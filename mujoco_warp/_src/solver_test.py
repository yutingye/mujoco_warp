# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Tests for solver functions."""

import dataclasses
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import ConeType
from mujoco_warp import SolverType
from mujoco_warp import test_data
from mujoco_warp._src import island
from mujoco_warp._src import solver
from mujoco_warp._src import types

# tolerance for difference between MuJoCo and MJWarp solver calculations - mostly
# due to float precision
_TOLERANCE = 5e-3


def _assert_eq(a, b, name):
  tol = _TOLERANCE * 20  # avoid test noise
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


def _sparse_qfrc_constraint_reference(
  nefc,
  njmax,
  rownnz,
  rowadr,
  colind,
  jacobian,
  force,
  dof_cdof,
  changed,
  done,
  initial,
  compact,
):
  """Sequential float32 reference for the world-owned sparse J.T @ force."""
  result = np.array(initial, dtype=np.float32, copy=True)
  for worldid in range(len(nefc)):
    if done[worldid] or changed[worldid] == 0:
      continue
    for efcid in range(min(int(nefc[worldid]), njmax)):
      row_force = np.float32(force[worldid, efcid])
      if row_force == np.float32(0.0):
        continue
      for offset in range(int(rownnz[worldid, efcid])):
        sparseid = int(rowadr[worldid, efcid]) + offset
        dofid = int(colind[worldid, 0, sparseid])
        if compact:
          dofid = int(dof_cdof[worldid, dofid])
          if dofid < 0:
            continue
        contribution = np.float32(np.float32(jacobian[worldid, 0, sparseid]) * row_force)
        result[worldid, dofid] = np.float32(result[worldid, dofid] + contribution)
  return result


def _launch_sparse_qfrc_constraint(
  nefc,
  njmax,
  rownnz,
  rowadr,
  colind,
  jacobian,
  force,
  dof_cdof,
  changed,
  done,
  initial,
  compact,
  zero_first=False,
):
  """Launch the selected accumulation kernel with independently owned inputs."""
  output = wp.array(np.array(initial, dtype=np.float32, copy=True), dtype=float)
  changed_array = wp.array(np.asarray(changed, dtype=np.int32), dtype=int)
  done_array = wp.array(np.asarray(done, dtype=np.bool_), dtype=bool)
  if zero_first:
    wp.launch(
      solver._zero_qfrc_constraint_sparse,
      dim=(len(nefc), initial.shape[1]),
      inputs=[changed_array, done_array],
      outputs=[output],
    )
  wp.launch(
    solver._update_constraint_init_qfrc_constraint_sparse(compact),
    dim=len(nefc),
    inputs=[
      wp.array(np.asarray(nefc, dtype=np.int32), dtype=int),
      wp.array(np.asarray(rownnz, dtype=np.int32), dtype=int),
      wp.array(np.asarray(rowadr, dtype=np.int32), dtype=int),
      wp.array(np.asarray(colind, dtype=np.int32), dtype=int),
      wp.array(np.asarray(jacobian, dtype=np.float32), dtype=float),
      wp.array(np.asarray(force, dtype=np.float32), dtype=float),
      wp.array(np.asarray(dof_cdof, dtype=np.int32), dtype=int),
      njmax,
      changed_array,
      done_array,
    ],
    outputs=[output],
    block_dim=32,
  )
  wp.synchronize()
  return output.numpy()


@wp.kernel
def _single_writer_atomic_product_reference(
  # In:
  jacobian: wp.array2d[float],
  force: wp.array2d[float],
  count: wp.array[int],
  # Out:
  output: wp.array2d[float],
):
  """Device reference for the retained multiply-plus-atomic primitive."""
  worldid = wp.tid()
  for i in range(count[worldid]):
    wp.atomic_add(output[worldid], 0, jacobian[worldid, i] * force[worldid, i])


class SparseQfrcConstraintTest(parameterized.TestCase):
  @parameterized.named_parameters(
    ("registered_order", (2**24, 1.0, -(2**24)), np.float32(0.0)),
    ("permuted_order", (2**24, -(2**24), 1.0), np.float32(1.0)),
  )
  def test_world_owned_accumulation_matches_ordered_float32_reference(self, ordered_values, first_expected):
    nefc = np.array([7], dtype=np.int32)
    njmax = 6
    rownnz = np.array([[1, 1, 1, 0, 1, 1, 1]], dtype=np.int32)
    rowadr = np.array([[0, 1, 2, 3, 3, 4, 5]], dtype=np.int32)
    colind = np.array([[[0, 0, 0, 1, 2, 0]]], dtype=np.int32)
    jacobian = np.array([[list(ordered_values) + [999.0, 3.0, 777.0]]], dtype=np.float32)
    force = np.array([[1.0, 1.0, 1.0, 1.0, 0.0, 2.0, 1.0]], dtype=np.float32)
    dof_cdof = np.array([[0, 1, 2]], dtype=np.int32)
    changed = np.array([1], dtype=np.int32)
    done = np.array([False])
    initial = np.zeros((1, 4), dtype=np.float32)

    expected = _sparse_qfrc_constraint_reference(
      nefc,
      njmax,
      rownnz,
      rowadr,
      colind,
      jacobian,
      force,
      dof_cdof,
      changed,
      done,
      initial,
      compact=False,
    )
    self.assertEqual(expected[0, 0], first_expected)
    np.testing.assert_array_equal(expected[0, 1:], np.array([0.0, 6.0, 0.0], dtype=np.float32))

    repeated = []
    for _ in range(4):
      got = _launch_sparse_qfrc_constraint(
        nefc,
        njmax,
        rownnz,
        rowadr,
        colind,
        jacobian,
        force,
        dof_cdof,
        changed,
        done,
        initial,
        compact=False,
      )
      np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
      repeated.append(got.view(np.uint32))
    for got in repeated[1:]:
      np.testing.assert_array_equal(got, repeated[0])

  @parameterized.named_parameters(
    ("identity", (0, 1, 2)),
    ("permuted", (2, 0, 1)),
    ("inactive", (0, -1, 1)),
    ("duplicate", (0, 0, 1)),
  )
  def test_compact_mapping_matches_ordered_reference(self, mapping):
    nefc = np.array([4], dtype=np.int32)
    njmax = 4
    rownnz = np.ones((1, 4), dtype=np.int32)
    rowadr = np.array([[0, 1, 2, 3]], dtype=np.int32)
    colind = np.array([[[0, 1, 2, 1]]], dtype=np.int32)
    jacobian = np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32)
    force = np.ones((1, 4), dtype=np.float32)
    dof_cdof = np.array([mapping], dtype=np.int32)
    changed = np.array([1], dtype=np.int32)
    done = np.array([False])
    initial = np.zeros((1, 5), dtype=np.float32)

    expected = _sparse_qfrc_constraint_reference(
      nefc,
      njmax,
      rownnz,
      rowadr,
      colind,
      jacobian,
      force,
      dof_cdof,
      changed,
      done,
      initial,
      compact=True,
    )
    got = _launch_sparse_qfrc_constraint(
      nefc,
      njmax,
      rownnz,
      rowadr,
      colind,
      jacobian,
      force,
      dof_cdof,
      changed,
      done,
      initial,
      compact=True,
    )
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(got[0, 3:], np.zeros(2, dtype=np.float32))

  @parameterized.product(compact=(False, True), stable_fast=(False, True))
  def test_done_and_stable_fast_worlds_preserve_output(self, compact, stable_fast):
    nefc = np.ones(3, dtype=np.int32)
    njmax = 1
    rownnz = np.ones((3, 1), dtype=np.int32)
    rowadr = np.zeros((3, 1), dtype=np.int32)
    colind = np.zeros((3, 1, 1), dtype=np.int32)
    jacobian = np.array([[[2.0]], [[3.0]], [[4.0]]], dtype=np.float32)
    force = np.ones((3, 1), dtype=np.float32)
    dof_cdof = np.zeros((3, 1), dtype=np.int32)
    changed = np.array([1, 0, 1], dtype=np.int32) if stable_fast else nefc.copy()
    done = np.array([False, False, True])
    initial = np.array([[0.0], [17.0 if stable_fast else 0.0], [23.0]], dtype=np.float32)

    expected = _sparse_qfrc_constraint_reference(
      nefc,
      njmax,
      rownnz,
      rowadr,
      colind,
      jacobian,
      force,
      dof_cdof,
      changed,
      done,
      initial,
      compact,
    )
    got = _launch_sparse_qfrc_constraint(
      nefc,
      njmax,
      rownnz,
      rowadr,
      colind,
      jacobian,
      force,
      dof_cdof,
      changed,
      done,
      initial,
      compact,
    )
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
    self.assertEqual(got[2, 0], np.float32(23.0))
    if stable_fast:
      self.assertEqual(got[1, 0], np.float32(17.0))

  def test_zero_then_accumulate_clears_only_rebuilt_worlds_and_padding(self):
    nefc = np.ones(3, dtype=np.int32)
    njmax = 1
    rownnz = np.ones((3, 1), dtype=np.int32)
    rowadr = np.zeros((3, 1), dtype=np.int32)
    colind = np.zeros((3, 1, 1), dtype=np.int32)
    jacobian = np.array([[[2.0]], [[3.0]], [[4.0]]], dtype=np.float32)
    force = np.ones((3, 1), dtype=np.float32)
    dof_cdof = np.zeros((3, 1), dtype=np.int32)
    changed = np.array([1, 0, 1], dtype=np.int32)
    done = np.array([False, False, True])
    poisoned = np.full((3, 5), np.float32(12345.0), dtype=np.float32)
    zeroed = poisoned.copy()
    zeroed[0] = 0.0

    expected = _sparse_qfrc_constraint_reference(
      nefc,
      njmax,
      rownnz,
      rowadr,
      colind,
      jacobian,
      force,
      dof_cdof,
      changed,
      done,
      zeroed,
      compact=True,
    )
    got = _launch_sparse_qfrc_constraint(
      nefc,
      njmax,
      rownnz,
      rowadr,
      colind,
      jacobian,
      force,
      dof_cdof,
      changed,
      done,
      poisoned,
      compact=True,
      zero_first=True,
    )
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(got[0, 1:], np.zeros(4, dtype=np.float32))
    np.testing.assert_array_equal(got[1:], poisoned[1:])

  def test_retained_atomic_primitive_matches_device_reference(self):
    tiny = np.nextafter(np.float32(0.0), np.float32(1.0))
    values = np.array(
      [
        [np.float32(-0.0), 0.0, 0.0],
        [tiny, tiny, -tiny],
      ],
      dtype=np.float32,
    )
    forces = np.array([[-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    nefc = np.array([1, 3], dtype=np.int32)
    rownnz = np.array([[1, 0, 0], [1, 1, 1]], dtype=np.int32)
    rowadr = np.array([[0, 1, 1], [0, 1, 2]], dtype=np.int32)
    colind = np.zeros((2, 1, values.shape[1]), dtype=np.int32)
    initial = np.array([[np.float32(-0.0)], [np.float32(0.0)]], dtype=np.float32)

    got = _launch_sparse_qfrc_constraint(
      nefc,
      values.shape[1],
      rownnz,
      rowadr,
      colind,
      values[:, None, :],
      forces,
      np.zeros((2, 1), dtype=np.int32),
      np.ones(2, dtype=np.int32),
      np.zeros(2, dtype=np.bool_),
      initial,
      compact=False,
    )
    reference = wp.array(initial, dtype=float)
    wp.launch(
      _single_writer_atomic_product_reference,
      dim=len(nefc),
      inputs=[
        wp.array(values, dtype=float),
        wp.array(forces, dtype=float),
        wp.array(nefc, dtype=int),
      ],
      outputs=[reference],
      block_dim=32,
    )
    wp.synchronize()
    reference_bits = reference.numpy().view(np.uint32)
    np.testing.assert_array_equal(got.view(np.uint32), reference_bits)
    self.assertEqual(reference_bits[0, 0], np.uint32(0), "-0 + +0 must produce positive zero")

  def test_update_constraint_launch_contract_and_storage_ownership(self):
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE, "opt.iterations": 0},
    )
    ctx = solver._create_solver_context(m, d)
    calls = []

    def record_launch(kernel, *, dim, inputs, outputs, **kwargs):
      calls.append({"kernel": kernel, "dim": dim, "inputs": inputs, "outputs": outputs, **kwargs})

    with mock.patch.object(solver.wp, "launch", side_effect=record_launch):
      solver._update_constraint(m, d, ctx)

    qfrc_calls = [call for call in calls if call["outputs"] == [d.qfrc_constraint]]
    self.assertLen(qfrc_calls, 2)
    accumulation = qfrc_calls[1]
    self.assertIs(accumulation["kernel"], solver._update_constraint_init_qfrc_constraint_sparse(False))
    self.assertEqual(accumulation["dim"], d.nworld)
    self.assertEqual(accumulation["block_dim"], 32)
    self.assertEqual(accumulation["inputs"][7], d.njmax)
    for input_value in accumulation["inputs"]:
      if hasattr(input_value, "ptr"):
        self.assertNotEqual(input_value.ptr, d.qfrc_constraint.ptr)


def _elliptic_dense_hessian_reference(m, d, ctx):
  contact_dim = d.contact.dim.numpy()
  contact_dist = d.contact.dist.numpy()
  contact_efc_address = d.contact.efc_address.numpy()
  contact_friction = d.contact.friction.numpy()
  contact_includemargin = d.contact.includemargin.numpy()
  contact_worldid = d.contact.worldid.numpy()
  efc_D = d.efc.D.numpy()
  efc_J = d.efc.J.numpy()
  efc_state = d.efc.state.numpy()
  impratio_invsqrt = m.opt.impratio_invsqrt.numpy()
  jaref = ctx.Jaref.numpy()
  h = np.zeros((d.nworld, m.nv, m.nv), dtype=np.float64)

  for conid in range(d.nacon.numpy()[0]):
    if contact_dist[conid] - contact_includemargin[conid] >= 0.0:
      continue
    worldid = contact_worldid[conid]
    efcid0 = contact_efc_address[conid, 0]
    if efcid0 < 0 or efc_state[worldid, efcid0] != types.ConstraintState.CONE.value:
      continue

    condim = contact_dim[conid]
    friction = contact_friction[conid]
    mu = friction[0] * impratio_invsqrt[worldid % impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    dm = efc_D[worldid, efcid0] / (mu2 * (1.0 + mu2))
    if dm == 0.0:
      continue

    u = np.zeros(condim)
    scale = np.zeros(condim)
    u[0] = jaref[worldid, efcid0] * mu
    scale[0] = mu
    jac = np.zeros((condim, m.nv))
    for dim in range(condim):
      efcid = contact_efc_address[conid, dim]
      if efcid < 0:
        continue
      if dim > 0:
        scale[dim] = friction[dim - 1]
        u[dim] = jaref[worldid, efcid] * scale[dim]
      jac[dim] = efc_J[worldid, efcid, : m.nv]

    t = max(np.linalg.norm(u[1:]), types.MJ_MINVAL)
    ttt = max(t * t * t, types.MJ_MINVAL)
    cone = np.zeros((condim, condim))
    for dim1 in range(condim):
      for dim2 in range(dim1 + 1):
        if dim1 == 0 and dim2 == 0:
          value = 1.0
        elif dim2 == 0:
          value = -mu / t * u[dim1]
        else:
          value = mu * u[0] / ttt * u[dim1] * u[dim2]
          if dim1 == dim2:
            value += mu2 - mu * u[0] / t
        value *= dm * scale[dim1] * scale[dim2]
        cone[dim1, dim2] = value
        cone[dim2, dim1] = value

    h[worldid] += np.triu(jac.T @ cone @ jac)

  return h


@wp.kernel
def _eval_elliptic_delta(
  # In:
  alpha: float,
  d_values: wp.array[float],
  frictionloss_values: wp.array[float],
  quad: wp.vec3,
  quad1: wp.vec3,
  quad2: wp.vec3,
  friction: types.vec5,
  # Out:
  result_out: wp.array[wp.vec3],
):
  result_out[0] = solver._compute_efc_eval_pt_elliptic(
    0,
    alpha,
    0,
    0,
    1.0,
    int(types.ConstraintType.CONTACT_ELLIPTIC),
    d_values,
    frictionloss_values,
    0.0,
    0.0,
    quad,
    friction,
    0,
    quad1,
    quad2,
  )


class SolverTest(parameterized.TestCase):
  def test_newton_decrement_termination(self):
    """Newton stops when only its local model predicts convergence."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)

    wp.launch(
      solver._solve_done,
      dim=1,
      inputs=[
        1,
        wp.array([1.0e-6], dtype=float),
        2,
        wp.array([1.0], dtype=float),
        wp.array([4.0e-12], dtype=float),
        wp.array([1.0e-6], dtype=float),
        wp.array([2.0e-6], dtype=float),
        done,
      ],
      outputs=[solver_niter, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)

  # Transition cases use powers of two so the exact delta is below the absolute-cost ulp.
  @parameterized.named_parameters(
    ("middle_zone", 1.0e-4, (0.0, 0.0, 0.0), (0.5, 1.0e-4, 1.0), (0.0, 0.0, 1.0e8), (-0.5, -5000.0, 1.0)),
    (
      "quadratic_zone",
      1.0e-4,
      (1.25e7, -5000.0, 0.5),
      (-2.0, 0.0, 1.0),
      (0.0, 0.0, 1.0),
      (-0.5, -5000.0, 1.0),
    ),
    (
      "cone_to_quadratic",
      2.44140625e-4,
      (33546241.0, -8192.0, 33554432.0),
      (-0.999755859375, -1.0, 1.0),
      (-1.0, 1.0, 16777216.0),
      (0.5, 8192.0, 67108864.0),
    ),
    (
      "quadratic_to_cone",
      2.44140625e-4,
      (33546241.0, -8192.0, 33554432.0),
      (-1.0, 1.0, 0.9995117783546448),
      (0.999755859375, 1.0, 16777216.0),
      (-0.5, 0.0, 0.0),
    ),
    (
      "satisfied_to_quadratic",
      2.44140625e-4,
      (1.0, -16384.0, 67108864.0),
      (2.44140625e-4, -2.0, 0.0),
      (0.0, 0.0, 16777216.0),
      (1.0, 16384.0, 134217728.0),
    ),
  )
  def test_elliptic_shifted_cost_preserves_small_delta(self, alpha, quad, quad1, quad2, expected):
    """Elliptic cost deltas remain visible below the absolute-cost ulp."""
    result = wp.empty(1, dtype=wp.vec3)
    wp.launch(
      _eval_elliptic_delta,
      dim=1,
      inputs=[
        alpha,
        wp.zeros(1, dtype=float),
        wp.zeros(1, dtype=float),
        wp.vec3(*quad),
        wp.vec3(*quad1),
        wp.vec3(*quad2),
        types.vec5(1.0, 0.0, 0.0, 0.0, 0.0),
      ],
      outputs=[result],
    )

    np.testing.assert_allclose(result.numpy()[0], expected, rtol=1.0e-6, atol=1.0e-6)

  def test_M_fullm_upper_indices_are_row_sorted(self):
    """Sparse M seeding uses upper-triangle row-sorted writes."""
    _, _, m, _ = test_data.fixture("humanoid/humanoid.xml")

    lower_row = np.repeat(np.arange(m.nv), m.M_rownnz.numpy())
    lower_col = m.M_colind.numpy()
    upper_row = m.M_fullm_upper_i.numpy()
    upper_col = m.M_fullm_upper_j.numpy()
    upper_elemid = m.M_fullm_upper_elemid.numpy()

    self.assertEqual(upper_row.size, lower_row.size)
    self.assertTrue(np.all(upper_row <= upper_col))
    self.assertTrue(np.all(upper_row[:-1] <= upper_row[1:]))
    np.testing.assert_array_equal(upper_row, lower_col[upper_elemid])
    np.testing.assert_array_equal(upper_col, lower_row[upper_elemid])

  @parameterized.product(
    cone=tuple(ConeType),
    solver_=tuple(SolverType),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_constraint_update(self, cone, solver_, jacobian):
    """Tests _update_constraint function is correct."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={"opt.solver": solver_, "opt.cone": cone, "opt.jacobian": jacobian, "opt.iterations": 0},
      )

      def update_constraints(qacc):
        jaref = np.zeros(mjd.nefc, dtype=float)
        cost = np.zeros(1)
        mujoco.mj_mulJacVec(mjm, mjd, jaref, qacc)
        mujoco.mj_constraintUpdate(mjm, mjd, jaref - mjd.efc_aref, cost, 0)

      update_constraints(mjd.qacc)

      # solve with 0 iterations just initializes constraints and then exits
      d.efc.force.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      ctx = solver._create_solver_context(m, d)
      solver._solve(m, d, ctx)

      # Get the ordering indices based on efc_force, efc_state for MJWarp
      nefc = d.nefc.numpy()[0]
      efc_force = d.efc.force.numpy()[0, :nefc]
      efc_state = d.efc.state.numpy()[0, :nefc]
      # Get the ordering indices based on efc_force, efc_state for MuJoCo
      mjd_efc_force = mjd.efc_force[:nefc]
      mjd_efc_state = mjd.efc_state[:nefc]

      # Create sorting keys using lexsort (more efficient for multiple keys)
      d_sort_indices = np.lexsort((efc_force, efc_state))
      mjd_sort_indices = np.lexsort((mjd_efc_force, mjd_efc_state))

      solver.init_context(m, d, ctx, grad=False)
      qfrc_constraint = d.qfrc_constraint.numpy()[0]

      efc_sorted_force = efc_force[d_sort_indices]
      efc_sorted_state = efc_state[d_sort_indices]
      mjd_sorted_force = mjd_efc_force[mjd_sort_indices]
      mjd_sorted_state = mjd_efc_state[mjd_sort_indices]

      _assert_eq(efc_sorted_state, mjd_sorted_state, "efc_state")
      _assert_eq(efc_sorted_force, mjd_sorted_force, "efc_force")
      _assert_eq(qfrc_constraint, mjd.qfrc_constraint, "qfrc_constraint")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_init_linesearch(self, cone, jacobian):
    """Test linesearch initialization."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={
          "opt.iterations": 0,
          "opt.ls_iterations": 1,
          "opt.cone": cone,
          "opt.jacobian": jacobian,
        },
      )

      # One step to obtain more non-zeros results
      mjw.step(m, d)

      # Create a SolverContext to access internal solver arrays
      ctx = solver._create_solver_context(m, d)
      solver._solve(m, d, ctx)

      # Calculate target values
      nefc = d.nefc.numpy()[0]
      ctx_search_np = ctx.search.numpy()[0]
      if m.is_sparse:
        efc_J_np = np.zeros((nefc, m.nv))
        mujoco.mju_sparse2dense(
          efc_J_np,
          d.efc.J.numpy()[0, 0],
          d.efc.J_rownnz.numpy()[0, :nefc],
          d.efc.J_rowadr.numpy()[0, :nefc],
          d.efc.J_colind.numpy()[0, 0],
        )
      else:
        efc_J_np = d.efc.J.numpy()[0, :nefc, : m.nv]
      efc_Ma_np = d.efc.Ma.numpy()[0]
      ctx_Jaref_np = ctx.Jaref.numpy()[0][:nefc]
      efc_D_np = d.efc.D.numpy()[0][:nefc]
      qfrc_smooth_np = d.qfrc_smooth.numpy()[0]

      target_mv = np.zeros(mjm.nv)
      mujoco.mj_mulM(mjm, mjd, target_mv, ctx_search_np)
      target_jv = efc_J_np @ ctx_search_np
      target_quad_gauss = np.array(
        [
          0.0,
          np.dot(ctx_search_np, efc_Ma_np - qfrc_smooth_np),
          0.5 * np.dot(ctx_search_np, target_mv),
        ]
      )
      target_quad = np.transpose(
        np.vstack(
          [
            0.5 * ctx_Jaref_np * ctx_Jaref_np * efc_D_np,
            target_jv * ctx_Jaref_np * efc_D_np,
            0.5 * target_jv * target_jv * efc_D_np,
          ]
        )
      )

      # Reset and launch linesearch
      ctx.jv.fill_(wp.inf)
      ctx.search_unchanged.fill_(False)
      solver._linesearch(m, d, ctx)

      # mv and jv are always written
      ctx_mv = ctx.mv.numpy()[0]
      ctx_jv = ctx.jv.numpy()[0]
      _assert_eq(ctx_mv, target_mv, "mv")
      _assert_eq(ctx_jv[:nefc], target_jv[:nefc], "jv")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC), jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  )
  def test_update_gradient_CG(self, cone, jacobian):
    """Test _update_gradient function is correct for the CG solver."""
    mjm, mjd, m, d = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=0,
      overrides={"opt.cone": cone, "opt.solver": SolverType.CG, "opt.jacobian": jacobian, "opt.iterations": 0},
    )

    # Create SolverContext and initialize
    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)

    # Calculate Mgrad with Mujoco C
    mj_Mgrad = np.zeros(shape=(1, mjm.nv), dtype=float)
    mj_grad = np.tile(ctx.grad.numpy()[:, : mjm.nv], (1, 1))
    mujoco.mj_solveM(mjm, mjd, mj_Mgrad, mj_grad)

    ctx_Mgrad = ctx.Mgrad.numpy()[0, : mjm.nv]
    _assert_eq(ctx_Mgrad, mj_Mgrad[0], name="Mgrad")

  def test_linesearch_accepts_sub_float32_improvement(self):
    """Line search should not lose small improvements on large absolute costs."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
    )

    ctx = solver._create_solver_context(m, d)

    d.ne = wp.array([0], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([1], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M = wp.zeros(d.M.shape, dtype=float)
    d.qacc = wp.zeros(d.qacc.shape, dtype=float)
    d.efc.Ma = wp.zeros(d.efc.Ma.shape, dtype=float)
    d.qfrc_smooth = wp.zeros(d.qfrc_smooth.shape, dtype=float)

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, 0, 0] = 1.0
    d.efc.J = wp.array(efc_j, dtype=float)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, 0] = 0.004
    d.efc.D = wp.array(efc_d, dtype=float)
    d.efc.frictionloss = wp.zeros(d.efc.frictionloss.shape, dtype=float)

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search = wp.array(search, dtype=float)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, 0] = -1.0
    ctx.Jaref = wp.array(jaref, dtype=float)
    ctx.search_dot = wp.array([1.0], dtype=float)
    ctx.done = wp.array([False], dtype=bool)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    self.assertGreater(d.qacc.numpy()[0, 0], 0.5)
    self.assertGreater(ctx.improvement.numpy()[0], 0.001)

    qfrc_smooth = np.zeros(d.qfrc_smooth.shape, dtype=np.float32)
    qfrc_smooth[0, 0] = -0.0005
    d.qfrc_smooth = wp.array(qfrc_smooth, dtype=float)
    d.qacc = wp.zeros(d.qacc.shape, dtype=float)
    d.efc.Ma = wp.zeros(d.efc.Ma.shape, dtype=float)

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = -2.0
    ctx.search = wp.array(search, dtype=float)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, 0] = 1.0
    ctx.Jaref = wp.array(jaref, dtype=float)
    ctx.search_dot = wp.array([4.0], dtype=float)
    ctx.done = wp.array([False], dtype=bool)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    self.assertLess(d.qacc.numpy()[0, 0], -1.0)
    self.assertLess(ctx.improvement.numpy()[0], 0.001)
    self.assertGreater(ctx.improvement.numpy()[0], 0.0004)

  def test_linesearch_requires_cost_improvement_to_converge(self):
    """Line search should not converge at an unimproved bound."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
    )
    ctx = solver._create_solver_context(m, d)

    # Exercise derivative convergence with a loose scaled tolerance.
    m.stat.meaninertia.fill_(1.0e9)
    d.ne = wp.array([1], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([4], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, :4, 0] = [1.0, -1.0, -1.0, 1.0]
    d.efc.J.assign(efc_j)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, :4] = [0.0030866014, 1.7318993, 4555.986, 0.14425136]
    d.efc.D.assign(efc_d)
    d.efc.frictionloss.zero_()

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search.assign(search)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, :4] = [-4.634305, 1.5213286, 0.03916324, 1.388601]
    ctx.Jaref.assign(jaref)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)

    solver._linesearch(m, d, ctx)

    self.assertGreater(d.qacc.numpy()[0, 0], 0.03)
    self.assertGreater(ctx.improvement.numpy()[0], 5.0e-4)

  @parameterized.parameters(
    (ConeType.PYRAMIDAL, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.ELLIPTIC, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.PYRAMIDAL, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.ELLIPTIC, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.ELLIPTIC, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.ELLIPTIC, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_solve(self, cone, solver_, iterations, ls_iterations, jacobian):
    """Tests solve."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={
          "opt.jacobian": jacobian,
          "opt.cone": cone,
          "opt.solver": solver_,
          "opt.iterations": iterations,
          "opt.ls_iterations": ls_iterations,
        },
      )

      mujoco.mj_forward(mjm, mjd)

      d.qacc.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      d.efc.force.fill_(wp.inf)

      if solver_ == mujoco.mjtSolver.mjSOL_CG:
        mjw.factor_m(m, d)
      mjw.solve(m, d)

      def cost(qacc):
        jaref = np.zeros(mjd.nefc, dtype=float)
        cost = np.zeros(1)
        mujoco.mj_mulJacVec(mjm, mjd, jaref, qacc)
        mujoco.mj_constraintUpdate(mjm, mjd, jaref - mjd.efc_aref, cost, 0)
        return cost

      mj_cost = cost(mjd.qacc)
      mjwarp_cost = cost(d.qacc.numpy()[0])
      self.assertLessEqual(mjwarp_cost, mj_cost * 1.025)

      if m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON:
        _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
        _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")
        _assert_eq(d.efc.force.numpy()[0, : mjd.nefc], mjd.efc_force, "efc_force")

  def test_solve_elliptic_sparse_diagonal_inertia(self):
    """Sparse elliptic Newton solve over diagonal-inertia bodies must not NaN (jtcj sizing)."""
    n = 12  # 72 dofs -> sparse path
    bodies = "".join(
      f'<body pos="{(i % 4) * 0.25 - 0.4:.3f} {(i // 4) * 0.25 - 0.3:.3f} 0.020">'
      f'<freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5"/></body>'
      for i in range(n)
    )
    xml = f"""
    <mujoco>
      <option cone="elliptic" solver="Newton" jacobian="sparse" iterations="20" ls_iterations="20" integrator="implicitfast"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 .1" friction="1 0.01 0.001"/>
        {bodies}
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertTrue(m.is_sparse)

    mjd.qvel[0::6] = 1.5  # slide -> cone middle zone
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 0)

    d = mjw.put_data(mjm, mjd)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    mjw.solve(m, d)

    qacc = d.qacc.numpy()[0]
    self.assertTrue(np.all(np.isfinite(qacc)), "Newton solve produced non-finite qacc")
    _assert_eq(qacc, mjd.qacc, "qacc")

  def test_elliptic_dense_hessian(self):
    """Structured dense cone contraction matches the reference Hessian."""
    condims = (3, 4, 6)
    bodies = "".join(
      f'<body pos="{i * 0.25 - 0.25:.3f} 0 0.020">'
      f'<freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="{condim}"/></body>'
      for i, condim in enumerate(condims)
    )
    xml = f"""
    <mujoco>
      <option cone="elliptic" solver="Newton" jacobian="dense" iterations="20" ls_iterations="20"/>
      <worldbody>
        <geom type="plane" size="5 5 .1" friction="1 0.01 0.001" condim="1"/>
        {bodies}
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertFalse(m.is_sparse)

    mjd.qvel[0::6] = 1.5
    mujoco.mj_forward(mjm, mjd)
    self.assertEqual(set(mjd.contact.dim[: mjd.ncon]), set(condims))

    d = mjw.put_data(mjm, mjd)
    ctx = solver._create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    ctx.h.zero_()
    ctx.done.fill_(False)

    if wp.get_device().is_cuda:
      dim_block = (wp.get_device().sm_count * 6 * 256 + m.dof_tri_row.size - 1) // m.dof_tri_row.size
    else:
      dim_block = d.naconmax
    nblocks_perblock = (d.naconmax + dim_block - 1) // dim_block
    wp.launch(
      solver._update_gradient_JTCJ_dense,
      dim=(dim_block, m.dof_tri_row.size),
      inputs=[
        m.opt.impratio_invsqrt,
        m.dof_tri_row,
        m.dof_tri_col,
        d.contact.dist,
        d.contact.includemargin,
        d.contact.friction,
        d.contact.dim,
        d.contact.efc_address,
        d.contact.worldid,
        d.efc.J,
        d.efc.D,
        d.efc.state,
        d.naconmax,
        d.nacon,
        ctx.Jaref,
        ctx.done,
        nblocks_perblock,
        dim_block,
      ],
      outputs=[ctx.h],
    )

    np.testing.assert_allclose(
      ctx.h.numpy()[:, : m.nv, : m.nv],
      _elliptic_dense_hessian_reference(m, d, ctx),
      rtol=1e-5,
      atol=1e-6,
    )

  @parameterized.parameters(
    (ConeType.PYRAMIDAL, SolverType.CG, 25, 5),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 2, 4),
  )
  def test_solve_batch(self, cone, solver_, iterations, ls_iterations):
    """Tests solve (batch)."""
    mjm0, mjd0, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=0,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart0 = mjd0.qacc_warmstart.copy()
    mujoco.mj_forward(mjm0, mjd0)
    mjd0.qacc_warmstart = qacc_warmstart0

    mjm1, mjd1, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=2,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart1 = mjd1.qacc_warmstart.copy()
    mujoco.mj_forward(mjm1, mjd1)
    mjd1.qacc_warmstart = qacc_warmstart1

    mjm2, mjd2, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=1,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart2 = mjd2.qacc_warmstart.copy()
    mujoco.mj_forward(mjm2, mjd2)
    mjd2.qacc_warmstart = qacc_warmstart2

    nefc_active = mjd0.nefc + mjd1.nefc + mjd2.nefc
    ne_active = mjd0.ne + mjd1.ne + mjd2.ne

    mjm, mjd, m, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    d = mjw.put_data(mjm, mjd, nworld=3, njmax=2 * nefc_active)

    d.nefc = wp.array([nefc_active, nefc_active, nefc_active], dtype=wp.int32, ndim=1)
    d.ne = wp.array([ne_active, ne_active, ne_active], dtype=wp.int32, ndim=1)

    qacc_warmstart = np.vstack(
      [
        np.expand_dims(qacc_warmstart0, axis=0),
        np.expand_dims(qacc_warmstart1, axis=0),
        np.expand_dims(qacc_warmstart2, axis=0),
      ]
    )

    def _csr_M(mjmw, mjdw):
      return np.asarray(mjdw.M, dtype=np.float32)

    M = np.stack([_csr_M(mjm0, mjd0), _csr_M(mjm1, mjd1), _csr_M(mjm2, mjd2)])
    qacc_smooth = np.vstack(
      [
        np.expand_dims(mjd0.qacc_smooth, axis=0),
        np.expand_dims(mjd1.qacc_smooth, axis=0),
        np.expand_dims(mjd2.qacc_smooth, axis=0),
      ]
    )
    qfrc_smooth = np.vstack(
      [
        np.expand_dims(mjd0.qfrc_smooth, axis=0),
        np.expand_dims(mjd1.qfrc_smooth, axis=0),
        np.expand_dims(mjd2.qfrc_smooth, axis=0),
      ]
    )

    # Reshape the Jacobians
    efc_J0 = mjd0.efc_J.reshape((mjd0.nefc, mjm0.nv))
    efc_J1 = mjd1.efc_J.reshape((mjd1.nefc, mjm1.nv))
    efc_J2 = mjd2.efc_J.reshape((mjd2.nefc, mjm2.nv))

    if m.is_sparse:
      nv = m.nv
      njmax = d.njmax
      J_rownnz = np.zeros((3, njmax), dtype=np.int32)
      J_rowadr = np.zeros((3, njmax), dtype=np.int32)
      J_colind = np.zeros((3, 1, njmax * nv), dtype=np.int32)
      J_vals = np.zeros((3, 1, njmax * nv), dtype=np.float32)

      for w, efc_Jw, nefc_w in [(0, efc_J0, mjd0.nefc), (1, efc_J1, mjd1.nefc), (2, efc_J2, mjd2.nefc)]:
        offset = 0
        for i in range(nefc_w):
          cols = np.nonzero(efc_Jw[i])[0]
          J_rowadr[w, i] = offset
          J_rownnz[w, i] = len(cols)
          J_colind[w, 0, offset : offset + len(cols)] = cols
          J_vals[w, 0, offset : offset + len(cols)] = efc_Jw[i, cols]
          offset += len(cols)

      d.efc.J = wp.from_numpy(J_vals, dtype=wp.float32)
      d.efc.J_rownnz = wp.from_numpy(J_rownnz, dtype=wp.int32)
      d.efc.J_rowadr = wp.from_numpy(J_rowadr, dtype=wp.int32)
      d.efc.J_colind = wp.from_numpy(J_colind, dtype=wp.int32)
    else:
      efc_J_fill = np.zeros((3, d.njmax_pad, m.nv_pad))
      efc_J_fill[0, : mjd0.nefc, : mjm0.nv] = efc_J0
      efc_J_fill[1, : mjd1.nefc, : mjm1.nv] = efc_J1
      efc_J_fill[2, : mjd2.nefc, : mjm2.nv] = efc_J2
      d.efc.J = wp.from_numpy(efc_J_fill, dtype=wp.float32)

    # Similarly for D and aref values
    efc_D0 = mjd0.efc_D[: mjd0.nefc]
    efc_D1 = mjd1.efc_D[: mjd1.nefc]
    efc_D2 = mjd2.efc_D[: mjd2.nefc]

    efc_D_fill = np.zeros((3, d.njmax))
    efc_D_fill[0, : mjd0.nefc] = efc_D0
    efc_D_fill[1, : mjd1.nefc] = efc_D1
    efc_D_fill[2, : mjd2.nefc] = efc_D2

    efc_aref0 = mjd0.efc_aref[: mjd0.nefc]
    efc_aref1 = mjd1.efc_aref[: mjd1.nefc]
    efc_aref2 = mjd2.efc_aref[: mjd2.nefc]

    efc_aref_fill = np.zeros((3, d.njmax))
    efc_aref_fill[0, : mjd0.nefc] = efc_aref0
    efc_aref_fill[1, : mjd1.nefc] = efc_aref1
    efc_aref_fill[2, : mjd2.nefc] = efc_aref2

    d.qacc_warmstart = wp.from_numpy(qacc_warmstart, dtype=wp.float32)
    d.M = wp.from_numpy(M, dtype=wp.float32)
    d.qacc_smooth = wp.from_numpy(qacc_smooth, dtype=wp.float32)
    d.qfrc_smooth = wp.from_numpy(qfrc_smooth, dtype=wp.float32)
    d.efc.D = wp.from_numpy(efc_D_fill, dtype=wp.float32)
    d.efc.aref = wp.from_numpy(efc_aref_fill, dtype=wp.float32)

    if solver_ == SolverType.CG:
      m0 = mjw.put_model(mjm0)
      d0 = mjw.put_data(mjm0, mjd0)
      mjw.factor_m(m0, d0)
      qLD0 = d0.qLD.numpy()

      m1 = mjw.put_model(mjm1)
      d1 = mjw.put_data(mjm1, mjd1)
      mjw.factor_m(m1, d1)
      qLD1 = d1.qLD.numpy()

      m2 = mjw.put_model(mjm2)
      d2 = mjw.put_data(mjm2, mjd2)
      mjw.factor_m(m2, d2)
      qLD2 = d2.qLD.numpy()

      qLD = np.vstack([qLD0, qLD1, qLD2])
      d.qLD = wp.from_numpy(qLD, dtype=wp.float32)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    solver.solve(m, d)

    def cost(m, d, qacc):
      jaref = np.zeros(d.nefc, dtype=float)
      cost = np.zeros(1)
      mujoco.mj_mulJacVec(m, d, jaref, qacc)
      mujoco.mj_constraintUpdate(m, d, jaref - d.efc_aref, cost, 0)
      return cost

    mj_cost0 = cost(mjm0, mjd0, mjd0.qacc)
    mjwarp_cost0 = cost(mjm0, mjd0, d.qacc.numpy()[0])
    self.assertLessEqual(mjwarp_cost0, mj_cost0 * 1.025)

    mj_cost1 = cost(mjm1, mjd1, mjd1.qacc)
    mjwarp_cost1 = cost(mjm1, mjd1, d.qacc.numpy()[1])
    self.assertLessEqual(mjwarp_cost1, mj_cost1 * 1.025)

    mj_cost2 = cost(mjm2, mjd2, mjd2.qacc)
    mjwarp_cost2 = cost(mjm2, mjd2, d.qacc.numpy()[2])
    self.assertLessEqual(mjwarp_cost2, mj_cost2 * 1.025)

    if m.opt.solver == SolverType.NEWTON:
      _assert_eq(d.qacc.numpy()[0], mjd0.qacc, "qacc0")
      _assert_eq(d.qacc.numpy()[1], mjd1.qacc, "qacc1")
      _assert_eq(d.qacc.numpy()[2], mjd2.qacc, "qacc2")

      _assert_eq(d.qfrc_constraint.numpy()[0], mjd0.qfrc_constraint, "qfrc_constraint0")
      _assert_eq(d.qfrc_constraint.numpy()[1], mjd1.qfrc_constraint, "qfrc_constraint1")
      _assert_eq(d.qfrc_constraint.numpy()[2], mjd2.qfrc_constraint, "qfrc_constraint2")

      # Get world 0 forces - equality constraints at start, inequality constraints later
      nieq0 = mjd0.nefc - mjd0.ne
      nieq1 = mjd1.nefc - mjd1.ne
      nieq2 = mjd2.nefc - mjd2.ne
      world0_eq_forces = d.efc.force.numpy()[0, : mjd0.ne]
      world0_ineq_forces = d.efc.force.numpy()[0, ne_active : ne_active + nieq0]
      world0_forces = np.concatenate([world0_eq_forces, world0_ineq_forces])
      _assert_eq(world0_forces, mjd0.efc_force, "efc_force0")

      # Get world 1 forces
      world1_eq_forces = d.efc.force.numpy()[1, : mjd1.ne]
      world1_ineq_forces = d.efc.force.numpy()[1, ne_active : ne_active + nieq1]
      world1_forces = np.concatenate([world1_eq_forces, world1_ineq_forces])
      _assert_eq(world1_forces, mjd1.efc_force, "efc_force1")

      # Get world 2 forces
      world2_eq_forces = d.efc.force.numpy()[2, : mjd2.ne]
      world2_ineq_forces = d.efc.force.numpy()[2, ne_active : ne_active + nieq2]
      world2_forces = np.concatenate([world2_eq_forces, world2_ineq_forces])
      _assert_eq(world2_forces, mjd2.efc_force, "efc_force2")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_frictionloss(self, jacobian):
    """Tests solver with frictionloss."""
    for keyframe in range(3):
      overrides = {"opt.jacobian": jacobian}
      _, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides=overrides,
      )
      mjw.solve(m, d)

      _assert_eq(d.nf.numpy()[0], mjd.nf, "nf")
      _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
      _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")
      _assert_eq(d.efc.force.numpy()[0, : mjd.nefc], mjd.efc_force, "efc_force")

  def test_incremental_vs_full_hessian(self):
    """Tests that incremental Hessian updates produce same result as full recomputation."""
    total_any_changes = False
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "humanoid/humanoid.xml",
        keyframe=keyframe,
        overrides={
          "opt.cone": ConeType.PYRAMIDAL,
          "opt.solver": SolverType.NEWTON,
          "opt.iterations": 5,
          "opt.ls_iterations": 10,
        },
      )

      def _run_solver(d, update_fn, track=False):
        """Run solver iterations with a given gradient update function."""
        d.qacc.zero_()
        d.qfrc_constraint.zero_()
        d.efc.force.zero_()
        ctx = solver._create_solver_context(m, d)
        solver.init_context(m, d, ctx, grad=True)
        any_changes = False
        ctx.search_unchanged.fill_(False)
        for _ in range(m.opt.iterations):
          solver._linesearch(m, d, ctx)
          if track:
            ctx.quad_changed_count.zero_()
          solver._update_constraint(m, d, ctx, track_changes=track)
          if track:
            wp.synchronize()
            if np.any(ctx.quad_changed_count.numpy() > 0):
              any_changes = True
          update_fn(m, d, ctx)
        return d.qacc.numpy().copy(), any_changes

      qacc_full, _ = _run_solver(mjw.put_data(mjm, mjd), solver._update_gradient)
      qacc_inc, any_changes = _run_solver(mjw.put_data(mjm, mjd), solver._update_gradient_incremental, track=True)
      total_any_changes = total_any_changes or any_changes

      _assert_eq(qacc_inc, qacc_full, f"qacc keyframe={keyframe}")

    self.assertTrue(total_any_changes, "no state changes detected across any keyframe")

  def test_qfrc_constraint_early_convergence(self):
    """Sparse qfrc_constraint must survive for a world that converges before the batch.

    The sparse solve clears qfrc_constraint each iteration and only rewrites
    unconverged worlds; a world that converges early must keep its value rather
    than be zeroed by a later iteration's clear. Uses CG, which has no post-solve
    recovery. World 0 rests on the floor (converges immediately, contacts active);
    world 1 is kicked so it takes several more iterations.
    """
    xml = """
    <mujoco>
      <option jacobian="sparse" solver="CG" iterations="20" ls_iterations="10"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 .1"/>
        <body pos="0 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".3 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".6 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".9 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    for _ in range(200):  # settle onto the floor: active contacts, warmstart near solution
      mujoco.mj_step(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    mjd.qacc_warmstart = mjd.qacc

    m = mjw.put_model(mjm)
    self.assertTrue(m.is_sparse)
    d = mjw.put_data(mjm, mjd, nworld=2)

    qvel = d.qvel.numpy()
    qvel[1] += 5.0  # kick world 1 only
    d.qvel = wp.array(qvel, dtype=float)

    mjw.step(m, d)

    nefc = d.nefc.numpy()
    efc_force = d.efc.force.numpy()
    niter = d.solver_niter.numpy()
    qfrc = np.abs(d.qfrc_constraint.numpy()).sum(axis=1)

    # Precondition: both worlds have active constraint forces and converge at
    # different iteration counts (world 0 early), the setup that triggers the bug.
    for w in range(2):
      self.assertGreater(np.abs(efc_force[w, : nefc[w]]).sum(), 0.0, f"world {w} has no constraint force")
    self.assertLess(niter[0], niter[1], "worlds did not converge at staggered iterations")

    self.assertGreater(qfrc[0], 0.0, "early-converged world was zeroed")
    self.assertGreater(qfrc[1], 0.0)


class LinesearchJvFusionTest(parameterized.TestCase):
  @parameterized.named_parameters(
    ("dense_small", False, 50, SolverType.NEWTON, ConeType.PYRAMIDAL, False, True),
    ("dense_large", False, 51, SolverType.NEWTON, ConeType.PYRAMIDAL, False, False),
    ("sparse_newton", True, 64, SolverType.NEWTON, ConeType.PYRAMIDAL, False, True),
    ("sparse_cg", True, 64, SolverType.CG, ConeType.PYRAMIDAL, False, False),
    ("sparse_elliptic", True, 64, SolverType.NEWTON, ConeType.ELLIPTIC, False, False),
    ("sparse_compact", False, 32, SolverType.NEWTON, ConeType.PYRAMIDAL, True, False),
  )
  def test_dispatch_matrix(self, sparse, nv, solver_type, cone, compact, expected_fused):
    m = mock.MagicMock()
    m.is_sparse = sparse
    m.nv = nv
    m.opt.solver = solver_type
    m.opt.cone = cone
    d = mock.MagicMock()
    d.nworld = 2
    d.njmax = 64
    ctx = mock.MagicMock()
    ctx.compact_d_full = mock.MagicMock() if compact else None
    ctx.compact_m_full = mock.MagicMock(is_sparse=True) if compact else None
    standalone_kernel = object()

    with (
      mock.patch.object(solver, "_mul_m_compact_aware"),
      mock.patch.object(solver, "_linesearch_jv_fused_kernel", return_value=standalone_kernel) as kernel_factory,
      mock.patch.object(solver.wp, "launch") as launch,
      mock.patch.object(solver, "_linesearch_iterative") as iterative,
    ):
      solver._linesearch(m, d, ctx)

    iterative.assert_called_once_with(m, d, ctx, expected_fused)
    if expected_fused:
      kernel_factory.assert_not_called()
      launch.assert_not_called()
    else:
      kernel_factory.assert_called_once()
      self.assertGreaterEqual(launch.call_count, 1)

  @staticmethod
  def _many_contact_xml():
    bodies = []
    for index in range(12):
      x = 0.2 * (index % 4)
      y = 0.2 * (index // 4)
      bodies.append(
        f'<body name="sphere{index}" pos="{x:.2f} {y:.2f} 0.04">'
        f'<freejoint/><geom type="sphere" size="0.05" mass="1"/></body>'
      )
    return f"""
    <mujoco>
      <option jacobian="sparse" solver="Newton" cone="pyramidal"
              iterations="4" ls_iterations="4">
        <flag warmstart="disable"/>
      </option>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1"/>
        {''.join(bodies)}
      </worldbody>
    </mujoco>
    """

  @staticmethod
  def _clone_context(ctx):
    replacements = {}
    for field in dataclasses.fields(ctx):
      value = getattr(ctx, field.name)
      replacements[field.name] = wp.clone(value) if hasattr(value, "numpy") else value
    return dataclasses.replace(ctx, **replacements)

  @staticmethod
  def _clone_data(d):
    return dataclasses.replace(
      d,
      qacc=wp.clone(d.qacc),
      efc=dataclasses.replace(d.efc, Ma=wp.clone(d.efc.Ma)),
    )

  @staticmethod
  def _standalone_linesearch(m, d, ctx):
    skip = ctx.search_unchanged
    solver._mul_m_compact_aware(m, d, ctx, ctx.mv, ctx.search, skip)
    wp.launch(
      solver._linesearch_jv_fused_kernel(True, m.nv, m.nv, False),
      dim=(d.nworld, d.njmax, 1),
      inputs=[
        d.nefc,
        d.efc.J_rownnz,
        d.efc.J_rowadr,
        d.efc.J_colind,
        d.efc.J,
        d.dof_cdof,
        ctx.search,
        skip,
      ],
      outputs=[ctx.jv],
    )
    solver._linesearch_iterative(m, d, ctx, False)

  @staticmethod
  def _fused_linesearch(m, d, ctx):
    skip = ctx.search_unchanged
    solver._mul_m_compact_aware(m, d, ctx, ctx.mv, ctx.search, skip)
    solver._linesearch_iterative(m, d, ctx, True)

  def test_forced_standalone_matches_fused_post_h_snapshot(self):
    with wp.ScopedDevice("cpu"):
      _, _, m, d = test_data.fixture(xml=self._many_contact_xml(), nworld=3)
      self.assertTrue(m.is_sparse)
      self.assertTrue(solver._use_incremental(m))

      ctx = solver._create_solver_context(m, d)
      solver.init_context(m, d, ctx, grad=True)
      self.assertTrue(np.all(d.nefc.numpy() > 32))

      active = wp.zeros(d.nworld, dtype=bool)
      solver._mul_m_compact_aware(m, d, ctx, ctx.mv, ctx.search, active)
      wp.launch(
        solver._linesearch_jv_fused_kernel(True, m.nv, m.nv, False),
        dim=(d.nworld, d.njmax, 1),
        inputs=[
          d.nefc,
          d.efc.J_rownnz,
          d.efc.J_rowadr,
          d.efc.J_colind,
          d.efc.J,
          d.dof_cdof,
          ctx.search,
          active,
        ],
        outputs=[ctx.jv],
      )
      ctx.search_unchanged.assign(np.array([False, True, True]))
      ctx.done.assign(np.array([False, False, True]))

      standalone_d = self._clone_data(d)
      fused_d = self._clone_data(d)
      standalone_ctx = self._clone_context(ctx)
      fused_ctx = self._clone_context(ctx)

      self._standalone_linesearch(m, standalone_d, standalone_ctx)
      self._fused_linesearch(m, fused_d, fused_ctx)
      wp.synchronize()

      compared = (
        ("ctx.mv", standalone_ctx.mv, fused_ctx.mv),
        ("d.qacc", standalone_d.qacc, fused_d.qacc),
        ("d.efc.Ma", standalone_d.efc.Ma, fused_d.efc.Ma),
        ("ctx.Jaref", standalone_ctx.Jaref, fused_ctx.Jaref),
        ("ctx.jv", standalone_ctx.jv, fused_ctx.jv),
        ("ctx.quad", standalone_ctx.quad, fused_ctx.quad),
        ("ctx.alpha", standalone_ctx.alpha, fused_ctx.alpha),
        ("ctx.improvement", standalone_ctx.improvement, fused_ctx.improvement),
        ("ctx.ls_exhausted", standalone_ctx.ls_exhausted, fused_ctx.ls_exhausted),
      )
      for name, standalone, fused in compared:
        np.testing.assert_array_equal(
          standalone.numpy().view(np.uint8),
          fused.numpy().view(np.uint8),
          err_msg=name,
        )


_FRICTION_CHAIN_XML = """
<mujoco>
  <option timestep="0.01" solver="Newton" cone="pyramidal" jacobian="dense">
    <flag warmstart="disable"/>
  </option>
  <worldbody>
    <body>
      <joint type="hinge" axis="0 1 0" frictionloss="1.5"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="1"/>
      <body pos="0.2 0 0">
        <joint type="hinge" axis="0 1 0" frictionloss="0.8"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="0.5"/>
        <body pos="0.2 0 0">
          <joint type="hinge" axis="1 0 0" frictionloss="2.0"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 0.15 0 0" mass="0.3"/>
          <body pos="0.15 0 0">
            <joint type="hinge" axis="0 1 0" frictionloss="0.5"/>
            <geom type="capsule" size="0.02" fromto="0 0 0 0.1 0 0" mass="0.2"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class SolverFastPathTest(parameterized.TestCase):
  @parameterized.product(compact=(False, True), sparse=(False, True))
  def test_fast_path_friction_transitions(self, compact, sparse):
    """qfrc_constraint must stay consistent when friction rows cross linear zones."""
    mjm = mujoco.MjModel.from_xml_string(_FRICTION_CHAIN_XML)
    if sparse:
      mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    if compact:
      # SLEEP routes every solve through solve_compact, even with nothing asleep
      mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    nworld = 64
    d = mjw.put_data(mjm, mjd, nworld=nworld, nvmax=mjm.nv if compact else None)
    rng = np.random.default_rng(3)
    qvel = rng.uniform(-8.0, 8.0, size=(nworld, mjm.nv)).astype(np.float32)
    wp.copy(d.qvel, wp.array(qvel, dtype=float))

    max_rel = 0.0
    cap_steps = 0
    for _ in range(20):
      mjw.step(m, d)
      cap_steps += int(d.solver_niter.numpy().max() >= mjm.opt.iterations)
      nefc = d.nefc.numpy()
      J = d.efc.J.numpy()
      force = d.efc.force.numpy()
      got = d.qfrc_constraint.numpy()
      rownnz = d.efc.J_rownnz.numpy() if sparse else None
      rowadr = d.efc.J_rowadr.numpy() if sparse else None
      colind = d.efc.J_colind.numpy() if sparse else None
      for w in range(nworld):
        n = nefc[w]
        if n == 0:
          continue
        if sparse:
          ref = np.zeros(mjm.nv, dtype=np.float64)
          for efcid in range(n):
            for offset in range(rownnz[w, efcid]):
              sparseid = rowadr[w, efcid] + offset
              ref[colind[w, 0, sparseid]] += np.float64(J[w, 0, sparseid]) * np.float64(force[w, efcid])
        else:
          ref = J[w, :n, : mjm.nv].astype(np.float64).T @ force[w, :n].astype(np.float64)
        scale = max(np.abs(ref).max(), 1.0)
        max_rel = max(max_rel, np.abs(ref - got[w]).max() / scale)
    self.assertLess(max_rel, 1e-4, f"qfrc_constraint inconsistent with J^T f: rel {max_rel:.3e}")
    # Friction chatter legitimately caps a couple of steps here even with full
    # per-iteration rebuilds; an exhausted stale ray that never re-anchors spins
    # to the cap on most steps (warmstart is off, so every solve starts far away).
    self.assertLess(cap_steps, 5, f"solver stalled: {cap_steps}/20 steps hit the iteration cap")


# Basic weld constraint model.
_WELD_XML = """
<mujoco>
  <worldbody>
    <body name="b1">
      <joint type="free"/>
      <geom size=".1"/>
    </body>
    <body name="b2" pos="1 0 0">
      <joint type="free"/>
      <geom size=".1"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="b1" body2="b2"/>
  </equality>
</mujoco>"""

# Mixed-constraint model (taken from mujoco's island_efc.xml C test).
_RICH_MODEL_XML = """
<mujoco>
  <default>
    <geom size=".1"/>
  </default>

  <worldbody>
    <body>
      <joint type="slide" axis="0 0 1" range="0 1" limited="true"/>
      <geom/>
    </body>

    <body pos=".25 0 0">
      <joint type="slide" axis="1 0 0"/>
      <geom/>
    </body>

    <body pos="0 0 0.25">
      <joint type="slide" axis="0 0 1"/>
      <geom/>
      <body pos="0 -.15 0">
        <joint name="hinge1" axis="0 1 0"/>
        <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
        <body pos="-.2 0 0">
          <joint axis="0 1 0"/>
          <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
        </body>
      </body>
    </body>

    <body pos=".5 0 0">
      <joint type="slide" axis="0 0 1" frictionloss="15"/>
      <geom type="box" size=".08 .08 .02" euler="0 10 0"/>
    </body>

    <body pos="-.5 0 0">
      <joint axis="0 1 0" frictionloss=".01"/>
      <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
    </body>

    <body pos="0 0 .5">
      <joint name="hinge2" axis="0 1 0"/>
      <geom type="box" size=".08 .02 .08"/>
    </body>

    <body pos=".5 0 .1">
      <freejoint/>
      <geom type="box" size=".03 .03 .03" pos="0.01 0.01 0.01"/>
    </body>

    <site name="0" pos="-.45 -.05 .35"/>
    <body pos="-.5 0 .3" name="connect">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
      <site name="1" pos=".05 -.05 .05"/>
    </body>
  </worldbody>

  <equality>
    <joint joint1="hinge1" joint2="hinge2"/>
    <connect body1="connect" body2="world" anchor="-.05 -.05 .05"/>
    <connect site1="0" site2="1"/>
  </equality>
</mujoco>"""

# Leg & hfield model (adapted from mujoco's 2humanoid100.xml C test).
_LEGS_HFIELD_XML = """
<mujoco>
  <option density="1.225" viscosity="1.8e-5" wind="0 0 1">
    <flag energy="enable"/>
  </option>

  <asset>
    <hfield name="hfield" nrow="3" ncol="3" size=".2 .2 .03 .03"
            elevation="1 0 1
                       0 1 0
                       1 0 1"/>
  </asset>

  <default>
    <joint armature="1" damping="10"/>
    <default class="hip0">
      <joint springref="30" stiffness="60"/>
    </default>
    <default class="hip1">
      <joint limited="true" range="-60 60" stiffness="10"/>
    </default>
  </default>

  <worldbody>
    <geom name="floor" type="plane" size="4 4 .1" margin="0.01" gap="0.005"/>
    <geom type="hfield" hfield="hfield" pos="-.4 .6 .05"/>
    <body name="head" pos="0 0 .7" gravcomp="0.5">
      <geom type="ellipsoid" size=".2 .2 .4" density="200"/>
      <freejoint/>
      <body euler="0 0 0" pos=".2 0 -.2">
        <joint name="hipz_0" class="hip1" axis="0 0 1"/>
        <joint name="hipy_0" class="hip0" axis="0 1 0"/>
        <geom type="capsule" size=".04" fromto="0 0 0 .2 0 -.25"/>
        <body pos=".2 0 -.25">
          <joint name="knee_0" axis="0 1 0"
                 limited="true" range="-160 -2" stiffness="40" springref="-30"/>
          <geom type="capsule" size=".03" fromto="0 0 0 -.2 0 -.25"/>
        </body>
      </body>
      <body euler="0 0 180" pos="-.2 0 -.2">
        <joint name="hipz_1" class="hip1" axis="0 0 1"/>
        <joint name="hipy_1" class="hip0" axis="0 1 0"/>
        <geom type="capsule" size=".04" fromto="0 0 0 .2 0 -.25"/>
        <body pos=".2 0 -.25">
          <joint name="knee_1" axis="0 1 0"
                 limited="true" range="-160 -2" stiffness="40" springref="-30"/>
          <geom type="capsule" size=".03" fromto="0 0 0 -.2 0 -.25"/>
        </body>
      </body>
    </body>
    <body name="box1" pos=".5 0 .1">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
    <body name="box2" pos="-.5 0 .1">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
  </worldbody>
</mujoco>"""


# An actuated 2-hinge arm (tree 0, dofs 0-1) plus two free bodies (trees 1 and 2).
_COMPACT_ARM_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body>
      <joint name="j0" type="hinge"/>
      <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      <body pos="0 0 .3">
        <joint name="j1" type="hinge"/>
        <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      </body>
    </body>
    <body pos="1 0 1"><freejoint/><geom name="ball0" type="sphere" size=".1"/></body>
    <body pos="2 0 1"><freejoint/><geom name="ball1" type="sphere" size=".1"/></body>
  </worldbody>
  <actuator>
    <motor joint="j0"/>
    <motor joint="j1"/>
  </actuator>
</mujoco>
"""


# Two free spheres resting (penetrating) on a floor, plus an actuated hinge arm.
# Generates contacts so the constrained solver does real work.
_COMPACT_CONTACT_XML = """
<mujoco>
  <option jacobian="sparse" solver="Newton" iterations="20"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body>
      <joint name="j0" type="hinge"/>
      <geom type="capsule" fromto="0 0 .5 .3 0 .5" size=".05"/>
    </body>
    <body pos="1 0 .08"><freejoint/><geom type="sphere" size=".1"/></body>
    <body pos="2 0 .08"><freejoint/><geom type="sphere" size=".1"/></body>
  </worldbody>
  <actuator><motor joint="j0"/></actuator>
</mujoco>
"""


def _put_compact(xml: str, nvmax: int | None = None, sparse: bool = False):
  """Build (mjm, mjd, m, d) with the compact workspace allocated via nvmax.

  The model has no SLEEP flag, so forward() runs the full baseline solve; passing nvmax
  still allocates the compact arrays (nvmax defaults to nv) so the compacted smooth/constrained
  solves can be invoked directly and compared against that baseline.
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  if sparse:
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nvmax=mjm.nv if nvmax is None else nvmax)
  return mjm, mjd, m, d


class CompactSolverTest(absltest.TestCase):
  """Tests for the compacted smooth and constrained solves (solver.py compact path)."""

  def test_smooth_solve_equivalence_all_active(self):
    """With every tree active and nvmax=nv, compacted qacc_smooth matches baseline."""
    _, _, m, d = _put_compact(_COMPACT_ARM_XML, sparse=True)
    self.assertTrue(m.is_sparse)
    mjw.forward(m, d)
    baseline = d.qacc_smooth.numpy().copy()

    d.tree_awake = wp.array(np.ones((d.nworld, m.ntree), dtype=int), dtype=int)
    island.update_active_dofs(m, d)
    self.assertEqual(d.ncdof.numpy()[0], m.nv)

    solver.smooth_solve_compact(m, d)

    np.testing.assert_allclose(d.qacc_smooth.numpy(), baseline, rtol=1e-4, atol=1e-5)

  def test_smooth_solve_partial_active_freezes_rest(self):
    """Active trees match baseline (M is block-diagonal); inactive DOFs are frozen to 0."""
    _, _, m, d = _put_compact(_COMPACT_ARM_XML, sparse=True)
    mjw.forward(m, d)
    baseline = d.qacc_smooth.numpy().copy()

    # only the actuated arm tree (dofs 0-1) is active
    d.tree_awake = wp.array([[1, 0, 0]], dtype=int)
    island.update_active_dofs(m, d)
    self.assertEqual(d.ncdof.numpy()[0], 2)

    solver.smooth_solve_compact(m, d)

    out = d.qacc_smooth.numpy()
    np.testing.assert_allclose(out[0, :2], baseline[0, :2], rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(out[0, 2:], np.zeros(m.nv - 2))

  def test_constrained_solve_equivalence_all_active(self):
    """With every tree active and nvmax=nv, the compacted Newton solve matches baseline qacc."""
    _, _, m, d = _put_compact(_COMPACT_CONTACT_XML)
    self.assertTrue(m.is_sparse)
    mjw.forward(m, d)  # full baseline solve (also builds efc.J, M)
    self.assertGreater(d.nacon.numpy()[0], 0)  # contacts exist
    baseline_qacc = d.qacc.numpy().copy()

    d.tree_awake = wp.array(np.ones((d.nworld, m.ntree), dtype=int), dtype=int)
    island.update_active_dofs(m, d)
    self.assertEqual(d.ncdof.numpy()[0], m.nv)

    solver.solve_compact(m, d)

    np.testing.assert_allclose(d.qacc.numpy(), baseline_qacc, rtol=1e-3, atol=1e-4)

  def test_production_mapping_is_injective_and_qfrc_is_bitwise_exact(self):
    _, _, m, d = _put_compact(_COMPACT_CONTACT_XML)
    self.assertTrue(m.is_sparse)
    mjw.forward(m, d)
    baseline_qfrc = d.qfrc_constraint.numpy().copy()

    for tree_awake in ([1, 0, 1], [0, 1, 0], [1, 1, 1]):
      d.tree_awake = wp.array([tree_awake], dtype=int)
      island.update_active_dofs(m, d)
      ncdof = int(d.ncdof.numpy()[0])
      dof_cdof = d.dof_cdof.numpy()[0, : m.nv]
      active_dofs = np.flatnonzero(dof_cdof >= 0)
      compact_ids = dof_cdof[active_dofs]
      self.assertLen(np.unique(compact_ids), ncdof)
      np.testing.assert_array_equal(np.sort(compact_ids), np.arange(ncdof, dtype=np.int32))
      inverse = d.cdof_dof.numpy()[0, :ncdof]
      np.testing.assert_array_equal(inverse[compact_ids], active_dofs)

    compact_output = d.cqfrc_constraint
    for input_array in (
      d.nefc,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
      d.efc.force,
      d.dof_cdof,
    ):
      self.assertNotEqual(input_array.ptr, compact_output.ptr)

    solver.solve_compact(m, d)
    np.testing.assert_array_equal(
      d.qfrc_constraint.numpy().view(np.uint32),
      baseline_qfrc.view(np.uint32),
    )

  def test_solve_compact_populates_islands(self):
    """When using the compact solver via mjw.solve, island mapping fields are updated."""
    mjm = mujoco.MjModel.from_xml_string(_COMPACT_CONTACT_XML)
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP  # compact newton solver
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    # nv = 13. We set nvmax = 8 to size the compacted block below nv.
    d = mjw.put_data(mjm, mjd, nvmax=8)

    # Artificially set tree_island map on device
    d.tree_island = wp.array([[2, 2, 2]], dtype=int)
    d.nisland = wp.array([3], dtype=int)

    # Run solver which triggers solve_compact
    mjw.solve(m, d)

    # Assert that d.dof_island and d.efc.island are updated based on the new tree_island
    dof_island = d.dof_island.numpy()[0]
    np.testing.assert_array_equal(dof_island, [2] * m.nv)

    nefc = d.nefc.numpy()[0]
    efc_island = d.efc.island.numpy()[0]
    self.assertGreater(nefc, 0)
    np.testing.assert_array_equal(efc_island[:nefc], [2] * nefc)
    np.testing.assert_array_equal(efc_island[nefc:], [-1] * (d.njmax - nefc))

  def test_qfrc_constraint_initialization(self):
    """Verify that qfrc_constraint is initially zeroed when nefc==0."""
    xml = """
    <mujoco>
      <option solver="CG" jacobian="sparse"/>
      <worldbody>
        <geom type="plane" size="10 10 .001"/>
        <body name="sphere" pos="0 0 0.04">
          <freejoint/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    # 1. Step once (starts in contact because Z=0.04 < radius=0.05)
    mjw.step(m, d)

    self.assertGreater(d.nefc.numpy()[0], 0, "Should have active constraints")
    self.assertGreater(np.max(np.abs(d.qfrc_constraint.numpy()[0])), 1.0, "Should have non-zero constraint forces")

    # 2. Teleport sphere up (no contacts)
    qpos_np = d.qpos.numpy()
    qpos_np[0, 2] = 1.0  # Move up to Z=1.0
    wp.copy(d.qpos, wp.array(qpos_np))
    d.qvel.zero_()

    # 3. Step again (will update nefc to 0 and should zero qfrc_constraint)
    mjw.step(m, d)

    self.assertEqual(d.nefc.numpy()[0], 0, "Should have no active constraints after teleport")
    qfrc_constraint_post = d.qfrc_constraint.numpy()[0]
    self.assertLess(
      np.max(np.abs(qfrc_constraint_post)),
      1e-5,
      f"qfrc_constraint should be zeroed, but got max abs: {np.max(np.abs(qfrc_constraint_post))}",
    )


if __name__ == "__main__":
  wp.init()
  absltest.main()
