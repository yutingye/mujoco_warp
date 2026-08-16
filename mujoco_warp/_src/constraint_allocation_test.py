# Copyright 2026 The Newton Developers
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

"""Tests for deterministic rigid contact constraint allocation."""

import dataclasses
import os
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp
from absl.testing import absltest

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import contact_order as contact_order_lib
from mujoco_warp._src import types
from mujoco_warp._src.constraint_allocation import CONTACT_ALLOCATION_MODE_ENV
from mujoco_warp._src.constraint_allocation import ContactAllocationMode
from mujoco_warp._src.constraint_allocation import allocate_rigid_contact_constraints
from mujoco_warp._src.constraint_allocation import configured_contact_allocation_mode
from mujoco_warp._src.constraint_allocation import prepare_rigid_contact_allocation_context
from mujoco_warp._src.constraint_allocation import require_rigid_contact_allocation_context
from mujoco_warp._src.constraint_allocation import validate_rigid_contact_allocation_envelope
from mujoco_warp._src.types import ContactType


def _array(values, *, dtype=int):
  return wp.array(values, dtype=dtype, device="cpu")


def _fixture():
  nworld = 2
  njmax = 32
  njmax_nnz = 256
  naconmax = 3
  contact = SimpleNamespace(
    dist=_array([-0.1, -0.2, -0.3], dtype=float),
    dim=_array([1, 3, 3]),
    includemargin=_array([0.0, 0.0, 0.0], dtype=float),
    geom=_array([(0, 1), (2, 3), (0, 1)], dtype=wp.vec2i),
    geomcollisionid=_array([1, 0, 0]),
    worldid=_array([0, 1, 0]),
    type=_array([int(ContactType.CONSTRAINT)] * naconmax),
    efc_address=wp.full((naconmax, 10), -1, dtype=int, device="cpu"),
  )
  efc = SimpleNamespace(
    id=wp.full((nworld, njmax), -1, dtype=int, device="cpu"),
    jtdaj_adr=wp.full((nworld, njmax), -1, dtype=int, device="cpu"),
    jtdaj_nrow=wp.full((nworld, njmax), -1, dtype=int, device="cpu"),
    jtdaj_nblock=_array([1, 0]),
    J_rownnz=wp.full((nworld, njmax), -1, dtype=int, device="cpu"),
    J_rowadr=wp.full((nworld, njmax), -1, dtype=int, device="cpu"),
  )
  d = SimpleNamespace(
    nworld=nworld,
    njmax=njmax,
    njmax_nnz=njmax_nnz,
    naconmax=naconmax,
    nacon=_array([naconmax]),
    nefc=_array([2, 1]),
    overflow=_array([0, 0]),
    contact=contact,
    efc=efc,
  )
  m = SimpleNamespace(
    nflex=0,
    ngeom=4,
    has_sdf_geom=False,
    is_sparse=True,
    callback=SimpleNamespace(contactfilter=None),
    opt=SimpleNamespace(
      solver=types.SolverType.NEWTON,
      cone=types.ConeType.PYRAMIDAL,
    ),
    body_weldid=_array([0, 1, 2, 3]),
    body_dofnum=_array([1, 1, 1, 1]),
    body_dofadr=_array([0, 1, 2, 3]),
    dof_parentid=_array([-1, -1, -1, -1]),
    geom_bodyid=_array([0, 1, 2, 3]),
  )
  return m, d


def _contact_order(m, d):
  return contact_order_lib.build_contact_order(
    nworld=d.nworld,
    ngeom=m.ngeom,
    nflex=m.nflex,
    has_sdf_geom=m.has_sdf_geom,
    contact_callback=m.callback.contactfilter,
    nacon=d.nacon,
    contact_geom=d.contact.geom,
    contact_worldid=d.contact.worldid,
    contact_geomcollisionid=d.contact.geomcollisionid,
    contact_type=d.contact.type,
  )


class ConstraintAllocationTest(absltest.TestCase):
  def test_required_mode_integrates_with_collision_generated_contacts(self):
    xml = """
      <mujoco>
        <option solver="Newton" cone="pyramidal" jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .05">
            <freejoint/>
            <geom type="sphere" size=".1" condim="3"/>
          </body>
        </worldbody>
      </mujoco>
    """
    with mock.patch.dict(
      os.environ,
      {CONTACT_ALLOCATION_MODE_ENV: ContactAllocationMode.REQUIRED.value},
    ):
      _, _, m, d = test_data.fixture(xml=xml, nworld=2)
      prepare_rigid_contact_allocation_context(m, d)
      context = require_rigid_contact_allocation_context(d)
      permutation_ptr = context.contact_order.permutation.ptr
      mjw.fwd_position(m, d)
    wp.synchronize()

    self.assertEqual(int(d.nacon.numpy()[0]), 2)
    np.testing.assert_array_equal(d.nefc.numpy(), [4, 4])
    np.testing.assert_array_equal(d.overflow.numpy(), [0, 0])
    np.testing.assert_array_equal(d.contact.worldid.numpy()[:2], [0, 1])
    np.testing.assert_array_equal(d.contact.geomcollisionid.numpy()[:2], [0, 0])
    self.assertEqual(
      require_rigid_contact_allocation_context(d).contact_order.permutation.ptr,
      permutation_ptr,
    )

  def test_preparation_validates_full_model_before_attaching_context(self):
    m, d = _fixture()
    m.is_sparse = False

    with self.assertRaisesRegex(ValueError, "requires a sparse Jacobian"):
      prepare_rigid_contact_allocation_context(m, d)
    with self.assertRaisesRegex(ValueError, "persistent context prepared"):
      require_rigid_contact_allocation_context(d)

  def test_mode_defaults_off_and_rejects_unknown_value(self):
    with mock.patch.dict(os.environ, {}, clear=True):
      self.assertEqual(
        configured_contact_allocation_mode(),
        ContactAllocationMode.OFF,
      )
    with mock.patch.dict(os.environ, {CONTACT_ALLOCATION_MODE_ENV: "required"}, clear=True):
      self.assertEqual(
        configured_contact_allocation_mode(),
        ContactAllocationMode.REQUIRED,
      )
    with mock.patch.dict(os.environ, {CONTACT_ALLOCATION_MODE_ENV: "enabled"}, clear=True):
      with self.assertRaisesRegex(ValueError, "expected one of: off, required"):
        configured_contact_allocation_mode()

  def test_allocates_rows_nnz_and_blocks_in_logical_order(self):
    m, d = _fixture()
    efc_nnz = _array([5, 0])

    allocate_rigid_contact_constraints(
      m,
      d,
      efc_nnz,
      contact_order=_contact_order(m, d),
    )
    wp.synchronize()

    np.testing.assert_array_equal(d.nefc.numpy(), [7, 5])
    np.testing.assert_array_equal(efc_nnz.numpy(), [15, 8])
    np.testing.assert_array_equal(d.efc.jtdaj_nblock.numpy(), [3, 1])
    np.testing.assert_array_equal(
      d.contact.efc_address.numpy()[0, :1],
      [6],
    )
    np.testing.assert_array_equal(
      d.contact.efc_address.numpy()[1, :4],
      [1, 2, 3, 4],
    )
    np.testing.assert_array_equal(
      d.contact.efc_address.numpy()[2, :4],
      [2, 3, 4, 5],
    )
    np.testing.assert_array_equal(d.efc.id.numpy()[0, 2:7], [2, 2, 2, 2, 0])
    np.testing.assert_array_equal(d.efc.id.numpy()[1, 1:5], [1, 1, 1, 1])
    np.testing.assert_array_equal(d.efc.jtdaj_adr.numpy()[0, 1:3], [2, 6])
    np.testing.assert_array_equal(d.efc.jtdaj_nrow.numpy()[0, 1:3], [4, 1])
    np.testing.assert_array_equal(d.efc.J_rowadr.numpy()[0, 2:7], [5, 7, 9, 11, 13])
    np.testing.assert_array_equal(d.efc.J_rownnz.numpy()[0, 2:7], [2] * 5)

  def test_preserves_world_bases_when_a_world_has_no_contacts(self):
    m, d = _fixture()
    efc_nnz = _array([5, 9])
    d.nefc = _array([2, 4])
    d.efc.jtdaj_nblock = _array([1, 3])
    d.nacon = _array([2])
    d.contact.dist = _array([-0.1, -0.3, -0.2], dtype=float)
    d.contact.geom = _array([(0, 1), (0, 1), (2, 3)], dtype=wp.vec2i)
    d.contact.geomcollisionid = _array([1, 0, 0])
    d.contact.worldid = _array([0, 0, 1])

    allocate_rigid_contact_constraints(
      m,
      d,
      efc_nnz,
      contact_order=_contact_order(m, d),
    )
    wp.synchronize()

    np.testing.assert_array_equal(d.nefc.numpy(), [7, 4])
    np.testing.assert_array_equal(efc_nnz.numpy(), [15, 9])
    np.testing.assert_array_equal(d.efc.jtdaj_nblock.numpy(), [3, 3])

  def test_allocation_is_invariant_to_raw_contact_permutation(self):
    m, first = _fixture()
    first_nnz = _array([5, 0])
    allocate_rigid_contact_constraints(
      m,
      first,
      first_nnz,
      contact_order=_contact_order(m, first),
    )

    m, second = _fixture()
    second.contact.dist = _array([-0.3, -0.2, -0.1], dtype=float)
    second.contact.dim = _array([3, 3, 1])
    second.contact.includemargin = _array([0.0, 0.0, 0.0], dtype=float)
    second.contact.geom = _array([(0, 1), (2, 3), (0, 1)], dtype=wp.vec2i)
    second.contact.geomcollisionid = _array([0, 0, 1])
    second.contact.worldid = _array([0, 1, 0])
    second_nnz = _array([5, 0])
    allocate_rigid_contact_constraints(
      m,
      second,
      second_nnz,
      contact_order=_contact_order(m, second),
    )
    wp.synchronize()

    np.testing.assert_array_equal(first.nefc.numpy(), second.nefc.numpy())
    np.testing.assert_array_equal(first_nnz.numpy(), second_nnz.numpy())
    np.testing.assert_array_equal(first.efc.jtdaj_adr.numpy(), second.efc.jtdaj_adr.numpy())
    np.testing.assert_array_equal(first.efc.jtdaj_nrow.numpy(), second.efc.jtdaj_nrow.numpy())
    np.testing.assert_array_equal(first.efc.J_rowadr.numpy(), second.efc.J_rowadr.numpy())
    np.testing.assert_array_equal(first.efc.J_rownnz.numpy(), second.efc.J_rownnz.numpy())
    np.testing.assert_array_equal(
      first.contact.efc_address.numpy()[2],
      second.contact.efc_address.numpy()[0],
    )
    np.testing.assert_array_equal(
      first.contact.efc_address.numpy()[0],
      second.contact.efc_address.numpy()[2],
    )

  def test_rejects_unsupported_envelopes(self):
    m, _ = _fixture()

    m.nflex = 1
    with self.assertRaisesRegex(ValueError, "does not support flex"):
      validate_rigid_contact_allocation_envelope(m)
    m.nflex = 0

    m.has_sdf_geom = True
    with self.assertRaisesRegex(ValueError, "does not support SDF"):
      validate_rigid_contact_allocation_envelope(m)
    m.has_sdf_geom = False

    m.callback.contactfilter = object()
    with self.assertRaisesRegex(ValueError, "does not support contact callbacks"):
      validate_rigid_contact_allocation_envelope(m)
    m.callback.contactfilter = None

    m.is_sparse = False
    with self.assertRaisesRegex(ValueError, "requires a sparse Jacobian"):
      validate_rigid_contact_allocation_envelope(m)
    m.is_sparse = True

    m.opt.solver = types.SolverType.CG
    with self.assertRaisesRegex(ValueError, "requires Newton"):
      validate_rigid_contact_allocation_envelope(m)
    m.opt.solver = types.SolverType.NEWTON

    m.opt.cone = types.ConeType.ELLIPTIC
    with self.assertRaisesRegex(ValueError, "requires a pyramidal cone"):
      validate_rigid_contact_allocation_envelope(m)

  def test_rejects_malformed_workspace_shapes(self):
    m, d = _fixture()
    efc_nnz = _array([5, 0])
    valid = _contact_order(m, d)

    with self.assertRaisesRegex(ValueError, "capacity does not match"):
      allocate_rigid_contact_constraints(
        m,
        d,
        efc_nnz,
        contact_order=dataclasses.replace(
          valid,
          domain=dataclasses.replace(valid.domain, capacity=d.naconmax - 1),
        ),
      )
    with self.assertRaisesRegex(ValueError, "world count does not match"):
      allocate_rigid_contact_constraints(
        m,
        d,
        efc_nnz,
        contact_order=dataclasses.replace(
          valid,
          domain=dataclasses.replace(valid.domain, nworld=d.nworld + 1),
        ),
      )
    with self.assertRaisesRegex(ValueError, "permutation"):
      allocate_rigid_contact_constraints(
        m,
        d,
        efc_nnz,
        contact_order=dataclasses.replace(valid, permutation=_array([2, 0])),
      )
    with self.assertRaisesRegex(ValueError, "world offsets"):
      allocate_rigid_contact_constraints(
        m,
        d,
        efc_nnz,
        contact_order=dataclasses.replace(valid, world_offsets=_array([0, 2])),
      )
    with self.assertRaisesRegex(ValueError, "world counts"):
      allocate_rigid_contact_constraints(
        m,
        d,
        efc_nnz,
        contact_order=dataclasses.replace(valid, world_counts=_array([2])),
      )
    with self.assertRaisesRegex(ValueError, "status"):
      allocate_rigid_contact_constraints(
        m,
        d,
        efc_nnz,
        contact_order=dataclasses.replace(valid, status=_array([0, 0])),
      )
    with self.assertRaisesRegex(ValueError, "efc_nnz"):
      allocate_rigid_contact_constraints(
        m,
        d,
        _array([5]),
        contact_order=valid,
      )

  def test_reports_capacity_overflow_without_out_of_bounds_writes(self):
    m, d = _fixture()
    d.njmax = 4
    d.njmax_nnz = 6
    d.efc.id = wp.full((d.nworld, d.njmax), -1, dtype=int, device="cpu")
    d.efc.jtdaj_adr = wp.full((d.nworld, d.njmax), -1, dtype=int, device="cpu")
    d.efc.jtdaj_nrow = wp.full((d.nworld, d.njmax), -1, dtype=int, device="cpu")
    d.efc.J_rownnz = wp.full((d.nworld, d.njmax), -1, dtype=int, device="cpu")
    d.efc.J_rowadr = wp.full((d.nworld, d.njmax), -1, dtype=int, device="cpu")
    efc_nnz = _array([5, 0])

    allocate_rigid_contact_constraints(
      m,
      d,
      efc_nnz,
      contact_order=_contact_order(m, d),
    )
    wp.synchronize()

    np.testing.assert_array_equal(d.nefc.numpy(), [7, 5])
    np.testing.assert_array_equal(efc_nnz.numpy(), [15, 8])
    np.testing.assert_array_equal(d.efc.jtdaj_nblock.numpy(), [2, 1])
    np.testing.assert_array_equal(d.contact.efc_address.numpy()[2, :4], [2, 3, -1, -1])
    np.testing.assert_array_equal(d.contact.efc_address.numpy()[0, :1], [-1])
    np.testing.assert_array_equal(d.efc.J_rowadr.numpy(), -1)
    np.testing.assert_array_equal(d.efc.J_rownnz.numpy(), -1)
    np.testing.assert_array_equal(
      d.overflow.numpy(),
      [int(types.OverflowType.NEFC | types.OverflowType.NJMAX_NNZ)] * 2,
    )

  def test_invalid_contact_order_fails_before_allocation(self):
    m, d = _fixture()
    efc_nnz = _array([5, 0])
    d.contact.efc_address.fill_(7)
    invalid = dataclasses.replace(
      _contact_order(m, d),
      status=_array([int(contact_order_lib.ContactOrderStatus.DUPLICATE_KEY)]),
    )

    allocate_rigid_contact_constraints(m, d, efc_nnz, contact_order=invalid)
    wp.synchronize()

    np.testing.assert_array_equal(d.nefc.numpy(), [2, 1])
    np.testing.assert_array_equal(efc_nnz.numpy(), [5, 0])
    np.testing.assert_array_equal(d.efc.jtdaj_nblock.numpy(), [1, 0])
    np.testing.assert_array_equal(d.contact.efc_address.numpy(), -1)
    np.testing.assert_array_equal(
      d.overflow.numpy(),
      [int(types.OverflowType.NARROWPHASE)] * 2,
    )

  def test_invalid_device_metadata_fails_before_allocation(self):
    cases = (
      ("segment", {"world_counts": _array([3, 1]), "world_offsets": _array([1, 4, 4])}),
      ("permutation", {"permutation": _array([0, 2, 99])}),
      ("prefix", {"world_counts": _array([2, 1]), "world_offsets": _array([0, 1, 3])}),
      ("cross_world", {"permutation": _array([1, 0, 2])}),
    )
    for name, replacements in cases:
      with self.subTest(name=name):
        m, d = _fixture()
        efc_nnz = _array([5, 0])
        d.contact.efc_address.fill_(7)
        invalid = dataclasses.replace(_contact_order(m, d), **replacements)

        allocate_rigid_contact_constraints(m, d, efc_nnz, contact_order=invalid)
        wp.synchronize()

        self.assertTrue(int(invalid.status.numpy()[0]) & int(contact_order_lib.ContactOrderStatus.INVALID_SLOT))
        np.testing.assert_array_equal(d.nefc.numpy(), [2, 1])
        np.testing.assert_array_equal(efc_nnz.numpy(), [5, 0])
        np.testing.assert_array_equal(d.contact.efc_address.numpy(), -1)
        np.testing.assert_array_equal(
          d.overflow.numpy(),
          [int(types.OverflowType.NARROWPHASE)] * 2,
        )

  def test_inactive_contact_index_fails_and_clears_only_active_prefix(self):
    m, d = _fixture()
    d.nacon = _array([2])
    d.contact.efc_address.fill_(7)
    efc_nnz = _array([5, 0])
    invalid = dataclasses.replace(
      _contact_order(m, d),
      permutation=_array([0, 2, 1]),
    )

    allocate_rigid_contact_constraints(m, d, efc_nnz, contact_order=invalid)
    wp.synchronize()

    self.assertTrue(int(invalid.status.numpy()[0]) & int(contact_order_lib.ContactOrderStatus.INVALID_SLOT))
    np.testing.assert_array_equal(d.contact.efc_address.numpy()[:2], -1)
    np.testing.assert_array_equal(d.contact.efc_address.numpy()[2], 7)
    np.testing.assert_array_equal(
      d.overflow.numpy(),
      [int(types.OverflowType.NARROWPHASE)] * 2,
    )

  def test_contact_dimension_larger_than_address_width_fails_closed(self):
    m, d = _fixture()
    efc_nnz = _array([5, 0])
    d.contact.dim = _array([7, 3, 3])
    d.contact.efc_address.fill_(7)
    order = _contact_order(m, d)

    allocate_rigid_contact_constraints(m, d, efc_nnz, contact_order=order)
    wp.synchronize()

    self.assertTrue(int(order.status.numpy()[0]) & int(contact_order_lib.ContactOrderStatus.INVALID_SLOT))
    np.testing.assert_array_equal(d.contact.efc_address.numpy(), -1)
    np.testing.assert_array_equal(
      d.overflow.numpy(),
      [int(types.OverflowType.NARROWPHASE)] * 2,
    )


if __name__ == "__main__":
  absltest.main()
