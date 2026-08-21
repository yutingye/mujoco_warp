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

"""Tests for smooth dynamics functions."""

import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import ConeType
from mujoco_warp import DisableBit
from mujoco_warp import test_data
from mujoco_warp._src import smooth
from mujoco_warp._src import types

# tolerance for difference between MuJoCo and MJWarp smooth calculations - mostly
# due to float precision
_TOLERANCE = 5e-5


def _assert_eq(a, b, name):
  tol = _TOLERANCE * 10  # avoid test noise
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


def _reverse_subtree_com(body_parentid, body_mass, body_subtreemass, xipos):
  """Computes the fixed float32 reverse-body subtree center of mass."""
  body_parentid = np.asarray(body_parentid, dtype=np.int32)
  body_mass = np.asarray(body_mass, dtype=np.float32)
  body_subtreemass = np.asarray(body_subtreemass, dtype=np.float32)
  xipos = np.asarray(xipos, dtype=np.float32)
  result = np.empty_like(xipos)
  for worldid in range(xipos.shape[0]):
    massid = worldid % body_mass.shape[0]
    subtreemassid = worldid % body_subtreemass.shape[0]
    result[worldid] = np.float32(xipos[worldid] * body_mass[massid, :, None])
    for bodyid in range(body_parentid.size - 1, 0, -1):
      pid = body_parentid[bodyid]
      result[worldid, pid] = np.float32(result[worldid, pid] + result[worldid, bodyid])
    for bodyid in range(body_parentid.size):
      mass = body_subtreemass[subtreemassid, bodyid]
      if mass != 0.0:
        result[worldid, bodyid] = np.float32(result[worldid, bodyid] / mass)
  return result


def _reverse_crb(body_parentid, cinert):
  """Computes composite rigid-body inertias in fixed float32 reverse-body order."""
  body_parentid = np.asarray(body_parentid, dtype=np.int32)
  result = np.array(cinert, dtype=np.float32, copy=True)
  for worldid in range(result.shape[0]):
    for bodyid in range(body_parentid.size - 1, 0, -1):
      pid = body_parentid[bodyid]
      if pid > 0:
        result[worldid, pid] = result[worldid, pid] + result[worldid, bodyid]
  return result


def _reverse_cfrc(body_parentid, cfrc_int):
  """Computes internal forces in fixed float32 reverse-body order."""
  body_parentid = np.asarray(body_parentid, dtype=np.int32)
  result = np.array(cfrc_int, dtype=np.float32, copy=True)
  for worldid in range(result.shape[0]):
    for bodyid in range(body_parentid.size - 1, 0, -1):
      pid = body_parentid[bodyid]
      result[worldid, pid] = np.float32(result[worldid, pid] + result[worldid, bodyid])
  return result


def _level_csr_accumulate(m, values, include_world):
  """Emulates the level/child CSR traversal with explicit float32 ordering."""
  leveladr = m.body_tree_leveladr.numpy()
  bodyid = m.body_tree_bodyid.numpy()
  childadr = m.body_childadr.numpy()
  childid = m.body_childid.numpy()
  result = np.array(values, dtype=np.float32, copy=True)
  first_level = 0 if include_world else 1
  for worldid in range(result.shape[0]):
    for level in range(m.nbodytreelevel - 1, first_level - 1, -1):
      for level_index in range(leveladr[level], leveladr[level + 1]):
        body = bodyid[level_index]
        value = result[worldid, body].copy()
        for child_index in range(childadr[body], childadr[body + 1]):
          value = np.float32(value + result[worldid, childid[child_index]])
        result[worldid, body] = value
  return result


class SmoothTest(parameterized.TestCase):
  def test_tree_level_metadata_preserves_model_schema_and_order(self):
    """Tests flattened levels and descending child CSR on mixed tree shapes."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="root_a">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
          <body name="chain_1">
            <body name="chain_2"><geom type="sphere" size="0.1" mass="1"/></body>
          </body>
          <body name="star_0"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="star_1"><geom type="sphere" size="0.1" mass="1"/></body>
        </body>
        <body name="root_b">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
          <body name="branch_a">
            <body name="branch_a_leaf"><geom type="sphere" size="0.1" mass="1"/></body>
          </body>
          <body name="branch_b"><geom type="sphere" size="0.1" mass="1"/></body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    parentid_before = mjm.body_parentid.copy()
    m = mjw.put_model(mjm)
    np.testing.assert_array_equal(mjm.body_parentid, parentid_before)
    np.testing.assert_array_equal(m.body_parentid.numpy(), parentid_before)

    depth = np.full(m.nbody, -1, dtype=np.int32)
    levels = {}
    for bodyid in range(m.nbody):
      depth[bodyid] = depth[parentid_before[bodyid]] + 1
      levels.setdefault(int(depth[bodyid]), []).append(bodyid)
    expected_levels = [levels[level] for level in sorted(levels)]
    expected_leveladr = np.zeros(len(expected_levels) + 1, dtype=np.int32)
    expected_leveladr[1:] = np.cumsum([len(level) for level in expected_levels])
    np.testing.assert_array_equal(m.body_tree_leveladr.numpy(), expected_leveladr)
    np.testing.assert_array_equal(m.body_tree_bodyid.numpy(), np.concatenate(expected_levels))
    self.assertEqual(m.nbodytreelevel, len(expected_levels))

    expected_children = [[] for _ in range(m.nbody)]
    for bodyid in range(1, m.nbody):
      expected_children[parentid_before[bodyid]].append(bodyid)
    for children in expected_children:
      children.reverse()
    expected_childadr = np.zeros(m.nbody + 1, dtype=np.int32)
    expected_childadr[1:] = np.cumsum([len(children) for children in expected_children])
    np.testing.assert_array_equal(m.body_childadr.numpy(), expected_childadr)
    np.testing.assert_array_equal(m.body_childid.numpy(), [child for children in expected_children for child in children])
    for children in expected_children:
      self.assertEqual(children, sorted(children, reverse=True))

    field_names = [field.name for field in dataclasses.fields(types.Model)]
    warp_only_start = field_names.index("callback")
    for name in ("nbodytreelevel", "body_tree_leveladr", "body_tree_bodyid", "body_childadr", "body_childid"):
      self.assertGreater(field_names.index(name), warp_only_start)
    body_tree_index = field_names.index("body_tree")
    self.assertEqual(
      field_names[body_tree_index : body_tree_index + 6],
      ["body_tree", "nbodytreelevel", "body_tree_leveladr", "body_tree_bodyid", "body_childadr", "body_childid"],
    )

    root_a = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "root_a")
    root_a_children = sorted(expected_children[root_a])
    self.assertLen(root_a_children, 3)
    for width, reference, include_world in (
      (3, _reverse_cfrc, True),
      (10, _reverse_crb, False),
      (6, _reverse_cfrc, True),
    ):
      values = np.arange(3 * m.nbody * width, dtype=np.float32).reshape(3, m.nbody, width) * np.float32(0.03125)
      values[:, :, 0] = 0.0
      values[:, root_a, 0] = np.float32(1.0e8)
      values[:, root_a_children, 0] = np.array([1.0, -1.0e8, 8.0], dtype=np.float32)
      expected = reference(parentid_before, values)
      actual = _level_csr_accumulate(m, values, include_world)
      np.testing.assert_array_equal(actual, expected)

      ascending = np.float32(values[0, root_a, 0])
      for child in root_a_children:
        ascending = np.float32(ascending + values[0, child, 0])
      self.assertNotEqual(actual[0, root_a, 0], ascending)

  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_tree_level_reductions_replay_cuda_graph(self):
    """Tests bitwise vec3/vec10/vec6 reductions across CUDA graph replays."""
    xml = """
    <mujoco>
      <worldbody>
        <body><freejoint/><geom type="sphere" size="0.1" mass="1"/>
          <body><body><geom type="sphere" size="0.1" mass="1"/></body></body>
          <body><geom type="sphere" size="0.1" mass="1"/></body>
          <body><geom type="sphere" size="0.1" mass="1"/></body>
        </body>
        <body><freejoint/><geom type="sphere" size="0.1" mass="1"/>
          <body><geom type="sphere" size="0.1" mass="1"/></body>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=3)
    parentid = m.body_parentid.numpy()
    vec3 = wp.empty((d.nworld, m.nbody), dtype=wp.vec3)
    vec10_data = wp.empty((d.nworld, m.nbody), dtype=types.vec10)
    vec6 = wp.empty((d.nworld, m.nbody), dtype=wp.spatial_vector)

    def launch_reductions():
      inputs = [m.nbodytreelevel, m.body_tree_leveladr, m.body_tree_bodyid, m.body_childadr, m.body_childid]
      wp.launch(smooth._subtree_com_acc, dim=d.nworld * 64, block_dim=64, inputs=inputs + [vec3], outputs=[vec3])
      wp.launch(smooth._crb_accumulate, dim=d.nworld * 64, block_dim=64, inputs=inputs + [vec10_data], outputs=[vec10_data])
      wp.launch(smooth._cfrc_backward, dim=d.nworld * 64, block_dim=64, inputs=inputs + [vec6], outputs=[vec6])

    zeros3 = np.arange(d.nworld * m.nbody * 3, dtype=np.float32).reshape(d.nworld, m.nbody, 3)
    zeros10 = np.arange(d.nworld * m.nbody * 10, dtype=np.float32).reshape(d.nworld, m.nbody, 10)
    zeros6 = np.arange(d.nworld * m.nbody * 6, dtype=np.float32).reshape(d.nworld, m.nbody, 6)
    rootid = max(range(1, m.nbody), key=lambda bodyid: np.count_nonzero(parentid == bodyid))
    childids = np.flatnonzero(parentid == rootid)
    self.assertLen(childids, 3)
    for values in (zeros3, zeros10, zeros6):
      values[:, :, 0] = 0.0
      values[:, rootid, 0] = np.float32(1.0e8)
      values[:, childids, 0] = np.array([1.0, -1.0e8, 8.0], dtype=np.float32)
    vec3.assign(zeros3)
    vec10_data.assign(zeros10)
    vec6.assign(zeros6)
    launch_reductions()
    with wp.ScopedCapture() as capture:
      launch_reductions()

    for offset in (0.0, 0.125, -3.5):
      values3 = np.float32(zeros3 + np.float32(offset))
      values10 = np.float32(zeros10 + np.float32(offset))
      values6 = np.float32(zeros6 + np.float32(offset))
      vec3.assign(values3)
      vec10_data.assign(values10)
      vec6.assign(values6)
      wp.capture_launch(capture.graph)
      np.testing.assert_array_equal(vec3.numpy(), _reverse_cfrc(parentid, values3))
      np.testing.assert_array_equal(vec10_data.numpy(), _reverse_crb(parentid, values10))
      np.testing.assert_array_equal(vec6.numpy(), _reverse_cfrc(parentid, values6))

  def test_mocap_kinematics(self):
    """Tests that mocap bodies and child bodies are correctly updated after mocap_pos changes.

    This is a regression test for a bug where mocap positions were updated after kinematics,
    causing child bodies of mocap bodies to have incorrect positions based on stale mocap data.
    """
    # Create a simple scene with a mocap body that has a child body attached
    xml = """
    <mujoco>
      <worldbody>
        <body name="mocap_parent" mocap="true">
          <geom type="sphere" size="0.1"/>
          <body name="child" pos="1 0 0">
            <geom type="box" size="0.1 0.1 0.1"/>
            <site name="child_site" pos="0.5 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """

    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertEqual(m.nmocap, 1)

    # Find mocap body and child body IDs
    mocap_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mocap_parent")
    child_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "child")
    child_site_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, "child_site")

    # Initial kinematics
    mjw.kinematics(m, d)
    initial_mocap_xpos = d.xpos.numpy()[0, mocap_body_id]
    initial_child_xpos = d.xpos.numpy()[0, child_body_id]
    initial_site_xpos = d.site_xpos.numpy()[0, child_site_id].copy()

    # Verify initial positions match MuJoCo
    _assert_eq(d.xpos.numpy()[0], mjd.xpos, "initial xpos")

    # Expected: child should be at mocap_pos + (1, 0, 0) relative offset
    _assert_eq(initial_child_xpos, [1.0, 0.0, 0.0], "initial child xpos")
    _assert_eq(initial_site_xpos, [1.5, 0.0, 0.0], "initial site xpos")

    # Update mocap_pos to a new position
    new_mocap_pos = np.array([[2.0, 3.0, 4.0]], dtype=np.float32)
    d.mocap_pos.assign(new_mocap_pos)
    mjd.mocap_pos[:] = new_mocap_pos

    # Run kinematics again - this is the critical test
    # Before the fix, this would compute child positions based on the OLD mocap position
    mjw.kinematics(m, d)
    mujoco.mj_kinematics(mjm, mjd)

    # Check positions after update
    updated_mocap_xpos = d.xpos.numpy()[0, mocap_body_id]
    updated_child_xpos = d.xpos.numpy()[0, child_body_id]
    updated_site_xpos = d.site_xpos.numpy()[0, child_site_id]

    # Verify mocap body moved to new position
    _assert_eq(updated_mocap_xpos, new_mocap_pos[0], "Mocap body should be at new position")

    # KEY TEST: Child body should be at new_mocap_pos + (1, 0, 0)
    expected_child_pos = new_mocap_pos[0] + np.array([1.0, 0.0, 0.0])
    _assert_eq(updated_child_xpos, expected_child_pos, "Child body should be offset from NEW mocap position")

    # Site should also be correctly positioned relative to new mocap position
    expected_site_pos = new_mocap_pos[0] + np.array([1.5, 0.0, 0.0])
    _assert_eq(updated_site_xpos, expected_site_pos, "Site should be offset from NEW mocap position")

    # Verify matches MuJoCo reference
    _assert_eq(d.xpos.numpy()[0], mjd.xpos, "updated xpos")
    _assert_eq(d.site_xpos.numpy()[0], mjd.site_xpos, "updated site_xpos")

  @parameterized.parameters(True, False)
  def test_kinematics(self, make_data):
    """Tests kinematics."""
    # TODO(team): improve batched Model field testing (eg, body_pos, body_quat, jnt_axis)
    nworld = 2
    mjm, mjd, m, d = test_data.fixture("pendula.xml", nworld=nworld, keyframe=0)
    if make_data:
      mjd = mujoco.MjData(mjm)
      d = mjw.make_data(mjm, nworld=nworld)

    for arr in (d.xpos, d.xipos, d.xquat, d.xmat, d.ximat, d.xanchor, d.xaxis, d.site_xpos, d.site_xmat):
      arr_view = arr[:, 1:]  # skip world body
      arr_view.fill_(wp.inf)

    qpos = mjm.key_qpos[0]
    mocap_pos = mjm.key_mpos[0]
    mocap_quat = mjm.key_mquat[0]

    mjd.qpos[:] = qpos
    mjd.mocap_pos[:] = mocap_pos.reshape((mjm.nmocap, 3))
    mjd.mocap_quat[:] = mocap_quat.reshape((mjm.nmocap, 4))

    wp.copy(d.qpos, wp.array(np.tile(qpos, (nworld, 1)), shape=(nworld, mjm.nq), dtype=float))
    wp.copy(d.mocap_pos, wp.array(np.tile(mocap_pos, (nworld, 1)), shape=(nworld, mjm.nmocap), dtype=wp.vec3))
    wp.copy(d.mocap_quat, wp.array(np.tile(mocap_quat, (nworld, 1)), shape=(nworld, mjm.nmocap), dtype=wp.quat))

    mujoco.mj_kinematics(mjm, mjd)
    mjw.kinematics(m, d)

    for i in range(nworld):
      _assert_eq(d.xanchor.numpy()[i], mjd.xanchor, "xanchor")
      _assert_eq(d.xaxis.numpy()[i], mjd.xaxis, "xaxis")
      _assert_eq(d.xpos.numpy()[i], mjd.xpos, "xpos")
      _assert_eq(d.xquat.numpy()[i], mjd.xquat, "xquat")
      _assert_eq(d.xmat.numpy()[i], mjd.xmat.reshape((-1, 3, 3)), "xmat")
      _assert_eq(d.xipos.numpy()[i], mjd.xipos, "xipos")
      _assert_eq(d.ximat.numpy()[i], mjd.ximat.reshape((-1, 3, 3)), "ximat")
      _assert_eq(d.geom_xpos.numpy()[i], mjd.geom_xpos, "geom_xpos")
      _assert_eq(d.geom_xmat.numpy()[i], mjd.geom_xmat.reshape((-1, 3, 3)), "geom_xmat")
      _assert_eq(d.site_xpos.numpy()[i], mjd.site_xpos, "site_xpos")
      _assert_eq(d.site_xmat.numpy()[i], mjd.site_xmat.reshape((-1, 3, 3)), "site_xmat")
      _assert_eq(d.mocap_pos.numpy()[i], mjd.mocap_pos, "mocap_pos")
      _assert_eq(d.mocap_quat.numpy()[i], mjd.mocap_quat, "mocap_quat")

  def test_com_pos(self):
    """Tests com_pos."""
    _, mjd, m, d = test_data.fixture("pendula.xml", nworld=2)

    for arr in (d.subtree_com, d.cinert, d.cdof):
      arr.fill_(wp.inf)

    mjw.com_pos(m, d)
    first = tuple(arr.numpy().copy() for arr in (d.subtree_com, d.cinert, d.cdof))
    expected = _reverse_subtree_com(
      m.body_parentid.numpy(),
      m.body_mass.numpy(),
      m.body_subtreemass.numpy(),
      d.xipos.numpy(),
    )
    np.testing.assert_array_equal(first[0], expected)

    mjw.com_pos(m, d)
    second = tuple(arr.numpy().copy() for arr in (d.subtree_com, d.cinert, d.cdof))
    for first_value, second_value in zip(first, second):
      np.testing.assert_array_equal(first_value, second_value)

    for worldid in range(d.nworld):
      _assert_eq(second[0][worldid], mjd.subtree_com, "subtree_com")
      _assert_eq(second[1][worldid], mjd.cinert, "cinert")
      _assert_eq(second[2][worldid], mjd.cdof, "cdof")

  def test_com_pos_uses_fixed_reverse_order_for_wide_siblings(self):
    """Tests exact reverse-body accumulation for five siblings."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="root">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
          <body name="child_0"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_1"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_2"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_3"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_4"><geom type="sphere" size="0.1" mass="1"/></body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=4)
    rootid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "root")
    childids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"child_{i}") for i in range(5)]
    np.testing.assert_array_equal(mjm.body_parentid[childids], np.full(5, rootid))

    xipos = np.zeros((d.nworld, m.nbody, 3), dtype=np.float32)
    xipos[:, rootid, 0] = np.float32(1.0e8)
    xipos[:, childids, 0] = np.array([1.0, 1.0, 1.0, -1.0e8, 8.0], dtype=np.float32)
    xipos[:, :, 1] = np.arange(m.nbody, dtype=np.float32)
    xipos[:, :, 2] = np.arange(m.nbody, dtype=np.float32) * np.float32(-0.25)
    d.xipos.assign(xipos)

    expected = _reverse_subtree_com(
      m.body_parentid.numpy(),
      m.body_mass.numpy(),
      m.body_subtreemass.numpy(),
      xipos,
    )
    forward_sum = np.float32(1.0e8)
    for value in (1.0, 1.0, 1.0, -1.0e8, 8.0):
      forward_sum = np.float32(forward_sum + np.float32(value))
    self.assertNotEqual(expected[0, rootid, 0], forward_sum / np.float32(6.0))

    repeats = []
    for _ in range(4):
      d.subtree_com.fill_(wp.inf)
      mjw.com_pos(m, d)
      repeats.append(d.subtree_com.numpy().copy())
    np.testing.assert_array_equal(repeats[0], expected)
    for repeat in repeats[1:]:
      np.testing.assert_array_equal(repeat, repeats[0])

  def test_com_pos_handles_deep_multi_root_fixed_massless_shared_mass(self):
    """Tests fixed-order accumulation across rigid tree shapes and worlds."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="root_a">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="2"/>
          <body name="massless_mid">
            <body name="deep_1">
              <joint type="hinge"/>
              <geom type="sphere" size="0.1" mass="3"/>
              <body name="deep_2">
                <joint type="hinge"/>
                <geom type="sphere" size="0.1" mass="4"/>
              </body>
            </body>
          </body>
          <body name="root_a_sibling">
            <joint type="hinge"/>
            <geom type="sphere" size="0.1" mass="5"/>
          </body>
        </body>
        <body name="root_b" pos="1 0 0">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="6"/>
          <body name="root_b_child">
            <joint type="hinge"/>
            <geom type="sphere" size="0.1" mass="7"/>
          </body>
        </body>
        <body name="fixed_root" pos="2 0 0">
          <geom type="sphere" size="0.1" mass="8"/>
          <body name="fixed_massless">
            <body name="fixed_child">
              <geom type="sphere" size="0.1" mass="9"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=3)
    self.assertEqual(m.body_mass.shape[0], 1)
    self.assertEqual(m.body_subtreemass.shape[0], 1)
    np.testing.assert_array_less(m.body_parentid.numpy()[1:], np.arange(1, m.nbody, dtype=np.int32))
    massless_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "massless_mid")
    fixed_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "fixed_root")
    self.assertEqual(mjm.body_mass[massless_id], 0.0)
    self.assertGreater(mjm.body_subtreemass[massless_id], 0.0)
    self.assertEqual(mjm.body_dofnum[fixed_id], 0)

    xipos = d.xipos.numpy().copy()
    for worldid in range(d.nworld):
      xipos[worldid, 1:, 0] += np.float32(worldid * 0.25)
      xipos[worldid, 1:, 2] -= np.float32(worldid * 0.5)
    d.xipos.assign(xipos)
    expected = _reverse_subtree_com(
      m.body_parentid.numpy(),
      m.body_mass.numpy(),
      m.body_subtreemass.numpy(),
      xipos,
    )

    mjw.com_pos(m, d)
    first = d.subtree_com.numpy().copy()
    np.testing.assert_array_equal(first, expected)
    mjw.com_pos(m, d)
    np.testing.assert_array_equal(d.subtree_com.numpy(), first)

  def test_com_pos_rejects_flex_before_mutation(self):
    """Tests that the fixed-order rigid-only implementation rejects flex."""
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1"/>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)
    self.assertEqual(m.nflex, 1)
    d.subtree_com.fill_(wp.inf)
    before = d.subtree_com.numpy().copy()
    with self.assertRaisesRegex(ValueError, "does not support flex"):
      mjw.com_pos(m, d)
    np.testing.assert_array_equal(d.subtree_com.numpy(), before)

  def test_camlight(self):
    """Tests camlight."""
    _, mjd, m, d = test_data.fixture("pendula.xml")

    d.cam_xpos.fill_(wp.inf)
    d.cam_xmat.fill_(wp.inf)
    d.light_xpos.fill_(wp.inf)
    d.light_xdir.fill_(wp.inf)

    mjw.camlight(m, d)
    _assert_eq(d.cam_xpos.numpy()[0], mjd.cam_xpos, "cam_xpos")
    _assert_eq(d.cam_xmat.numpy()[0], mjd.cam_xmat.reshape((-1, 3, 3)), "cam_xmat")
    _assert_eq(d.light_xpos.numpy()[0], mjd.light_xpos, "light_xpos")
    _assert_eq(d.light_xdir.numpy()[0], mjd.light_xdir, "light_xdir")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_crb(self, jacobian):
    """Tests crb."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", overrides={"opt.jacobian": jacobian})

    d.crb.fill_(wp.inf)

    mjw.crb(m, d)
    _assert_eq(d.crb.numpy()[0], mjd.crb, "crb")

    _assert_eq(d.M.numpy()[0], mjd.M, "M")

  def test_crb_uses_fixed_reverse_order_for_wide_siblings(self):
    """Tests exact reverse-body CRB accumulation for five siblings."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="root">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
          <body name="child_0"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_1"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_2"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_3"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_4"><geom type="sphere" size="0.1" mass="1"/></body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=4)
    rootid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "root")
    childids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"child_{i}") for i in range(5)]
    np.testing.assert_array_equal(mjm.body_parentid[childids], np.full(5, rootid))

    cinert = np.zeros((d.nworld, m.nbody, 10), dtype=np.float32)
    cinert[:, 0] = np.arange(10, dtype=np.float32) + np.float32(100.0)
    cinert[:, rootid, 0] = np.float32(1.0e8)
    cinert[:, childids, 0] = np.array([1.0, 1.0, 1.0, -1.0e8, 8.0], dtype=np.float32)
    cinert[:, :, 1:] = np.arange(d.nworld * m.nbody * 9, dtype=np.float32).reshape(d.nworld, m.nbody, 9) * np.float32(0.125)
    expected = _reverse_crb(m.body_parentid.numpy(), cinert)

    forward_sum = np.float32(1.0e8)
    for value in (1.0, 1.0, 1.0, -1.0e8, 8.0):
      forward_sum = np.float32(forward_sum + np.float32(value))
    self.assertNotEqual(expected[0, rootid, 0], forward_sum)

    d.cinert.assign(cinert)
    mjw.crb(m, d)
    np.testing.assert_array_equal(d.crb.numpy(), expected)
    np.testing.assert_array_equal(d.crb.numpy()[:, 0], cinert[:, 0])
    np.testing.assert_array_equal(d.cinert.numpy(), cinert)

  def test_crb_handles_deep_multi_root_fixed_massless_multiworld_alias(self):
    """Tests in-place reverse accumulation across rigid tree shapes and worlds."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="root_a">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="2"/>
          <body name="massless_mid">
            <body name="deep_1">
              <joint type="hinge"/>
              <geom type="sphere" size="0.1" mass="3"/>
              <body name="deep_2">
                <joint type="hinge"/>
                <geom type="sphere" size="0.1" mass="4"/>
              </body>
            </body>
          </body>
          <body name="root_a_sibling">
            <joint type="hinge"/>
            <geom type="sphere" size="0.1" mass="5"/>
          </body>
        </body>
        <body name="root_b" pos="1 0 0">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="6"/>
          <body name="root_b_child">
            <joint type="hinge"/>
            <geom type="sphere" size="0.1" mass="7"/>
          </body>
        </body>
        <body name="fixed_root" pos="2 0 0">
          <geom type="sphere" size="0.1" mass="8"/>
          <body name="fixed_massless">
            <body name="fixed_child">
              <geom type="sphere" size="0.1" mass="9"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=3)
    parentid = m.body_parentid.numpy()
    np.testing.assert_array_less(parentid[1:], np.arange(1, m.nbody, dtype=np.int32))
    massless_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "massless_mid")
    fixed_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "fixed_root")
    self.assertEqual(mjm.body_mass[massless_id], 0.0)
    self.assertEqual(mjm.body_dofnum[fixed_id], 0)

    cinert = np.arange(d.nworld * m.nbody * 10, dtype=np.float32).reshape(d.nworld, m.nbody, 10)
    cinert = np.float32(cinert * np.float32(0.03125) - np.float32(4.0))
    cinert[:, 0] = np.arange(d.nworld * 10, dtype=np.float32).reshape(d.nworld, 10) + np.float32(1000.0)
    expected = _reverse_crb(parentid, cinert)

    d.cinert.assign(cinert)
    mjw.crb(m, d)
    np.testing.assert_array_equal(d.crb.numpy(), expected)
    np.testing.assert_array_equal(d.crb.numpy()[:, 0], cinert[:, 0])
    np.testing.assert_array_equal(d.cinert.numpy(), cinert)

  def test_crb_and_m_are_bitwise_repeatable(self):
    """Tests four-run exact repeatability for CRB and joint-space inertia."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", nworld=4)
    parentid = m.body_parentid.numpy()
    np.testing.assert_array_less(parentid[1:], np.arange(1, m.nbody, dtype=np.int32))

    repeats = []
    for _ in range(4):
      d.crb.fill_(wp.inf)
      d.M.fill_(wp.inf)
      mjw.crb(m, d)
      repeats.append((d.crb.numpy().copy(), d.M.numpy().copy()))

    for crb, M in repeats[1:]:
      np.testing.assert_array_equal(crb, repeats[0][0])
      np.testing.assert_array_equal(M, repeats[0][1])
    for worldid in range(d.nworld):
      _assert_eq(repeats[0][0][worldid], mjd.crb, "crb")
      _assert_eq(repeats[0][1][worldid], mjd.M, "M")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_factor_m(self, jacobian):
    """Tests factor_m."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", overrides={"opt.jacobian": jacobian})

    d.qLDiagInv.fill_(wp.inf)
    d.qLD.fill_(wp.inf)

    mjw.factor_m(m, d)

    # qLD layout is per-block, independent of is_sparse (which selects only the constraint
    # Jacobian/Hessian layout). A packed dense region is not MuJoCo's LDL, so verify via solve;
    # a pure sparse model can compare the LDL factor directly.
    if m.M_tiles:
      # packed block Cholesky: factor layout differs from LDL, so verify it solves correctly
      ref = np.zeros((1, mjm.nv))
      mujoco.mj_solveM(mjm, mjd, ref, np.tile(mjd.qfrc_smooth, (1, 1)))
      res = wp.zeros((1, mjm.nv), dtype=float)
      mjw.solve_m(m, d, res, d.qfrc_smooth)
      _assert_eq(res.numpy()[0], ref[0], "M \\ qfrc_smooth (block-dense)")
    else:
      _assert_eq(d.qLD.numpy()[0], mjd.qLD, "qLD (sparse)")
      _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, "qLDiagInv")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_solve_m(self, jacobian):
    """Tests solve_m."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", overrides={"opt.jacobian": jacobian})

    qfrc_smooth = np.tile(mjd.qfrc_smooth, (1, 1))
    qacc_smooth = np.zeros(shape=(1, mjm.nv), dtype=float)
    mujoco.mj_solveM(mjm, mjd, qacc_smooth, qfrc_smooth)

    d.qacc_smooth.fill_(wp.inf)

    mjw.solve_m(m, d, d.qacc_smooth, d.qfrc_smooth)
    _assert_eq(d.qacc_smooth.numpy()[0], qacc_smooth[0], "qacc_smooth")

  def test_rne_cfrc_backward_uses_fixed_reverse_order_for_wide_siblings(self):
    """Tests exact reverse-body force accumulation for five siblings."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="root">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
          <body name="child_0"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_1"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_2"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_3"><geom type="sphere" size="0.1" mass="1"/></body>
          <body name="child_4"><geom type="sphere" size="0.1" mass="1"/></body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=4)
    parentid = m.body_parentid.numpy()
    np.testing.assert_array_less(parentid[1:], np.arange(1, m.nbody, dtype=np.int32))
    rootid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "root")
    childids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"child_{i}") for i in range(5)]
    np.testing.assert_array_equal(parentid[childids], np.full(5, rootid))

    cfrc_int = np.zeros((d.nworld, m.nbody, 6), dtype=np.float32)
    cfrc_int[:, 0, 0] = np.arange(d.nworld, dtype=np.float32) + np.float32(1000.0)
    cfrc_int[:, rootid, 0] = np.float32(1.0e8)
    cfrc_int[:, childids, 0] = np.array([1.0, 1.0, 1.0, -1.0e8, 8.0], dtype=np.float32)
    cfrc_int[:, :, 1:] = np.arange(d.nworld * m.nbody * 5, dtype=np.float32).reshape(d.nworld, m.nbody, 5)
    expected = _reverse_cfrc(parentid, cfrc_int)

    ascending = np.array(cfrc_int, copy=True)
    for worldid in range(d.nworld):
      for bodyid in range(1, m.nbody):
        pid = parentid[bodyid]
        ascending[worldid, pid] = np.float32(ascending[worldid, pid] + ascending[worldid, bodyid])
    self.assertFalse(np.array_equal(expected, ascending))

    alternative = np.array(cfrc_int, copy=True)
    alternative_order = [childids[4], childids[0], childids[3], childids[1], childids[2], rootid]
    for worldid in range(d.nworld):
      for bodyid in alternative_order:
        pid = parentid[bodyid]
        alternative[worldid, pid] = np.float32(alternative[worldid, pid] + alternative[worldid, bodyid])
    self.assertFalse(np.array_equal(expected, alternative))

    repeats = []
    for _ in range(4):
      d.cfrc_int.assign(cfrc_int)
      smooth._rne_cfrc_backward(m, d)
      repeats.append(d.cfrc_int.numpy().copy())
    np.testing.assert_array_equal(repeats[0], expected)
    self.assertFalse(np.array_equal(repeats[0][:, 0], cfrc_int[:, 0]))
    for repeat in repeats[1:]:
      np.testing.assert_array_equal(repeat, repeats[0])

  def test_rne_cfrc_backward_handles_deep_multi_root_fixed_massless_multiworld_alias(self):
    """Tests fixed in-place force accumulation across rigid tree shapes."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="root_a">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="2"/>
          <body name="massless_mid">
            <body name="deep_1">
              <joint type="hinge"/>
              <geom type="sphere" size="0.1" mass="3"/>
              <body name="deep_2">
                <joint type="hinge"/>
                <geom type="sphere" size="0.1" mass="4"/>
              </body>
            </body>
          </body>
          <body name="root_a_sibling">
            <joint type="hinge"/>
            <geom type="sphere" size="0.1" mass="5"/>
          </body>
        </body>
        <body name="root_b" pos="1 0 0">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="6"/>
          <body name="root_b_child">
            <joint type="hinge"/>
            <geom type="sphere" size="0.1" mass="7"/>
          </body>
        </body>
        <body name="fixed_root" pos="2 0 0">
          <geom type="sphere" size="0.1" mass="8"/>
          <body name="fixed_massless">
            <body name="fixed_child">
              <geom type="sphere" size="0.1" mass="9"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=3)
    parentid = m.body_parentid.numpy()
    np.testing.assert_array_less(parentid[1:], np.arange(1, m.nbody, dtype=np.int32))
    massless_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "massless_mid")
    fixed_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "fixed_root")
    self.assertEqual(mjm.body_mass[massless_id], 0.0)
    self.assertEqual(mjm.body_dofnum[fixed_id], 0)

    cfrc_int = np.arange(d.nworld * m.nbody * 6, dtype=np.float32).reshape(d.nworld, m.nbody, 6)
    cfrc_int = np.float32(cfrc_int * np.float32(0.03125) - np.float32(4.0))
    cfrc_int[:, 0] = np.arange(d.nworld * 6, dtype=np.float32).reshape(d.nworld, 6) + np.float32(1000.0)
    expected = _reverse_cfrc(parentid, cfrc_int)

    d.cfrc_int.assign(cfrc_int)
    smooth._rne_cfrc_backward(m, d)
    np.testing.assert_array_equal(d.cfrc_int.numpy(), expected)
    self.assertFalse(np.array_equal(d.cfrc_int.numpy()[:, 0], cfrc_int[:, 0]))

  def test_rne_cfrc_and_qfrc_bias_are_bitwise_repeatable(self):
    """Tests four-run exact repeatability for internal and generalized forces."""
    _, _, m, d = test_data.fixture("pendula.xml", nworld=4)
    np.testing.assert_array_less(m.body_parentid.numpy()[1:], np.arange(1, m.nbody, dtype=np.int32))

    repeats = []
    for _ in range(4):
      d.cfrc_int.fill_(wp.inf)
      d.qfrc_bias.fill_(wp.inf)
      mjw.rne(m, d)
      repeats.append((d.cfrc_int.numpy().copy(), d.qfrc_bias.numpy().copy()))

    for cfrc_int, qfrc_bias in repeats[1:]:
      np.testing.assert_array_equal(cfrc_int, repeats[0][0])
      np.testing.assert_array_equal(qfrc_bias, repeats[0][1])

  @parameterized.parameters(0, DisableBit.GRAVITY)
  def test_rne(self, gravity):
    """Tests rne."""
    _, mjd, m, d = test_data.fixture("pendula.xml", overrides={"opt.disableflags": DisableBit.CONTACT | gravity})

    d.qfrc_bias.fill_(wp.inf)

    mjw.rne(m, d)
    _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, "qfrc_bias")

  @parameterized.parameters(0, DisableBit.GRAVITY)
  def test_rne_postconstraint(self, gravity):
    """Tests rne_postconstraint."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", overrides={"opt.disableflags": DisableBit.CONTACT | gravity})

    mjd.xfrc_applied = np.random.uniform(low=-0.01, high=0.01, size=mjd.xfrc_applied.shape)
    d.xfrc_applied = wp.array(np.expand_dims(mjd.xfrc_applied, axis=0), dtype=wp.spatial_vector)

    mujoco.mj_rnePostConstraint(mjm, mjd)

    for arr in (d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)

    mjw.rne_postconstraint(m, d)

    _assert_eq(d.cacc.numpy()[0], mjd.cacc, "cacc")
    _assert_eq(d.cfrc_int.numpy()[0], mjd.cfrc_int, "cfrc_int")
    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext")

    _EQUALITY = """
      <mujoco>
        <option gravity="1 1 -1">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <site name="siteworld"/>
          <body name="body0">
            <geom type="sphere" size=".1"/>
            <freejoint/>
          </body>
          <body name="body1">
            <geom type="sphere" size=".1"/>
            <site name="site1"/>
            <freejoint/>
          </body>
          <body name="body2">
            <geom type="sphere" size=".1"/>
            <freejoint/>
          </body>
          <body name="body3">
            <geom type="sphere" size=".1"/>
            <site name="site3" quat="0 1 0 0"/>
            <freejoint/>
          </body>
        </worldbody>
        <equality>
          <connect body1="body0" anchor="1 1 1"/>
          <connect site1="siteworld" site2="site1"/>
          <weld body1="body2" relpose="1 1 1 0 1 0 0"/>
          <weld site1="siteworld" site2="site3"/>
        </equality>
        <keyframe>
          <key qpos="0 0 0 1 0 0 0 1 1 1 1 0 0 0 0 0 0 1 0 0 0 1 1 1 1 0 0 0"/>
        </keyframe>
      </mujoco>
      """
    mjm, mjd, m, d = test_data.fixture(xml=_EQUALITY, qvel_noise=0.01, ctrl_noise=0.1, keyframe=0)

    mujoco.mj_rnePostConstraint(mjm, mjd)

    d.cfrc_ext.zero_()
    mjw.rne_postconstraint(m, d)

    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext (equality)")

    mjm, mjd, m, d = test_data.fixture("constraints.xml", keyframe=1, overrides={"opt.disableflags": DisableBit.EQUALITY})

    mujoco.mj_rnePostConstraint(mjm, mjd)

    d.cfrc_ext.zero_()

    mjw.rne_postconstraint(m, d)

    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext (contact)")

  def test_com_vel(self):
    """Tests com_vel."""
    _, mjd, m, d = test_data.fixture("pendula.xml")

    for arr in (d.cvel, d.cdof_dot):
      arr.fill_(wp.inf)

    mjw.com_vel(m, d)
    _assert_eq(d.cvel.numpy()[0], mjd.cvel, "cvel")
    _assert_eq(d.cdof_dot.numpy()[0], mjd.cdof_dot, "cdof_dot")

  @parameterized.parameters("pendula.xml", "actuation/site.xml", "actuation/slidercrank.xml")
  def test_transmission(self, xml):
    """Tests transmission."""
    mjm, mjd, m, d = test_data.fixture(xml)

    for arr in (d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)

    mj_actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(
      mj_actuator_moment,
      mjd.actuator_moment,
      mjd.moment_rownnz,
      mjd.moment_rowadr,
      mjd.moment_colind,
    )

    mjw.transmission(m, d)

    actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(
      actuator_moment,
      d.actuator_moment.numpy()[0],
      d.moment_rownnz.numpy()[0],
      d.moment_rowadr.numpy()[0],
      d.moment_colind.numpy()[0],
    )

    _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, "actuator_length")
    _assert_eq(actuator_moment, mj_actuator_moment, "actuator_moment")

  @parameterized.product(
    keyframe=list(range(4)), cone=list(ConeType), jacobian=[mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE]
  )
  def test_actuator_adhesion(self, keyframe, cone, jacobian):
    """Tests adhesion actuator."""
    mjm, mjd, m, d = test_data.fixture(
      "actuation/adhesion.xml", keyframe=keyframe, overrides={"opt.cone": cone, "opt.jacobian": jacobian}
    )

    for arr in (d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)

    mjw._src.collision_driver.collision(m, d)  # compute contact.includemargin
    mjw._src.constraint.make_constraint(m, d)  # compute contact.efc_address
    mjw._src.smooth.transmission(m, d)

    actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(actuator_moment, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)

    _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, "actuator_length")
    wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(
      wp_actuator_moment,
      d.actuator_moment.numpy()[0],
      d.moment_rownnz.numpy()[0],
      d.moment_rowadr.numpy()[0],
      d.moment_colind.numpy()[0],
    )
    _assert_eq(wp_actuator_moment, actuator_moment, "actuator_moment")

  def test_subtree_vel(self):
    """Tests subtree_vel."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml")

    for arr in (d.subtree_linvel, d.subtree_angmom):
      arr.fill_(wp.inf)

    mujoco.mj_subtreeVel(mjm, mjd)
    mjw.subtree_vel(m, d)

    _assert_eq(d.subtree_linvel.numpy()[0], mjd.subtree_linvel, "subtree_linvel")
    _assert_eq(d.subtree_angmom.numpy()[0], mjd.subtree_angmom, "subtree_angmom")

  @parameterized.product(
    xml=[
      "tendon/fixed.xml",
      "tendon/site.xml",
      "tendon/pulley_site.xml",
      "tendon/fixed_site.xml",
      "tendon/pulley_fixed_site.xml",
      "tendon/site_fixed.xml",
      "tendon/pulley_site_fixed.xml",
      "tendon/wrap.xml",
      "tendon/pulley_wrap.xml",
    ],
    jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE),
  )
  def test_tendon(self, xml, jacobian):
    """Tests tendon."""
    mjm, mjd, m, d = test_data.fixture(xml, keyframe=0, overrides={"opt.jacobian": jacobian})

    for arr in (d.ten_length, d.ten_J, d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)

    mjw.tendon(m, d)
    mjw.transmission(m, d)

    _assert_eq(d.ten_length.numpy()[0], mjd.ten_length, "ten_length")
    ten_J = np.zeros((mjm.ntendon, mjm.nv))
    mujoco.mju_sparse2dense(ten_J, mjd.ten_J.reshape(-1), mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind.reshape(-1))
    _assert_eq(d.wrap_xpos.numpy()[0], mjd.wrap_xpos, "wrap_xpos")
    _assert_eq(d.wrap_obj.numpy()[0], mjd.wrap_obj, "wrap_obj")
    _assert_eq(d.ten_wrapnum.numpy()[0], mjd.ten_wrapnum, "ten_wrapnum")
    _assert_eq(d.ten_wrapadr.numpy()[0], mjd.ten_wrapadr, "ten_wrapadr")
    _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, "actuator_length")
    if mjm.nu:
      mj_actuator_moment = np.zeros((mjm.nu, mjm.nv))
      mujoco.mju_sparse2dense(
        mj_actuator_moment,
        mjd.actuator_moment,
        mjd.moment_rownnz,
        mjd.moment_rowadr,
        mjd.moment_colind,
      )
      wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
      mujoco.mju_sparse2dense(
        wp_actuator_moment,
        d.actuator_moment.numpy()[0],
        d.moment_rownnz.numpy()[0],
        d.moment_rowadr.numpy()[0],
        d.moment_colind.numpy()[0],
      )
      _assert_eq(wp_actuator_moment, mj_actuator_moment, "actuator_moment")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_factor_solve_i(self, jacobian):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size=".1"/>
          <freejoint/>
        </body>
      </worldbody>
    </mujoco>
    """,
      overrides={"opt.jacobian": jacobian},
    )

    qM = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sym2dense(qM, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)

    d.qLD.fill_(wp.inf)
    d.qLDiagInv.fill_(wp.inf)

    res = wp.zeros((1, mjm.nv), dtype=float)
    vec = wp.ones((1, mjm.nv), dtype=float)

    mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, res, vec)

    _assert_eq(res.numpy()[0], np.linalg.solve(qM, vec.numpy()[0]), "M \\ 1")

    # The M \ 1 check above verifies the solve regardless of layout. The raw factor matches MuJoCo's
    # only in specific cases: a pure sparse-LDL model stores the L'DL factor in qLD, while a
    # compact diagonal model stores nothing in qLD and just 1/diag in qLDiagInv.
    if d.qLD.shape[1] > m.qLD_block_total and not m.M_tiles:
      _assert_eq(d.qLD.numpy()[0].reshape(-1), mjd.qLD, "qLD")
      _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, "qLDiagInv")
    elif m.M_tiles and d.qLD.shape[1] == 0:
      _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, "qLDiagInv")

  def test_factor_solve_i_coupled_small_block(self):
    """A full small block handles coupling introduced outside rigid-body inertia."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option integrator="implicitfast" gravity="0 0 0"/>
      <worldbody>
        <site name="anchor" pos="0 0 0"/>
        <body pos="0.4 0.2 0.1">
          <freejoint/>
          <inertial pos="0 0 0" quat="0 1 0 0" mass="1" diaginertia="0.1 0.2 0.3"/>
          <site name="tip" pos="0.2 0.3 0.4"/>
        </body>
      </worldbody>
      <tendon>
        <spatial damping="10">
          <site site="anchor"/>
          <site site="tip"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    )

    self.assertEqual(mjm.nC, 21)
    # full triangular block -> scalar path
    self.assertEqual(len(m.M_tiles), 1)
    self.assertEqual(m.M_tiles[0].elemid.size, 0)
    qH = wp.empty((d.nworld, m.nC), dtype=float)
    mjw.deriv_smooth_vel(m, d, qH)
    qH_dense = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(qH_dense, qH.numpy()[0].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    self.assertGreater(np.max(np.abs(qH_dense - np.diag(np.diag(qH_dense)))), 1e-4)

    rhs = wp.ones((d.nworld, m.nv), dtype=float)
    result = wp.zeros_like(rhs)
    qLD = wp.empty_like(d.qLD)
    qLDiagInv = wp.empty_like(d.qLDiagInv)
    mjw._src.smooth.factor_solve_i(m, d, qH, qLD, qLDiagInv, result, rhs)

    _assert_eq(result.numpy()[0], np.linalg.solve(qH_dense, np.ones(m.nv)), "coupled small-block solve")

  def test_factor_solve_i_partial_small_block(self):
    """A branched small tree densifies its partial native CSR block."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint axis="0 0 1"/>
          <geom size="0.1" mass="1"/>
          <body pos="0.2 0 0">
            <joint axis="0 1 0"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body pos="0 0.2 0">
            <joint axis="1 0 0"/>
            <geom size="0.1" mass="1"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    self.assertEqual(mjm.nC, 5)
    # partial block (neither diagonal nor full triangle) -> gather-tile path
    self.assertEqual(len(m.M_tiles), 1)
    self.assertGreater(m.M_tiles[0].elemid.size, 0)
    matrix = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(matrix, d.M.numpy()[0], mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    rhs = wp.ones((1, m.nv), dtype=float)
    result = wp.zeros_like(rhs)
    mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, result, rhs)
    _assert_eq(result.numpy()[0], np.linalg.solve(matrix, np.ones(m.nv)), "partial small-block solve")

  def test_factor_solve_i_heterogeneous_scalar_blocks(self):
    """Compact and triangular blocks of the same size share one scalar launch."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <freejoint/>
          <geom type="sphere" size=".1" pos=".2 .3 .4"/>
        </body>
        <body pos="1 0 0">
          <freejoint/>
          <geom type="sphere" size=".1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    # one size-6 scalar tile holding both blocks: the offset-geom body factors (triangular), the
    # centered body stores only reciprocal diagonals (compact) and sorts first in the launch
    self.assertEqual(len(m.M_tiles), 1)
    self.assertEqual(m.M_tiles[0].size, 6)
    self.assertEqual(m.M_tiles[0].elemid.size, 0)
    block_adr = m.qLD_block_adr.numpy()
    self.assertTrue((block_adr[:6] >= 0).all())
    self.assertTrue((block_adr[6:] == types.Q_LD_BLOCK_COMPACT).all())
    np.testing.assert_array_equal(m.M_tiles[0].adr.numpy(), [6, 0])

    matrix = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(matrix, d.M.numpy()[0], mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    expected = np.linalg.solve(matrix, np.ones(m.nv))
    rhs = wp.ones((1, m.nv), dtype=float)
    result = wp.zeros_like(rhs)
    mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, result, rhs)
    _assert_eq(result.numpy()[0], expected, "heterogeneous fused factor/solve")

    mjw.factor_m(m, d)
    result.zero_()
    mjw.solve_m(m, d, result, rhs)
    _assert_eq(result.numpy()[0], expected, "heterogeneous factor + solve")

  def test_factor_solve_mixed_blocks(self):
    """Per-block factor/solve: sparse LDL, scalar, and tile blocks all share one qLD."""

    # A 70-dof hinge chain (one block > M_BLOCK_DENSE_MAX -> sparse LDL), a 6-dof hinge chain
    # (scalar Cholesky), and a 7-dof hinge chain (tile Cholesky): factor_m/solve_m must run all
    # three passes into one qLD. (Coupled blocks, not free joints: a free joint on a sphere has
    # diagonal M and would take the compact path, which stores no factor.)
    def _hinge_chain(k):
      return (
        "".join(
          '<body pos="0 0 .05"><joint type="hinge" axis="0 1 0"/><geom type="capsule" size=".02 .025"/>' for _ in range(k)
        )
        + "</body>" * k
      )

    n = 70
    chain = (
      "".join('<body pos="0 0 .05"><joint type="hinge" axis="1 0 0"/><geom type="capsule" size=".02 .025"/>' for _ in range(n))
      + "</body>" * n
    )
    small = "".join(f'<body pos="{i} 0 1">{_hinge_chain(k)}</body>' for i, k in enumerate((6, 7)))
    xml = f"<mujoco><worldbody><body pos='0 0 2'>{chain}</body>{small}</worldbody></mujoco>"

    mjm, mjd, m, d = test_data.fixture(xml=xml)
    # genuinely mixed: all three factor paths active in one model
    self.assertTrue(any(tile.elemid.size == 0 for tile in m.M_tiles))
    self.assertTrue(any(tile.elemid.size > 0 for tile in m.M_tiles))
    self.assertGreater(d.qLD.shape[1], m.qLD_block_total)

    # M^{-1} @ qfrc_smooth parity against MuJoCo exercises both the packed and the LDL solve.
    ref = np.zeros((1, mjm.nv))
    mujoco.mj_solveM(mjm, mjd, ref, np.tile(mjd.qfrc_smooth, (1, 1)))

    mjw.crb(m, d)
    mjw.factor_m(m, d)
    res = wp.zeros((1, mjm.nv), dtype=float)
    mjw.solve_m(m, d, res, d.qfrc_smooth)
    _assert_eq(res.numpy()[0], ref[0], "M \\ qfrc_smooth (mixed blocks)")

  def test_factor_solve_lu(self):
    """Tests factor_solve_lu with a sparse matrix representing a tree."""
    xml = """
    <mujoco>
      <option>
        <flag constraint="disable"/>
      </option>
      <worldbody>
        <body>
          <joint type="slide" axis="0 0 1"/>
          <geom size=".03"/>
          <body>
            <joint axis="0 1 0"/>
            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>
          </body>
        </body>
        <body pos="0 0.1 0">
          <joint name="slide" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
          <body>
            <joint name="hinge" axis="0 1 0"/>
            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    nv = m.nv
    nD = m.nD

    # Create a random non-symmetric diagonally dominant matrix
    np.random.seed(42)
    A = np.random.rand(nv, nv)
    A += np.diag(np.sum(np.abs(A), axis=1) + 1.0)

    # Zero out elements not in D-structure to enforce sparsity
    D_rowadr = m.D_rowadr.numpy()
    D_rownnz = m.D_rownnz.numpy()
    D_colind = m.D_colind.numpy()

    A_sparse = np.zeros((nv, nv))
    qLU_np = np.zeros((1, 1, nD), dtype=np.float32)

    for i in range(nv):
      row_start = D_rowadr[i]
      row_nnz = D_rownnz[i]
      for k in range(row_nnz):
        j = D_colind[row_start + k]
        A_sparse[i, j] = A[i, j]
        qLU_np[0, 0, row_start + k] = A[i, j]

    wp.copy(d.qLU, wp.array(qLU_np, dtype=float))

    vec = wp.ones((1, nv), dtype=float)
    res = wp.zeros((1, nv), dtype=float)

    mjw._src.smooth.factor_solve_lu(m, d, d.qLU, res, vec)

    expected_res = np.linalg.solve(A_sparse, vec.numpy()[0])
    _assert_eq(res.numpy()[0], expected_res, "qLU \\ 1 (sparse)")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_tendon_armature(self, jacobian):
    mjm, mjd, m, d = test_data.fixture("tendon/armature.xml", keyframe=0, overrides={"opt.jacobian": jacobian})

    # M
    d.M.fill_(wp.inf)

    mjw._src.smooth.crb(m, d)
    mjw._src.smooth.tendon_armature(m, d)

    _assert_eq(d.M.numpy()[0], mjd.M, "M")

    # qfrc_bias
    d.qfrc_bias.fill_(wp.inf)

    mjw._src.smooth.rne(m, d)
    mjw._src.smooth.tendon_bias(m, d, d.qfrc_bias)
    _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, "qfrc_bias")


if __name__ == "__main__":
  wp.init()
  absltest.main()
