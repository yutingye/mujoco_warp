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

"""Tests for convex collision kernel launch configuration."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjwarp
from mujoco_warp import test_data
from mujoco_warp._src import collision_convex
from mujoco_warp._src import collision_gjk
from mujoco_warp._src import constraint_allocation
from mujoco_warp._src.types import ConvexCcdLaunchConfig
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import OverflowType

_CUBE_MESH = """
<asset>
  <mesh name="cube" scale="0.5 0.5 0.5"
    vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
</asset>
"""
_MIXED_COST_MESHES = """
<asset>
  <mesh name="cube" scale="0.5 0.5 0.5"
    vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
  <mesh name="tetra" scale="0.5 0.5 0.5"
    vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1"/>
</asset>
"""

_SPLIT_BOX_MESH_FIXTURE = f"""
  <mujoco>{_CUBE_MESH}<worldbody>
    <geom type="box" size="0.5 0.5 0.5"/>
    <body pos="0.8 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
  </worldbody></mujoco>
  """
_SPLIT_MESH_MESH_FIXTURE = f"""
  <mujoco>{_CUBE_MESH}<worldbody>
    <geom type="mesh" mesh="cube"/>
    <body pos="0.8 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
  </worldbody></mujoco>
  """
_SPLIT_GRAPH_MESH_MESH_FIXTURE = """
<mujoco>
  <asset><mesh name="sphere" builtin="sphere" params="0"/></asset>
  <worldbody>
    <geom type="mesh" mesh="sphere"/>
    <body pos="0.5 0 0"><freejoint/><geom type="mesh" mesh="sphere"/></body>
  </worldbody>
</mujoco>
"""
_SPLIT_MIXED_COST_MESH_MESH_FIXTURE = f"""
<mujoco>{_MIXED_COST_MESHES}<worldbody>
  <body><freejoint/><geom type="mesh" mesh="tetra"/></body>
  <body pos="0.1 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
  <body pos="-0.1 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
</worldbody></mujoco>
"""
_SPLIT_BOTH_HOT_ROLES_FIXTURE = f"""
<mujoco>{_CUBE_MESH}<worldbody>
  <body><freejoint/><geom type="box" size="0.5 0.5 0.5"/></body>
  <body pos="0.4 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
  <body pos="-0.4 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
</worldbody></mujoco>
"""
_SPLIT_DETERMINISTIC_FIXTURE = f"""
<mujoco>
  <option jacobian="sparse" solver="Newton"/>
  {_CUBE_MESH}
  <worldbody>
    <body><freejoint/><geom type="box" size="0.5 0.5 0.5"/></body>
    <body pos="0.4 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
    <body pos="-0.4 0 0"><freejoint/><geom type="mesh" mesh="cube"/></body>
  </worldbody>
</mujoco>
"""
_SPLIT_PARITY_FIXTURES = {
  "box_mesh": _SPLIT_BOX_MESH_FIXTURE,
  "mesh_mesh": _SPLIT_MESH_MESH_FIXTURE,
  "mixed_cost_mesh_mesh": _SPLIT_MIXED_COST_MESH_MESH_FIXTURE,
  "both_hot_roles": _SPLIT_BOTH_HOT_ROLES_FIXTURE,
}


@wp.kernel(module="unique", enable_backward=False, grid_stride=False)
def _epa_closest_face_warp_test_kernel(
  face: wp.array2d[int],
  norm2: wp.array2d[float],
  count: int,
  selected_face: wp.array[int],
  selected_norm2: wp.array[float],
):
  tid = wp.tid()
  tileid = tid // collision_convex._MESH_EPA_SUBWARP_WIDTH
  lane = tid % collision_convex._MESH_EPA_SUBWARP_WIDTH
  polytope = collision_gjk.Polytope()
  polytope.face = face[tileid]
  polytope.face_norm2 = norm2[tileid]
  choice = collision_gjk._epa_closest_face_warp(polytope, count, lane)
  if lane == 0:
    selected_face[tileid] = choice.faceid
    selected_norm2[tileid] = choice.norm2


def _contact_snapshot(data):
  ncon = int(data.nacon.numpy()[0])
  count = min(ncon, data.naconmax)
  return {
    "ncon": ncon,
    "ncollision": int(data.ncollision.numpy()[0]),
    "overflow": data.overflow.numpy().copy(),
    "dist": data.contact.dist.numpy()[:count].copy(),
    "pos": data.contact.pos.numpy()[:count].copy(),
    "frame": data.contact.frame.numpy()[:count].copy(),
    "includemargin": data.contact.includemargin.numpy()[:count].copy(),
    "friction": data.contact.friction.numpy()[:count].copy(),
    "solref": data.contact.solref.numpy()[:count].copy(),
    "solreffriction": data.contact.solreffriction.numpy()[:count].copy(),
    "solimp": data.contact.solimp.numpy()[:count].copy(),
    "dim": data.contact.dim.numpy()[:count].copy(),
    "geom": data.contact.geom.numpy()[:count].copy(),
    "worldid": data.contact.worldid.numpy()[:count].copy(),
    "type": data.contact.type.numpy()[:count].copy(),
    "geomcollisionid": data.contact.geomcollisionid.numpy()[:count].copy(),
  }


def _assert_contact_snapshots_equal(test_case, actual, expected):
  test_case.assertEqual(actual.keys(), expected.keys())
  for name in expected:
    np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def _forward_snapshot(data):
  return {
    "nefc": data.nefc.numpy().copy(),
    "efc_J": data.efc.J.numpy().copy(),
    "efc_D": data.efc.D.numpy().copy(),
    "efc_aref": data.efc.aref.numpy().copy(),
    "qacc": data.qacc.numpy().copy(),
    "qfrc_constraint": data.qfrc_constraint.numpy().copy(),
  }


class ConvexCcdLaunchTest(parameterized.TestCase):
  def _role_queue_snapshot(
    self,
    geom_type,
    collision_pair,
    collision_worldid,
    ncollision,
    queue_capacity,
    *,
    geom_dataid=None,
    mesh_vertnum=None,
    mesh_pair_vertex_cost_limit=2,
    include_bucket_counts=False,
  ):
    with wp.ScopedDevice("cpu"):
      nccd = wp.zeros(
        collision_convex._CCD_PAIR_TYPE_COUNT + collision_convex._CCD_ROLE_COUNT + collision_convex._CCD_COST_BUCKET_COUNT,
        dtype=int,
      )
      box_mesh_collisionid = wp.full(queue_capacity, -1, dtype=int)
      mesh_mesh_collisionid = wp.full(queue_capacity, -1, dtype=int)
      overflow = wp.zeros(max(collision_worldid) + 1 if collision_worldid else 1, dtype=int)
      if geom_dataid is None:
        geom_dataid = [[0] * len(geom_type)]
      if mesh_vertnum is None:
        mesh_vertnum = [1]
      collision_pair = np.asarray(collision_pair, dtype=np.int32)
      if collision_pair.size == 0:
        collision_pair = np.full((1, 2), -1, dtype=np.int32)
      collision_worldid = np.asarray(collision_worldid or [0], dtype=np.int32)
      kernel = collision_convex.ccd_role_queue_kernel_builder(64, 8, False)
      wp.launch(
        kernel,
        dim=max(1, ncollision),
        block_dim=64,
        inputs=[
          wp.array(np.asarray(geom_type, dtype=np.int32), dtype=int),
          wp.array(np.asarray(geom_dataid, dtype=np.int32), dtype=int, ndim=2),
          wp.array(np.asarray(mesh_vertnum, dtype=np.int32), dtype=int),
          wp.array(np.asarray([ncollision], dtype=np.int32), dtype=int),
          queue_capacity,
          max(1, ncollision),
          mesh_pair_vertex_cost_limit,
          wp.array(collision_pair, dtype=wp.vec2i),
          wp.array(collision_worldid, dtype=int),
        ],
        outputs=[overflow, nccd, box_mesh_collisionid, mesh_mesh_collisionid],
      )
      counts = nccd.numpy()
      result = (
        counts[
          collision_convex._CCD_ROLE_COUNT_OFFSET : collision_convex._CCD_ROLE_COUNT_OFFSET + collision_convex._CCD_ROLE_COUNT
        ],
        box_mesh_collisionid.numpy(),
        mesh_mesh_collisionid.numpy(),
        overflow.numpy(),
      )
      if not include_bucket_counts:
        return result
      return result + (counts[collision_convex._CCD_MESH_ROLE_LIGHT_COUNT : collision_convex._CCD_MESH_ROLE_HEAVY_COUNT + 1],)

  def test_role_queue_classifies_interleaved_candidates_by_original_id(self):
    role_count, box_mesh, mesh_mesh, overflow = self._role_queue_snapshot(
      [GeomType.BOX.value, GeomType.MESH.value, GeomType.SPHERE.value, GeomType.BOX.value, GeomType.MESH.value],
      [(2, 3), (0, 1), (1, 4), (3, 4), (0, 3)],
      [0, 0, 1, 1, 0],
      ncollision=5,
      queue_capacity=5,
    )

    np.testing.assert_array_equal(role_count, [2, 1])
    np.testing.assert_array_equal(np.sort(box_mesh[:2]), [1, 3])
    np.testing.assert_array_equal(mesh_mesh[:1], [2])
    np.testing.assert_array_equal(overflow, [0, 0])

  def test_role_queue_handles_zero_candidates(self):
    role_count, box_mesh, mesh_mesh, overflow = self._role_queue_snapshot(
      [GeomType.BOX.value, GeomType.MESH.value],
      [],
      [],
      ncollision=0,
      queue_capacity=2,
    )

    np.testing.assert_array_equal(role_count, [0, 0])
    np.testing.assert_array_equal(box_mesh, [-1, -1])
    np.testing.assert_array_equal(mesh_mesh, [-1, -1])
    np.testing.assert_array_equal(overflow, [0])

  def test_role_queue_partitions_interleaved_mesh_pairs_by_vertex_cost(self):
    role_count, box_mesh, mesh_mesh, overflow, bucket_count = self._role_queue_snapshot(
      [GeomType.MESH.value] * 4,
      [(0, 2), (0, 1), (2, 3), (1, 1)],
      [0, 0, 0, 0],
      ncollision=4,
      queue_capacity=4,
      geom_dataid=[[0, 1, 2, 3]],
      mesh_vertnum=[4, 5, 20, 30],
      mesh_pair_vertex_cost_limit=20,
      include_bucket_counts=True,
    )

    np.testing.assert_array_equal(role_count, [0, 4])
    np.testing.assert_array_equal(bucket_count, [2, 2])
    np.testing.assert_array_equal(np.sort(mesh_mesh[:2]), [1, 3])
    np.testing.assert_array_equal(np.sort(mesh_mesh[-2:]), [0, 2])
    np.testing.assert_array_equal(box_mesh, [-1, -1, -1, -1])
    np.testing.assert_array_equal(overflow, [0])

  def test_role_queue_accepts_exact_capacity(self):
    role_count, box_mesh, mesh_mesh, overflow = self._role_queue_snapshot(
      [GeomType.BOX.value, GeomType.MESH.value, GeomType.MESH.value],
      [(0, 1), (1, 2), (0, 2), (1, 2)],
      [0, 0, 0, 0],
      ncollision=4,
      queue_capacity=2,
    )

    np.testing.assert_array_equal(role_count, [2, 2])
    np.testing.assert_array_equal(np.sort(box_mesh), [0, 2])
    np.testing.assert_array_equal(np.sort(mesh_mesh), [1, 3])
    np.testing.assert_array_equal(overflow, [0])

  def test_role_queue_reports_overflow_without_overwriting_capacity(self):
    role_count, box_mesh, mesh_mesh, overflow = self._role_queue_snapshot(
      [GeomType.BOX.value, GeomType.MESH.value],
      [(0, 1), (0, 1), (0, 1)],
      [0, 1, 1],
      ncollision=3,
      queue_capacity=2,
    )

    np.testing.assert_array_equal(role_count, [3, 0])
    np.testing.assert_array_equal(np.sort(box_mesh), [0, 1])
    np.testing.assert_array_equal(mesh_mesh, [-1, -1])
    np.testing.assert_array_equal(overflow, [0, int(OverflowType.CCD)])

  def test_role_queue_mesh_buckets_report_overflow_without_overlap(self):
    role_count, box_mesh, mesh_mesh, overflow, bucket_count = self._role_queue_snapshot(
      [GeomType.MESH.value] * 4,
      [(0, 1), (2, 3), (0, 2)],
      [0, 0, 0],
      ncollision=3,
      queue_capacity=2,
      geom_dataid=[[0, 1, 2, 3]],
      mesh_vertnum=[4, 5, 20, 30],
      mesh_pair_vertex_cost_limit=20,
      include_bucket_counts=True,
    )

    np.testing.assert_array_equal(role_count, [0, 3])
    self.assertEqual(int(bucket_count.sum()), 2)
    self.assertEqual(len(set(mesh_mesh.tolist())), 2)
    self.assertTrue(np.all(mesh_mesh >= 0))
    np.testing.assert_array_equal(box_mesh, [-1, -1])
    np.testing.assert_array_equal(overflow, [int(OverflowType.CCD)])

  def test_role_queue_launch_precedes_each_split_role_pipeline(self):
    launch_keys = []
    launch = wp.launch

    def record_launch(*args, **kwargs):
      kernel = kwargs.get("kernel", args[0] if args else None)
      launch_keys.append(kernel.key)
      return launch(*args, **kwargs)

    with (
      mock.patch.dict(
        os.environ,
        {
          collision_convex.CCD_PHASE_SPLIT_ENV: "1",
          collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "0",
        },
      ),
      mock.patch.object(wp, "launch", side_effect=record_launch),
      wp.ScopedDevice("cpu"),
    ):
      _, _, model, data = test_data.fixture(xml=_SPLIT_BOTH_HOT_ROLES_FIXTURE)
      mjwarp.collision(model, data)

    split_launches = [
      key
      for key in launch_keys
      if key
      in (
        "ccd_role_queue_kernel_builder__locals__ccd_role_queue",
        "ccd_split_kernel_builder__locals__ccd_gjk_producer",
        "ccd_split_kernel_builder__locals__ccd_epa_consumer",
        "ccd_split_kernel_builder__locals__ccd_contact_writer",
      )
    ]
    self.assertEqual(
      split_launches,
      [
        "ccd_role_queue_kernel_builder__locals__ccd_role_queue",
        "ccd_split_kernel_builder__locals__ccd_gjk_producer",
        "ccd_split_kernel_builder__locals__ccd_epa_consumer",
        "ccd_split_kernel_builder__locals__ccd_contact_writer",
        "ccd_split_kernel_builder__locals__ccd_gjk_producer",
        "ccd_split_kernel_builder__locals__ccd_gjk_producer",
        "ccd_split_kernel_builder__locals__ccd_epa_consumer",
        "ccd_split_kernel_builder__locals__ccd_contact_writer",
      ],
    )

  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_role_queue_counts_reset_across_cuda_graph_replays(self):
    geom_type = wp.array(
      np.asarray(
        [
          GeomType.BOX.value,
          GeomType.MESH.value,
          GeomType.MESH.value,
          GeomType.MESH.value,
        ],
        dtype=np.int32,
      ),
      dtype=int,
    )
    collision_pair = wp.array(
      np.asarray([(0, 1), (1, 2), (2, 3)], dtype=np.int32),
      dtype=wp.vec2i,
    )
    collision_worldid = wp.zeros(3, dtype=int)
    ncollision = wp.array(np.asarray([3], dtype=np.int32), dtype=int)
    geom_dataid = wp.array(np.asarray([[0, 0, 1, 2]], dtype=np.int32), dtype=int, ndim=2)
    mesh_vertnum = wp.array(np.asarray([1, 1, 20], dtype=np.int32), dtype=int)
    nccd = wp.empty(
      collision_convex._CCD_PAIR_TYPE_COUNT + collision_convex._CCD_ROLE_COUNT + collision_convex._CCD_COST_BUCKET_COUNT,
      dtype=int,
    )
    box_mesh_collisionid = wp.full(3, -1, dtype=int)
    mesh_mesh_collisionid = wp.full(3, -1, dtype=int)
    overflow = wp.zeros(1, dtype=int)
    kernel = collision_convex.ccd_role_queue_kernel_builder(64, 8, False)

    with wp.ScopedCapture() as capture:
      nccd.zero_()
      wp.launch(
        kernel,
        dim=3,
        block_dim=64,
        inputs=[
          geom_type,
          geom_dataid,
          mesh_vertnum,
          ncollision,
          3,
          3,
          10,
          collision_pair,
          collision_worldid,
        ],
        outputs=[overflow, nccd, box_mesh_collisionid, mesh_mesh_collisionid],
      )

    def replay_count(count: int) -> np.ndarray:
      ncollision.assign(np.asarray([count], dtype=np.int32))
      wp.capture_launch(capture.graph)
      counts = nccd.numpy()
      return counts[collision_convex._CCD_ROLE_COUNT_OFFSET : collision_convex._CCD_MESH_ROLE_HEAVY_COUNT + 1]

    np.testing.assert_array_equal(replay_count(3), [1, 2, 1, 1])
    np.testing.assert_array_equal(replay_count(2), [1, 1, 1, 0])
    np.testing.assert_array_equal(replay_count(1), [1, 0, 0, 0])
    np.testing.assert_array_equal(replay_count(0), [0, 0, 0, 0])
    np.testing.assert_array_equal(replay_count(3), [1, 2, 1, 1])

  def test_phase_split_kernels_use_lean_launches(self):
    kernels = collision_convex.ccd_split_kernel_builder(
      GeomType.BOX.value,
      GeomType.MESH.value,
      35,
      35,
      True,
      52,
      64,
      8,
      True,
    )

    for kernel in kernels:
      self.assertIs(kernel.options["grid_stride"], False)

  def test_mesh_epa_warp_kernel_uses_subwarps_and_occupancy_bound(self):
    kernel = collision_convex.ccd_mesh_epa_warp_kernel_builder(35, 56, True)

    self.assertIs(kernel.options["grid_stride"], False)
    self.assertEqual(
      kernel.options["launch_bounds"],
      (
        collision_convex._MESH_EPA_WARP_BLOCK_DIM,
        collision_convex._MESH_EPA_WARP_MIN_BLOCKS_PER_SM,
      ),
    )

  @parameterized.parameters(
    (1, 4, 1),
    (3, 4, 1),
    (4, 4, 1),
    (5, 8, 2),
    (1728, 1728, 432),
  )
  def test_mesh_epa_subwarp_launch_shape(self, ccd_grid, launch_dim, worker_count):
    self.assertEqual(
      collision_convex._mesh_epa_subwarp_launch_shape(ccd_grid),
      (launch_dim, worker_count),
    )

  def test_mesh_epa_subwarp_launch_shape_rejects_nonpositive_grid(self):
    with self.assertRaisesRegex(ValueError, "ccd_grid must be positive"):
      collision_convex._mesh_epa_subwarp_launch_shape(0)

  @parameterized.parameters((1, 1), (2, 1), (432, 288), (27648, 18432))
  def test_mesh_epa_cooperative_limit(self, worker_count, expected):
    self.assertEqual(collision_convex._mesh_epa_cooperative_limit(worker_count), expected)

  def test_mesh_epa_cooperative_limit_rejects_nonpositive_count(self):
    with self.assertRaisesRegex(ValueError, "worker_count must be positive"):
      collision_convex._mesh_epa_cooperative_limit(0)

  @parameterized.named_parameters(
    ("ascending", (8, 12, 16)),
    ("descending", (16, 12, 8)),
  )
  def test_launch_bound_cache_is_order_independent(self, order):
    script = textwrap.dedent(
      f"""
      from mujoco_warp._src.collision_convex import ccd_kernel_builder

      order = {order!r}

      def build(min_blocks_per_sm):
        return ccd_kernel_builder(2, 6, 50, 50, False, 3, 64, min_blocks_per_sm, True)

      kernels = {{min_blocks: build(min_blocks) for min_blocks in order}}
      assert len({{id(kernel) for kernel in kernels.values()}}) == len(order)
      assert len({{id(kernel.module) for kernel in kernels.values()}}) == len(order)
      assert len({{kernel.key for kernel in kernels.values()}}) == 1
      assert len({{kernel.hash for kernel in kernels.values()}}) == len(order)
      assert len({{kernel.module.name for kernel in kernels.values()}}) == len(order)
      assert len({{kernel.module.get_module_hash() for kernel in kernels.values()}}) == len(order)

      for min_blocks, kernel in kernels.items():
        assert kernel.options["enable_backward"] is False
        assert kernel.options["launch_bounds"] == (64, min_blocks)
        assert build(min_blocks) is kernel
      """
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
      [sys.executable, "-c", script],
      check=False,
      capture_output=True,
      env=env,
      text=True,
    )
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

  @parameterized.parameters(8, 12, 16)
  def test_fixed_grid_stride_bypasses_occupancy_sizing(self, min_blocks_per_sm):
    config = ConvexCcdLaunchConfig(min_blocks_per_sm=min_blocks_per_sm, fixed_grid_stride=110592)
    device = mock.Mock(is_cpu=False)
    with mock.patch.object(wp, "get_suggested_block_size", side_effect=AssertionError("unexpected occupancy query")):
      grid_stride = collision_convex._ccd_grid_size(object(), 1_000_000, device, 64, config)

    self.assertEqual(grid_stride, 110592)
    self.assertEqual(grid_stride // 64, 1728)

  def test_default_grid_stride_remains_occupancy_derived(self):
    config = ConvexCcdLaunchConfig()
    device = mock.Mock(is_cpu=False)
    with mock.patch.object(wp, "get_suggested_block_size", return_value=(64, 10)) as suggested_block_size:
      grid_stride = collision_convex._ccd_grid_size(object(), 5000, device, 64, config)

    self.assertEqual(grid_stride, 1280)
    suggested_block_size.assert_called_once()

  def test_default_cpu_grid_stride_remains_contact_capacity(self):
    config = ConvexCcdLaunchConfig()
    device = mock.Mock(is_cpu=True)
    with mock.patch.object(wp, "get_suggested_block_size", side_effect=AssertionError("unexpected occupancy query")):
      grid_stride = collision_convex._ccd_grid_size(object(), 1234, device, 64, config)

    self.assertEqual(grid_stride, 1234)

  @parameterized.named_parameters(
    ("zero_min_blocks", {"min_blocks_per_sm": 0}, "min_blocks_per_sm"),
    ("boolean_min_blocks", {"min_blocks_per_sm": True}, "min_blocks_per_sm"),
    ("negative_fixed_stride", {"fixed_grid_stride": -1}, "fixed_grid_stride"),
    ("boolean_fixed_stride", {"fixed_grid_stride": False}, "fixed_grid_stride"),
  )
  def test_invalid_config_rejected(self, kwargs, field_name):
    with self.assertRaisesRegex(ValueError, field_name):
      ConvexCcdLaunchConfig(**kwargs)

  def test_fixed_grid_stride_must_be_block_aligned(self):
    config = ConvexCcdLaunchConfig(fixed_grid_stride=100)
    with self.assertRaisesRegex(ValueError, "must be divisible by block_dim"):
      collision_convex._ccd_grid_size(object(), 1000, mock.Mock(is_cpu=False), 64, config)

  def test_put_model_sets_default_launch_config(self):
    model = mjwarp.put_model(mujoco.MjModel.from_xml_string("<mujoco/>"))

    self.assertIsInstance(model.convex_ccd_launch, ConvexCcdLaunchConfig)
    self.assertEqual(model.convex_ccd_launch.min_blocks_per_sm, 8)
    self.assertEqual(model.convex_ccd_launch.fixed_grid_stride, 0)

  @parameterized.parameters(("0", False), ("1", True))
  def test_phase_split_environment_is_strict(self, value, expected):
    with mock.patch.dict(os.environ, {collision_convex.CCD_PHASE_SPLIT_ENV: value}):
      self.assertEqual(collision_convex._ccd_phase_split_enabled(), expected)

  def test_phase_split_environment_rejects_unknown_value(self):
    with mock.patch.dict(os.environ, {collision_convex.CCD_PHASE_SPLIT_ENV: "enabled"}):
      with self.assertRaisesRegex(ValueError, collision_convex.CCD_PHASE_SPLIT_ENV):
        collision_convex._ccd_phase_split_enabled()

  @parameterized.parameters(("0", False), ("1", True))
  def test_mesh_epa_warp_environment_is_strict(self, value, expected):
    with mock.patch.dict(os.environ, {collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: value}):
      self.assertEqual(collision_convex._mesh_epa_warp_cooperative_enabled(), expected)

  def test_mesh_epa_warp_environment_rejects_unknown_value(self):
    with mock.patch.dict(os.environ, {collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "enabled"}):
      with self.assertRaisesRegex(ValueError, collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV):
        collision_convex._mesh_epa_warp_cooperative_enabled()

  def test_mesh_epa_warp_requires_phase_split(self):
    with (
      mock.patch.dict(
        os.environ,
        {
          collision_convex.CCD_PHASE_SPLIT_ENV: "0",
          collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "1",
        },
      ),
      wp.ScopedDevice("cpu"),
    ):
      _, _, model, data = test_data.fixture(xml=_SPLIT_MESH_MESH_FIXTURE)
      with self.assertRaisesRegex(ValueError, collision_convex.CCD_PHASE_SPLIT_ENV):
        mjwarp.collision(model, data)

  def test_mesh_epa_warp_requires_cuda(self):
    with (
      mock.patch.dict(
        os.environ,
        {
          collision_convex.CCD_PHASE_SPLIT_ENV: "1",
          collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "1",
        },
      ),
      wp.ScopedDevice("cpu"),
    ):
      _, _, model, data = test_data.fixture(xml=_SPLIT_MESH_MESH_FIXTURE)
      with self.assertRaisesRegex(ValueError, "requires a CUDA device"):
        mjwarp.collision(model, data)

  @parameterized.named_parameters(
    (
      "block_dim",
      32,
      ConvexCcdLaunchConfig(),
      8,
      8,
      "block_dim=64",
    ),
    (
      "minimum_blocks",
      64,
      ConvexCcdLaunchConfig(min_blocks_per_sm=9),
      8,
      8,
      "min_blocks_per_sm=8",
    ),
    (
      "fixed_grid_stride",
      64,
      ConvexCcdLaunchConfig(fixed_grid_stride=64),
      8,
      8,
      "fixed convex_ccd grid stride",
    ),
    (
      "smaller_compact_queue",
      64,
      ConvexCcdLaunchConfig(),
      7,
      8,
      "naccdmax == naconmax",
    ),
  )
  def test_phase_split_rejects_unprofiled_envelope(
    self,
    block_dim,
    launch_config,
    naccdmax,
    naconmax,
    message,
  ):
    model = SimpleNamespace(
      block_dim=SimpleNamespace(convex_ccd=block_dim),
      convex_ccd_launch=launch_config,
    )
    data = SimpleNamespace(naccdmax=naccdmax, naconmax=naconmax)

    with self.assertRaisesRegex(ValueError, message):
      collision_convex._validate_ccd_phase_split_envelope(model, data)

  def test_phase_split_accepts_profiled_envelope(self):
    model = SimpleNamespace(
      block_dim=SimpleNamespace(convex_ccd=64),
      convex_ccd_launch=ConvexCcdLaunchConfig(),
    )
    data = SimpleNamespace(naccdmax=8, naconmax=8)

    collision_convex._validate_ccd_phase_split_envelope(model, data)

  @parameterized.named_parameters(*_SPLIT_PARITY_FIXTURES.items())
  def test_phase_split_matches_monolithic_contacts(self, xml):
    def collision_snapshot(enabled):
      with (
        mock.patch.dict(
          os.environ,
          {collision_convex.CCD_PHASE_SPLIT_ENV: "1" if enabled else "0"},
        ),
        wp.ScopedDevice("cpu"),
      ):
        _, _, model, data = test_data.fixture(xml=xml)
        mjwarp.collision(model, data)
        return _contact_snapshot(data)

    baseline = collision_snapshot(False)
    split = collision_snapshot(True)
    self.assertGreater(baseline["ncon"], 0)
    _assert_contact_snapshots_equal(self, split, baseline)

  def test_phase_split_mixed_cost_meshes_feed_epa_heavy_first(self):
    def collision_snapshot(enabled, record_buckets=False):
      bucket_counts = []
      epa_counts = []
      launch = wp.launch

      def record_launch(*args, **kwargs):
        kernel = kwargs.get("kernel", args[0] if args else None)
        result = launch(*args, **kwargs)
        if record_buckets and kernel.key == "ccd_role_queue_kernel_builder__locals__ccd_role_queue":
          counts = kwargs["outputs"][1].numpy()
          bucket_counts.append(
            counts[collision_convex._CCD_MESH_ROLE_LIGHT_COUNT : collision_convex._CCD_MESH_ROLE_HEAVY_COUNT + 1].copy()
          )
        elif record_buckets and kernel.key == "ccd_split_kernel_builder__locals__ccd_gjk_producer":
          counts = kwargs["inputs"][-1].numpy()
          epa_counts.append(int(np.max(counts[: collision_convex._CCD_PAIR_TYPE_COUNT])))
        return result

      with (
        mock.patch.dict(
          os.environ,
          {collision_convex.CCD_PHASE_SPLIT_ENV: "1" if enabled else "0"},
        ),
        mock.patch.object(wp, "launch", side_effect=record_launch),
        wp.ScopedDevice("cpu"),
      ):
        _, _, model, data = test_data.fixture(xml=_SPLIT_MIXED_COST_MESH_MESH_FIXTURE)
        self.assertEqual(model.mesh_ccd_vertex_cost_threshold, 12)
        mjwarp.collision(model, data)
        return _contact_snapshot(data), bucket_counts, epa_counts

    baseline, _, _ = collision_snapshot(False)
    split, bucket_counts, epa_counts = collision_snapshot(True, record_buckets=True)
    np.testing.assert_array_equal(bucket_counts, [[2, 1]])
    # The heavy cube-cube pair reaches EPA in the first producer launch; both
    # lighter tetra-cube pairs append after it in the second launch.
    np.testing.assert_array_equal(epa_counts, [1, 3])
    _assert_contact_snapshots_equal(self, split, baseline)

  @parameterized.named_parameters(
    ("box_mesh", _SPLIT_BOX_MESH_FIXTURE),
    ("mesh_mesh", _SPLIT_MESH_MESH_FIXTURE),
  )
  def test_phase_split_matches_monolithic_when_contact_output_is_full(self, xml):
    def collision_snapshot(enabled):
      with (
        mock.patch.dict(
          os.environ,
          {collision_convex.CCD_PHASE_SPLIT_ENV: "1" if enabled else "0"},
        ),
        wp.ScopedDevice("cpu"),
      ):
        mjm = mujoco.MjModel.from_xml_string(xml)
        model = mjwarp.put_model(mjm)
        data = mjwarp.make_data(mjm, naconmax=1, naccdmax=1)
        mjwarp.reset_data(model, data)
        mjwarp.fwd_kinematics(model, data)
        mjwarp.collision(model, data)
        return _contact_snapshot(data)

    baseline = collision_snapshot(False)
    split = collision_snapshot(True)
    self.assertGreater(baseline["ncon"], baseline["dist"].shape[0])
    _assert_contact_snapshots_equal(self, split, baseline)

  def test_phase_split_matches_deterministic_constraint_outputs(self):
    def forward_snapshot(enabled):
      with (
        mock.patch.dict(
          os.environ,
          {
            collision_convex.CCD_PHASE_SPLIT_ENV: "1" if enabled else "0",
            constraint_allocation.CONTACT_ALLOCATION_MODE_ENV: "required",
          },
        ),
        wp.ScopedDevice("cpu"),
      ):
        _, _, model, data = test_data.fixture(xml=_SPLIT_DETERMINISTIC_FIXTURE)
        constraint_allocation.prepare_rigid_contact_allocation_context(model, data)
        mjwarp.forward(model, data)
        return _contact_snapshot(data), _forward_snapshot(data)

    baseline_contacts, baseline_forward = forward_snapshot(False)
    split_contacts, split_forward = forward_snapshot(True)
    _assert_contact_snapshots_equal(self, split_contacts, baseline_contacts)
    self.assertEqual(split_forward.keys(), baseline_forward.keys())
    for name in baseline_forward:
      np.testing.assert_array_equal(split_forward[name], baseline_forward[name], err_msg=name)

  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_phase_split_matches_monolithic_contacts_on_cuda_with_both_hot_roles(self):
    def collision_snapshot(enabled):
      with mock.patch.dict(
        os.environ,
        {collision_convex.CCD_PHASE_SPLIT_ENV: "1" if enabled else "0"},
      ):
        _, _, model, data = test_data.fixture(xml=_SPLIT_BOTH_HOT_ROLES_FIXTURE)
        mjwarp.collision(model, data)
        return _contact_snapshot(data)

    baseline = collision_snapshot(False)
    split = collision_snapshot(True)
    self.assertGreater(baseline["ncon"], 0)
    _assert_contact_snapshots_equal(self, split, baseline)

  @parameterized.named_parameters(
    ("cube", _SPLIT_MESH_MESH_FIXTURE),
    ("graph_backed", _SPLIT_GRAPH_MESH_MESH_FIXTURE),
    ("mixed_cost", _SPLIT_MIXED_COST_MESH_MESH_FIXTURE),
  )
  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_mesh_epa_warp_matches_scalar_phase_split_contacts_on_cuda(self, xml):
    def collision_snapshot(enabled):
      with mock.patch.dict(
        os.environ,
        {
          collision_convex.CCD_PHASE_SPLIT_ENV: "1",
          collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "1" if enabled else "0",
        },
      ):
        _, _, model, data = test_data.fixture(xml=xml)
        if xml == _SPLIT_GRAPH_MESH_MESH_FIXTURE:
          self.assertGreaterEqual(int(model.mesh_vertnum.numpy()[0]), 10)
          self.assertGreaterEqual(int(model.mesh_graphadr.numpy()[0]), 0)
        mjwarp.collision(model, data)
        return _contact_snapshot(data)

    scalar = collision_snapshot(False)
    cooperative = collision_snapshot(True)
    self.assertGreater(scalar["ncon"], 0)
    _assert_contact_snapshots_equal(self, cooperative, scalar)

  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_mesh_epa_warp_matches_scalar_with_partial_subwarp_capacity(self):
    def collision_snapshot(enabled):
      with mock.patch.dict(
        os.environ,
        {
          collision_convex.CCD_PHASE_SPLIT_ENV: "1",
          collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "1" if enabled else "0",
        },
      ):
        mjm = mujoco.MjModel.from_xml_string(_SPLIT_MESH_MESH_FIXTURE)
        model = mjwarp.put_model(mjm)
        data = mjwarp.make_data(mjm, naconmax=1, naccdmax=1)
        mjwarp.reset_data(model, data)
        mjwarp.fwd_kinematics(model, data)
        mjwarp.collision(model, data)
        return _contact_snapshot(data)

    scalar = collision_snapshot(False)
    cooperative = collision_snapshot(True)
    self.assertGreater(scalar["ncon"], scalar["dist"].shape[0])
    _assert_contact_snapshots_equal(self, cooperative, scalar)

  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_mesh_epa_warp_falls_back_to_scalar_for_dense_queue(self):
    def collision_snapshot(enabled):
      with mock.patch.dict(
        os.environ,
        {
          collision_convex.CCD_PHASE_SPLIT_ENV: "1",
          collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "1" if enabled else "0",
        },
      ):
        mjm = mujoco.MjModel.from_xml_string(_SPLIT_MESH_MESH_FIXTURE)
        model = mjwarp.put_model(mjm)
        data = mjwarp.make_data(mjm, nworld=4, naconmax=4, naccdmax=4)
        mjwarp.reset_data(model, data)
        mjwarp.fwd_kinematics(model, data)
        mjwarp.collision(model, data)
        return _contact_snapshot(data)

    scalar = collision_snapshot(False)
    adaptive = collision_snapshot(True)
    self.assertGreater(scalar["ncon"], scalar["dist"].shape[0])
    _assert_contact_snapshots_equal(self, adaptive, scalar)

  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_mesh_epa_warp_face_choice_preserves_scalar_order(self):
    face = np.zeros((2, 64), dtype=np.int32)
    norm2 = np.full((2, 64), np.finfo(np.float32).max, dtype=np.float32)
    face[0, 0] = np.array(0x80000000, dtype=np.uint32).view(np.int32)
    face[0, 2] = 0x40000000
    norm2[0, 0] = -10.0
    norm2[0, 1] = 2.0
    norm2[0, 2] = -9.0
    norm2[0, 3] = np.nan
    norm2[0, 32] = 2.0

    selected_face = wp.empty(2, dtype=int)
    selected_norm2 = wp.empty(2, dtype=float)
    wp.launch(
      _epa_closest_face_warp_test_kernel,
      dim=2 * collision_convex._MESH_EPA_SUBWARP_WIDTH,
      block_dim=collision_convex._MESH_EPA_WARP_BLOCK_DIM,
      inputs=[wp.array(face), wp.array(norm2), 64],
      outputs=[selected_face, selected_norm2],
    )

    np.testing.assert_array_equal(selected_face.numpy(), np.array([1, 2147483647], dtype=np.int32))
    self.assertEqual(selected_norm2.numpy()[0], 2.0)

  @parameterized.named_parameters(("scalar", False), ("cooperative_mesh_epa", True))
  @absltest.skipIf(not wp.get_device().is_cuda, "Skipping test that requires GPU.")
  def test_phase_split_role_queues_reset_across_cuda_graph_replays(self, cooperative_mesh_epa):
    with mock.patch.dict(
      os.environ,
      {
        collision_convex.CCD_PHASE_SPLIT_ENV: "1",
        collision_convex.MESH_EPA_WARP_COOPERATIVE_ENV: "1" if cooperative_mesh_epa else "0",
      },
    ):
      mujoco_model, _, model, data = test_data.fixture(xml=_SPLIT_BOTH_HOT_ROLES_FIXTURE)
      mjwarp.collision(model, data)

      with wp.ScopedCapture() as capture:
        mjwarp.collision(model, data)

      wp.capture_launch(capture.graph)
      first = _contact_snapshot(data)

      # Replay the same graph while the hot-role population falls from both
      # roles to one and then zero. Stale captured role counts would replay old
      # queue entries and leave contacts in either of the next two snapshots.
      initial_qpos = data.qpos.numpy().copy()
      one_role_qpos = initial_qpos.copy()
      one_role_qpos[0, mujoco_model.jnt_qposadr[2]] += 20.0
      wp.copy(data.qpos, wp.array(one_role_qpos, dtype=data.qpos.dtype, device=data.qpos.device))
      mjwarp.fwd_kinematics(model, data)
      wp.capture_launch(capture.graph)
      one_role = _contact_snapshot(data)

      separated_qpos = one_role_qpos.copy()
      separated_qpos[0, mujoco_model.jnt_qposadr[1]] += 10.0
      wp.copy(data.qpos, wp.array(separated_qpos, dtype=data.qpos.dtype, device=data.qpos.device))
      mjwarp.fwd_kinematics(model, data)
      wp.capture_launch(capture.graph)
      separated = _contact_snapshot(data)

      wp.copy(data.qpos, wp.array(initial_qpos, dtype=data.qpos.dtype, device=data.qpos.device))
      mjwarp.fwd_kinematics(model, data)
      wp.capture_launch(capture.graph)
      restored = _contact_snapshot(data)

    self.assertGreater(first["ncon"], 0)
    self.assertEqual(first["ncollision"], 3)
    self.assertGreater(one_role["ncon"], 0)
    self.assertEqual(one_role["ncollision"], 1)
    self.assertLess(one_role["ncon"], first["ncon"])
    self.assertEqual(separated["ncollision"], 0)
    self.assertEqual(separated["ncon"], 0)
    _assert_contact_snapshots_equal(self, restored, first)


if __name__ == "__main__":
  wp.init()
  absltest.main()
