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
from unittest import mock

import mujoco
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjwarp
from mujoco_warp._src import collision_convex
from mujoco_warp._src.types import ConvexCcdLaunchConfig


class ConvexCcdLaunchTest(parameterized.TestCase):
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


if __name__ == "__main__":
  wp.init()
  absltest.main()
