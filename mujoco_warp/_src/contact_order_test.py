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

"""Tests for canonical logical raw-contact ordering."""

import dataclasses
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp._src import contact_order

_Row = tuple[int, int, int, int, int]


def _canonical_key(row: _Row) -> tuple[int, int, int, int, int]:
  worldid, geom0, geom1, geomcollisionid, contact_type = row
  return worldid, min(geom0, geom1), max(geom0, geom1), geomcollisionid, contact_type


def _build_order(
  rows: list[_Row],
  *,
  nworld: int,
  ngeom: int,
  capacity: int,
  nacon: int | None = None,
  context: contact_order.ContactOrderContext | None = None,
) -> contact_order.ContactOrder:
  if len(rows) > capacity:
    raise ValueError("test rows exceed capacity")

  # Deliberately malformed inactive slots verify that only the device-dynamic
  # active prefix participates in validation.
  padded = rows + [(-99, -99, -99, -99, -99)] * (capacity - len(rows))
  return contact_order.build_contact_order(
    nworld=nworld,
    ngeom=ngeom,
    nflex=0,
    has_sdf_geom=False,
    contact_callback=None,
    nacon=wp.array([len(rows) if nacon is None else nacon], dtype=wp.int32, device="cpu"),
    contact_geom=wp.array([(row[1], row[2]) for row in padded], dtype=wp.vec2i, device="cpu"),
    contact_worldid=wp.array([row[0] for row in padded], dtype=wp.int32, device="cpu"),
    contact_geomcollisionid=wp.array([row[3] for row in padded], dtype=wp.int32, device="cpu"),
    contact_type=wp.array([row[4] for row in padded], dtype=wp.int32, device="cpu"),
    context=context,
  )


def _ordered_active_keys(order: contact_order.ContactOrder, rows: list[_Row]) -> list[tuple[int, int, int, int, int]]:
  valid_count = int(order.world_offsets.numpy()[-1])
  permutation = order.permutation.numpy()[:valid_count]
  return [_canonical_key(rows[int(rawid)]) for rawid in permutation]


class ContactOrderTest(parameterized.TestCase):
  """Validates canonical ordering and fail-closed status reporting."""

  def test_prepares_cuda_workspace_on_bound_stream(self):
    device = SimpleNamespace(is_cuda=True)
    stream = SimpleNamespace(cuda_stream=123, is_capturing=False)
    sort_keys = mock.MagicMock(device=device)
    sort_values = mock.MagicMock(device=device)
    permutation = SimpleNamespace(device=device)
    world_counts = mock.MagicMock(device=device)
    world_offsets = mock.MagicMock(device=device)
    status = mock.MagicMock(device=device)
    context = contact_order.ContactOrderContext(
      domain=contact_order.validate_contact_order_envelope(
        nworld=2,
        ngeom=4,
        naconmax=7,
        nflex=0,
        has_sdf_geom=False,
        contact_callback=None,
      ),
      sort_keys=sort_keys,
      sort_values=sort_values,
      permutation=permutation,
      world_counts=world_counts,
      world_offsets=world_offsets,
      status=status,
      sort_scratch_bytes=168,
      stream=stream,
      stream_handle=123,
    )

    with (
      mock.patch.object(wp, "get_stream", return_value=stream),
      mock.patch.object(wp.utils, "radix_sort_pairs") as radix_sort_pairs,
      mock.patch.object(wp.utils, "array_scan") as array_scan,
      mock.patch.object(wp, "synchronize_stream") as synchronize_stream,
    ):
      contact_order.prepare_contact_order_context(context)

    radix_sort_pairs.assert_called_once_with(sort_keys, sort_values, 7)
    sort_keys.fill_.assert_called_once_with(context.domain.inactive_key)
    sort_values.zero_.assert_called_once_with()
    array_scan.assert_called_once_with(world_counts, world_offsets.__getitem__.return_value, inclusive=True)
    self.assertEqual(synchronize_stream.call_args_list, [mock.call(stream), mock.call(stream)])
    self.assertEqual(world_counts.zero_.call_count, 2)
    world_offsets.zero_.assert_called_once_with()
    status.zero_.assert_called_once_with()
    self.assertTrue(context.prepared)

  def test_rejects_cuda_workspace_on_different_stream(self):
    device = SimpleNamespace(is_cuda=True)
    context = SimpleNamespace(
      permutation=SimpleNamespace(device=device),
      stream=SimpleNamespace(cuda_stream=123),
      stream_handle=123,
    )
    with (
      mock.patch.object(wp, "get_stream", return_value=SimpleNamespace(cuda_stream=456)),
      self.assertRaisesRegex(ValueError, "context stream changed"),
    ):
      contact_order.require_contact_order_stream(context)

  def test_reuses_persistent_context_storage(self):
    rows = [(0, 0, 1, 1, 1), (1, 2, 3, 0, 3)]
    context = contact_order.create_contact_order_context(
      nworld=2,
      ngeom=4,
      naconmax=5,
      nflex=0,
      has_sdf_geom=False,
      contact_callback=None,
      device="cpu",
    )

    first = _build_order(rows, nworld=2, ngeom=4, capacity=5, context=context)
    second = _build_order(list(reversed(rows)), nworld=2, ngeom=4, capacity=5, context=context)
    wp.synchronize()

    self.assertEqual(first.permutation.ptr, context.permutation.ptr)
    self.assertEqual(second.permutation.ptr, context.permutation.ptr)
    self.assertEqual(second.status.ptr, context.status.ptr)
    self.assertEqual(_ordered_active_keys(second, list(reversed(rows))), sorted(_canonical_key(row) for row in rows))

  def test_rejects_malformed_context_storage_before_launch(self):
    rows = [(0, 0, 1, 1, 1)]
    context = contact_order.create_contact_order_context(
      nworld=1,
      ngeom=2,
      naconmax=3,
      nflex=0,
      has_sdf_geom=False,
      contact_callback=None,
      device="cpu",
    )
    context.permutation = wp.empty(2, dtype=wp.int32, device="cpu")

    with self.assertRaisesRegex(ValueError, "context.permutation must have size 3"):
      _build_order(rows, nworld=1, ngeom=2, capacity=3, context=context)

  def test_shuffled_raw_order_produces_exact_permutation(self):
    rows = [
      (1, 4, 1, 2, 1),
      (0, 3, 0, 0, 3),
      (2, 2, 5, 1, 2),
      (0, 0, 2, 1, 1),
      (1, 1, 4, 0, 3),
      (2, 0, 5, 0, 1),
    ]
    expected = sorted(_canonical_key(row) for row in rows)
    shuffles = (rows, list(reversed(rows)), [rows[i] for i in (2, 5, 0, 3, 1, 4)])

    for shuffled in shuffles:
      with self.subTest(shuffled=shuffled):
        order = _build_order(shuffled, nworld=3, ngeom=6, capacity=10)
        self.assertEqual(int(order.status.numpy()[0]), contact_order.ContactOrderStatus.VALID)
        np.testing.assert_array_equal(order.world_counts.numpy(), [2, 2, 2])
        np.testing.assert_array_equal(order.world_offsets.numpy(), [0, 2, 4, 6])
        self.assertEqual(_ordered_active_keys(order, shuffled), expected)
        self.assertEqual(order.permutation.dtype, wp.int32)
        self.assertEqual(order.sort_scratch_bytes, 10 * 2 * (8 + 4))
        with self.assertRaises(dataclasses.FrozenInstanceError):
          setattr(order, "sort_scratch_bytes", 0)

  def test_empty_and_uneven_world_segments(self):
    rows = [
      (3, 4, 5, 0, 1),
      (0, 0, 1, 1, 1),
      (3, 1, 5, 0, 2),
      (2, 2, 3, 0, 3),
      (0, 1, 2, 0, 1),
      (3, 0, 5, 1, 1),
    ]
    order = _build_order(rows, nworld=4, ngeom=6, capacity=9)

    self.assertEqual(int(order.status.numpy()[0]), contact_order.ContactOrderStatus.VALID)
    np.testing.assert_array_equal(order.world_counts.numpy(), [2, 0, 1, 3])
    np.testing.assert_array_equal(order.world_offsets.numpy(), [0, 2, 2, 3, 6])
    self.assertEqual(_ordered_active_keys(order, rows), sorted(_canonical_key(row) for row in rows))

    empty = _build_order([], nworld=4, ngeom=6, capacity=5)
    self.assertEqual(int(empty.status.numpy()[0]), contact_order.ContactOrderStatus.VALID)
    np.testing.assert_array_equal(empty.world_counts.numpy(), [0, 0, 0, 0])
    np.testing.assert_array_equal(empty.world_offsets.numpy(), [0, 0, 0, 0, 0])

  @parameterized.named_parameters(
    ("negative_world", (-1, 0, 1, 0, 1)),
    ("world_too_large", (2, 0, 1, 0, 1)),
    ("negative_geom", (0, -1, 1, 0, 1)),
    ("geom_too_large", (0, 0, 4, 0, 1)),
    ("negative_slot", (0, 0, 1, -1, 1)),
    ("slot_too_large", (0, 0, 1, 50, 1)),
    ("zero_type", (0, 0, 1, 0, 0)),
    ("unknown_type_bit", (0, 0, 1, 0, 4)),
  )
  def test_invalid_active_slot_fails_closed(self, invalid_row):
    valid_row = (1, 2, 3, 0, 3)
    order = _build_order([invalid_row, valid_row], nworld=2, ngeom=4, capacity=5)
    status = contact_order.ContactOrderStatus(int(order.status.numpy()[0]))

    self.assertTrue(status & contact_order.ContactOrderStatus.INVALID_SLOT)
    self.assertFalse(status & contact_order.ContactOrderStatus.DUPLICATE_KEY)
    np.testing.assert_array_equal(order.world_counts.numpy(), [0, 1])
    np.testing.assert_array_equal(order.world_offsets.numpy(), [0, 0, 1])
    self.assertEqual(_ordered_active_keys(order, [invalid_row, valid_row]), [_canonical_key(valid_row)])

  def test_duplicate_key_detects_swapped_geom_order(self):
    rows = [(0, 1, 3, 2, 1), (0, 3, 1, 2, 1)]
    order = _build_order(rows, nworld=1, ngeom=4, capacity=4)
    status = contact_order.ContactOrderStatus(int(order.status.numpy()[0]))

    self.assertTrue(status & contact_order.ContactOrderStatus.DUPLICATE_KEY)
    np.testing.assert_array_equal(order.world_counts.numpy(), [2])
    np.testing.assert_array_equal(order.world_offsets.numpy(), [0, 2])
    self.assertEqual(_ordered_active_keys(order, rows), [_canonical_key(rows[0]), _canonical_key(rows[1])])

  def test_capacity_overflow_reports_available_prefix(self):
    rows = [(1, 2, 3, 0, 1), (0, 0, 1, 0, 3)]
    order = _build_order(rows, nworld=2, ngeom=4, capacity=2, nacon=3)
    status = contact_order.ContactOrderStatus(int(order.status.numpy()[0]))

    self.assertTrue(status & contact_order.ContactOrderStatus.CAPACITY_OVERFLOW)
    np.testing.assert_array_equal(order.world_counts.numpy(), [1, 1])
    np.testing.assert_array_equal(order.world_offsets.numpy(), [0, 1, 2])
    self.assertEqual(_ordered_active_keys(order, rows), sorted(_canonical_key(row) for row in rows))

  def test_unsupported_model_envelope_rejected(self):
    base = {
      "nworld": 1,
      "ngeom": 2,
      "naconmax": 8,
      "nflex": 0,
      "has_sdf_geom": False,
      "contact_callback": None,
    }

    with self.assertRaisesRegex(ValueError, "nflex=0"):
      contact_order.validate_contact_order_envelope(**(base | {"nflex": 1}))
    with self.assertRaisesRegex(ValueError, "SDF"):
      contact_order.validate_contact_order_envelope(**(base | {"has_sdf_geom": True}))
    with self.assertRaisesRegex(ValueError, "contact callback"):
      contact_order.validate_contact_order_envelope(**(base | {"contact_callback": object()}))
    with self.assertRaisesRegex(OverflowError, "signed 64-bit"):
      contact_order.validate_contact_order_envelope(**(base | {"nworld": (1 << 31) - 1, "ngeom": (1 << 31) - 1}))

  def test_input_capacity_mismatch_rejected(self):
    with self.assertRaisesRegex(ValueError, "contact_type must have size 2"):
      contact_order.build_contact_order(
        nworld=1,
        ngeom=2,
        nflex=0,
        has_sdf_geom=False,
        contact_callback=None,
        nacon=wp.array([1], dtype=wp.int32, device="cpu"),
        contact_geom=wp.array([(0, 1), (0, 1)], dtype=wp.vec2i, device="cpu"),
        contact_worldid=wp.array([0, 0], dtype=wp.int32, device="cpu"),
        contact_geomcollisionid=wp.array([0, 0], dtype=wp.int32, device="cpu"),
        contact_type=wp.array([1], dtype=wp.int32, device="cpu"),
      )


if __name__ == "__main__":
  wp.init()
  absltest.main()
