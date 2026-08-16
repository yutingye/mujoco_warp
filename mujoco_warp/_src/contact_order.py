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

"""Canonical logical ordering for rigid raw contacts."""

import dataclasses
import enum
import numbers

import warp as wp

from mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco_warp._src.types import ContactType

wp.set_module_options({"enable_backward": False})

_INT32_MAX = (1 << 31) - 1
_INACTIVE_KEY = (1 << 63) - 1
_CONTACT_TYPE_MASK = int(ContactType.CONSTRAINT | ContactType.SENSOR)
_CONTACT_TYPE_RADIX = _CONTACT_TYPE_MASK + 1
_GEOM_COLLISION_SLOTS = int(MJ_MAXCONPAIR)


class ContactOrderStatus(enum.IntFlag):
  """Device validation status for a canonical contact order."""

  VALID = 0
  INVALID_SLOT = 1 << 0
  DUPLICATE_KEY = 1 << 1
  CAPACITY_OVERFLOW = 1 << 2


_STATUS_INVALID_SLOT = int(ContactOrderStatus.INVALID_SLOT)
_STATUS_DUPLICATE_KEY = int(ContactOrderStatus.DUPLICATE_KEY)
_STATUS_CAPACITY_OVERFLOW = int(ContactOrderStatus.CAPACITY_OVERFLOW)


@dataclasses.dataclass(frozen=True)
class ContactKeyDomain:
  """Checked integer domain used to pack canonical contact keys."""

  nworld: int
  ngeom: int
  capacity: int
  geom_collision_slots: int
  contact_type_radix: int
  max_active_key: int
  inactive_key: int


@dataclasses.dataclass
class ContactOrderContext:
  """Reusable sort and result storage owned by one Data instance.

  CUDA contexts are bound to the stream that owns Warp's hidden radix-sort
  workspace.  ``prepared`` becomes true only after that workspace and the scan
  path have been exercised and synchronized outside graph capture.  The
  rigid-only envelope has no other radix sort; callers must keep this Data as
  the only sort owner on the stream while captured graphs remain live.
  """

  domain: ContactKeyDomain
  sort_keys: wp.array
  sort_values: wp.array
  permutation: wp.array
  world_counts: wp.array
  world_offsets: wp.array
  status: wp.array
  sort_scratch_bytes: int
  stream: object | None
  stream_handle: int | None
  prepared: bool = False


@dataclasses.dataclass(frozen=True)
class ContactOrder:
  """Immutable per-substep canonical ordering metadata.

  The Warp arrays remain device-owned buffers, but their association with this
  result cannot be replaced. ``permutation`` contains raw contact indices in
  canonical order followed by invalid and inactive capacity rows.
  """

  permutation: wp.array
  world_counts: wp.array
  world_offsets: wp.array
  status: wp.array
  domain: ContactKeyDomain
  sort_scratch_bytes: int


def _checked_int(name: str, value: int, minimum: int, maximum: int = _INT32_MAX) -> int:
  if isinstance(value, bool) or not isinstance(value, numbers.Integral):
    raise TypeError(f"{name} must be an integer, got {value!r}")
  value = int(value)
  if value < minimum or value > maximum:
    raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {value}")
  return value


def validate_contact_order_envelope(
  *,
  nworld: int,
  ngeom: int,
  naconmax: int,
  nflex: int,
  has_sdf_geom: bool,
  contact_callback: object | None,
) -> ContactKeyDomain:
  """Validates the supported rigid-only model and checked key domain.

  Args:
    nworld: Number of simulated worlds.
    ngeom: Number of rigid geoms in the model.
    naconmax: Allocated raw-contact capacity.
    nflex: Number of flex objects in the model.
    has_sdf_geom: Whether the model contains an SDF geom.
    contact_callback: Custom callback that can mutate raw contacts.

  Returns:
    The checked key-domain description used by :func:`build_contact_order`.

  Raises:
    TypeError: If an integer field is malformed.
    ValueError: If the model is outside the supported rigid-only envelope.
    OverflowError: If a canonical key could collide with the inactive sentinel.
  """
  nworld = _checked_int("nworld", nworld, 1)
  ngeom = _checked_int("ngeom", ngeom, 1)
  naconmax = _checked_int("naconmax", naconmax, 0)
  nflex = _checked_int("nflex", nflex, 0)

  if nflex != 0:
    raise ValueError(f"deterministic contact order requires nflex=0, got {nflex}")
  if has_sdf_geom:
    raise ValueError("deterministic contact order does not support SDF geoms")
  if contact_callback is not None:
    raise ValueError("deterministic contact order does not support a contact callback")

  max_geom = ngeom - 1
  max_active_key = nworld - 1
  max_active_key = max_active_key * ngeom + max_geom
  max_active_key = max_active_key * ngeom + max_geom
  max_active_key = max_active_key * _GEOM_COLLISION_SLOTS + (_GEOM_COLLISION_SLOTS - 1)
  max_active_key = max_active_key * _CONTACT_TYPE_RADIX + _CONTACT_TYPE_MASK
  if max_active_key >= _INACTIVE_KEY:
    raise OverflowError(
      "canonical contact key exceeds the checked signed 64-bit domain: "
      f"nworld={nworld}, ngeom={ngeom}, max_key={max_active_key}"
    )

  return ContactKeyDomain(
    nworld=nworld,
    ngeom=ngeom,
    capacity=naconmax,
    geom_collision_slots=_GEOM_COLLISION_SLOTS,
    contact_type_radix=_CONTACT_TYPE_RADIX,
    max_active_key=max_active_key,
    inactive_key=_INACTIVE_KEY,
  )


@wp.kernel
def _validate_contact_count(
  # Data in:
  nacon_in: wp.array[int],
  # In:
  capacity: int,
  # Out:
  status_out: wp.array[int],
):
  nacon = nacon_in[0]
  if nacon < 0:
    wp.atomic_or(status_out, 0, _STATUS_INVALID_SLOT)
  elif nacon > capacity:
    wp.atomic_or(status_out, 0, _STATUS_CAPACITY_OVERFLOW)


@wp.kernel
def _build_contact_keys(
  # Model:
  ngeom: int,
  # Data in:
  nworld_in: int,
  nacon_in: wp.array[int],
  # In:
  capacity: int,
  geom_in: wp.array[wp.vec2i],
  worldid_in: wp.array[int],
  geomcollisionid_in: wp.array[int],
  type_in: wp.array[int],
  # Out:
  key_out: wp.array[wp.int64],
  value_out: wp.array[int],
  status_out: wp.array[int],
):
  rawid = wp.tid()
  value_out[rawid] = rawid

  nacon = wp.max(0, wp.min(nacon_in[0], capacity))
  if rawid >= nacon:
    key_out[rawid] = wp.int64(_INACTIVE_KEY)
    return

  worldid = worldid_in[rawid]
  geom = geom_in[rawid]
  geomcollisionid = geomcollisionid_in[rawid]
  contact_type = type_in[rawid]
  valid_type = contact_type > 0 and (contact_type & _CONTACT_TYPE_MASK) == contact_type
  valid = (
    worldid >= 0
    and worldid < nworld_in
    and geom[0] >= 0
    and geom[0] < ngeom
    and geom[1] >= 0
    and geom[1] < ngeom
    and geomcollisionid >= 0
    and geomcollisionid < _GEOM_COLLISION_SLOTS
    and valid_type
  )
  if not valid:
    key_out[rawid] = wp.int64(_INACTIVE_KEY)
    wp.atomic_or(status_out, 0, _STATUS_INVALID_SLOT)
    return

  geom_min = wp.min(geom[0], geom[1])
  geom_max = wp.max(geom[0], geom[1])
  key = wp.int64(worldid)
  key = key * wp.int64(ngeom) + wp.int64(geom_min)
  key = key * wp.int64(ngeom) + wp.int64(geom_max)
  key = key * wp.int64(_GEOM_COLLISION_SLOTS) + wp.int64(geomcollisionid)
  key = key * wp.int64(_CONTACT_TYPE_RADIX) + wp.int64(contact_type)
  key_out[rawid] = key


@wp.kernel
def _collect_contact_order(
  # In:
  capacity: int,
  sorted_key_in: wp.array[wp.int64],
  sorted_value_in: wp.array[int],
  worldid_in: wp.array[int],
  # Out:
  permutation_out: wp.array[int],
  world_counts_out: wp.array[int],
  status_out: wp.array[int],
):
  orderid = wp.tid()
  rawid = sorted_value_in[orderid]
  key = sorted_key_in[orderid]
  permutation_out[orderid] = rawid

  if key == wp.int64(_INACTIVE_KEY):
    return

  wp.atomic_add(world_counts_out, worldid_in[rawid], 1)
  if orderid > 0 and orderid < capacity and sorted_key_in[orderid - 1] == key:
    wp.atomic_or(status_out, 0, _STATUS_DUPLICATE_KEY)


def _validate_contact_array(name: str, value: wp.array, dtype: type, capacity: int | None = None) -> int:
  if not hasattr(value, "dtype") or not hasattr(value, "ndim") or not hasattr(value, "size"):
    raise TypeError(f"{name} must be a Warp array")
  if value.ndim != 1:
    raise ValueError(f"{name} must be one-dimensional, got ndim={value.ndim}")
  if value.dtype != dtype:
    raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
  if capacity is not None and value.size != capacity:
    raise ValueError(f"{name} must have size {capacity}, got {value.size}")
  return value.size


def create_contact_order_context(
  *,
  nworld: int,
  ngeom: int,
  naconmax: int,
  nflex: int,
  has_sdf_geom: bool,
  contact_callback: object | None,
  device: wp.DeviceLike = None,
) -> ContactOrderContext:
  """Allocates persistent storage for canonical contact ordering."""
  domain = validate_contact_order_envelope(
    nworld=nworld,
    ngeom=ngeom,
    naconmax=naconmax,
    nflex=nflex,
    has_sdf_geom=has_sdf_geom,
    contact_callback=contact_callback,
  )
  resolved_device = wp.get_device(device)
  stream = None
  stream_handle = None
  if resolved_device.is_cuda:
    stream = wp.get_stream(resolved_device)
    if stream.is_capturing:
      raise ValueError("contact-order context must be created before CUDA graph capture")
    stream_handle = int(stream.cuda_stream or 0)

  sort_scratch_bytes = 2 * domain.capacity * (wp.types.type_size_in_bytes(wp.int64) + wp.types.type_size_in_bytes(wp.int32))
  return ContactOrderContext(
    domain=domain,
    sort_keys=wp.empty(2 * domain.capacity, dtype=wp.int64, device=resolved_device),
    sort_values=wp.empty(2 * domain.capacity, dtype=wp.int32, device=resolved_device),
    permutation=wp.empty(domain.capacity, dtype=wp.int32, device=resolved_device),
    world_counts=wp.zeros(domain.nworld, dtype=wp.int32, device=resolved_device),
    world_offsets=wp.zeros(domain.nworld + 1, dtype=wp.int32, device=resolved_device),
    status=wp.zeros(1, dtype=wp.int32, device=resolved_device),
    sort_scratch_bytes=sort_scratch_bytes,
    stream=stream,
    stream_handle=stream_handle,
    prepared=not resolved_device.is_cuda,
  )


def require_contact_order_stream(context: ContactOrderContext) -> None:
  """Rejects CUDA use on a stream other than the preallocated owner."""
  device = context.permutation.device
  if not device.is_cuda:
    return
  current = wp.get_stream(device)
  current_handle = int(current.cuda_stream or 0)
  if context.stream is None or int(context.stream.cuda_stream or 0) != context.stream_handle:
    raise ValueError("contact-order context does not retain its prepared CUDA stream")
  if context.stream_handle != current_handle:
    raise ValueError(f"contact-order context stream changed: prepared={context.stream_handle}, current={current_handle}")


def prepare_contact_order_context(context: ContactOrderContext) -> None:
  """Reserves stream-local sort/scan workspaces before CUDA graph capture."""
  device = context.permutation.device
  if not device.is_cuda:
    context.prepared = True
    return

  require_contact_order_stream(context)
  stream = wp.get_stream(device)
  if stream.is_capturing:
    raise ValueError("contact-order context must be prepared before CUDA graph capture")
  if context.domain.capacity > 0:
    context.sort_keys.fill_(context.domain.inactive_key)
    context.sort_values.zero_()
    wp.utils.radix_sort_pairs(context.sort_keys, context.sort_values, context.domain.capacity)
  context.world_counts.zero_()
  wp.utils.array_scan(context.world_counts, context.world_offsets[1:], inclusive=True)
  wp.synchronize_stream(stream)
  context.world_counts.zero_()
  context.world_offsets.zero_()
  context.status.zero_()
  wp.synchronize_stream(stream)
  context.prepared = True


def build_contact_order(
  *,
  nworld: int,
  ngeom: int,
  nflex: int,
  has_sdf_geom: bool,
  contact_callback: object | None,
  nacon: wp.array,
  contact_geom: wp.array,
  contact_worldid: wp.array,
  contact_geomcollisionid: wp.array,
  contact_type: wp.array,
  context: ContactOrderContext | None = None,
) -> ContactOrder:
  """Builds a canonical permutation without mutating physical contacts."""
  capacity = _validate_contact_array("contact_geom", contact_geom, wp.vec2i)
  _validate_contact_array("contact_worldid", contact_worldid, wp.int32, capacity)
  _validate_contact_array("contact_geomcollisionid", contact_geomcollisionid, wp.int32, capacity)
  _validate_contact_array("contact_type", contact_type, wp.int32, capacity)
  if not hasattr(nacon, "dtype") or not hasattr(nacon, "size") or nacon.ndim != 1:
    raise TypeError("nacon must be a one-dimensional Warp array")
  if nacon.dtype != wp.int32 or nacon.size != 1:
    raise ValueError(f"nacon must have dtype int32 and size 1, got dtype={nacon.dtype}, size={nacon.size}")

  device = contact_geom.device
  for name, value in (
    ("nacon", nacon),
    ("contact_worldid", contact_worldid),
    ("contact_geomcollisionid", contact_geomcollisionid),
    ("contact_type", contact_type),
  ):
    if value.device != device:
      raise ValueError(f"{name} must be on device {device}, got {value.device}")

  domain = validate_contact_order_envelope(
    nworld=nworld,
    ngeom=ngeom,
    naconmax=capacity,
    nflex=nflex,
    has_sdf_geom=has_sdf_geom,
    contact_callback=contact_callback,
  )
  if context is None:
    context = create_contact_order_context(
      nworld=domain.nworld,
      ngeom=domain.ngeom,
      naconmax=domain.capacity,
      nflex=nflex,
      has_sdf_geom=has_sdf_geom,
      contact_callback=contact_callback,
      device=device,
    )
    prepare_contact_order_context(context)
  elif context.domain != domain:
    raise ValueError(f"contact-order context domain changed: expected {domain!r}, got {context.domain!r}")
  require_contact_order_stream(context)
  if not context.prepared:
    raise ValueError("contact-order context must be prepared before use")
  _validate_contact_array("context.sort_keys", context.sort_keys, wp.int64, 2 * capacity)
  _validate_contact_array("context.sort_values", context.sort_values, wp.int32, 2 * capacity)
  _validate_contact_array("context.permutation", context.permutation, wp.int32, capacity)
  _validate_contact_array("context.world_counts", context.world_counts, wp.int32, domain.nworld)
  _validate_contact_array("context.world_offsets", context.world_offsets, wp.int32, domain.nworld + 1)
  _validate_contact_array("context.status", context.status, wp.int32, 1)
  for name, value in (
    ("sort_keys", context.sort_keys),
    ("sort_values", context.sort_values),
    ("permutation", context.permutation),
    ("world_counts", context.world_counts),
    ("world_offsets", context.world_offsets),
    ("status", context.status),
  ):
    if value.device != device:
      raise ValueError(f"contact-order context {name} must be on device {device}, got {value.device}")

  context.world_counts.zero_()
  context.world_offsets.zero_()
  context.status.zero_()
  wp.launch(_validate_contact_count, dim=1, inputs=[nacon, capacity], outputs=[context.status], device=device)

  if capacity > 0:
    wp.launch(
      _build_contact_keys,
      dim=capacity,
      inputs=[
        domain.ngeom,
        domain.nworld,
        nacon,
        capacity,
        contact_geom,
        contact_worldid,
        contact_geomcollisionid,
        contact_type,
      ],
      outputs=[context.sort_keys, context.sort_values, context.status],
      device=device,
    )
    wp.utils.radix_sort_pairs(context.sort_keys, context.sort_values, capacity)
    wp.launch(
      _collect_contact_order,
      dim=capacity,
      inputs=[capacity, context.sort_keys, context.sort_values, contact_worldid],
      outputs=[context.permutation, context.world_counts, context.status],
      device=device,
    )

  wp.utils.array_scan(context.world_counts, context.world_offsets[1:], inclusive=True)

  return ContactOrder(
    permutation=context.permutation,
    world_counts=context.world_counts,
    world_offsets=context.world_offsets,
    status=context.status,
    domain=domain,
    sort_scratch_bytes=context.sort_scratch_bytes,
  )
