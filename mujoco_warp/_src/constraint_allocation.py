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

"""Deterministic allocation of rigid contact constraint storage."""

import dataclasses
import enum
import os

import warp as wp

from mujoco_warp._src import contact_order as contact_order_lib
from mujoco_warp._src import types
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": False})

_CONTACT_ORDER_VALID = int(contact_order_lib.ContactOrderStatus.VALID)
_CONTACT_ORDER_INVALID_SLOT = int(contact_order_lib.ContactOrderStatus.INVALID_SLOT)
CONTACT_ALLOCATION_MODE_ENV = "MUJOCO_WARP_DETERMINISTIC_CONTACT_ALLOCATION"
_CONTEXT_ATTRIBUTE = "_deterministic_contact_allocation_context"


class ContactAllocationMode(enum.Enum):
  """Experimental contact-allocation selection."""

  OFF = "off"
  REQUIRED = "required"


@dataclasses.dataclass(frozen=True)
class ConstraintAllocationContext:
  """Persistent graph-safe workspace owned by one Data instance."""

  contact_order: contact_order_lib.ContactOrderContext


def configured_contact_allocation_mode() -> ContactAllocationMode:
  """Parses the process-wide experimental mode without permissive fallback."""
  value = os.environ.get(CONTACT_ALLOCATION_MODE_ENV, ContactAllocationMode.OFF.value)
  try:
    return ContactAllocationMode(value)
  except ValueError as error:
    expected = ", ".join(mode.value for mode in ContactAllocationMode)
    raise ValueError(f"{CONTACT_ALLOCATION_MODE_ENV}={value!r} is invalid; expected one of: {expected}") from error


def prepare_rigid_contact_allocation_context(
  m: types.Model,
  d: types.Data,
) -> ConstraintAllocationContext:
  """Validates the model and attaches buffers before CUDA graph capture."""
  validate_rigid_contact_allocation_envelope(m)
  domain = contact_order_lib.validate_contact_order_envelope(
    nworld=d.nworld,
    ngeom=m.ngeom,
    naconmax=d.naconmax,
    nflex=m.nflex,
    has_sdf_geom=m.has_sdf_geom,
    contact_callback=m.callback.contactfilter,
  )
  existing = getattr(d, _CONTEXT_ATTRIBUTE, None)
  if existing is not None:
    if not isinstance(existing, ConstraintAllocationContext):
      raise TypeError(f"{_CONTEXT_ATTRIBUTE} has unexpected type {type(existing).__name__}")
    if existing.contact_order.domain != domain:
      raise ValueError("Existing deterministic contact-allocation context has a different domain.")
    contact_order_lib.require_contact_order_stream(existing.contact_order)
    if not existing.contact_order.prepared:
      contact_order_lib.prepare_contact_order_context(existing.contact_order)
    return existing
  context = ConstraintAllocationContext(
    contact_order=contact_order_lib.create_contact_order_context(
      nworld=domain.nworld,
      ngeom=domain.ngeom,
      naconmax=domain.capacity,
      nflex=m.nflex,
      has_sdf_geom=m.has_sdf_geom,
      contact_callback=m.callback.contactfilter,
      device=d.nefc.device,
    )
  )
  contact_order_lib.prepare_contact_order_context(context.contact_order)
  setattr(d, _CONTEXT_ATTRIBUTE, context)
  return context


def require_rigid_contact_allocation_context(d: types.Data) -> ConstraintAllocationContext:
  """Returns the preallocated context or rejects graph-unsafe lazy allocation."""
  context = getattr(d, _CONTEXT_ATTRIBUTE, None)
  if not isinstance(context, ConstraintAllocationContext):
    raise ValueError("Deterministic contact allocation requires a persistent context prepared before graph capture.")
  contact_order_lib.require_contact_order_stream(context.contact_order)
  if not context.contact_order.prepared:
    raise ValueError("Deterministic contact-allocation context was not prepared before use.")
  return context


@cache_kernel
def _allocate_rigid_contacts():
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    dof_parentid: wp.array[int],
    geom_bodyid: wp.array[int],
    # Data in:
    njmax_in: int,
    njmax_nnz_in: int,
    nacon_in: wp.array[int],
    # In:
    contact_order_status_in: wp.array[int],
    contact_order_in: wp.array[int],
    world_contact_offset_in: wp.array[int],
    world_contact_count_in: wp.array[int],
    dist_in: wp.array[float],
    condim_in: wp.array[int],
    includemargin_in: wp.array[float],
    geom_in: wp.array[wp.vec2i],
    type_in: wp.array[int],
    # Data out:
    nefc_out: wp.array[int],
    contact_efc_address_out: wp.array2d[int],
    efc_id_out: wp.array2d[int],
    efc_jtdaj_adr_out: wp.array2d[int],
    efc_jtdaj_nrow_out: wp.array2d[int],
    efc_jtdaj_nblock_out: wp.array[int],
    efc_J_rownnz_out: wp.array2d[int],
    efc_J_rowadr_out: wp.array2d[int],
    overflow_out: wp.array[int],
    # Out:
    efc_nnz_out: wp.array[int],
  ):
    worldid = wp.tid()
    if contact_order_status_in[0] != _CONTACT_ORDER_VALID:
      overflow_out[worldid] = overflow_out[worldid] | OverflowType.NARROWPHASE
      if worldid == 0:
        active_contact_count = wp.max(
          0,
          wp.min(nacon_in[0], contact_efc_address_out.shape[0]),
        )
        conid = int(0)
        while conid < active_contact_count:
          dimid = int(0)
          while dimid < contact_efc_address_out.shape[1]:
            contact_efc_address_out[conid, dimid] = -1
            dimid += 1
          conid += 1
      return

    contact_offset = world_contact_offset_in[worldid]
    contact_count = world_contact_count_in[worldid]
    next_efcid = nefc_out[worldid]
    next_jtdaj_block = efc_jtdaj_nblock_out[worldid]
    next_nnz = efc_nnz_out[worldid]

    local_contact = int(0)
    while local_contact < contact_count:
      conid = contact_order_in[contact_offset + local_contact]
      local_contact += 1

      if not type_in[conid] & ContactType.CONSTRAINT:
        continue

      includemargin = includemargin_in[conid]
      if dist_in[conid] - includemargin >= 0.0:
        continue

      condim = condim_in[conid]
      ndim = wp.where(condim == 1, 1, 2 * (condim - 1))
      base_efcid = next_efcid
      next_efcid += ndim

      for dim in range(ndim):
        efcid = base_efcid + dim
        if efcid >= njmax_in:
          contact_efc_address_out[conid, dim] = -1
        else:
          contact_efc_address_out[conid, dim] = efcid
          efc_id_out[worldid, efcid] = conid

      if base_efcid < njmax_in:
        jgid = next_jtdaj_block
        next_jtdaj_block += 1
        if jgid < njmax_in:
          efc_jtdaj_adr_out[worldid, jgid] = base_efcid
          efc_jtdaj_nrow_out[worldid, jgid] = wp.min(ndim, njmax_in - base_efcid)

      geom = geom_in[conid]
      body1 = body_weldid[geom_bodyid[geom[0]]]
      body2 = body_weldid[geom_bodyid[geom[1]]]
      da1 = int(body_dofadr[body1] + body_dofnum[body1] - 1)
      da2 = int(body_dofadr[body2] + body_dofnum[body2] - 1)
      rownnz = int(0)
      while da1 >= 0 or da2 >= 0:
        da = wp.max(da1, da2)
        if da1 == da and da2 == da:
          break
        if da1 == da:
          da1 = dof_parentid[da1]
        if da2 == da:
          da2 = dof_parentid[da2]
        rownnz += 1

      rowadr = next_nnz
      next_nnz += rownnz * ndim
      if rowadr + rownnz * ndim > njmax_nnz_in:
        continue
      for dim in range(ndim):
        efcid = base_efcid + dim
        if efcid < njmax_in:
          efc_J_rowadr_out[worldid, efcid] = rowadr + dim * rownnz
          efc_J_rownnz_out[worldid, efcid] = rownnz

    nefc_out[worldid] = next_efcid
    efc_jtdaj_nblock_out[worldid] = next_jtdaj_block
    efc_nnz_out[worldid] = next_nnz
    if next_efcid > njmax_in:
      overflow_out[worldid] = overflow_out[worldid] | OverflowType.NEFC
    if next_nnz > njmax_nnz_in:
      overflow_out[worldid] = overflow_out[worldid] | OverflowType.NJMAX_NNZ

  return kernel


@wp.kernel
def _validate_contact_allocation_metadata(
  # Data in:
  contact_worldid_in: wp.array[int],
  nacon_in: wp.array[int],
  # In:
  contact_capacity: int,
  contact_address_width: int,
  contact_order_in: wp.array[int],
  world_contact_offset_in: wp.array[int],
  world_contact_count_in: wp.array[int],
  condim_in: wp.array[int],
  # Out:
  contact_order_status_out: wp.array[int],
):
  worldid = wp.tid()
  active_contact_count = nacon_in[0]
  if active_contact_count < 0 or active_contact_count > contact_capacity:
    wp.atomic_or(contact_order_status_out, 0, _CONTACT_ORDER_INVALID_SLOT)
    return

  contact_offset = world_contact_offset_in[worldid]
  contact_count = world_contact_count_in[worldid]
  expected_offset = int(0)
  if worldid > 0:
    expected_offset = world_contact_offset_in[worldid - 1] + world_contact_count_in[worldid - 1]
  if contact_offset != expected_offset or contact_count < 0 or contact_offset + contact_count > active_contact_count:
    wp.atomic_or(contact_order_status_out, 0, _CONTACT_ORDER_INVALID_SLOT)
    return
  if worldid == world_contact_count_in.shape[0] - 1:
    if contact_offset + contact_count != active_contact_count:
      wp.atomic_or(contact_order_status_out, 0, _CONTACT_ORDER_INVALID_SLOT)
      return
    if world_contact_offset_in[worldid + 1] != active_contact_count:
      wp.atomic_or(contact_order_status_out, 0, _CONTACT_ORDER_INVALID_SLOT)
      return

  local_contact = int(0)
  while local_contact < contact_count:
    conid = contact_order_in[contact_offset + local_contact]
    if conid < 0 or conid >= active_contact_count:
      wp.atomic_or(contact_order_status_out, 0, _CONTACT_ORDER_INVALID_SLOT)
      return
    if contact_worldid_in[conid] != worldid:
      wp.atomic_or(contact_order_status_out, 0, _CONTACT_ORDER_INVALID_SLOT)
      return
    condim = condim_in[conid]
    ndim = wp.where(condim == 1, 1, 2 * (condim - 1))
    if condim < 1 or ndim > contact_address_width:
      wp.atomic_or(contact_order_status_out, 0, _CONTACT_ORDER_INVALID_SLOT)
      return
    local_contact += 1


def validate_rigid_contact_allocation_envelope(m: types.Model) -> None:
  """Reject model envelopes not covered by the causal allocation canary."""
  if m.nflex:
    raise ValueError("Deterministic contact allocation does not support flex.")
  if m.has_sdf_geom:
    raise ValueError("Deterministic contact allocation does not support SDF.")
  if m.callback.contactfilter:
    raise ValueError("Deterministic contact allocation does not support contact callbacks.")
  if not m.is_sparse:
    raise ValueError("Deterministic contact allocation requires a sparse Jacobian.")
  if m.opt.solver != types.SolverType.NEWTON:
    raise ValueError("Deterministic contact allocation requires Newton.")
  if m.opt.cone != types.ConeType.PYRAMIDAL:
    raise ValueError("Deterministic contact allocation requires a pyramidal cone.")


@event_scope
def allocate_rigid_contact_constraints(
  m: types.Model,
  d: types.Data,
  efc_nnz: wp.array,
  *,
  contact_order: contact_order_lib.ContactOrder,
) -> None:
  """Assign contact EFC, sparse-NNZ, and JTDAJ storage in logical order."""
  validate_rigid_contact_allocation_envelope(m)
  if contact_order.domain.capacity != d.naconmax:
    raise ValueError(f"contact_order capacity does not match Data: {contact_order.domain.capacity} != {d.naconmax}")
  if contact_order.domain.nworld != d.nworld:
    raise ValueError(f"contact_order world count does not match Data: {contact_order.domain.nworld} != {d.nworld}")
  if contact_order.permutation.shape != (d.naconmax,):
    raise ValueError("contact_order permutation must have one row per contact slot.")
  if contact_order.world_offsets.shape != (d.nworld + 1,):
    raise ValueError("contact_order world offsets must have nworld + 1 rows.")
  if contact_order.world_counts.shape != (d.nworld,):
    raise ValueError("contact_order world counts must have one row per world.")
  if contact_order.status.shape != (1,):
    raise ValueError("contact_order status must contain one row.")
  if efc_nnz.shape != (d.nworld,):
    raise ValueError("efc_nnz must have one row per world.")
  arrays = (
    contact_order.permutation,
    contact_order.world_offsets,
    contact_order.world_counts,
    contact_order.status,
    efc_nnz,
  )
  if any(array.device != d.nefc.device for array in arrays):
    raise ValueError("Contact allocation arrays must share the Data device.")

  wp.launch(
    _validate_contact_allocation_metadata,
    dim=d.nworld,
    inputs=[
      d.contact.worldid,
      d.nacon,
      d.naconmax,
      d.contact.efc_address.shape[1],
      contact_order.permutation,
      contact_order.world_offsets,
      contact_order.world_counts,
      d.contact.dim,
    ],
    outputs=[contact_order.status],
    device=d.nefc.device,
  )

  wp.launch(
    _allocate_rigid_contacts(),
    dim=d.nworld,
    inputs=[
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.dof_parentid,
      m.geom_bodyid,
      d.njmax,
      d.njmax_nnz,
      d.nacon,
      contact_order.status,
      contact_order.permutation,
      contact_order.world_offsets,
      contact_order.world_counts,
      d.contact.dist,
      d.contact.dim,
      d.contact.includemargin,
      d.contact.geom,
      d.contact.type,
    ],
    outputs=[
      d.nefc,
      d.contact.efc_address,
      d.efc.id,
      d.efc.jtdaj_adr,
      d.efc.jtdaj_nrow,
      d.efc.jtdaj_nblock,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.overflow,
      efc_nnz,
    ],
    device=d.nefc.device,
  )
