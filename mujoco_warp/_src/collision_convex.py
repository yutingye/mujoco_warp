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

import os
from typing import Tuple

import warp as wp

from mujoco_warp._src.collision_core import CollisionContext
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_core import contact_margin_gap
from mujoco_warp._src.collision_core import contact_material_params
from mujoco_warp._src.collision_core import contact_params
from mujoco_warp._src.collision_core import geom_collision_pair
from mujoco_warp._src.collision_core import geom_collision_pair_from_types
from mujoco_warp._src.collision_core import write_contact
from mujoco_warp._src.collision_gjk import GJKResult
from mujoco_warp._src.collision_gjk import ccd
from mujoco_warp._src.collision_gjk import epa_phase
from mujoco_warp._src.collision_gjk import epa_phase_mesh_warp
from mujoco_warp._src.collision_gjk import gjk_phase
from mujoco_warp._src.collision_gjk import multicontact
from mujoco_warp._src.collision_gjk import support
from mujoco_warp._src.collision_primitive import Geom
from mujoco_warp._src.collision_primitive import contact_params
from mujoco_warp._src.collision_primitive import geom_collision_pair
from mujoco_warp._src.collision_primitive import write_contact
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.math import upper_trid_index
from mujoco_warp._src.types import MJ_MAX_EPAFACES
from mujoco_warp._src.types import MJ_MAX_EPAHORIZON
from mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import ConvexCcdLaunchConfig
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import vec5
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

# TODO(team): improve compile time to enable backward pass
wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

vec_maxconpair = wp.types.vector(length=MJ_MAXCONPAIR, dtype=float)
mat_maxconpair = wp.types.matrix(shape=(MJ_MAXCONPAIR, 3), dtype=float)


@wp.func
def _hfield_filter(
  # Model:
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  geom_rbound: wp.array2d[float],
  geom_margin: wp.array2d[float],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  hfield_size: wp.array[wp.vec4],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xmat_in: wp.array2d[wp.mat33],
  # In:
  worldid: int,
  g1: int,
  g2: int,
) -> Tuple[bool, float, float, float, float, float, float]:
  """Filter for height field collisions.

  See MuJoCo mjc_ConvexHField.
  """
  # height field info
  dataid_setid = worldid % geom_dataid.shape[0]
  hfdataid = geom_dataid[dataid_setid, g1]
  size1 = hfield_size[hfdataid]

  # geom info
  rbound_id = worldid % geom_rbound.shape[0]
  margin_id = worldid % geom_margin.shape[0]
  size_id = worldid % geom_size.shape[0]

  pos1 = geom_xpos_in[worldid, g1]
  mat1 = geom_xmat_in[worldid, g1]
  mat1T = wp.transpose(mat1)
  pos2 = geom_xpos_in[worldid, g2]
  pos = mat1T @ (pos2 - pos1)
  r2 = geom_rbound[rbound_id, g2]

  # TODO(team): margin?
  margin = geom_margin[margin_id, g1] + geom_margin[margin_id, g2]

  # box-sphere test: horizontal plane
  for i in range(2):
    if (size1[i] < pos[i] - r2 - margin) or (-size1[i] > pos[i] + r2 + margin):
      return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

  # box-sphere test: vertical direction
  if size1[2] < pos[2] - r2 - margin:  # up
    return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

  if -size1[3] > pos[2] + r2 + margin:  # down
    return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

  mat2 = geom_xmat_in[worldid, g2]
  mat = mat1T @ mat2

  # create geom in height field frame for support function queries
  geom2 = Geom()
  geom2.pos = pos
  geom2.rot = mat
  geom2.size = geom_size[size_id, g2]
  geom2.margin = 0.0  # margin handled separately
  geom2.index = -1

  geomtype2 = geom_type[g2]

  # load mesh vertex data for support function queries
  if geomtype2 == GeomType.MESH:
    dataid = geom_dataid[dataid_setid, g2]
    geom2.vertadr = wp.where(dataid >= 0, mesh_vertadr[dataid], -1)
    geom2.vertnum = wp.where(dataid >= 0, mesh_vertnum[dataid], -1)
    geom2.graphadr = wp.where(dataid >= 0, mesh_graphadr[dataid], -1)
    geom2.vert = mesh_vert
    geom2.graph = mesh_graph

  # use support functions for tight AABB bounds
  xmax = support(geom2, geomtype2, wp.vec3(1.0, 0.0, 0.0)).point[0]
  xmin = support(geom2, geomtype2, wp.vec3(-1.0, 0.0, 0.0)).point[0]
  ymax = support(geom2, geomtype2, wp.vec3(0.0, 1.0, 0.0)).point[1]
  ymin = support(geom2, geomtype2, wp.vec3(0.0, -1.0, 0.0)).point[1]
  zmax = support(geom2, geomtype2, wp.vec3(0.0, 0.0, 1.0)).point[2]
  zmin = support(geom2, geomtype2, wp.vec3(0.0, 0.0, -1.0)).point[2]

  # box-box test
  if (
    (xmin - margin > size1[0])
    or (xmax + margin < -size1[0])
    or (ymin - margin > size1[1])
    or (ymax + margin < -size1[1])
    or (zmin - margin > size1[2])
    or (zmax + margin < -size1[3])
  ):
    return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL
  else:
    return False, xmin, xmax, ymin, ymax, zmin, zmax


@cache_kernel
def ccd_hfield_kernel_builder(
  geomtype1: int,
  geomtype2: int,
  gjk_iterations: int,
  epa_iterations: int,
  geomgeomid: int,
  warn_overflow: bool,
):
  """Kernel builder for heightfield CCD collisions (no multiccd args)."""

  # runs convex collision on a set of geom pairs to recover contact info
  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def ccd_hfield_kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    hfield_size: wp.array[wp.vec4],
    hfield_nrow: wp.array[int],
    hfield_ncol: wp.array[int],
    hfield_adr: wp.array[int],
    hfield_data: wp.array[float],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    naconmax_in: int,
    naccdmax_in: int,
    ncollision_in: wp.array[int],
    # In:
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    nccd_in: wp.array[int],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    nacon_out: wp.array[int],
    # Data out:
    overflow_out: wp.array[int],
  ):
    collisionid = wp.tid()
    if collisionid >= ncollision_in[0]:
      return

    geoms = collision_pair_in[collisionid]
    g1 = geoms[0]
    g2 = geoms[1]

    if geom_type[g1] != geomtype1 or geom_type[g2] != geomtype2:
      return

    worldid = collision_worldid_in[collisionid]

    # height field filter
    no_hf_collision, xmin, xmax, ymin, ymax, zmin, zmax = _hfield_filter(
      geom_type,
      geom_dataid,
      geom_size,
      geom_rbound,
      geom_margin,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_vert,
      mesh_graph,
      hfield_size,
      geom_xpos_in,
      geom_xmat_in,
      worldid,
      g1,
      g2,
    )
    if no_hf_collision:
      return

    ccdid = wp.atomic_add(nccd_in, wp.static(geomgeomid), 1)
    if ccdid >= naccdmax_in:
      if wp.static(warn_overflow):
        wp.printf("CCD overflow - please increase naccdmax to %u\n", ccdid)
      wp.atomic_or(overflow_out, worldid, wp.static(OverflowType.CCD))
      return

    _, margin, gap, condim, friction, solref, solreffriction, solimp = contact_params(
      geom_condim,
      geom_priority,
      geom_solmix,
      geom_solref,
      geom_solimp,
      geom_friction,
      geom_margin,
      geom_gap,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_margin,
      pair_gap,
      pair_friction,
      collision_pair_in,
      collision_pairid_in,
      collisionid,
      worldid,
    )

    geom1, geom2 = geom_collision_pair(
      geom_type,
      geom_dataid,
      geom_size,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_vert,
      mesh_graph,
      mesh_polynum,
      mesh_polyadr,
      mesh_polynormal,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      geom_xpos_in,
      geom_xmat_in,
      geoms,
      worldid,
    )

    # transform geom2 into heightfield frame
    hf_pos = geom_xpos_in[worldid, g1]
    hf_mat = geom_xmat_in[worldid, g1]
    hf_matT = wp.transpose(hf_mat)

    geom2.pos = hf_matT @ (geom2.pos - hf_pos)
    geom2.rot = hf_matT @ geom2.rot

    # geom1 has identity pose
    geom1.pos = wp.vec3(0.0, 0.0, 0.0)
    geom1.rot = wp.identity(n=3, dtype=float)

    # see MuJoCo mjc_ConvexHField
    geom1_dataid = geom_dataid[worldid % geom_dataid.shape[0], g1]

    # height field subgrid
    nrow = hfield_nrow[geom1_dataid]
    ncol = hfield_ncol[geom1_dataid]
    size = hfield_size[geom1_dataid]

    # subgrid
    x_scale = 0.5 * float(ncol - 1) / size[0]
    y_scale = 0.5 * float(nrow - 1) / size[1]
    cmin = wp.max(0, int(wp.floor((xmin + size[0]) * x_scale)))
    cmax = wp.min(ncol - 1, int(wp.ceil((xmax + size[0]) * x_scale)))
    rmin = wp.max(0, int(wp.floor((ymin + size[1]) * y_scale)))
    rmax = wp.min(nrow - 1, int(wp.ceil((ymax + size[1]) * y_scale)))

    dx = (2.0 * size[0]) / float(ncol - 1)
    dy = (2.0 * size[1]) / float(nrow - 1)
    dr = wp.vec2i(1, 0)

    prism = mat63()

    # set zbottom value using base size
    prism[0, 2] = -size[3]
    prism[1, 2] = -size[3]
    prism[2, 2] = -size[3]

    adr = hfield_adr[geom1_dataid]

    hfield_contact_dist = vec_maxconpair()
    hfield_contact_pos = mat_maxconpair()
    hfield_contact_normal = mat_maxconpair()
    min_dist = float(MJ_MAXVAL)
    min_normal = wp.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    min_pos = wp.vec3(MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL)
    min_id = int(-1)

    # geom1 margin added to z-axis of hfield prism top points below
    geom2.margin = margin

    # EPA memory
    epa_vert = epa_vert_in[ccdid]
    epa_vert_index = epa_vert_index_in[ccdid]
    epa_face = epa_face_in[ccdid]
    epa_pr = epa_pr_in[ccdid]
    epa_norm2 = epa_norm2_in[ccdid]
    epa_horizon = epa_horizon_in[ccdid]

    collision_pairid = collision_pairid_in[collisionid]

    # process all prisms in subgrid
    count = int(0)
    for r in range(rmin, rmax):
      # pre-initialize first 2 vertices
      for init_i in range(2):
        x = dx * float(cmin) - size[0]
        y = dy * float(r + dr[init_i]) - size[1]
        z = hfield_data[adr + (r + dr[init_i]) * ncol + cmin] * size[2] + margin

        prism[0] = prism[1]
        prism[1] = prism[2]
        prism[3] = prism[4]
        prism[4] = prism[5]

        prism[2, 0] = x
        prism[5, 0] = x
        prism[2, 1] = y
        prism[5, 1] = y
        prism[5, 2] = z

      for c in range(cmin + 1, cmax + 1):
        # add both triangles from this cell
        for i in range(2):
          if count >= MJ_MAXCONPAIR:
            if wp.static(warn_overflow):
              wp.printf(
                "height field collision overflow, number of collisions >= %u - please adjust resolution: \n decrease the number of hfield rows/cols or modify size of colliding geom\n",
                MJ_MAXCONPAIR,
              )
            wp.atomic_or(overflow_out, worldid, OverflowType.HFIELD)
            continue

          # add vert
          x = dx * float(c) - size[0]
          y = dy * float(r + dr[i]) - size[1]
          z = hfield_data[adr + (r + dr[i]) * ncol + c] * size[2] + margin

          prism[0] = prism[1]
          prism[1] = prism[2]
          prism[3] = prism[4]
          prism[4] = prism[5]

          prism[2, 0] = x
          prism[5, 0] = x
          prism[2, 1] = y
          prism[5, 1] = y
          prism[5, 2] = z

          # prism height test
          if prism[3, 2] < zmin and prism[4, 2] < zmin and prism[5, 2] < zmin:
            continue

          geom1.hfprism = prism

          # prism center
          x1 = geom1.pos + geom1.rot @ (prism[0] + prism[1] + prism[2] + prism[3] + prism[4] + prism[5]) * wp.static(1.0 / 6.0)

          dist, ncontact, w1, w2, idx = ccd(
            opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]],
            0.0,
            gjk_iterations,
            epa_iterations,
            geom1,
            geom2,
            geomtype1,
            geomtype2,
            x1,
            geom2.pos,
            epa_vert,
            epa_vert_index,
            epa_face,
            epa_pr,
            epa_norm2,
            epa_horizon,
            wp.static(warn_overflow),
            worldid,
            overflow_out,
          )

          if ncontact == 0:
            continue

          # cache contact information
          hfield_contact_dist[count] = dist

          # transform contact to global frame
          pos_local = 0.5 * (w1 + w2)
          pos = hf_mat @ pos_local + hf_pos
          hfield_contact_pos[count, 0] = pos[0]
          hfield_contact_pos[count, 1] = pos[1]
          hfield_contact_pos[count, 2] = pos[2]

          frame_local = make_frame(w1 - w2)
          normal_local = wp.vec3(frame_local[0, 0], frame_local[0, 1], frame_local[0, 2])
          normal = hf_mat @ normal_local
          hfield_contact_normal[count, 0] = normal[0]
          hfield_contact_normal[count, 1] = normal[1]
          hfield_contact_normal[count, 2] = normal[2]

          # contact with minimum distance
          if dist < min_dist:
            min_dist = dist
            min_normal = normal
            min_pos = pos
            min_id = count

          count += 1

    # contact 0: minimum distance
    write_contact(
      naconmax_in,
      0,
      min_dist,
      min_pos,
      make_frame(min_normal),
      margin,
      gap,
      condim,
      friction,
      solref,
      solreffriction,
      solimp,
      geoms,
      collision_pairid,
      worldid,
      contact_dist_out,
      contact_pos_out,
      contact_frame_out,
      contact_includemargin_out,
      contact_friction_out,
      contact_solref_out,
      contact_solreffriction_out,
      contact_solimp_out,
      contact_dim_out,
      contact_geom_out,
      contact_efc_address_out,
      contact_worldid_out,
      contact_type_out,
      contact_geomcollisionid_out,
      nacon_out,
    )

    # TODO(team): routine for select subset of contacts
    if wp.static(True):
      MIN_DIST_TO_NEXT_CONTACT = 1.0e-3

      # contact 1: furthest from minimum distance contact
      id1 = int(-1)
      dist1 = float(-MJ_MAXVAL)
      for i in range(count):
        if i == min_id:
          continue

        hf_pos = wp.vec3(hfield_contact_pos[i, 0], hfield_contact_pos[i, 1], hfield_contact_pos[i, 2])
        dist = wp.norm_l2(hf_pos - min_pos)

        if dist > dist1:
          id1 = i
          dist1 = dist

      if id1 == -1 or (0.0 < dist1 and dist1 < MIN_DIST_TO_NEXT_CONTACT):
        return

      pos1 = wp.vec3(hfield_contact_pos[id1, 0], hfield_contact_pos[id1, 1], hfield_contact_pos[id1, 2])
      normal1 = wp.vec3(hfield_contact_normal[id1, 0], hfield_contact_normal[id1, 1], hfield_contact_normal[id1, 2])

      write_contact(
        naconmax_in,
        1,
        hfield_contact_dist[id1],
        pos1,
        make_frame(normal1),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        collision_pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
      )

      # contact 2: point furthest from min_pos - pos1 line
      dist_min1 = wp.cross(min_normal, min_pos - pos1)

      id2 = int(-1)
      dist_12 = float(-MJ_MAXVAL)
      for i in range(count):
        if i == min_id or i == id1:
          continue

        hf_pos = wp.vec3(hfield_contact_pos[i, 0], hfield_contact_pos[i, 1], hfield_contact_pos[i, 2])
        dist = wp.abs(wp.dot(hf_pos - min_pos, dist_min1))

        if dist > dist_12:
          id2 = i
          dist_12 = dist

      if id2 == -1 or (0.0 < dist_12 and dist_12 < MIN_DIST_TO_NEXT_CONTACT):
        return

      pos2 = wp.vec3(hfield_contact_pos[id2, 0], hfield_contact_pos[id2, 1], hfield_contact_pos[id2, 2])
      normal2 = wp.vec3(hfield_contact_normal[id2, 0], hfield_contact_normal[id2, 1], hfield_contact_normal[id2, 2])

      write_contact(
        naconmax_in,
        2,
        hfield_contact_dist[id2],
        pos2,
        make_frame(normal2),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        collision_pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
      )

      # contact 3: point furthest from other triangle edge
      vec_min2 = wp.cross(min_normal, min_pos - pos2)
      vec_12 = wp.cross(min_normal, pos1 - pos2)

      id3 = int(-1)
      dist3 = float(-MJ_MAXVAL)
      for i in range(count):
        if i == min_id or i == id1 or i == id2:
          continue

        hf_pos = wp.vec3(hfield_contact_pos[i, 0], hfield_contact_pos[i, 1], hfield_contact_pos[i, 2])
        dist = wp.abs(wp.dot(hf_pos - min_pos, vec_min2)) + wp.abs(wp.dot(pos1 - hf_pos, vec_12))

        if dist > dist3:
          id3 = i
          dist3 = dist

      if id3 == -1 or (0.0 < dist3 and dist3 < MIN_DIST_TO_NEXT_CONTACT):
        return

      pos3 = wp.vec3(hfield_contact_pos[id3, 0], hfield_contact_pos[id3, 1], hfield_contact_pos[id3, 2])
      normal3 = wp.vec3(hfield_contact_normal[id3, 0], hfield_contact_normal[id3, 1], hfield_contact_normal[id3, 2])

      write_contact(
        naconmax_in,
        3,
        hfield_contact_dist[id3],
        pos3,
        make_frame(normal3),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        collision_pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
      )

  return ccd_hfield_kernel


_CCD_OVERSUBSCRIBE_WAVES = 2
CCD_PHASE_SPLIT_ENV = "MUJOCO_WARP_EXPERIMENTAL_CCD_PHASE_SPLIT"
MESH_EPA_WARP_COOPERATIVE_ENV = "MUJOCO_WARP_EXPERIMENTAL_MESH_EPA_WARP_COOPERATIVE"
_CCD_PHASE_SPLIT_BLOCK_DIM = 64
_CCD_PHASE_SPLIT_MIN_BLOCKS_PER_SM = 8
_CCD_PHASE_SPLIT_PRODUCER_MIN_BLOCKS_PER_SM = 9
_CCD_PAIR_TYPE_COUNT = len(GeomType) * (len(GeomType) + 1) // 2
_CCD_ROLE_BOX_MESH = 0
_CCD_ROLE_MESH_MESH = 1
_CCD_ROLE_COUNT = 2
_CCD_ROLE_COUNT_OFFSET = _CCD_PAIR_TYPE_COUNT
_CCD_MESH_ROLE_LIGHT_COUNT = _CCD_ROLE_COUNT_OFFSET + _CCD_ROLE_COUNT
_CCD_MESH_ROLE_HEAVY_COUNT = _CCD_MESH_ROLE_LIGHT_COUNT + 1
_CCD_COST_BUCKET_COUNT = 2
_CCD_MESH_ROLE_BUCKET_NONE = -1
_CCD_MESH_ROLE_BUCKET_LIGHT = 0
_CCD_MESH_ROLE_BUCKET_HEAVY = 1
_MESH_EPA_WARP_BLOCK_DIM = 64
_MESH_EPA_SUBWARP_WIDTH = 4
_MESH_EPA_WARP_MIN_BLOCKS_PER_SM = 9
_MESH_EPA_COOPERATIVE_WORKER_NUMERATOR = 2
_MESH_EPA_COOPERATIVE_WORKER_DENOMINATOR = 3


def _ccd_phase_split_enabled() -> bool:
  value = os.environ.get(CCD_PHASE_SPLIT_ENV, "0")
  if value not in ("0", "1"):
    raise ValueError(f"{CCD_PHASE_SPLIT_ENV}={value!r} is invalid; expected '0' or '1'")
  return value == "1"


def _mesh_epa_warp_cooperative_enabled() -> bool:
  value = os.environ.get(MESH_EPA_WARP_COOPERATIVE_ENV, "0")
  if value not in ("0", "1"):
    raise ValueError(f"{MESH_EPA_WARP_COOPERATIVE_ENV}={value!r} is invalid; expected '0' or '1'")
  return value == "1"


def _mesh_epa_subwarp_launch_shape(ccd_grid: int) -> tuple[int, int]:
  """Return a complete-subgroup launch width and its logical worker count."""
  if ccd_grid < 1:
    raise ValueError("ccd_grid must be positive")
  worker_count = (ccd_grid + _MESH_EPA_SUBWARP_WIDTH - 1) // _MESH_EPA_SUBWARP_WIDTH
  return worker_count * _MESH_EPA_SUBWARP_WIDTH, worker_count


def _mesh_epa_cooperative_limit(worker_count: int) -> int:
  """Leave pair-level concurrency headroom near a saturated EPA queue."""
  if worker_count < 1:
    raise ValueError("worker_count must be positive")
  return max(
    1,
    worker_count * _MESH_EPA_COOPERATIVE_WORKER_NUMERATOR // _MESH_EPA_COOPERATIVE_WORKER_DENOMINATOR,
  )


def _validate_ccd_phase_split_envelope(m: Model, d: Data) -> None:
  """Reject split configurations outside the profiled launch/capacity envelope."""
  block_dim = m.block_dim.convex_ccd
  launch_config = m.convex_ccd_launch
  if block_dim != _CCD_PHASE_SPLIT_BLOCK_DIM:
    raise ValueError(f"{CCD_PHASE_SPLIT_ENV}=1 requires convex_ccd block_dim={_CCD_PHASE_SPLIT_BLOCK_DIM}, got {block_dim}")
  if launch_config.min_blocks_per_sm != _CCD_PHASE_SPLIT_MIN_BLOCKS_PER_SM:
    raise ValueError(
      f"{CCD_PHASE_SPLIT_ENV}=1 requires convex_ccd min_blocks_per_sm="
      f"{_CCD_PHASE_SPLIT_MIN_BLOCKS_PER_SM}, got {launch_config.min_blocks_per_sm}"
    )
  if launch_config.fixed_grid_stride:
    raise ValueError(f"{CCD_PHASE_SPLIT_ENV}=1 does not support a fixed convex_ccd grid stride")
  if d.naccdmax != d.naconmax:
    raise ValueError(
      f"{CCD_PHASE_SPLIT_ENV}=1 requires naccdmax == naconmax so the compact queue is not smaller "
      f"than contact capacity, "
      f"got {d.naccdmax} != {d.naconmax}"
    )


@wp.struct
class CcdSplitPhaseResult:
  """Per-candidate values exchanged by split convex CCD kernels."""

  status: int
  ccdid: int
  multiccd_idx: int
  ncollision: int
  dist: float
  witness1: wp.vec3
  witness2: wp.vec3


@cache_kernel
def ccd_role_queue_kernel_builder(
  block_dim: int,
  min_blocks_per_sm: int,
  warn_overflow: bool,
):
  """Build one classifier that compacts both profiled split-CCD roles."""
  ConvexCcdLaunchConfig(min_blocks_per_sm=min_blocks_per_sm).validate(block_dim)

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, launch_bounds=(block_dim, min_blocks_per_sm))
  def ccd_role_queue(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    mesh_vertnum: wp.array[int],
    # Data in:
    ncollision_in: wp.array[int],
    # In:
    queue_capacity_in: int,
    grid_stride_in: int,
    mesh_pair_vertex_cost_limit_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    nccd_out: wp.array[int],
    box_mesh_collisionid_out: wp.array[int],
    mesh_mesh_collisionid_out: wp.array[int],
  ):
    wp.static(min_blocks_per_sm)
    tid = wp.tid()
    candidate_count = wp.min(ncollision_in[0], collision_pair_in.shape[0])
    for collisionid in range(tid, candidate_count, grid_stride_in):
      geoms = collision_pair_in[collisionid]
      geomtype1 = geom_type[geoms[0]]
      geomtype2 = geom_type[geoms[1]]
      queueid = int(-1)
      if geomtype1 == GeomType.BOX and geomtype2 == GeomType.MESH:
        queueid = wp.atomic_add(nccd_out, _CCD_ROLE_COUNT_OFFSET + _CCD_ROLE_BOX_MESH, 1)
        if queueid < queue_capacity_in:
          box_mesh_collisionid_out[queueid] = collisionid
      elif geomtype1 == GeomType.MESH and geomtype2 == GeomType.MESH:
        queueid = wp.atomic_add(nccd_out, _CCD_ROLE_COUNT_OFFSET + _CCD_ROLE_MESH_MESH, 1)
        if queueid < queue_capacity_in:
          dataid_setid = collision_worldid_in[collisionid] % geom_dataid.shape[0]
          dataid1 = geom_dataid[dataid_setid, geoms[0]]
          dataid2 = geom_dataid[dataid_setid, geoms[1]]
          pair_vertex_cost = mesh_vertnum[dataid1] + mesh_vertnum[dataid2]
          if pair_vertex_cost <= mesh_pair_vertex_cost_limit_in:
            bucketid = wp.atomic_add(nccd_out, _CCD_MESH_ROLE_LIGHT_COUNT, 1)
            mesh_mesh_collisionid_out[bucketid] = collisionid
          else:
            bucketid = wp.atomic_add(nccd_out, _CCD_MESH_ROLE_HEAVY_COUNT, 1)
            mesh_mesh_collisionid_out[queue_capacity_in - 1 - bucketid] = collisionid

      if queueid >= queue_capacity_in:
        if wp.static(warn_overflow):
          if queueid == queue_capacity_in:
            wp.printf("CCD role queue overflow - please increase naconmax above %u\n", queue_capacity_in)
        wp.atomic_or(overflow_out, collision_worldid_in[collisionid], OverflowType.CCD)

  return ccd_role_queue


@cache_kernel
def ccd_kernel_builder(
  geomtype1: int,
  geomtype2: int,
  gjk_iterations: int,
  epa_iterations: int,
  use_multiccd: bool,
  geomgeomid: int,
  block_dim: int,
  min_blocks_per_sm: int,
  warn_overflow: bool,
):
  """Kernel builder for non-heightfield CCD collisions (no hfield args)."""
  ConvexCcdLaunchConfig(min_blocks_per_sm=min_blocks_per_sm).validate(block_dim)

  @wp.func
  def eval_ccd_write_contact(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_friction: wp.array2d[vec5],
    # Data in:
    naconmax_in: int,
    naccdmax_in: int,
    # In:
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    geom1: Geom,
    geom2: Geom,
    geoms: wp.vec2i,
    worldid: int,
    nccd_in: wp.array[int],
    margin: float,
    gap: float,
    pairid: wp.vec2i,
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    nacon_out: wp.array[int],
    overflow_out: wp.array[int],
  ):
    geom1.margin = margin
    geom2.margin = margin
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    is_collision_sensor = pairid[1] >= 0
    if is_collision_sensor:
      cutoff = 1.0e32
    else:
      cutoff = gap
    needs_epa, dist, ncollision, w1, w2, gjk_result, geom1, geom2 = gjk_phase(
      tolerance,
      cutoff,
      gjk_iterations,
      geom1,
      geom2,
      geomtype1,
      geomtype2,
      geom1.pos,
      geom2.pos,
    )

    ccdid = int(-1)
    multiccd_idx = int(-1)

    if needs_epa:
      ccdid = wp.atomic_add(nccd_in, geomgeomid, 1)
      if ccdid >= naccdmax_in:
        if wp.static(warn_overflow):
          wp.printf("CCD overflow - please increase naccdmax to %u\n", ccdid)
        wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
        return
      dist, ncollision, w1, w2, multiccd_idx = epa_phase(
        tolerance,
        epa_iterations,
        gjk_result,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        epa_vert_in[ccdid],
        epa_vert_index_in[ccdid],
        epa_face_in[ccdid],
        epa_pr_in[ccdid],
        epa_norm2_in[ccdid],
        epa_horizon_in[ccdid],
        wp.static(warn_overflow),
        worldid,
        overflow_out,
      )

    if dist >= gap and not is_collision_sensor:
      return

    # CCD operates on margin-inflated shapes (support() inflates each geom by
    # 0.5 * margin).  The returned dist is therefore relative to the inflated
    # geometry.  Correct back to the true surface-to-surface distance so that
    # the constraint pipeline (pos = dist - includemargin) works consistently
    # with the primitive narrowphase, which reports un-inflated distances.
    dist += margin

    witness1 = mat43()
    witness2 = mat43()
    witness1[0] = w1
    witness2[0] = w2

    if wp.static(
      (use_multiccd or (geomtype1 == GeomType.BOX and geomtype2 == GeomType.BOX))
      and (geomtype1 == GeomType.BOX or geomtype1 == GeomType.MESH)
      and (geomtype2 == GeomType.BOX or geomtype2 == GeomType.MESH)
    ):
      if wp.static(geomtype1 == GeomType.MESH):
        # verify that geom1 mesh data is present for multicontact
        if geom1.mesh_polyadr < 0:
          multiccd_idx = -1

      if wp.static(geomtype2 == GeomType.MESH):
        # verify that geom2 mesh data is present for multicontact
        if geom2.mesh_polyadr < 0:
          multiccd_idx = -1

      if multiccd_idx > -1:
        ncollision, witness1, witness2 = multicontact(
          multiccd_polygon_in[ccdid],
          multiccd_clipped_in[ccdid],
          multiccd_pnormal_in[ccdid],
          multiccd_pdist_in[ccdid],
          multiccd_idx1_in[ccdid],
          multiccd_idx2_in[ccdid],
          multiccd_n1_in[ccdid],
          multiccd_n2_in[ccdid],
          multiccd_endvert_in[ccdid],
          multiccd_face1_in[ccdid],
          multiccd_face2_in[ccdid],
          epa_vert_in[ccdid],
          epa_vert_index_in[ccdid],
          epa_face_in[ccdid, multiccd_idx],
          w1,
          w2,
          geom1,
          geom2,
          geomtype1,
          geomtype2,
        )

    condim, friction, solref, solreffriction, solimp = contact_material_params(
      geom_condim,
      geom_priority,
      geom_solmix,
      geom_solref,
      geom_solimp,
      geom_friction,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_friction,
      geoms,
      pairid[0],
      worldid,
    )

    frame = make_frame(witness1[0] - witness2[0])
    if is_collision_sensor:
      frame *= -1.0
      geoms = wp.vec2i(geoms[1], geoms[0])

    for i in range(ncollision):
      write_contact(
        naconmax_in,
        i,
        dist,
        0.5 * (witness1[i] + witness2[i]),
        frame,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
      )

  # runs convex collision on a set of geom pairs to recover contact info (non-heightfield)
  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, launch_bounds=(block_dim, min_blocks_per_sm))
  def ccd_kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    naconmax_in: int,
    naccdmax_in: int,
    ncollision_in: wp.array[int],
    # In:
    grid_stride_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    nccd_in: wp.array[int],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    nacon_out: wp.array[int],
    # Data out:
    overflow_out: wp.array[int],
  ):
    # Warp 1.14 does not include kernel launch options in the module hash. This static expression is
    # semantically inert, but salts code generation so each launch bound gets a distinct module.
    wp.static(min_blocks_per_sm)
    tid = wp.tid()
    for collisionid in range(tid, ncollision_in[0], grid_stride_in):
      geoms = collision_pair_in[collisionid]
      g1 = geoms[0]
      g2 = geoms[1]

      if geom_type[g1] != geomtype1 or geom_type[g2] != geomtype2:
        continue

      worldid = collision_worldid_in[collisionid]
      pairid = collision_pairid_in[collisionid]
      margin, gap = contact_margin_gap(
        geom_margin,
        geom_gap,
        pair_margin,
        pair_gap,
        geoms,
        pairid[0],
        worldid,
      )

      geom1, geom2 = geom_collision_pair_from_types(
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_vert,
        mesh_graph,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        geom_xpos_in,
        geom_xmat_in,
        geomtype1,
        geomtype2,
        geoms,
        worldid,
      )

      eval_ccd_write_contact(
        opt_ccd_tolerance,
        geom_condim,
        geom_priority,
        geom_solmix,
        geom_solref,
        geom_solimp,
        geom_friction,
        pair_dim,
        pair_solref,
        pair_solreffriction,
        pair_solimp,
        pair_friction,
        naconmax_in,
        naccdmax_in,
        epa_vert_in,
        epa_vert_index_in,
        epa_face_in,
        epa_pr_in,
        epa_norm2_in,
        epa_horizon_in,
        multiccd_polygon_in,
        multiccd_clipped_in,
        multiccd_pnormal_in,
        multiccd_pdist_in,
        multiccd_idx1_in,
        multiccd_idx2_in,
        multiccd_n1_in,
        multiccd_n2_in,
        multiccd_endvert_in,
        multiccd_face1_in,
        multiccd_face2_in,
        geom1,
        geom2,
        geoms,
        worldid,
        nccd_in,
        margin,
        gap,
        pairid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
        overflow_out,
      )

  return ccd_kernel


@cache_kernel
def ccd_split_kernel_builder(
  geomtype1: int,
  geomtype2: int,
  gjk_iterations: int,
  epa_iterations: int,
  use_multiccd: bool,
  geomgeomid: int,
  block_dim: int,
  min_blocks_per_sm: int,
  warn_overflow: bool,
  producer_min_blocks_per_sm: int = 0,
  skip_light_mesh_epa_queue: bool = False,
  mesh_role_bucket: int = _CCD_MESH_ROLE_BUCKET_NONE,
):
  """Build separate GJK, EPA, and contact kernels for profiled convex roles."""
  if geomtype1 == GeomType.BOX and geomtype2 == GeomType.MESH:
    role_index = _CCD_ROLE_BOX_MESH
    if mesh_role_bucket != _CCD_MESH_ROLE_BUCKET_NONE:
      raise ValueError("BOX-MESH split producer does not accept a MESH-MESH cost bucket")
  elif geomtype1 == GeomType.MESH and geomtype2 == GeomType.MESH:
    role_index = _CCD_ROLE_MESH_MESH
    if mesh_role_bucket not in (_CCD_MESH_ROLE_BUCKET_LIGHT, _CCD_MESH_ROLE_BUCKET_HEAVY):
      raise ValueError("MESH-MESH split producer requires a light or heavy cost bucket")
  else:
    raise ValueError("split CCD kernels are only supported for BOX-MESH and MESH-MESH roles")
  ConvexCcdLaunchConfig(min_blocks_per_sm=min_blocks_per_sm).validate(block_dim)
  if producer_min_blocks_per_sm == 0:
    producer_min_blocks_per_sm = min_blocks_per_sm
  ConvexCcdLaunchConfig(min_blocks_per_sm=producer_min_blocks_per_sm).validate(block_dim)
  epa_min_blocks_per_sm = 9 if geomtype1 == GeomType.MESH and geomtype2 == GeomType.MESH else min_blocks_per_sm
  ConvexCcdLaunchConfig(min_blocks_per_sm=epa_min_blocks_per_sm).validate(block_dim)

  @wp.func
  def write_split_contacts(
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_friction: wp.array2d[vec5],
    naconmax_in: int,
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    geom1: Geom,
    geom2: Geom,
    geoms: wp.vec2i,
    worldid: int,
    margin: float,
    gap: float,
    pairid: wp.vec2i,
    ccdid: int,
    multiccd_idx: int,
    dist: float,
    ncollision: int,
    w1: wp.vec3,
    w2: wp.vec3,
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    nacon_out: wp.array[int],
  ):
    is_collision_sensor = pairid[1] >= 0
    if dist >= gap and not is_collision_sensor:
      return

    dist += margin
    witness1 = mat43()
    witness2 = mat43()
    witness1[0] = w1
    witness2[0] = w2
    if wp.static(
      (use_multiccd or (geomtype1 == GeomType.BOX and geomtype2 == GeomType.BOX))
      and (geomtype1 == GeomType.BOX or geomtype1 == GeomType.MESH)
      and (geomtype2 == GeomType.BOX or geomtype2 == GeomType.MESH)
    ):
      if wp.static(geomtype1 == GeomType.MESH):
        if geom1.mesh_polyadr < 0:
          multiccd_idx = -1
      if wp.static(geomtype2 == GeomType.MESH):
        if geom2.mesh_polyadr < 0:
          multiccd_idx = -1
      if multiccd_idx > -1:
        ncollision, witness1, witness2 = multicontact(
          multiccd_polygon_in[ccdid],
          multiccd_clipped_in[ccdid],
          multiccd_pnormal_in[ccdid],
          multiccd_pdist_in[ccdid],
          multiccd_idx1_in[ccdid],
          multiccd_idx2_in[ccdid],
          multiccd_n1_in[ccdid],
          multiccd_n2_in[ccdid],
          multiccd_endvert_in[ccdid],
          multiccd_face1_in[ccdid],
          multiccd_face2_in[ccdid],
          epa_vert_in[ccdid],
          epa_vert_index_in[ccdid],
          epa_face_in[ccdid, multiccd_idx],
          w1,
          w2,
          geom1,
          geom2,
          geomtype1,
          geomtype2,
        )

    condim, friction, solref, solreffriction, solimp = contact_material_params(
      geom_condim,
      geom_priority,
      geom_solmix,
      geom_solref,
      geom_solimp,
      geom_friction,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_friction,
      geoms,
      pairid[0],
      worldid,
    )
    frame = make_frame(witness1[0] - witness2[0])
    if is_collision_sensor:
      frame *= -1.0
      geoms = wp.vec2i(geoms[1], geoms[0])
    for i in range(ncollision):
      write_contact(
        naconmax_in,
        i,
        dist,
        0.5 * (witness1[i] + witness2[i]),
        frame,
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        geoms,
        pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
      )

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, launch_bounds=(block_dim, producer_min_blocks_per_sm))
  def ccd_gjk_producer(
    opt_ccd_tolerance: wp.array[float],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    naccdmax_in: int,
    grid_stride_in: int,
    role_collisionid_in: wp.array[int],
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    nccd_in: wp.array[int],
    epa_collisionid_out: wp.array[int],
    gjk_result_out: wp.array(dtype=GJKResult),
    phase_result_out: wp.array(dtype=CcdSplitPhaseResult),
    overflow_out: wp.array[int],
  ):
    wp.static(producer_min_blocks_per_sm)
    tid = wp.tid()
    # The validated split envelope guarantees role queues and EPA scratch have
    # the same capacity, so the existing naccdmax argument bounds both.
    count_index = _CCD_ROLE_COUNT_OFFSET + role_index
    if wp.static(mesh_role_bucket == _CCD_MESH_ROLE_BUCKET_LIGHT):
      count_index = _CCD_MESH_ROLE_LIGHT_COUNT
    elif wp.static(mesh_role_bucket == _CCD_MESH_ROLE_BUCKET_HEAVY):
      count_index = _CCD_MESH_ROLE_HEAVY_COUNT
    count = wp.min(nccd_in[count_index], naccdmax_in)
    for queueid in range(tid, count, grid_stride_in):
      if wp.static(mesh_role_bucket == _CCD_MESH_ROLE_BUCKET_HEAVY):
        queueid = naccdmax_in - 1 - queueid
      collisionid = role_collisionid_in[queueid]
      geoms = collision_pair_in[collisionid]
      worldid = collision_worldid_in[collisionid]
      pairid = collision_pairid_in[collisionid]
      margin, gap = contact_margin_gap(geom_margin, geom_gap, pair_margin, pair_gap, geoms, pairid[0], worldid)
      geom1, geom2 = geom_collision_pair_from_types(
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_vert,
        mesh_graph,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        geom_xpos_in,
        geom_xmat_in,
        geomtype1,
        geomtype2,
        geoms,
        worldid,
      )
      geom1.margin = margin
      geom2.margin = margin
      tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
      is_collision_sensor = pairid[1] >= 0
      cutoff = wp.where(is_collision_sensor, 1.0e32, gap)
      needs_epa, dist, _ncollision, w1, w2, gjk_result, _geom1, _geom2 = gjk_phase(
        tolerance,
        cutoff,
        gjk_iterations,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        geom1.pos,
        geom2.pos,
      )
      phase_result = CcdSplitPhaseResult()
      phase_result.status = 1
      phase_result.ccdid = -1
      phase_result.multiccd_idx = -1
      phase_result.ncollision = _ncollision
      phase_result.dist = dist
      phase_result.witness1 = w1
      phase_result.witness2 = w2
      if needs_epa:
        ccdid = wp.atomic_add(nccd_in, geomgeomid, 1)
        if ccdid >= naccdmax_in:
          if wp.static(warn_overflow):
            wp.printf("CCD overflow - please increase naccdmax to %u\n", ccdid)
          wp.atomic_or(overflow_out, collision_worldid_in[collisionid], OverflowType.CCD)
          phase_result.status = 3
          phase_result_out[collisionid] = phase_result
          continue
        epa_collisionid_out[ccdid] = collisionid
        gjk_result_out[ccdid] = gjk_result
        phase_result.status = 2
        phase_result.ccdid = ccdid
      phase_result_out[collisionid] = phase_result

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, launch_bounds=(block_dim, epa_min_blocks_per_sm))
  def ccd_epa_consumer(
    opt_ccd_tolerance: wp.array[float],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    naccdmax_in: int,
    grid_stride_in: int,
    light_mesh_epa_limit_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    nccd_in: wp.array[int],
    epa_collisionid_in: wp.array[int],
    gjk_result_in: wp.array(dtype=GJKResult),
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    phase_result_out: wp.array(dtype=CcdSplitPhaseResult),
    overflow_out: wp.array[int],
  ):
    wp.static(epa_min_blocks_per_sm)
    tid = wp.tid()
    count = wp.min(nccd_in[geomgeomid], naccdmax_in)
    if wp.static(skip_light_mesh_epa_queue):
      if count <= light_mesh_epa_limit_in:
        count = 0
    for ccdid in range(tid, count, grid_stride_in):
      collisionid = epa_collisionid_in[ccdid]
      geoms = collision_pair_in[collisionid]
      worldid = collision_worldid_in[collisionid]
      pairid = collision_pairid_in[collisionid]
      margin, gap = contact_margin_gap(geom_margin, geom_gap, pair_margin, pair_gap, geoms, pairid[0], worldid)
      geom1, geom2 = geom_collision_pair_from_types(
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_vert,
        mesh_graph,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        geom_xpos_in,
        geom_xmat_in,
        geomtype1,
        geomtype2,
        geoms,
        worldid,
      )
      geom1.margin = margin
      geom2.margin = margin
      gjk_result = gjk_result_in[ccdid]
      geom1.index = gjk_result.index1
      geom2.index = gjk_result.index2
      tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
      dist, ncollision, w1, w2, multiccd_idx = epa_phase(
        tolerance,
        epa_iterations,
        gjk_result,
        geom1,
        geom2,
        geomtype1,
        geomtype2,
        epa_vert_in[ccdid],
        epa_vert_index_in[ccdid],
        epa_face_in[ccdid],
        epa_pr_in[ccdid],
        epa_norm2_in[ccdid],
        epa_horizon_in[ccdid],
        wp.static(warn_overflow),
        worldid,
        overflow_out,
      )
      phase_result = phase_result_out[collisionid]
      phase_result.status = 4
      phase_result.multiccd_idx = multiccd_idx
      phase_result.ncollision = ncollision
      phase_result.dist = dist
      phase_result.witness1 = w1
      phase_result.witness2 = w2
      phase_result_out[collisionid] = phase_result

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, launch_bounds=(block_dim, min_blocks_per_sm))
  def ccd_contact_writer(
    geom_type: wp.array[int],
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solmix: wp.array2d[float],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    naconmax_in: int,
    ncollision_in: wp.array[int],
    grid_stride_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    gjk_result_in: wp.array(dtype=GJKResult),
    phase_result_in: wp.array(dtype=CcdSplitPhaseResult),
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    nacon_out: wp.array[int],
  ):
    wp.static(min_blocks_per_sm)
    tid = wp.tid()
    for collisionid in range(tid, ncollision_in[0], grid_stride_in):
      geoms = collision_pair_in[collisionid]
      g1 = geoms[0]
      g2 = geoms[1]
      if geom_type[g1] != geomtype1 or geom_type[g2] != geomtype2:
        continue

      phase_result = phase_result_in[collisionid]
      if phase_result.status != 1 and phase_result.status != 4:
        continue

      worldid = collision_worldid_in[collisionid]
      pairid = collision_pairid_in[collisionid]
      margin, gap = contact_margin_gap(
        geom_margin,
        geom_gap,
        pair_margin,
        pair_gap,
        geoms,
        pairid[0],
        worldid,
      )
      geom1, geom2 = geom_collision_pair_from_types(
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_vert,
        mesh_graph,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        geom_xpos_in,
        geom_xmat_in,
        geomtype1,
        geomtype2,
        geoms,
        worldid,
      )
      geom1.margin = margin
      geom2.margin = margin
      if phase_result.status == 4:
        gjk_result = gjk_result_in[phase_result.ccdid]
        geom1.index = gjk_result.index1
        geom2.index = gjk_result.index2

      write_split_contacts(
        geom_condim,
        geom_priority,
        geom_solmix,
        geom_solref,
        geom_solimp,
        geom_friction,
        pair_dim,
        pair_solref,
        pair_solreffriction,
        pair_solimp,
        pair_friction,
        naconmax_in,
        epa_vert_in,
        epa_vert_index_in,
        epa_face_in,
        multiccd_polygon_in,
        multiccd_clipped_in,
        multiccd_pnormal_in,
        multiccd_pdist_in,
        multiccd_idx1_in,
        multiccd_idx2_in,
        multiccd_n1_in,
        multiccd_n2_in,
        multiccd_endvert_in,
        multiccd_face1_in,
        multiccd_face2_in,
        geom1,
        geom2,
        geoms,
        worldid,
        margin,
        gap,
        pairid,
        phase_result.ccdid,
        phase_result.multiccd_idx,
        phase_result.dist,
        phase_result.ncollision,
        phase_result.witness1,
        phase_result.witness2,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        nacon_out,
      )

  return ccd_gjk_producer, ccd_epa_consumer, ccd_contact_writer


@cache_kernel
def ccd_mesh_epa_warp_kernel_builder(
  epa_iterations: int,
  geomgeomid: int,
  warn_overflow: bool,
):
  """Build the cooperative tiled EPA consumer for the mesh-mesh split role."""

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    launch_bounds=(_MESH_EPA_WARP_BLOCK_DIM, _MESH_EPA_WARP_MIN_BLOCKS_PER_SM),
  )
  def ccd_mesh_epa_warp_consumer(
    opt_ccd_tolerance: wp.array[float],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    naccdmax_in: int,
    epa_worker_count_in: int,
    cooperative_limit_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    nccd_in: wp.array[int],
    epa_collisionid_in: wp.array[int],
    gjk_result_in: wp.array(dtype=GJKResult),
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    phase_result_out: wp.array(dtype=CcdSplitPhaseResult),
    overflow_out: wp.array[int],
  ):
    tid = wp.tid()
    count = wp.min(nccd_in[geomgeomid], naccdmax_in)
    if count > cooperative_limit_in:
      count = 0
    lane = tid % _MESH_EPA_SUBWARP_WIDTH
    workerid = tid // _MESH_EPA_SUBWARP_WIDTH
    for ccdid in range(workerid, count, epa_worker_count_in):
      collisionid = epa_collisionid_in[ccdid]
      geoms = collision_pair_in[collisionid]
      worldid = collision_worldid_in[collisionid]
      pairid = collision_pairid_in[collisionid]
      margin, _gap = contact_margin_gap(geom_margin, geom_gap, pair_margin, pair_gap, geoms, pairid[0], worldid)
      geom1, geom2 = geom_collision_pair_from_types(
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_vert,
        mesh_graph,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        geom_xpos_in,
        geom_xmat_in,
        GeomType.MESH,
        GeomType.MESH,
        geoms,
        worldid,
      )
      geom1.margin = margin
      geom2.margin = margin
      gjk_result = gjk_result_in[ccdid]
      geom1.index = gjk_result.index1
      geom2.index = gjk_result.index2
      tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
      dist, ncollision, w1, w2, multiccd_idx = epa_phase_mesh_warp(
        tolerance,
        epa_iterations,
        gjk_result,
        geom1,
        geom2,
        GeomType.MESH,
        GeomType.MESH,
        epa_vert_in[ccdid],
        epa_vert_index_in[ccdid],
        epa_face_in[ccdid],
        epa_pr_in[ccdid],
        epa_norm2_in[ccdid],
        epa_horizon_in[ccdid],
        wp.static(warn_overflow),
        worldid,
        lane,
        overflow_out,
      )
      if lane == 0:
        phase_result = phase_result_out[collisionid]
        phase_result.status = 4
        phase_result.multiccd_idx = multiccd_idx
        phase_result.ncollision = ncollision
        phase_result.dist = dist
        phase_result.witness1 = w1
        phase_result.witness2 = w2
        phase_result_out[collisionid] = phase_result

  return ccd_mesh_epa_warp_consumer


def _ccd_grid_size(
  kernel,
  naconmax: int,
  device,
  block_dim: int,
  launch_config: ConvexCcdLaunchConfig,
) -> int:
  # Grid-stride launch width for the CCD kernel: a few device waves, capped at the contact
  # capacity. The kernel strides over the actual candidate count, so we avoid launching one
  # (mostly idle) thread per naconmax slot.
  launch_config.validate(block_dim)
  if launch_config.fixed_grid_stride:
    return launch_config.fixed_grid_stride

  if device.is_cpu:
    # Warp forces CPU block_dim to 1 and has no CUDA occupancy information.
    return naconmax

  block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
  return max(1, min(naconmax, _CCD_OVERSUBSCRIBE_WAVES * block_size * min_grid_size))


@event_scope
def convex_narrowphase(m: Model, d: Data, ctx: CollisionContext, collision_table: list[tuple[GeomType, GeomType]]):
  """Runs narrowphase collision detection for convex geom pairs.

  This function handles collision detection for pairs of convex geometries that were
  identified during the broadphase. It uses the Gilbert-Johnson-Keerthi (GJK) algorithm to
  determine the distance between shapes and the Expanding Polytope Algorithm (EPA) to find
  the penetration depth and contact normal for colliding pairs.

  The convex geom types handled by this function are `SPHERE`, `CAPSULE`, `ELLIPSOID`, `CYLINDER`,
  `BOX`, `MESH`, `HFIELD`.

  To optimize performance, this function dynamically builds and launches a specialized
  kernel for each type of convex collision pair present in the model, avoiding unnecessary
  computations for non-existent pair types.
  """

  def _pair_count(p1: int, p2: int) -> Tuple[int, int]:
    idx = upper_trid_index(len(GeomType), p1, p2)
    return m.geom_pair_type_count[idx], idx

  ncollision = sum(_pair_count(g[0].value, g[1].value)[0] for g in collision_table)
  # no convex collisions, early return

  if ncollision == 0:
    return

  # compute nmaxpolygon and nmaxmeshdeg given the geom pairs for the model
  nboxbox, _ = _pair_count(GeomType.BOX.value, GeomType.BOX.value)
  if (GeomType.BOX, GeomType.BOX) not in collision_table:
    nboxbox = 0
  nboxmesh, _ = _pair_count(GeomType.BOX.value, GeomType.MESH.value)
  nmeshmesh, _ = _pair_count(GeomType.MESH.value, GeomType.MESH.value)

  epa_iterations = 16 if nboxbox == ncollision else m.opt.ccd_iterations

  # set to true to enable multiccd
  use_multiccd = m.opt.disableflags & DisableBit.MULTICCD == 0

  # need at least 4 (square sides) if there's a box collision needing multiccd
  nmaxpolygon = 4 if nboxbox > 0 else 0
  nmaxmeshdeg = 3 if nboxbox > 0 else 0

  # need to allocate more memory if there's meshes
  if use_multiccd and nmeshmesh + nboxmesh > 0:
    minval = 4 if nboxmesh else nmaxpolygon
    nmaxpolygon = max(m.nmaxpolygon, minval)
    nmaxmeshdeg = max(m.nmaxmeshdeg, 3)

  use_split_ccd = _ccd_phase_split_enabled()
  use_mesh_epa_warp = _mesh_epa_warp_cooperative_enabled()

  # Per-pair EPA counts. Split CCD appends two role counts to the same resettable
  # allocation. Two more counters partition the MESH-MESH role queue from
  # opposite ends without another classification scan or launch.
  nccd_size = _CCD_PAIR_TYPE_COUNT
  if use_split_ccd and nboxmesh + nmeshmesh > 0:
    nccd_size += _CCD_ROLE_COUNT + _CCD_COST_BUCKET_COUNT
  nccd = wp.zeros(nccd_size, dtype=int)

  # epa_vert: vertices in EPA polytope
  epa_vert = wp.empty(shape=(d.naccdmax, 10 + 2 * epa_iterations), dtype=wp.vec3)
  # epa_vert_index: vertex indices in EPA polytope
  epa_vert_index = wp.empty(shape=(d.naccdmax, 10 + 2 * epa_iterations), dtype=int)
  # epa_face: faces of polytope represented by three indices
  epa_face = wp.empty(shape=(d.naccdmax, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int)
  # epa_pr: projection of origin on polytope faces
  epa_pr = wp.empty(shape=(d.naccdmax, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3)
  # epa_norm2: epa_pr * epa_pr
  epa_norm2 = wp.empty(shape=(d.naccdmax, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float)
  # epa_horizon: index pair (i j) of edges on horizon
  epa_horizon = wp.empty(shape=(d.naccdmax, MJ_MAX_EPAHORIZON), dtype=int)

  # Contact outputs
  contact_outputs = [
    d.contact.dist,
    d.contact.pos,
    d.contact.frame,
    d.contact.includemargin,
    d.contact.friction,
    d.contact.solref,
    d.contact.solreffriction,
    d.contact.solimp,
    d.contact.dim,
    d.contact.geom,
    d.contact.efc_address,
    d.contact.worldid,
    d.contact.type,
    d.contact.geomcollisionid,
    d.nacon,
  ]

  # Launch heightfield collision kernels (no multiccd args, 72 args total)
  for geom_pair in collision_table:
    g1 = geom_pair[0].value
    g2 = geom_pair[1].value
    count, geomgeomid = _pair_count(g1, g2)
    if (g1 == GeomType.HFIELD or g2 == GeomType.HFIELD) and count:
      wp.launch(
        ccd_hfield_kernel_builder(g1, g2, m.opt.ccd_iterations, epa_iterations, geomgeomid, bool(m.opt.warn_overflow)),
        dim=d.naconmax,
        inputs=[
          m.opt.ccd_tolerance,
          m.geom_type,
          m.geom_condim,
          m.geom_dataid,
          m.geom_priority,
          m.geom_solmix,
          m.geom_solref,
          m.geom_solimp,
          m.geom_size,
          m.geom_rbound,
          m.geom_friction,
          m.geom_margin,
          m.geom_gap,
          m.mesh_vertadr,
          m.mesh_vertnum,
          m.mesh_graphadr,
          m.mesh_vert,
          m.mesh_graph,
          m.mesh_polynum,
          m.mesh_polyadr,
          m.mesh_polynormal,
          m.mesh_polyvertadr,
          m.mesh_polyvertnum,
          m.mesh_polyvert,
          m.mesh_polymapadr,
          m.mesh_polymapnum,
          m.mesh_polymap,
          m.hfield_size,
          m.hfield_nrow,
          m.hfield_ncol,
          m.hfield_adr,
          m.hfield_data,
          m.pair_dim,
          m.pair_solref,
          m.pair_solreffriction,
          m.pair_solimp,
          m.pair_margin,
          m.pair_gap,
          m.pair_friction,
          d.geom_xpos,
          d.geom_xmat,
          d.naconmax,
          d.naccdmax,
          d.ncollision,
          ctx.collision_pair,
          ctx.collision_pairid,
          ctx.collision_worldid,
          epa_vert,
          epa_vert_index,
          epa_face,
          epa_pr,
          epa_norm2,
          epa_horizon,
          nccd,
        ],
        outputs=contact_outputs + [d.overflow],
      )

  # Allocate multiccd arrays only for non-heightfield collisions
  # multiccd_polygon: clipped contact surface
  multiccd_polygon = wp.empty(shape=(d.naccdmax, 2 * nmaxpolygon), dtype=wp.vec3)
  # multiccd_clipped: clipped contact surface (intermediate)
  multiccd_clipped = wp.empty(shape=(d.naccdmax, 2 * nmaxpolygon), dtype=wp.vec3)
  # multiccd_pnormal: plane normal of clipping polygon
  multiccd_pnormal = wp.empty(shape=(d.naccdmax, nmaxpolygon), dtype=wp.vec3)
  # multiccd_pdist: plane distance of clipping polygon
  multiccd_pdist = wp.empty(shape=(d.naccdmax, nmaxpolygon), dtype=float)
  # multiccd_idx1: list of normal index candidates for Geom 1
  multiccd_idx1 = wp.empty(shape=(d.naccdmax, nmaxmeshdeg), dtype=int)
  # multiccd_idx2: list of normal index candidates for Geom 2
  multiccd_idx2 = wp.empty(shape=(d.naccdmax, nmaxmeshdeg), dtype=int)
  # multiccd_n1: list of normal candidates for Geom 1
  multiccd_n1 = wp.empty(shape=(d.naccdmax, nmaxmeshdeg), dtype=wp.vec3)
  # multiccd_n2: list of normal candidates for Geom 1
  multiccd_n2 = wp.empty(shape=(d.naccdmax, nmaxmeshdeg), dtype=wp.vec3)
  # multiccd_endvert: list of edge vertices candidates
  multiccd_endvert = wp.empty(shape=(d.naccdmax, nmaxmeshdeg), dtype=wp.vec3)
  # multiccd_face1: contact face
  multiccd_face1 = wp.empty(shape=(d.naccdmax, nmaxpolygon), dtype=wp.vec3)
  # multiccd_face2: contact face
  multiccd_face2 = wp.empty(shape=(d.naccdmax, nmaxpolygon), dtype=wp.vec3)

  if use_mesh_epa_warp and not use_split_ccd:
    raise ValueError(f"{MESH_EPA_WARP_COOPERATIVE_ENV}=1 requires {CCD_PHASE_SPLIT_ENV}=1")
  if use_mesh_epa_warp and not d.ncollision.device.is_cuda:
    raise ValueError(f"{MESH_EPA_WARP_COOPERATIVE_ENV}=1 requires a CUDA device")
  split_epa_collisionid = None
  split_gjk_result = None
  split_phase_result = None
  split_box_mesh_collisionid = None
  split_mesh_mesh_collisionid = None
  if use_split_ccd and nboxmesh + nmeshmesh > 0:
    _validate_ccd_phase_split_envelope(m, d)
    # Lightweight role queues retain original collision IDs. The final writer still traverses
    # original candidate order, while only penetrating pairs occupy the larger GJK/EPA buffers.
    # Those larger buffers are reused by immediate same-stream role launches.
    split_epa_collisionid = wp.empty(shape=d.naccdmax, dtype=int)
    split_gjk_result = wp.empty(shape=d.naccdmax, dtype=GJKResult)
    split_phase_result = wp.empty(shape=d.naconmax, dtype=CcdSplitPhaseResult)
    split_box_mesh_collisionid = wp.empty(shape=d.naconmax, dtype=int)
    split_mesh_mesh_collisionid = wp.empty(shape=d.naconmax, dtype=int)
    role_queue_k = ccd_role_queue_kernel_builder(
      m.block_dim.convex_ccd,
      m.convex_ccd_launch.min_blocks_per_sm,
      bool(m.opt.warn_overflow),
    )
    role_queue_grid = _ccd_grid_size(
      role_queue_k,
      d.naconmax,
      d.ncollision.device,
      m.block_dim.convex_ccd,
      m.convex_ccd_launch,
    )
    wp.launch(
      role_queue_k,
      dim=role_queue_grid,
      block_dim=m.block_dim.convex_ccd,
      inputs=[
        m.geom_type,
        m.geom_dataid,
        m.mesh_vertnum,
        d.ncollision,
        d.naconmax,
        role_queue_grid,
        m.mesh_ccd_vertex_cost_threshold,
        ctx.collision_pair,
        ctx.collision_worldid,
      ],
      outputs=[d.overflow, nccd, split_box_mesh_collisionid, split_mesh_mesh_collisionid],
    )

  # Launch non-heightfield collision kernels (no hfield args, 78 args total)
  for geom_pair in collision_table:
    g1 = geom_pair[0].value
    g2 = geom_pair[1].value
    count, geomgeomid = _pair_count(g1, g2)
    if g1 != GeomType.HFIELD and g2 != GeomType.HFIELD and count:
      if use_split_ccd and ((g1 == GeomType.BOX and g2 == GeomType.MESH) or (g1 == GeomType.MESH and g2 == GeomType.MESH)):
        split_role_collisionid = split_box_mesh_collisionid if g1 == GeomType.BOX else split_mesh_mesh_collisionid
        use_mesh_epa_warp_role = use_mesh_epa_warp and g1 == GeomType.MESH and g2 == GeomType.MESH
        mesh_role_bucket = _CCD_MESH_ROLE_BUCKET_HEAVY if g1 == GeomType.MESH else _CCD_MESH_ROLE_BUCKET_NONE
        gjk_k, epa_k, contact_k = ccd_split_kernel_builder(
          g1,
          g2,
          m.opt.ccd_iterations,
          epa_iterations,
          use_multiccd,
          geomgeomid,
          m.block_dim.convex_ccd,
          m.convex_ccd_launch.min_blocks_per_sm,
          bool(m.opt.warn_overflow),
          _CCD_PHASE_SPLIT_PRODUCER_MIN_BLOCKS_PER_SM,
          use_mesh_epa_warp_role,
          mesh_role_bucket,
        )
        light_mesh_gjk_k = None
        if g1 == GeomType.MESH:
          light_mesh_gjk_k = ccd_split_kernel_builder(
            g1,
            g2,
            m.opt.ccd_iterations,
            epa_iterations,
            use_multiccd,
            geomgeomid,
            m.block_dim.convex_ccd,
            m.convex_ccd_launch.min_blocks_per_sm,
            bool(m.opt.warn_overflow),
            _CCD_PHASE_SPLIT_PRODUCER_MIN_BLOCKS_PER_SM,
            use_mesh_epa_warp_role,
            _CCD_MESH_ROLE_BUCKET_LIGHT,
          )[0]
        cooperative_epa_k = None
        if use_mesh_epa_warp_role:
          cooperative_epa_k = ccd_mesh_epa_warp_kernel_builder(
            epa_iterations,
            geomgeomid,
            bool(m.opt.warn_overflow),
          )
        ccd_grid = _ccd_grid_size(
          contact_k,
          d.naconmax,
          d.ncollision.device,
          m.block_dim.convex_ccd,
          m.convex_ccd_launch,
        )
        gjk_inputs = [
          m.opt.ccd_tolerance,
          m.geom_dataid,
          m.geom_size,
          m.geom_margin,
          m.geom_gap,
          m.mesh_vertadr,
          m.mesh_vertnum,
          m.mesh_graphadr,
          m.mesh_vert,
          m.mesh_graph,
          m.mesh_polynum,
          m.mesh_polyadr,
          m.mesh_polynormal,
          m.mesh_polyvertadr,
          m.mesh_polyvertnum,
          m.mesh_polyvert,
          m.mesh_polymapadr,
          m.mesh_polymapnum,
          m.mesh_polymap,
          m.pair_margin,
          m.pair_gap,
          d.geom_xpos,
          d.geom_xmat,
          d.naccdmax,
          ccd_grid,
          split_role_collisionid,
          ctx.collision_pair,
          ctx.collision_pairid,
          ctx.collision_worldid,
          nccd,
        ]
        gjk_outputs = [split_epa_collisionid, split_gjk_result, split_phase_result, d.overflow]
        # Static heavy/light kernels keep each warp cost-coherent without
        # carrying a bucket branch through GJK. Same-stream launch order also
        # appends penetrating pairs to the EPA queue heavy-first.
        wp.launch(
          gjk_k,
          dim=ccd_grid,
          block_dim=m.block_dim.convex_ccd,
          inputs=gjk_inputs,
          outputs=gjk_outputs,
        )
        if light_mesh_gjk_k is not None:
          wp.launch(
            light_mesh_gjk_k,
            dim=ccd_grid,
            block_dim=m.block_dim.convex_ccd,
            inputs=gjk_inputs,
            outputs=gjk_outputs,
          )
        epa_launch_dim = ccd_grid
        epa_worker_count = ccd_grid
        epa_cooperative_limit = 0
        if use_mesh_epa_warp_role:
          epa_launch_dim, epa_worker_count = _mesh_epa_subwarp_launch_shape(ccd_grid)
          epa_cooperative_limit = _mesh_epa_cooperative_limit(epa_worker_count)
        epa_inputs_before_stride = [
          m.opt.ccd_tolerance,
          m.geom_dataid,
          m.geom_size,
          m.geom_margin,
          m.geom_gap,
          m.mesh_vertadr,
          m.mesh_vertnum,
          m.mesh_graphadr,
          m.mesh_vert,
          m.mesh_graph,
          m.mesh_polynum,
          m.mesh_polyadr,
          m.mesh_polynormal,
          m.mesh_polyvertadr,
          m.mesh_polyvertnum,
          m.mesh_polyvert,
          m.mesh_polymapadr,
          m.mesh_polymapnum,
          m.mesh_polymap,
          m.pair_margin,
          m.pair_gap,
          d.geom_xpos,
          d.geom_xmat,
          d.naccdmax,
        ]
        epa_inputs_after_stride = [
          ctx.collision_pair,
          ctx.collision_pairid,
          ctx.collision_worldid,
          nccd,
          split_epa_collisionid,
          split_gjk_result,
          epa_vert,
          epa_vert_index,
          epa_face,
          epa_pr,
          epa_norm2,
          epa_horizon,
        ]
        if use_mesh_epa_warp_role:
          # Both launches inspect the same queue length. Exactly one performs
          # work: subwarps handle a one-wave queue, while the original scalar
          # consumer preserves pair-level concurrency for denser queues.
          wp.launch(
            cooperative_epa_k,
            dim=epa_launch_dim,
            block_dim=_MESH_EPA_WARP_BLOCK_DIM,
            inputs=epa_inputs_before_stride + [epa_worker_count, epa_cooperative_limit] + epa_inputs_after_stride,
            outputs=[split_phase_result, d.overflow],
          )
          wp.launch(
            epa_k,
            dim=epa_launch_dim,
            block_dim=_MESH_EPA_WARP_BLOCK_DIM,
            inputs=epa_inputs_before_stride + [epa_launch_dim, epa_cooperative_limit] + epa_inputs_after_stride,
            outputs=[split_phase_result, d.overflow],
          )
        else:
          wp.launch(
            epa_k,
            dim=epa_launch_dim,
            block_dim=m.block_dim.convex_ccd,
            inputs=epa_inputs_before_stride + [epa_worker_count, epa_cooperative_limit] + epa_inputs_after_stride,
            outputs=[split_phase_result, d.overflow],
          )
        wp.launch(
          contact_k,
          dim=ccd_grid,
          block_dim=m.block_dim.convex_ccd,
          inputs=[
            m.geom_type,
            m.geom_condim,
            m.geom_dataid,
            m.geom_priority,
            m.geom_solmix,
            m.geom_solref,
            m.geom_solimp,
            m.geom_size,
            m.geom_friction,
            m.geom_margin,
            m.geom_gap,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_graphadr,
            m.mesh_vert,
            m.mesh_graph,
            m.mesh_polynum,
            m.mesh_polyadr,
            m.mesh_polynormal,
            m.mesh_polyvertadr,
            m.mesh_polyvertnum,
            m.mesh_polyvert,
            m.mesh_polymapadr,
            m.mesh_polymapnum,
            m.mesh_polymap,
            m.pair_dim,
            m.pair_solref,
            m.pair_solreffriction,
            m.pair_solimp,
            m.pair_margin,
            m.pair_gap,
            m.pair_friction,
            d.geom_xpos,
            d.geom_xmat,
            d.naconmax,
            d.ncollision,
            ccd_grid,
            ctx.collision_pair,
            ctx.collision_pairid,
            ctx.collision_worldid,
            split_gjk_result,
            split_phase_result,
            epa_vert,
            epa_vert_index,
            epa_face,
            multiccd_polygon,
            multiccd_clipped,
            multiccd_pnormal,
            multiccd_pdist,
            multiccd_idx1,
            multiccd_idx2,
            multiccd_n1,
            multiccd_n2,
            multiccd_endvert,
            multiccd_face1,
            multiccd_face2,
          ],
          outputs=contact_outputs,
        )
        continue

      ccd_k = ccd_kernel_builder(
        g1,
        g2,
        m.opt.ccd_iterations,
        epa_iterations,
        use_multiccd,
        geomgeomid,
        m.block_dim.convex_ccd,
        m.convex_ccd_launch.min_blocks_per_sm,
        bool(m.opt.warn_overflow),
      )
      ccd_grid = _ccd_grid_size(
        ccd_k,
        d.naconmax,
        d.ncollision.device,
        m.block_dim.convex_ccd,
        m.convex_ccd_launch,
      )
      wp.launch(
        ccd_k,
        dim=ccd_grid,
        block_dim=m.block_dim.convex_ccd,
        inputs=[
          m.opt.ccd_tolerance,
          m.geom_type,
          m.geom_condim,
          m.geom_dataid,
          m.geom_priority,
          m.geom_solmix,
          m.geom_solref,
          m.geom_solimp,
          m.geom_size,
          m.geom_friction,
          m.geom_margin,
          m.geom_gap,
          m.mesh_vertadr,
          m.mesh_vertnum,
          m.mesh_graphadr,
          m.mesh_vert,
          m.mesh_graph,
          m.mesh_polynum,
          m.mesh_polyadr,
          m.mesh_polynormal,
          m.mesh_polyvertadr,
          m.mesh_polyvertnum,
          m.mesh_polyvert,
          m.mesh_polymapadr,
          m.mesh_polymapnum,
          m.mesh_polymap,
          m.pair_dim,
          m.pair_solref,
          m.pair_solreffriction,
          m.pair_solimp,
          m.pair_margin,
          m.pair_gap,
          m.pair_friction,
          d.geom_xpos,
          d.geom_xmat,
          d.naconmax,
          d.naccdmax,
          d.ncollision,
          ccd_grid,
          ctx.collision_pair,
          ctx.collision_pairid,
          ctx.collision_worldid,
          epa_vert,
          epa_vert_index,
          epa_face,
          epa_pr,
          epa_norm2,
          epa_horizon,
          multiccd_polygon,
          multiccd_clipped,
          multiccd_pnormal,
          multiccd_pdist,
          multiccd_idx1,
          multiccd_idx2,
          multiccd_n1,
          multiccd_n2,
          multiccd_endvert,
          multiccd_face1,
          multiccd_face2,
          nccd,
        ],
        outputs=contact_outputs + [d.overflow],
      )
