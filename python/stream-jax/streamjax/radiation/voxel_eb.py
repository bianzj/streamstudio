"""VoxelEB's conditional shortwave, PAR and broadband grey longwave forcing."""
from __future__ import annotations

from operator import index
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from streamjax.core.settings import resolve
from streamjax.geometry.voxel_directions import voxel_dir_rotation
from streamjax.radiation.net import _blackbody_exitance_ve
from streamjax.radiation.voxel_periodic import periodic_solar_segments
from streamjax.radiation.voxel_proxy import proxy_weights
from streamjax.radiation.voxel_transport import match_transport
from streamjax.radiation.voxel_rt import (
    FACE_NORMALS, VoxelIllumination, VoxelOptics, VoxelScene, _angle_from_cosine, _angular_set, _backing_cell,
    _angular_sum, _batched_map, _gpu_headroom, _leaf_phase, _map_receivers, _medium_phase,
    _path, _path_capacity, _ray_batches,
    _prepare, _projection, _receiver_weights, _recollision, _segment_weights, _solar_visibility, _sqrt_nonnegative,
    _surface_brdf, _sweep, _unit, _voxel_state_shape,
)
from streamjax.solve.voxel_node import VoxelRadiation


class VoxelEBOptics(NamedTuple):
    """Per-material shortwave spectrum and grey thermal reflectance/transmittance."""

    shortwave: VoxelOptics
    longwave_reflectance: jnp.ndarray
    longwave_transmittance: jnp.ndarray = 0.0
    par_wavelength_nm: jnp.ndarray | None = None
    longwave_medium_albedo: jnp.ndarray = 0.0


class VoxelEBLight(NamedTuple):
    """Horizontal direct/diffuse energy per VNIR band and downwelling longwave [W m⁻²]."""

    sun_direction: jnp.ndarray
    direct_horizontal: jnp.ndarray
    diffuse_horizontal: jnp.ndarray
    sky_longwave: jnp.ndarray
    medium_air_temperature: jnp.ndarray | None = None


class VoxelEBShortwave(NamedTuple):
    """Radiation on the original grid or the packed scene and face axis."""

    radiation: VoxelRadiation
    sunlit_fraction: jnp.ndarray
    solar_visibility: jnp.ndarray
    emissivity: jnp.ndarray


# 汇集体元网格、材料、太阳可见性、角度积分和热辐射边界。
class _PreparedRadiation(NamedTuple):
    grid: object
    materials: object
    light: object
    wavelength_nm: jnp.ndarray
    angular: tuple[jnp.ndarray, ...]
    solar: jnp.ndarray
    sunlit: jnp.ndarray
    sky_longwave: jnp.ndarray
    emissivity: jnp.ndarray
    thermal_transmittance: jnp.ndarray
    thermal_medium_albedo: jnp.ndarray
    medium_air_temperature: jnp.ndarray | None
    rotation_shift: int | None
    face_id: jnp.ndarray
    index_origin: jnp.ndarray
    leaf_midplanes: jnp.ndarray | None
    exterior_leaf_cells: jnp.ndarray | None
    periodic_traversals: int
    # Static receiver, direction and working-set limits from param.voxel_rt.
    batch_settings: dict | None = None
    exchange_table: object = None
    exchange_receivers: jnp.ndarray | None = None


class _AngularKernels(NamedTuple):
    """Diffuse phase matrices indexed by outgoing gather ray then incoming sky direction."""
    quadrature: jnp.ndarray
    reflection: jnp.ndarray
    transmission: jnp.ndarray
    cosine: jnp.ndarray
    solar_cosine: jnp.ndarray
    solar_reflection: jnp.ndarray
    solar_transmission: jnp.ndarray
    projection: jnp.ndarray


# 预处理短波与长波共用的网格、光学和光照条件。
def _prepare_radiation(scene, optics, light, wavelength_nm, directions, direction_weights, max_steps, s,
                       *, solar_periodic_traversals=0, solar_max_steps=None, transport=None, geometry_only=False):
    p = s.section("param.voxel_rt")
    wave = jnp.atleast_1d(jnp.asarray(wavelength_nm))
    sun, _ = _unit(light.sun_direction)
    if sun.shape != (3,):
        raise ValueError("VoxelEB needs one sun direction per node")
    vn = (wave >= s["param.spectral.first_nm"]) & (wave <= s["param.spectral.last_nm"])
    beam, sky = (jnp.where(vn, jnp.maximum(jnp.asarray(part), 0.0), 0.0)
                 for part in (light.direct_horizontal, light.diffuse_horizontal))
    above_cutoff = sun[1] > p["solar_cosine_min"]
    direct_normal = jnp.where(above_cutoff, beam / jnp.where(above_cutoff, sun[1], 1.0), 0.0)
    sky = sky + jnp.where(above_cutoff, 0.0, beam)
    incoming = VoxelIllumination(sun, direct_normal, sky, sky_longwave_radiance=0.0)
    grid, mat, rt_light, wave = _prepare(scene, optics.shortwave, incoming, wave, s, thermal_emission=False)
    angular = _angular_set(mat, directions, direction_weights, p, s)
    face_id = jnp.broadcast_to(0 if scene.face_id is None else scene.face_id, grid.shape).ravel()
    physical = _backing_cell(grid, jnp.arange(grid.active.size))
    if scene.face_states is not None:
        face_id = jnp.concatenate((face_id, jnp.tile(jnp.arange(1, 6), scene.face_states.cells.size)))
    index_origin = jnp.zeros(3,dtype=jnp.int32) if scene.voxel_index_origin is None else scene.voxel_index_origin
    solar_grid = grid
    side, use_side = None, None
    if scene.face_id is not None or scene.building is not None or scene.face_states is not None:
        cell = jnp.stack(jnp.unravel_index(physical, grid.shape),axis=-1)
        centre = grid.origin+(cell+0.5)*grid.spacing
        face = jnp.asarray(FACE_NORMALS, dtype=grid.lad.dtype)
        facet_origin = centre + .5*grid.spacing*face[jnp.clip(face_id,0,5)]
        if scene.face_id is not None or scene.face_states is not None:
            grid = grid._replace(receivers=facet_origin)
        if scene.building is not None:
            centre_building = jnp.broadcast_to(scene.building,grid.shape).ravel()[physical] & (face_id==0)
            has_normal = (False if scene.normal is None else
                          jnp.sum(jnp.broadcast_to(scene.normal,(*grid.shape,3))**2,axis=-1).ravel()[physical]>.25)
            top = centre + .5*grid.spacing*jnp.array([0.,1.,0.])
            # grid.normal falls back to +y. For a valid stored normal the
            # signed ray from cell centre intersects the oriented cube face.
            distance = .5/jnp.max(jnp.abs(grid.normal)/grid.spacing,axis=-1)
            oriented = centre+distance[:,None]*grid.normal
            solar_origin = jnp.where(centre_building[:,None],jnp.where(jnp.asarray(has_normal)[...,None],
                                     oriented,top),grid.receivers)
            x_side = jnp.abs(sun[0])>=jnp.abs(sun[2])
            offset = jnp.array([jnp.where(x_side,jnp.sign(sun[0]),0.),0.,
                                jnp.where(x_side,0.,jnp.sign(sun[2]))])
            side = centre+.5*grid.spacing*offset
            use_side = centre_building & ~jnp.asarray(has_normal) & ((sun[0]**2+sun[2]**2)>1.e-8)
            solar_grid = grid._replace(receivers=solar_origin)
        else:
            solar_grid = grid
    midplanes = (None if scene.leaf_midplanes is None else
                 jnp.broadcast_to(scene.leaf_midplanes, grid.shape).ravel()[physical])
    if solar_max_steps is None:
        solar_max_steps = max(sum(grid.shape), max_steps or 0)
        if solar_periodic_traversals:
            # Upward rays are traced only for mu > 0.01. Bound the metric
            # path to the scene top for callers without static project angles.
            solar_max_steps = max(solar_max_steps, 145 * (grid.shape[1] + 2))
    if geometry_only:
        # A reusable diffuse plan has no solar direction. Actual solves always trace their own beam.
        solar = jnp.zeros_like(grid.lad)
    else:
        solar = _solar_visibility(solar_grid, mat, rt_light, solar_max_steps, s, side_origins=side, use_side=use_side,
                                  cutoff=s["param.voxel_eb_radiation.solar_transmittance_cutoff"],
                                  periodic_traversals=solar_periodic_traversals, leaf_midplanes=midplanes)
    faces_sun = ~grid.opaque | ((grid.normal @ rt_light.sun) > 0.0)
    if grid.first_face is not None:
        # The generated face's visibility is exported independently of its
        # incidence. Direct absorption still uses max(dot(normal, sun), 0).
        faces_sun |= jnp.arange(grid.active.size) >= grid.first_face.size
    sunlit = jnp.where(faces_sun, solar, 0.0)

    # 先按材料广播参数，再按材料编号映射到网格。
    def per_material(value):
        return jnp.broadcast_to(jnp.asarray(value, dtype=mat.rho.dtype), (mat.rho.shape[0],))[grid.material_id]

    reflectance = jnp.clip(per_material(optics.longwave_reflectance), 0.0, 1.0)
    transmittance = jnp.clip(per_material(optics.longwave_transmittance), 0.0, 1.0 - reflectance)
    emissivity = jnp.where(grid.active, 1.0 - reflectance - transmittance, 0.0)
    albedo = jnp.clip(per_material(optics.longwave_medium_albedo), 0.0, 1.0)
    sky_longwave = jnp.asarray(light.sky_longwave, dtype=mat.rho.dtype)
    if sky_longwave.ndim:
        raise ValueError("VoxelEB downwelling longwave must be one horizontal flux per node")
    air = light.medium_air_temperature
    if air is not None:
        air = jnp.broadcast_to(jnp.asarray(air, dtype=mat.rho.dtype), grid.shape).ravel()[physical]
    plan = match_transport(transport, scene, optics, wavelength_nm, directions, direction_weights, max_steps, s,
                           solar_periodic_traversals)
    if plan is not None:
        grid = grid._replace(diffuse_paths=plan.paths)
    return _PreparedRadiation(grid, mat, rt_light, wave, angular, solar, sunlit, jnp.maximum(sky_longwave, 0.0),
                              emissivity, transmittance, albedo, air, scene.diffuse_rotation_shift, face_id, index_origin,
                              midplanes, scene.exterior_leaf_cells, solar_periodic_traversals,
                              {key: p[key] for key in ("map_batch", "map_batch_bytes", "direction_batch") if key in p},
                              None if plan is None else plan.longwave, None if plan is None else plan.receivers)


# 按夹角余弦计算球形叶分布反射核并限制非负。
def _spherical_leaf_reflection(cosine):
    c = jnp.clip(cosine, -1.0, 1.0)
    return jnp.maximum(_sqrt_nonnegative(1.0 - c**2) + (jnp.pi - _angle_from_cosine(c)) * c, 0.0)


# 预计算离散方向间及太阳方向的散射核。
def _angular_kernels(prepared, p, s):
    mat, sun = prepared.materials, prepared.light.sun
    direction, weights, projections = prepared.angular
    total = jnp.sum(weights)
    quadrature = weights / jnp.where(total > 0.0, total, 1.0)
    cosine = direction @ direction.T

    # 用求积权重归一化相函数，零积分不作除法。
    def normalize_diffuse(phase):
        integral = quadrature @ phase
        return phase * quadrature[None, :] / jnp.where(integral > 0.0, integral, 1.0)

    # Column i points from the illuminated cell toward the incident source.
    # Row o gathers that cell looking along direction[o], so its outgoing
    # propagation vector is -direction[o]. No antipodal index is required.
    reflected = normalize_diffuse(_spherical_leaf_reflection(-cosine))
    transmitted = normalize_diffuse(_spherical_leaf_reflection(cosine))
    solar_cosine = direction @ sun
    g_r, g_t = jax.vmap(lambda ray: _leaf_phase(mat, sun, ray, s))(direction)
    g_r, g_t = jnp.maximum(g_r, 0.0), jnp.maximum(g_t, 0.0)
    # Normalize the two lobes independently. An antipodal set gives both
    # their native common integral; custom quadrature can differ.
    integral_r, integral_t = quadrature @ g_r, quadrature @ g_t
    floor = p["hotspot_extinction_min"]
    projection = jnp.maximum(projections, floor)
    proj_sun = _projection(mat, sun, s)
    lidf = False if mat.lidf is None else (True if mat.lidf_valid is None else mat.lidf_valid)
    ratio = jnp.where(jnp.asarray(lidf), proj_sun / projection, 1.0)
    solar_reflection = ratio * g_r / jnp.where(integral_r > 0.0, 4.0 * jnp.pi * integral_r, 1.0)
    solar_transmission = ratio * g_t / jnp.where(integral_t > 0.0, 4.0 * jnp.pi * integral_t, 1.0)
    solar_reflection = jnp.where(total > 0.0, solar_reflection, 0.0)
    solar_transmission = jnp.where(total > 0.0, solar_transmission, 0.0)
    return _AngularKernels(quadrature, reflected, transmitted, cosine, solar_cosine, solar_reflection,
                           solar_transmission, projection)


# 在定向表面模型与朗伯近似之间切换。
def _surface_scattering(mat, material, normal, directions, weights, incoming, beam, sun, p):
    rho = mat.rho[material]
    cosine_in = jnp.maximum(directions @ normal, 0.0)
    cosine_sun = jnp.maximum(normal @ sun, 0.0)
    incoming_weighted = 4.0 * (weights * cosine_in)[:, None] * incoming
    beam = beam * cosine_sun / jnp.pi
    emitted = rho * (jnp.sum(incoming_weighted, axis=0) + beam)
    visible = (directions @ normal) < 0.0
    lambert = jnp.where(visible[:, None], emitted[None, :], 0.0)
    if mat.surface is None:
        return lambert

    surface = jax.tree.map(lambda value: value[material], mat.surface)
    directional = (surface.water_model == 2) | ((surface.water_model == 0) & (surface.angular_strength > 0.0))

    # 遍历方向及可见性，按需重算以节省求导内存。
    def evaluate(_):
        count = directions.shape[0]
        normals = jnp.broadcast_to(normal, (count, 3))
        bands = jnp.broadcast_to(rho, incoming.shape)
        surface_rows = jax.tree.map(lambda value: jnp.broadcast_to(value, (count,)), surface)
        surface_beam = jax.tree.map(lambda value: value[None], surface)

        # 仅正面方向计算反射源，背面返回零。
        def reflect(sample):
            direction, front = sample

            # 合并加权散射入射与直射光束的反射贡献。
            def facet_source(_):
                diffuse_weight = _surface_brdf(surface_rows, bands, normals, directions, -direction, p)
                direct_weight = _surface_brdf(surface_beam, rho[None, :], normal[None, :], sun, -direction, p)[0]
                return jnp.sum(diffuse_weight * incoming_weighted, axis=0) + direct_weight * beam

            return lax.cond(front, facet_source, lambda _: jnp.zeros_like(rho), None)

        return lax.map(jax.checkpoint(reflect), (directions, visible))

    return lax.cond(directional, evaluate, lambda _: lambert, None)


# 按接收单元分批计算下一阶定向源。
def _directional_source(prepared, previous, kernels, first_order, p):
    grid, mat, light = prepared.grid, prepared.materials, prepared.light
    directions, _, _ = prepared.angular
    weights = kernels.quadrature
    zero = jnp.zeros(previous.shape[1:], dtype=previous.dtype)

    # 非活动单元不产生散射。
    def scatter(sample):
        cell, incoming = sample
        material = grid.material_id[cell]
        beam = jnp.where(first_order, prepared.sunlit[cell] * light.direct, 0.0)

        # 区分实体表面与可透射的体积单元。
        def active(_):
            # 体积单元按介质或叶群选择散射模型。
            def volume(_):
                # 将叶群散射与太阳光束的方向贡献相加。
                def foliage(_):
                    rho, tau = mat.rho[material], mat.tau[material]
                    projection = kernels.projection[:, material, None]
                    weighted_incoming = incoming * projection
                    diffuse = (rho * (kernels.reflection @ weighted_incoming)
                               + tau * (kernels.transmission @ weighted_incoming)) / projection
                    direct = rho * kernels.solar_reflection[:, material, None] + tau * kernels.solar_transmission[:, material, None]
                    return diffuse + beam * direct

                # 按介质单次散射反照率缩放漫射和太阳相函数项。
                def medium(_):
                    g = mat.g[material]
                    phase = _medium_phase(kernels.cosine, g, p)
                    total = weights @ phase
                    diffuse = (phase * weights[None, :] / jnp.where(total > 0.0, total, 1.0)) @ incoming
                    solar_phase = _medium_phase(kernels.solar_cosine, g, p)
                    solar_total = weights @ solar_phase
                    solar_phase = jnp.where(solar_total > 0.0, solar_phase / jnp.where(
                        solar_total > 0.0, 4.0 * jnp.pi * solar_total, 1.0), 0.0)
                    return mat.medium_albedo[material] * (diffuse + solar_phase[:, None] * beam)

                return lax.cond(grid.medium[cell], medium, foliage, None)

            # 用单元法线及表面材料计算定向散射。
            def solid(_):
                return _surface_scattering(mat, material, grid.normal[cell], directions, weights, incoming, beam, light.sun, p)

            return lax.cond(grid.opaque[cell], solid, volume, None)

        return lax.cond(grid.active[cell], active, lambda _: zero, None)

    return _map_receivers(scatter, grid, previous, prepared.batch_settings, 1, previous.shape[-1] * previous.shape[1])


def _hit_surface_source(prepared, cell, normal, direction, incident, first_order, params):
    """Integrate the BRDF at a geometrical hit, including a near-boundary lookup into another cell."""
    directions, weights, _ = prepared.angular
    material = prepared.grid.material_id[cell]
    incoming = incident[cell]
    cosine = jnp.maximum(directions @ normal, 0.)
    irradiance = ((4. * weights / jnp.sum(weights)) * cosine)[:, None] * incoming
    beam = (jnp.where(first_order, prepared.solar[cell], 0.) *
            jnp.maximum(normal @ prepared.light.sun, 0.) * prepared.light.direct / jnp.pi)
    materials = prepared.materials
    rho = materials.rho[material]
    if materials.surface is None:
        return rho * (jnp.sum(irradiance, axis=0) + beam)
    surface = jax.tree.map(lambda v: v[material], materials.surface)
    rows = jax.tree.map(lambda v: jnp.broadcast_to(v, (directions.shape[0],)), surface)
    emissive_direction = -direction
    diffuse = _surface_brdf(rows, jnp.broadcast_to(rho, incoming.shape), jnp.broadcast_to(normal, directions.shape),
                            directions, emissive_direction, params)
    direct = _surface_brdf(jax.tree.map(lambda v: v[None], surface), rho[None], normal[None],
                           prepared.light.sun, emissive_direction, params)[0]
    return jnp.sum(diffuse * irradiance, axis=0) + direct * beam


# 由网格和周期重复限制确定路径容量。
def _transport_steps(prepared, max_steps):
    if prepared.periodic_traversals and max_steps is None:
        return sum(prepared.grid.shape) * (1 + prepared.periodic_traversals)
    return _path_capacity(prepared.grid, max_steps, prepared.periodic_traversals)


def _transport_path(prepared, receiver, origin, direction, projection, max_steps, angle_index=None):
    """Trace one gather ray in metres, returning state indices and dimensionless segment optical depth."""
    grid = prepared.grid
    if not prepared.periodic_traversals:
        return _path(grid, origin, direction, projection, receiver, max_steps, angle_index=angle_index)
    capacity = _transport_steps(prepared, max_steps)
    track, cells, material, solid, depth = _path(grid, origin, direction, projection, -1, capacity,
                                               periodic_axes=(True, False, True))
    if not cells.size:
        return track, cells, material, solid, depth
    track, solid, depth = periodic_solar_segments(
        grid, origin, direction, _backing_cell(grid, receiver), track, _backing_cell(grid, cells), solid, depth,
        prepared.leaf_midplanes, prepared.periodic_traversals, return_track=True)
    return track, cells, material, solid, depth


def _directional_transport(prepared, max_steps, sources=None, *, surface_incident=None, first_order=False, params=None):
    """Return per-state angular fields and receiver-weighted means; spectral sources have bands last."""
    grid = prepared.grid
    directions, _, projections = prepared.angular
    angles = jnp.arange(directions.shape[0])
    sky = sources is None
    zero = jnp.zeros(() if sky else sources.shape[-1:], dtype=grid.lad.dtype)
    empty = jnp.broadcast_to(zero, (directions.shape[0], *zero.shape))

    # 只为活动接收体元积分，其他返回空贡献。
    def receive(sample):
        receiver, origin = sample

        # 同时返回逐向辐亮度与求积加权值。
        def integrate(_):
            weights = _receiver_weights(grid, receiver, prepared.angular)

            # 跳过积分权重为零的方向。
            def trace(ray):
                angle, direction, projection, weight = ray

                # 按体积与表面权重收集路径上的定向源。
                def incoming(_):
                    track, cells, _, solid, depth = _transport_path(prepared, receiver, origin, direction, projection,
                                                                   max_steps, angle)
                    if (prepared.leaf_midplanes is not None or grid.first_face is not None) and cells.size:
                        weights = proxy_weights(prepared, receiver, origin, direction, track, cells, depth, skip_own=True)
                        if sky:
                            return _sky_escape(direction, track, weights.escape)
                        surface_total = jnp.sum(weights.surface)
                        surface_id = weights.surface_id[jnp.argmax(weights.surface)]
                        normal = weights.surface_normal
                        terminal = sources[surface_id, angle]
                        if surface_incident is not None:
                            # Native surfaceSource uses the intersection normal,
                            # including at a leaf proxy within .05 of a solid.
                            def hit_source(_):
                                return _hit_surface_source(prepared, surface_id, normal, direction, surface_incident,
                                                           first_order, params)
                            needs_normal = (surface_total > 0.) & (jnp.sum(normal*grid.normal[surface_id]) < .99999)
                            terminal = lax.cond(needs_normal, hit_source, lambda _: terminal, None)
                        return (weights.volume @ sources[weights.volume_id, angle]
                                + surface_total*terminal
                                + weights.tail @ sources[cells, angle])
                    volume, surface, escape, _, _ = _segment_weights(depth, solid)
                    if sky:
                        return _sky_escape(direction, track, escape)
                    # sources[:, angle] propagates antiparallel to this gather ray.
                    return (volume + surface) @ sources[cells, angle]

                if prepared.leaf_midplanes is not None or grid.first_face is not None:
                    # A later ray can address this state with a different
                    # intersection normal. Its BRDF needs both hemispheres.
                    return incoming(None)
                return lax.cond(weight > 0.0, incoming, lambda _: zero, None)

            radiance = lax.map(jax.checkpoint(trace), (angles, directions, projections, weights))
            return radiance, weights @ radiance

        return lax.cond(grid.active[receiver], integrate, lambda _: (empty, zero), None)

    steps = _transport_steps(prepared, max_steps)
    bands = 1 if sky else sources.shape[-1]
    scalar = grid.lad.dtype.itemsize
    # trace is sequential over directions, with a rematerialized path. Only
    # angular outputs/weights persist; do not charge every ray's scratch at once.
    retained = directions.shape[0] * (bands + 1) * scalar
    return _map_receivers(receive, grid, grid.receivers, prepared.batch_settings, steps, bands, retained_bytes=retained)


# 迭代散射阶数，返回累计平均入射。
def _directional_incident(prepared, sky_fields, orders, max_steps, kernels, gain, p):
    directional_gap, average_gap = sky_fields
    sky = prepared.light.sky
    previous = directional_gap[..., None] * sky
    mean = average_gap[:, None] * sky

    # 推进一阶散射并按末阶系数加入累计量。
    def scatter(i, carry):
        incident, cumulative = carry
        source = _directional_source(prepared, incident, kernels, i == 0, p)
        scattered, mean_scattered = _directional_transport(prepared, max_steps, source, surface_incident=incident,
                                                          first_order=i == 0, params=p)
        final = jnp.where(i == orders - 1, gain, 1.0)
        return scattered, cumulative + final * mean_scattered

    return lax.fori_loop(0, orders, jax.checkpoint(scatter), (previous, mean))[1]


# 将一个光谱包内的直散辐射和光子量归并至状态网格。
def _shortwave_packet(prepared, effective, sky_gap, orders, max_steps, p, control, s, kernels=None):
    grid, mat, light = prepared.grid, prepared.materials, prepared.light
    material = grid.material_id
    cells = jnp.arange(material.size)
    w = mat.rho[material] + mat.tau[material]
    medium = grid.medium[:, None]
    medium_absorptivity = (-jnp.expm1(-grid.medium_extinction * grid.spacing[1]))[:, None] * (
        1.0 - mat.medium_albedo[material])
    absorptivity = jnp.where(medium, medium_absorptivity, 1.0 - w)
    gain = 1.0 if grid.canopy_lai is None else 1.0 + _recollision(grid, cells, w, p)
    if kernels is not None:
        incident = _directional_incident(prepared, sky_gap, orders, max_steps, kernels, gain, p)
    else:
        incident = sky_gap[:, None] * light.sky
    if orders and kernels is None:
        sky = incident
        no_sky = light._replace(sky=jnp.zeros_like(light.sky))
        # The primary trace adds beam sources to the reflected incident field.
        # Seed it with uncollided sky instead of tracing identical paths twice.
        first = _sweep(grid, mat, no_sky, prepared.sunlit, sky, prepared.angular, max_steps, p, s, primary=True)
        incident = sky + (first * gain if orders == 1 else first)

        # 保留本阶结果，仅在末阶累计时应用增益。
        def update(i, carry):
            previous, cumulative = carry
            current = _sweep(grid, mat, light, prepared.sunlit, previous, prepared.angular, max_steps, p, s,
                             primary=False)
            return current, cumulative + current * jnp.where(i == orders - 1, gain, 1.0)

        if orders > 1:
            incident = lax.fori_loop(1, orders, update, (first, incident))[1]

    receiver_area_factor = jnp.where(grid.opaque, jnp.pi, 2.0 * jnp.pi)
    diffuse = absorptivity * incident * receiver_area_factor[:, None]

    # A direct term is conditional on the cell or leaf patch being lit. The
    # separate area fraction drives thermal-state transfer and scene averages.
    sun_y = jnp.maximum(light.sun[1], 0.0)
    low_sun_factor = sun_y / jnp.maximum(sun_y, control["beam_projection_cosine_min"])
    leaf_projection = _projection(mat, light.sun, s)[material] * low_sun_factor
    solid_incidence = jnp.maximum(grid.normal @ light.sun, 0.0)
    projection = jnp.where(grid.opaque, solid_incidence,
                           jnp.where(grid.medium, prepared.solar * low_sun_factor, leaf_projection))
    direct = absorptivity * light.direct * projection[:, None]
    direct, diffuse = (jnp.where(grid.active[:, None], value, 0.0) for value in (direct, diffuse))

    wave = prepared.wavelength_nm
    in_par = (wave >= s["param.spectral.par_first_nm"]) & (wave <= s["param.spectral.par_last_nm"])
    photon = jnp.where(in_par, effective[material] / s["const.photon_divisor"], 0.0)

    state_shape = _voxel_state_shape(grid)

    # 沿谱轴求和并还原为状态形状。
    def integrate(value):
        return jnp.sum(value, axis=-1).reshape(state_shape)

    zero = jnp.zeros(state_shape, dtype=mat.rho.dtype)
    return VoxelRadiation(integrate(diffuse), integrate(direct), zero, zero,
                          integrate(diffuse * photon), integrate(direct * photon))


# 判断定向传输是否启用并限制分包宽度。
def _directional_plan(prepared, closure, width, orders, control):
    mode = control["shortwave_scattering_closure"] if closure is None else closure
    if mode not in ("auto", "scalar", "directional"):
        raise ValueError("VoxelEB scattering_closure must be 'auto', 'scalar' or 'directional'")
    if not orders or mode == "scalar":
        return False, width
    budget = index(control["directional_working_bytes"])
    n_angles = prepared.angular[0].shape[0]
    dtype_size = prepared.materials.rho.dtype.itemsize
    angle_field_bytes = prepared.grid.material_id.size * n_angles * dtype_size
    kernel_bytes = n_angles * (4 * n_angles + 3 * prepared.materials.rho.shape[0]) * dtype_size
    # One static gap field plus the incoming, source and propagated angular
    # fields and an extra field allowance during the packet sweep.
    fixed_bytes = angle_field_bytes + kernel_bytes
    maximum_width = (budget - fixed_bytes) // (4 * angle_field_bytes)
    if maximum_width < 1:
        if mode == "directional":
            raise ValueError("VoxelEB directional working budget cannot hold one band on this grid; "
                             "increase directional_working_bytes or choose scalar scattering")
        return False, width
    return True, min(width, maximum_width)


# 仅未截断的上行路径可以接收天空贡献。
def _sky_escape(direction, track, escape):
    return jnp.where((direction[1] > 0.0) & ~track.truncated, escape, 0.0)


def _uncollided_proxy_sky(prepared, receiver, origin, direction, track, cells, solid, depth):
    """Uncollided sky uses the same intersection geometry at every scattering order."""
    escape = (proxy_weights(prepared, receiver, origin, direction, track, cells, depth, skip_own=True).escape
              if cells.size else 1.0)
    return _sky_escape(direction, track, escape)


# 整合各谱包辐射与太阳可见性、日照份额。
def _shortwave(prepared, optics, scattering_orders, max_steps, s, packet_size=None, *, scattering_closure=None):
    grid, mat, light, wave = prepared.grid, prepared.materials, prepared.light, prepared.wavelength_nm
    p = s.section("param.voxel_rt")
    control = s.section("param.voxel_eb_radiation")
    orders = index(control["shortwave_scattering_orders"] if scattering_orders is None else scattering_orders)
    width = index(control["shortwave_packet_size"] if packet_size is None else packet_size)
    if orders < 0 or width < 1:
        raise ValueError("VoxelEB needs nonnegative scattering orders and a positive spectral packet size")
    width = min(width, wave.size)
    directional, width = _directional_plan(prepared, scattering_closure, width, orders, control)
    packets = (wave.size + width - 1) // width
    effective = wave if optics.par_wavelength_nm is None else jnp.asarray(optics.par_wavelength_nm, dtype=wave.dtype)
    effective = jnp.broadcast_to(effective, mat.rho.shape)
    state_shape = _voxel_state_shape(grid)
    empty = VoxelRadiation(*(jnp.zeros(state_shape, dtype=mat.rho.dtype) for _ in VoxelRadiation._fields))

    # 逐包推进短波传输，按需重算中间量。
    def transport(_):
        if directional:
            kernels = _angular_kernels(prepared, p, s)
            sky_gap = _directional_transport(prepared, max_steps)
        else:
            kernels = None

            # 依据传播方向和截断标记筛选天空逃逸量。
            def escape_to_sky(receiver, origin, direction, track, cells, solid, depth):
                if prepared.leaf_midplanes is not None or grid.first_face is not None:
                    return _uncollided_proxy_sky(prepared, receiver, origin, direction, track, cells, solid, depth)
                _, _, escape, _, _ = _segment_weights(depth, solid)
                return _sky_escape(direction, track, escape)

            sky_gap = _angular_query(prepared, max_steps, escape_to_sky)

        # 按树结构逐字段累加谱包结果。
        def add_packet(period, total):
            indices = period * width + jnp.arange(width)
            active = indices < wave.size
            indices = jnp.minimum(indices, wave.size - 1)
            packet_wave = wave[indices]
            spectral = mat._replace(rho=mat.rho[:, indices], tau=mat.tau[:, indices],
                                    medium_albedo=mat.medium_albedo[:, indices])
            packet_light = light._replace(direct=jnp.where(active, light.direct[indices], 0.0),
                                          sky=jnp.where(active, light.sky[indices], 0.0),
                                          reference=light.reference[indices], thermal=light.thermal[indices])
            packet = prepared._replace(materials=spectral, light=packet_light, wavelength_nm=packet_wave)
            result = _shortwave_packet(packet, effective[:, indices], sky_gap, orders, max_steps, p, control, s,
                                       kernels)
            return jax.tree.map(lambda a, b: a + b, total, result)

        return lax.fori_loop(0, packets, jax.checkpoint(add_packet), empty)

    night = (light.sun[1] <= 0.0) & (jnp.sum(light.reference) <= control["shortwave_floor"])
    radiation = lax.cond(night, lambda _: empty, transport, None)
    return VoxelEBShortwave(radiation, prepared.sunlit.reshape(state_shape), prepared.solar.reshape(state_shape),
                            prepared.emissivity.reshape(state_shape))


# 取接收体的方向、投影与归一化权重。
def _receiver_angles(prepared, receiver, rotation_settings):
    grid = prepared.grid
    angular = prepared.angular
    if rotation_settings is not None and prepared.rotation_shift is not None:
        cell = jnp.stack(jnp.unravel_index(_backing_cell(grid, receiver), grid.shape)) + prepared.index_origin
        rotation = voxel_dir_rotation(cell, prepared.face_id[receiver], prepared.rotation_shift, grid.lad.dtype)
        rotated = angular[0] @ rotation.T
        projected = jax.vmap(lambda d: _projection(prepared.materials, d, rotation_settings))(rotated)
        angular = rotated, angular[1], projected
    return angular[0], angular[2], _receiver_weights(grid, receiver, angular)


# 结合路径长度和元素字节数计算角度分批方案。
def _angular_batches(prepared, max_steps, receivers, retained_bytes=0):
    grid = prepared.grid
    selected = grid.receiver_indices if receivers is None else receivers
    count = grid.material_id.size if selected is None else selected.size
    complex_geometry = (grid.hex_lod is not None or grid.hex_medium is not None or
                        prepared.exterior_leaf_cells is not None or bool(prepared.periodic_traversals))
    return _ray_batches(prepared.batch_settings, count, _transport_steps(prepared, max_steps), 1,
                        grid.lad.dtype.itemsize, prepared.angular[0].shape[0], retained_bytes=retained_bytes,
                        complex_geometry=complex_geometry)


# 分批遍历指定单元及其接收位置。
def _angular_query(prepared, max_steps, source, rotation_settings=None, receivers=None):
    grid = prepared.grid
    zero = jnp.zeros((), dtype=grid.lad.dtype)
    batch, width = _angular_batches(prepared, max_steps, receivers)

    # 跳过不活动的接收单元。
    def receive(sample):
        receiver, origin = sample

        # 按给定分批宽度累加角度贡献。
        def integrate(_):
            samples = (jnp.arange(prepared.angular[0].shape[0]), *_receiver_angles(prepared, receiver, rotation_settings))

            # 只有权重为正时才追踪射线路径。
            def contribution(direction_sample):
                angle, direction, projection, weight = direction_sample

                # 将路径源项乘以当前方向的积分权重。
                def transport(_):
                    track, cells, _, solid, depth = _transport_path(prepared, receiver, origin, direction, projection,
                                                                   max_steps, angle)
                    return weight * source(receiver, origin, direction, track, cells, solid, depth)

                return lax.cond(weight > 0.0, transport, lambda _: zero, None)

            return _angular_sum(contribution, samples, zero, width)

        return lax.cond(grid.active[receiver], integrate, lambda _: zero, None)

    steps = _transport_steps(prepared, max_steps)
    if receivers is None:
        return _map_receivers(receive, grid, grid.receivers, prepared.batch_settings, steps, 1, batch=batch)
    cells = jnp.clip(receivers, 0, grid.material_id.size - 1)
    return _batched_map(jax.checkpoint(receive), (cells, grid.receivers[cells]), batch)


class _LongwaveRay(NamedTuple):
    """Temperature-independent coefficients; leading axes are receiver and direction."""
    cells: jnp.ndarray
    volume: jnp.ndarray
    surface: jnp.ndarray
    sky: jnp.ndarray
    surface_cells: jnp.ndarray | None = None
    last_leaf: jnp.ndarray | None = None
    tail: jnp.ndarray | None = None
    overflow: jnp.ndarray | None = None


def _pack_proxy_events(w, capacity):
    """Pack in flight order, retaining zero-extinction events with nonzero derivatives."""
    support = w.volume_support
    rank = jnp.cumsum(support, dtype=jnp.int32)
    slot = jnp.where(support, rank - 1, capacity)
    indices = jnp.zeros(capacity, jnp.int32).at[slot].set(jnp.arange(slot.size, dtype=jnp.int32), mode='drop')
    volume = jnp.where(jnp.arange(capacity) < rank[-1], w.volume[indices], 0.)
    # proxy_weights terminates after the first surface, including internal walls.
    first = jnp.argmax(w.surface, keepdims=True)
    return w.volume_id[indices], volume, w.surface_id[first], w.surface[first], rank[-1] > capacity


# 保存路径单元、体积和表面权重及天空逃逸量。
def _longwave_ray(prepared, receiver, origin, direction, track, cells, solid, depth, capacity=0):
    grid = prepared.grid
    if cells.size and (prepared.leaf_midplanes is not None or grid.first_face is not None):
        w = proxy_weights(prepared, receiver, origin, direction, track, cells, depth, skip_own=False)
        ids, volume, surfaces, surface, overflow = (w.volume_id, w.volume, w.surface_id, w.surface, None)
        if capacity:
            ids, volume, surfaces, surface, overflow = _pack_proxy_events(w, capacity)
        return _LongwaveRay(ids, volume, surface, jnp.where(direction[1] > 0., w.escape, 0.),
                            surfaces, w.last_leaf, jnp.sum(w.tail), overflow)
    volume, surface, escape, _, _ = _segment_weights(depth, solid)
    return _LongwaveRay(cells, volume, surface, _sky_escape(direction, track, escape))


# 用缓存权重聚合本次温度对应的体积、表面和天空辐射。
def _apply_longwave_ray(prepared, ray, volume_exitance, solid_exitance):
    grid = prepared.grid
    boundary = ray.sky * prepared.sky_longwave
    if ray.surface_cells is None:
        return jnp.sum(ray.volume * volume_exitance[ray.cells] + ray.surface * solid_exitance[ray.cells], axis=-1) + boundary
    # OBJ planes attribute the last flight to the last leaf, not to the last DDA cell.
    last = ray.last_leaf
    last_source = jnp.where(~grid.opaque[last] & ~grid.medium[last], volume_exitance[last], 0.)
    return (jnp.vecdot(ray.volume, volume_exitance[ray.cells])
            + jnp.vecdot(ray.surface, solid_exitance[ray.surface_cells]) + ray.tail * last_source + boundary)


# 按可用内存的八分之一分配缓存预算，另设上限与缺省值。
def _longwave_budget(s):
    budget = int(s.get('param.voxel_eb_radiation.longwave_cache_bytes', -1))
    if budget >= 0:
        return budget
    headroom = _gpu_headroom()
    return 256 << 20 if headroom is None else min(8 << 30, headroom // 8)


def _longwave_cache(prepared, max_steps, s, receivers=None, *, budget_limit=None):
    """Build a bounded ray table once per solve, never across changes to geometry or LAD.

    Cache only transport, not sky flux, sunlit fractions or temperatures. The
    coefficients stay in the JAX graph so extinction derivatives are retained.
    """
    budget = _longwave_budget(s)
    if budget_limit is not None:
        budget = min(budget, budget_limit)
    grid = prepared.grid
    count = grid.material_id.size if receivers is None else receivers.size
    angles = prepared.angular[0].shape[0]
    steps = _transport_steps(prepared, max_steps)
    proxy = prepared.leaf_midplanes is not None or grid.first_face is not None
    # Four candidate events per proxy segment, plus a possible exterior hit.
    # Allow 64-bit indices when x64 is enabled, including the last-leaf ID.
    scalar = grid.lad.dtype.itemsize
    integer = 8 if jax.config.x64_enabled else 4
    per_ray = (steps * (integer + 2 * scalar) + 2 * scalar if not proxy else
               (4 * steps + 1) * (2 * integer + 2 * scalar) + integer + 3 * scalar)
    capacity = 0
    if proxy and steps > 0 and s.get('param.voxel_eb_radiation.longwave_compact', True):
        capacity = steps
        per_ray = (capacity + 1) * (integer + scalar) + integer + 3 * scalar + 1
    if not count or steps <= 0 or count * angles * per_ray > budget:
        return None
    cells = jnp.arange(count) if receivers is None else jnp.clip(receivers, 0, grid.material_id.size - 1)
    batch, width = _angular_batches(prepared, max_steps, cells, angles * per_ray)

    # 同时缓存各方向路径及权重，非活动单元权重为零。
    def receive(receiver):
        origin = grid.receivers[receiver]
        directions, projections, weights = _receiver_angles(prepared, receiver, s)

        # 把当前路径压缩为长波传输所需记录。
        def trace(sample):
            angle, direction, projection = sample
            track, cells, _, solid, depth = _transport_path(prepared, receiver, origin, direction, projection,
                                                           max_steps, angle)
            return _longwave_ray(prepared, receiver, origin, direction, track, cells, solid, depth, capacity)

        rays = _batched_map(jax.checkpoint(trace), (jnp.arange(angles), directions, projections), width)
        return rays, jnp.where(grid.active[receiver], weights, 0.)

    rays, weights = _batched_map(jax.checkpoint(receive), cells, batch)
    if rays.overflow is not None:
        # One scalar outside the temperature loop. Never use a truncated table.
        rays = rays._replace(overflow=jnp.any(rays.overflow & (weights > 0)))
    return rays, weights


# 按发射率和面数换算吸收长波并恢复状态形状。
def _longwave(prepared, temperature, max_steps, s, *, cache=None, receivers=None):
    grid = prepared.grid
    if cache is None and receivers is None and prepared.exchange_table is not None:
        cache, receivers = prepared.exchange_table, prepared.exchange_receivers
    temperature = jnp.asarray(temperature, dtype=grid.lad.dtype)
    state_shape = _voxel_state_shape(grid)
    if temperature.shape != (*state_shape, 2):
        raise ValueError("VoxelEB longwave temperatures must match the grid or packed face states with a sunlit/shaded pair")
    temperature = jnp.where(grid.active[:, None], temperature.reshape((-1, 2)), s["const.kelvin"])
    planck_exitance = _blackbody_exitance_ve(temperature, s)
    black = prepared.sunlit * planck_exitance[:, 0] + (1.0 - prepared.sunlit) * planck_exitance[:, 1]
    medium_temperature = jnp.mean(temperature, axis=-1)
    air = medium_temperature if prepared.medium_air_temperature is None else prepared.medium_air_temperature
    w = prepared.thermal_medium_albedo
    emit_scale = prepared.materials.emission_scale[grid.material_id]
    medium_exitance = ((1.0 - w) * emit_scale * _blackbody_exitance_ve(medium_temperature, s)
                       + w * _blackbody_exitance_ve(air, s))
    volume_exitance = jnp.where(grid.medium, medium_exitance, black)
    solid_exitance = (1.0 - prepared.thermal_transmittance) * black

    # 用当前灰体出射度评价一条长波路径。
    def grey_source(receiver, origin, direction, track, cells, solid, depth):
        ray = _longwave_ray(prepared, receiver, origin, direction, track, cells, solid, depth)
        return _apply_longwave_ray(prepared, ray, volume_exitance, solid_exitance)

    # 没有可复用计划时重新执行角度积分。
    def retrace():
        return _angular_query(prepared, max_steps, grey_source, rotation_settings=s, receivers=receivers)

    if cache is None:
        incident = retrace()
    else:
        rays, weights = cache

        # Avoid saving a full ray-sized gather for every backward time step.
        @jax.checkpoint
        def apply(volume, solid):
            incoming = _apply_longwave_ray(prepared, rays, volume, solid)
            return jnp.sum(jnp.where(weights > 0., weights * incoming, 0.), axis=-1)

        # 将当前出射度交给预先生成的长波算子。
        def cached():
            return apply(volume_exitance, solid_exitance)

        incident = cached() if rays.overflow is None else lax.cond(rays.overflow, retrace, cached)
    if receivers is not None:
        incident = jnp.zeros_like(grid.lad).at[receivers].set(incident, mode="drop")
    faces = jnp.where(grid.opaque, 1.0, 2.0)
    return (faces * prepared.emissivity * incident).reshape(state_shape)


def voxel_eb_shortwave(scene: VoxelScene, optics: VoxelEBOptics, light: VoxelEBLight, wavelength_nm, *,
                       scattering_orders=None, diffuse_directions=None, direction_weights=None, max_steps=None,
                       spectral_packet_size=None, scattering_closure=None, solar_periodic_traversals=0, settings=None,
                       transport=None) -> VoxelEBShortwave:
    """Return grid SW/PAR and visibility on the VoxelEB energy-budget area basis.

    Direct and diffuse input arrays contain integrated energy in each supplied
    band, not spectral densities. Use the native 1 nm spectral grid or provide
    pregrouped VNIR bands that respect the PAR boundary. The direct beam is a
    conditional sunlit forcing for leaves and opaque surfaces. LW is zero in
    this result and is refreshed against the current temperature separately.
    The default closure prefers directional scattering within the configured
    working-set budget. Zero orders still includes uncollided diffuse sky.
    ``'scalar'`` approximates successive scattering using receiver-mean radiance.
    The finite X/Z crossing budget applies to each direct or directional diffuse
    flight. The scalar scattered-field sweeps use the central grid.
    """
    s = resolve("ve", settings, ("ve",), "voxel_eb_shortwave")
    prepared = _prepare_radiation(scene, optics, light, wavelength_nm, diffuse_directions, direction_weights, max_steps, s,
                                  solar_periodic_traversals=solar_periodic_traversals, transport=transport)
    return _shortwave(prepared, optics, scattering_orders, max_steps, s, spectral_packet_size,
                      scattering_closure=scattering_closure)


def voxel_eb_longwave(scene: VoxelScene, optics: VoxelEBOptics, light: VoxelEBLight, wavelength_nm, *,
                      temperature=None, diffuse_directions=None, direction_weights=None, max_steps=None,
                      solar_periodic_traversals=0, settings=None, transport=None):
    """Return absorbed broadband diffuse LW [W m⁻²] at the supplied trial temperatures."""
    s = resolve("ve", settings, ("ve",), "voxel_eb_longwave")
    prepared = _prepare_radiation(scene, optics, light, wavelength_nm, diffuse_directions, direction_weights, max_steps, s,
                                  solar_periodic_traversals=solar_periodic_traversals, transport=transport)
    temperature = _scene_temperature(scene, prepared.grid.shape) if temperature is None else temperature
    return _longwave(prepared, temperature, max_steps, s)


# 将双状态体元温度和表面温度拼到同一索引空间。
def _scene_temperature(scene, shape):
    fields = (scene.temperature_sunlit, scene.temperature_shaded)
    base = jnp.stack(tuple(jnp.broadcast_to(jnp.asarray(t), shape) for t in fields), axis=-1)
    if scene.face_states is None:
        return base
    face = jnp.stack(tuple(jnp.ravel(t) for t in scene.face_states[-2:]), axis=-1)
    return jnp.concatenate((base.reshape(-1, 2), face), axis=0)


def voxel_eb_radiation(scene: VoxelScene, optics: VoxelEBOptics, light: VoxelEBLight, wavelength_nm, *,
                       temperature=None, scattering_orders=None, diffuse_directions=None, direction_weights=None,
                       max_steps=None, spectral_packet_size=None, scattering_closure=None,
                       solar_periodic_traversals=0, settings=None, transport=None) -> VoxelRadiation:
    """Return six flux fields on the physical grid or packed building state axis for one snapshot."""
    s = resolve("ve", settings, ("ve",), "voxel_eb_radiation")
    prepared = _prepare_radiation(scene, optics, light, wavelength_nm, diffuse_directions, direction_weights, max_steps, s,
                                  solar_periodic_traversals=solar_periodic_traversals, transport=transport)
    shortwave = _shortwave(prepared, optics, scattering_orders, max_steps, s, spectral_packet_size,
                          scattering_closure=scattering_closure)
    if temperature is None:
        temperature = _scene_temperature(scene, prepared.grid.shape)
    return shortwave.radiation._replace(diffuse_longwave=_longwave(prepared, temperature, max_steps, s))
