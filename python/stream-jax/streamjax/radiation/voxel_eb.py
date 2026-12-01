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
from streamjax.radiation.voxel_rt import (
    FACE_NORMALS, VoxelIllumination, VoxelOptics, VoxelScene, _angle_from_cosine, _angular_set, _backing_cell,
    _leaf_phase, _medium_phase, _path,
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


def _prepare_radiation(scene, optics, light, wavelength_nm, directions, direction_weights, max_steps, s,
                       *, solar_periodic_traversals=0, solar_max_steps=None):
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
    solar = _solar_visibility(solar_grid, mat, rt_light, solar_max_steps, s, side_origins=side, use_side=use_side,
                              cutoff=s["param.voxel_eb_radiation.solar_transmittance_cutoff"],
                              periodic_traversals=solar_periodic_traversals, leaf_midplanes=midplanes)
    faces_sun = ~grid.opaque | ((grid.normal @ rt_light.sun) > 0.0)
    if grid.first_face is not None:
        # The generated face's visibility is exported independently of its
        # incidence. Direct absorption still uses max(dot(normal, sun), 0).
        faces_sun |= jnp.arange(grid.active.size) >= grid.first_face.size
    sunlit = jnp.where(faces_sun, solar, 0.0)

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
    return _PreparedRadiation(grid, mat, rt_light, wave, angular, solar, sunlit, jnp.maximum(sky_longwave, 0.0),
                              emissivity, transmittance, albedo, air, scene.diffuse_rotation_shift, face_id, index_origin,
                              midplanes, scene.exterior_leaf_cells, solar_periodic_traversals)


def _spherical_leaf_reflection(cosine):
    c = jnp.clip(cosine, -1.0, 1.0)
    return jnp.maximum(_sqrt_nonnegative(1.0 - c**2) + (jnp.pi - _angle_from_cosine(c)) * c, 0.0)


def _angular_kernels(prepared, p, s):
    mat, sun = prepared.materials, prepared.light.sun
    direction, weights, projections = prepared.angular
    total = jnp.sum(weights)
    quadrature = weights / jnp.where(total > 0.0, total, 1.0)
    cosine = direction @ direction.T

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

    def evaluate(_):
        count = directions.shape[0]
        normals = jnp.broadcast_to(normal, (count, 3))
        bands = jnp.broadcast_to(rho, incoming.shape)
        surface_rows = jax.tree.map(lambda value: jnp.broadcast_to(value, (count,)), surface)
        surface_beam = jax.tree.map(lambda value: value[None], surface)

        def reflect(sample):
            direction, front = sample

            def facet_source(_):
                diffuse_weight = _surface_brdf(surface_rows, bands, normals, directions, -direction, p)
                direct_weight = _surface_brdf(surface_beam, rho[None, :], normal[None, :], sun, -direction, p)[0]
                return jnp.sum(diffuse_weight * incoming_weighted, axis=0) + direct_weight * beam

            return lax.cond(front, facet_source, lambda _: jnp.zeros_like(rho), None)

        return lax.map(jax.checkpoint(reflect), (directions, visible))

    return lax.cond(directional, evaluate, lambda _: lambert, None)


def _directional_source(prepared, previous, kernels, first_order, p):
    grid, mat, light = prepared.grid, prepared.materials, prepared.light
    directions, _, _ = prepared.angular
    weights = kernels.quadrature
    zero = jnp.zeros(previous.shape[1:], dtype=previous.dtype)

    def scatter(sample):
        cell, incoming = sample
        material = grid.material_id[cell]
        beam = jnp.where(first_order, prepared.sunlit[cell] * light.direct, 0.0)

        def active(_):
            def volume(_):
                def foliage(_):
                    rho, tau = mat.rho[material], mat.tau[material]
                    projection = kernels.projection[:, material, None]
                    weighted_incoming = incoming * projection
                    diffuse = (rho * (kernels.reflection @ weighted_incoming)
                               + tau * (kernels.transmission @ weighted_incoming)) / projection
                    direct = rho * kernels.solar_reflection[:, material, None] + tau * kernels.solar_transmission[:, material, None]
                    return diffuse + beam * direct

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

            def solid(_):
                return _surface_scattering(mat, material, grid.normal[cell], directions, weights, incoming, beam, light.sun, p)

            return lax.cond(grid.opaque[cell], solid, volume, None)

        return lax.cond(grid.active[cell], active, lambda _: zero, None)

    cells = jnp.arange(grid.material_id.size)
    return lax.map(jax.checkpoint(scatter), (cells, previous))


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

def _transport_path(prepared, receiver, origin, direction, projection, max_steps):
    """Trace one gather ray in metres, returning state indices and dimensionless segment optical depth."""
    grid = prepared.grid
    if not prepared.periodic_traversals:
        return _path(grid, origin, direction, projection, receiver, max_steps)
    capacity = max_steps if max_steps is not None else sum(grid.shape) * (1 + prepared.periodic_traversals)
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

    def receive(sample):
        receiver, origin = sample

        def integrate(_):
            weights = _receiver_weights(grid, receiver, prepared.angular)

            def trace(ray):
                angle, direction, projection, weight = ray

                def incoming(_):
                    track, cells, _, solid, depth = _transport_path(prepared, receiver, origin, direction, projection, max_steps)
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

    cells = jnp.arange(grid.material_id.size)
    return lax.map(jax.checkpoint(receive), (cells, grid.receivers))


def _directional_incident(prepared, sky_fields, orders, max_steps, kernels, gain, p):
    directional_gap, average_gap = sky_fields
    sky = prepared.light.sky
    previous = directional_gap[..., None] * sky
    mean = average_gap[:, None] * sky

    def scatter(i, carry):
        incident, cumulative = carry
        source = _directional_source(prepared, incident, kernels, i == 0, p)
        scattered, mean_scattered = _directional_transport(prepared, max_steps, source, surface_incident=incident,
                                                          first_order=i == 0, params=p)
        final = jnp.where(i == orders - 1, gain, 1.0)
        return scattered, cumulative + final * mean_scattered

    return lax.fori_loop(0, orders, jax.checkpoint(scatter), (previous, mean))[1]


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
        beam_scattered = _sweep(grid, mat, no_sky, prepared.sunlit, jnp.zeros_like(sky), prepared.angular,
                                max_steps, p, s, primary=True)
        def update(i, carry):
            previous, cumulative = carry
            scattered = _sweep(grid, mat, light, prepared.sunlit, previous, prepared.angular, max_steps, p, s,
                               primary=False)
            current = scattered + jnp.where(i == 0, beam_scattered, 0.0)
            return current, cumulative + current * jnp.where(i == orders - 1, gain, 1.0)

        incident = lax.fori_loop(0, orders, update, (sky, sky))[1]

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

    def integrate(value):
        return jnp.sum(value, axis=-1).reshape(state_shape)

    zero = jnp.zeros(state_shape, dtype=mat.rho.dtype)
    return VoxelRadiation(integrate(diffuse), integrate(direct), zero, zero,
                          integrate(diffuse * photon), integrate(direct * photon))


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


def _sky_escape(direction, track, escape):
    return jnp.where((direction[1] > 0.0) & ~track.truncated, escape, 0.0)


def _uncollided_proxy_sky(prepared, receiver, origin, direction, track, cells, solid, depth):
    """Uncollided sky uses the same intersection geometry at every scattering order."""
    escape = (proxy_weights(prepared, receiver, origin, direction, track, cells, depth, skip_own=True).escape
              if cells.size else 1.0)
    return _sky_escape(direction, track, escape)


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

    def transport(_):
        if directional:
            kernels = _angular_kernels(prepared, p, s)
            sky_gap = _directional_transport(prepared, max_steps)
        else:
            kernels = None

            def escape_to_sky(direction, track, cells, volume, surface, escape):
                return _sky_escape(direction, track, escape)

            geometry_sky = None
            if prepared.leaf_midplanes is not None or grid.first_face is not None:
                geometry_sky = lambda *ray: _uncollided_proxy_sky(prepared, *ray)
            sky_gap = _angular_query(prepared, max_steps, escape_to_sky, proxy_source=geometry_sky)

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


def _angular_query(prepared, max_steps, source, rotation_settings=None, proxy_source=None):
    grid = prepared.grid
    directions, _, projections = prepared.angular
    zero = jnp.zeros((), dtype=grid.lad.dtype)

    def receive(sample):
        receiver, origin = sample

        def integrate(_):
            angular = prepared.angular
            if rotation_settings is not None and prepared.rotation_shift is not None:
                cell = jnp.stack(jnp.unravel_index(_backing_cell(grid, receiver),grid.shape))+prepared.index_origin
                rotation = voxel_dir_rotation(cell,prepared.face_id[receiver],prepared.rotation_shift,grid.lad.dtype)
                rotated = directions @ rotation.T
                projected = jax.vmap(lambda d: _projection(prepared.materials,d,rotation_settings))(rotated)
                angular = rotated,angular[1],projected
            weights = _receiver_weights(grid, receiver, angular)

            def add(total, direction_sample):
                direction, projection, weight = direction_sample

                def transport(_):
                    track, cells, _, solid, depth = _transport_path(prepared, receiver, origin, direction, projection, max_steps)
                    if proxy_source is not None:
                        return weight * proxy_source(receiver, origin, direction, track, cells, solid, depth)
                    volume, opaque, escape, _, _ = _segment_weights(depth, solid)
                    return weight * source(direction, track, cells, volume, opaque, escape)

                contribution = lax.cond(weight > 0.0, transport, lambda _: zero, None)
                return total + contribution, None

            incident, _ = lax.scan(jax.checkpoint(add), zero, (angular[0], angular[2], weights))
            return incident

        return lax.cond(grid.active[receiver], integrate, lambda _: zero, None)

    cells = jnp.arange(grid.material_id.size)
    return lax.map(jax.checkpoint(receive), (cells, grid.receivers))


def _proxy_longwave(prepared, receiver, origin, direction, track, cells, solid, depth, volume_exitance, solid_exitance):
    """Native OBJ leaf planes attribute flight extinction to the next hit, including on exit to sky."""
    grid = prepared.grid
    if not cells.size:
        return jnp.where((direction[1] > 0.) & ~track.truncated, prepared.sky_longwave, 0.)
    weights = proxy_weights(prepared, receiver, origin, direction, track, cells, depth, skip_own=False)
    last = weights.last_leaf
    last_source = jnp.where(~grid.opaque[last] & ~grid.medium[last], volume_exitance[last], 0.)
    sky = jnp.where(direction[1] > 0., prepared.sky_longwave, 0.)
    return (weights.volume @ volume_exitance[weights.volume_id]
            + weights.surface @ solid_exitance[weights.surface_id]
            + jnp.sum(weights.tail)*last_source + weights.escape*sky)

def _longwave(prepared, temperature, max_steps, s):
    grid = prepared.grid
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

    def grey_source(direction, track, cells, volume, surface, escape):
        boundary = jnp.where((direction[1] > 0.0) & ~track.truncated, escape * prepared.sky_longwave, 0.0)
        return jnp.sum(volume * volume_exitance[cells] + surface * solid_exitance[cells]) + boundary

    def proxy_source(receiver, origin, direction, track, cells, solid, depth):
        return _proxy_longwave(prepared, receiver, origin, direction, track, cells, solid, depth,
                               volume_exitance, solid_exitance)

    use_proxy = prepared.leaf_midplanes is not None or grid.first_face is not None
    incident = _angular_query(prepared, max_steps, grey_source, rotation_settings=s,
                              proxy_source=proxy_source if use_proxy else None)
    faces = jnp.where(grid.opaque, 1.0, 2.0)
    return (faces * prepared.emissivity * incident).reshape(state_shape)


def voxel_eb_shortwave(scene: VoxelScene, optics: VoxelEBOptics, light: VoxelEBLight, wavelength_nm, *,
                       scattering_orders=None, diffuse_directions=None, direction_weights=None, max_steps=None,
                       spectral_packet_size=None, scattering_closure=None, solar_periodic_traversals=0, settings=None) -> VoxelEBShortwave:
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
                                  solar_periodic_traversals=solar_periodic_traversals)
    return _shortwave(prepared, optics, scattering_orders, max_steps, s, spectral_packet_size,
                      scattering_closure=scattering_closure)


def voxel_eb_longwave(scene: VoxelScene, optics: VoxelEBOptics, light: VoxelEBLight, wavelength_nm, *,
                      temperature=None, diffuse_directions=None, direction_weights=None, max_steps=None,
                      solar_periodic_traversals=0, settings=None):
    """Return absorbed broadband diffuse LW [W m⁻²] at the supplied trial temperatures."""
    s = resolve("ve", settings, ("ve",), "voxel_eb_longwave")
    prepared = _prepare_radiation(scene, optics, light, wavelength_nm, diffuse_directions, direction_weights, max_steps, s,
                                  solar_periodic_traversals=solar_periodic_traversals)
    temperature = _scene_temperature(scene, prepared.grid.shape) if temperature is None else temperature
    return _longwave(prepared, temperature, max_steps, s)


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
                       solar_periodic_traversals=0, settings=None) -> VoxelRadiation:
    """Return six flux fields on the physical grid or packed building state axis for one snapshot."""
    s = resolve("ve", settings, ("ve",), "voxel_eb_radiation")
    prepared = _prepare_radiation(scene, optics, light, wavelength_nm, diffuse_directions, direction_weights, max_steps, s,
                                  solar_periodic_traversals=solar_periodic_traversals)
    shortwave = _shortwave(prepared, optics, scattering_orders, max_steps, s, spectral_packet_size,
                          scattering_closure=scattering_closure)
    if temperature is None:
        temperature = _scene_temperature(scene, prepared.grid.shape)
    return shortwave.radiation._replace(diffuse_longwave=_longwave(prepared, temperature, max_steps, s))
