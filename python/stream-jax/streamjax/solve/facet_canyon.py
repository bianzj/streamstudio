"""Optional Masson canyon boundary for a prepared FacetEB mesh."""
from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.aero.urban_canyon import (
    Canyon,
    canyon_air_temperature,
    convective_velocity,
    surface_coefficient,
    urban_canyon,
)
from streamjax.core.settings import resolve
from streamjax.aero.resistance import canopy
from streamjax.solve.facet_coupling import (
    CoupledFacets, _energy_converged, _evaluate_facets, _prepare, _with_column_resistances,
)
from streamjax.solve.facet_stability import select_sensible_side, stability_step
from streamjax.solve.node_balance import GroundEnv, LeafFacet


class UrbanRole(IntEnum):
    OTHER = 0
    ROAD = 1
    WALL = 2
    ROOF = 3
    CANOPY = 4


class FacetUrbanBoundary(NamedTuple):
    canyon: Canyon
    role: jax.Array
    facet_area: jax.Array
    heat_side: jax.Array
    reference_height: jax.Array
    wind: jax.Array
    air_density: jax.Array
    air_temperature: jax.Array


class _CanyonStep(NamedTuple):
    air: jax.Array
    coefficient: jax.Array
    energy: object
    stability: object
    inverse_l: jax.Array | None


def _mask_field(field, mask, value):
    field = jnp.asarray(field)
    if field.ndim == 0:
        field = jnp.broadcast_to(field, mask.shape)
    shape = mask.shape + (1,) * (field.ndim - 1)
    value = jnp.broadcast_to(value, mask.shape).reshape(shape)
    return jnp.where(mask.reshape(shape), value, field)


def _replace_air(air, mask, temperature):
    return air._replace(reference_temperature=_mask_field(air.reference_temperature, mask, temperature))


def _replace_boundary(case, role, canyon_air, ambient_air, surface, roof):
    canopy = role == UrbanRole.CANOPY
    if isinstance(case, GroundEnv):
        road = role == UrbanRole.ROAD
        return case._replace(
            air=_replace_air(case.air, road | canopy, canyon_air),
            sensible_override=_mask_field(case.sensible_override, road, surface),
        )

    body = case.body
    if isinstance(case, LeafFacet):
        return case._replace(body=body._replace(air=_replace_air(body.air, canopy, canyon_air)))
    wall = role == UrbanRole.WALL
    roof_facet = role == UrbanRole.ROOF
    # F2 falls back to forced convection at override <= 0. A prescribed zero
    # roof exchange therefore uses the smallest positive normal coefficient.
    roof = jnp.maximum(roof, jnp.finfo(jnp.asarray(roof).dtype).tiny)
    return case._replace(body=body._replace(
        air=_replace_air(body.air, wall | roof_facet, jnp.where(wall, canyon_air, ambient_air)),
        sensible_override=_mask_field(body.sensible_override, wall | roof_facet, jnp.where(wall, surface, roof)),
    ))


def _canyon_batches(batches, role, canyon_air, ambient_air, surface, roof):
    def update(batch):
        options = role[batch.indices], canyon_air, ambient_air, surface, roof
        return batch._replace(sunlit=_replace_boundary(batch.sunlit, *options),
                              shaded=_replace_boundary(batch.shaded, *options))
    return tuple(map(update, batches))


def couple_canyon(boundary, batches, sunlit_fraction, temperature, inverse_l, evaluate, *,
                 iterations=None, sweep=None, settings=None):
    """Wrap one prepared FacetEB node in the native canyon sensible-heat closure.

    evaluate(batches, start_temperature, start_inverse_l) solves a fixed
    canyon boundary and returns energy, optional column stability and 1/L.
    """
    s = resolve("fe", settings, ("fe",), "couple_canyon")
    count = s["control.urban_feedback_iterations"] if iterations is None else iterations
    if count < 0:
        raise ValueError("urban iterations must be nonnegative")
    dtype = temperature.dtype
    role = jnp.asarray(boundary.role)
    area = jnp.asarray(boundary.facet_area, dtype=dtype)
    side = jnp.asarray(boundary.heat_side, dtype=jnp.int32)
    if role.shape != temperature.shape[1:2] or area.shape != role.shape or side.shape != role.shape:
        raise ValueError("urban role, face area and heat side need one entry per facet")
    road = role == UrbanRole.ROAD
    wall = role == UrbanRole.WALL
    weighted = jnp.where(road | wall, area, 0.0)
    road_area = jnp.sum(jnp.where(road, area, 0.0))
    surface_area = jnp.sum(weighted)
    rho_cp = jnp.asarray(boundary.air_density, dtype=dtype) * s["const.cp_air"]
    ambient = jnp.asarray(boundary.air_temperature, dtype=dtype)
    neutral = urban_canyon(boundary.canyon, boundary.reference_height, boundary.wind, rho_cp, settings=s)
    neutral = jax.tree.map(lambda value: jnp.asarray(value, dtype=dtype), neutral)
    facet = jnp.arange(role.size)
    lit = sunlit_fraction[facet, side]

    def solve(air, coefficient, start, inverse):
        active = _canyon_batches(batches, role, air, ambient, coefficient, neutral.roof)
        return _CanyonStep(air, coefficient, *evaluate(active, start, inverse))

    def boundary_update(temperatures, sensible, old_air, old_coefficient):
        lit_t, shaded_t = temperatures[:, facet, side]
        mixed_temperature = lit * lit_t + (1.0 - lit) * shaded_t
        area_temperature = jnp.sum(weighted * mixed_temperature)
        heat = jnp.sum(weighted * sensible)
        live = neutral._replace(surface=old_coefficient)
        air = canyon_air_temperature(live, ambient, road_area, surface_area, area_temperature, settings=s)
        heat_capacity = road_area * rho_cp
        active = heat_capacity > 0.0
        kinematic = jnp.where(active, heat / jnp.where(active, heat_capacity, 1.0), 0.0)
        buoyancy = convective_velocity(kinematic, air, boundary.canyon.building_height, settings=s)
        proposed = surface_coefficient(neutral, buoyancy, settings=s)
        coefficient = old_coefficient + s["control.urban_surface_relaxation"] * (proposed - old_coefficient)
        air_defect = jnp.abs(air - old_air) / s["tol.urban_air_temperature"]
        exchange_defect = (jnp.abs(coefficient - old_coefficient) / jnp.maximum(1.0, coefficient)
                           / s["tol.urban_relative_conductance"])
        return air.astype(dtype), coefficient.astype(dtype), jnp.maximum(air_defect, exchange_defect)

    def heating(first, second):
        return lit * first.flux.h[facet, side] + (1.0 - lit) * second.flux.h[facet, side]

    if sweep is not None:
        def evaluate_at(t, inv, warm, air, coefficient, advance):
            active = _canyon_batches(batches, role, air, ambient, coefficient, neutral.roof)
            return sweep(active, t, inv, warm, advance)

        # facetrtcore seeds the canyon with this node's remapped temperatures
        # and a zero sensible-heat buffer. Each subsequent update uses the new
        # temperatures together with the flux just evaluated at the old state.
        initial_air, initial_h, initial_defect = boundary_update(temperature, jnp.zeros_like(area), ambient, neutral.surface)
        start = (temperature, inverse_l, initial_air, initial_h, initial_defect, jnp.zeros((), dtype),
                 evaluate_at(temperature, inverse_l, None, initial_air, initial_h, True))

        def advance(state):
            t, inv, air, coefficient, _, _, (lw, first, second, stability) = state
            new_t = jnp.stack((first.temperature, second.temperature)).astype(t.dtype)
            new_inv = inv if stability is None else stability.inverse_l.astype(inv.dtype)
            new_air, new_h, defect = boundary_update(new_t, heating(first, second), air, coefficient)
            fields = evaluate_at(new_t, new_inv, lw.radiosity, new_air, new_h, True)
            return new_t, new_inv, new_air, new_h, defect, jnp.max(jnp.abs(new_t - t)), fields

        def engine_step(_, state):
            _, first, second, _ = state[-1]
            stop = (state[4] <= 1.0) & _energy_converged(first, second, s)
            return lax.cond(stop, lambda x: x, advance, state)

        t, inv, air, coefficient, defect, step, fields = lax.fori_loop(0, count, engine_step, start)
        lw, first, second, stability = evaluate_at(t, inv, fields[0].radiosity, air, coefficient, False)
        good = (defect <= 1.0) & _energy_converged(first, second, s)
        result = CoupledFacets(t, lw, first._replace(temperature=t[0]), second._replace(temperature=t[1]), step, good)
        return result, stability, inv

    def residual(x):
        state = solve(x[0], x[1], temperature, inverse_l)
        heat = heating(state.energy.sunlit, state.energy.shaded)
        air, coefficient, _ = boundary_update(state.energy.temperature, heat, x[0], x[1])
        return x - jnp.stack((air, coefficient))

    initial = jnp.stack((ambient, neutral.surface))
    tol = jnp.maximum(s["tol.coupling_exact"], 4 * jnp.finfo(dtype).eps * jnp.max(jnp.abs(initial)))

    def fixed_point(fn, x):
        def step(state):
            i, current, defect = state
            new = current - defect
            return i + 1, new, fn(new)
        stop = lambda state: (state[0] < count) & (jnp.max(jnp.abs(state[2])) > tol)
        return lax.while_loop(stop, step, (0, x, fn(x)))[1]

    def tangent(matvec, b):
        matrix = jax.vmap(matvec)(jnp.eye(2, dtype=dtype)).T
        return jnp.linalg.solve(matrix, b)

    x = lax.custom_root(residual, initial, fixed_point, tangent)
    result = solve(x[0], x[1], temperature, inverse_l)
    heat = heating(result.energy.sunlit, result.energy.shaded)
    air, coefficient, _ = boundary_update(result.energy.temperature, heat, x[0], x[1])
    converged = result.energy.converged & (jnp.max(jnp.abs(x - jnp.stack((air, coefficient)))) <= tol)
    result = jax.tree.map(lambda v: jnp.where(converged, v, lax.stop_gradient(v)), result)
    return result.energy._replace(converged=converged), result.stability, result.inverse_l


def canyon_engine_sweep(graph, prepared, node, leaf_method, relaxation, settings):
    """Build a single energy evaluation for synchronized canyon, temperature and column updates."""
    fraction = prepared.sunlit_fraction
    indices, rho, tau, _ = _prepare(prepared.batches, len(fraction), prepared.temperature)
    boundary = node.boundary
    if boundary is not None:
        enabled = jnp.asarray(settings["method.stability_correction"] if boundary.enabled is None else boundary.enabled)
        masks = tuple(jnp.broadcast_to(jnp.asarray(mask, bool), (len(fraction),))
                      for mask in (boundary.leaf_aero_mask, boundary.ground_aero_mask))

    def evaluate(records, t, inv, warm, advance):
        if boundary is not None:
            cols = boundary.columns
            aero = canopy(boundary.reference_height, boundary.wind, cols.height, cols.lai, cols.leaf_width,
                          inv, settings=settings)
            records = _with_column_resistances(records, boundary.facet_column, aero, *masks, enabled)
        lw, first, second = _evaluate_facets(graph, records, indices, rho, tau, fraction.ravel(), node.sky,
                                             t, warm, "engine", leaf_method, relaxation, settings)
        stability = None
        if boundary is not None:
            sensible = jnp.stack((first.flux.h, second.flux.h), axis=-1)
            heat, part = select_sensible_side(sensible, fraction, boundary.heat_side)
            stability = stability_step(inv, heat, part, boundary.facet_area, boundary.facet_column, cols,
                                       boundary.reference_height, boundary.wind, boundary.air_density,
                                       boundary.air_temperature, current_aero=aero, enabled=enabled,
                                       advance=advance, settings=settings)
        return lw, first, second, stability

    return evaluate

