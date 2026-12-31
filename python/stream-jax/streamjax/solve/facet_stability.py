"""FacetEB column sensible heating and Monin–Obukhov update."""
from __future__ import annotations

from typing import NamedTuple

from jax import ops, tree
import jax.numpy as jnp

from streamjax.aero.resistance import Aero, canopy
from streamjax.aero.resistance import gust as _gust
from streamjax.aero.stability import inverse_obukhov
from streamjax.core.settings import resolve


def convective_velocity(sensible_heat, rho, temperature):
    """Deardorff w* of the scene-mean sensible heat (``ue.convective_velocity``, 规范 §1.3)."""
    return _gust(sensible_heat, rho, temperature, variant="fe")


# 保存各气柱高度、叶面积指数、叶宽和面积。
class FacetColumns(NamedTuple):
    height: jnp.ndarray
    lai: jnp.ndarray
    leaf_width: jnp.ndarray
    area: jnp.ndarray


class FacetStabilityStep(NamedTuple):
    """Per-column inverse lengths (m⁻¹) and heating (W/m² of footprint).
    stability_change is |target − incoming 1/L| times effective height.
    """

    inverse_l: jnp.ndarray
    aero: Aero
    target_inverse_l: jnp.ndarray
    column_sensible: jnp.ndarray
    stability_change: jnp.ndarray
    maximum_stability_change: jnp.ndarray
    # 2026-12-08 公式统一（规范 §1.3）：Deardorff w*（m s⁻¹）由本次场景平均显热（各柱按占地面积平均）给出，
    # 下一次求值的 aero 用 U_eff = hypot(max(U, 0.05), w*)（引擎 facetrtcore.cpp sceneConvectiveVelocity）
    convective_velocity: jnp.ndarray = 0.0


# 按气柱归约后将气柱索引移到末轴。
def _by_column(reduce, values, facet_column, num_columns):
    # Segment reductions group the leading axis. Keep the shared topology static
    # while allowing any number of batch dimensions before the facet axis.
    reduced = reduce(jnp.moveaxis(values, -1, 0), jnp.asarray(facet_column, dtype=int), num_segments=num_columns)
    return jnp.moveaxis(reduced, 0, -1)


def column_structure(facet_area, facet_column, facet_height, facet_top, leaf_width, is_leaf, is_ground,
                     column_area, scene_ground, *, num_columns, variant="fe", settings=None) -> FacetColumns:
    """Assemble aero inputs on a fixed column mapping and positive footprint areas.

    Leaf area excludes photovoltaic and non-vegetated objects. Ground elevation
    comes from the lowest ground-facet centroid or the scene minimum. Leaf tops
    are supplied from the highest vertex of each leaf facet.
    """
    s = resolve(variant, settings, ("fe",), "column_structure")
    tessellated_area = jnp.where(is_leaf, jnp.asarray(facet_area), 0.0)
    area = _by_column(ops.segment_sum, tessellated_area, facet_column, num_columns)
    width_area = _by_column(ops.segment_sum, tessellated_area * jnp.where(is_leaf, leaf_width, 0.0),
                            facet_column, num_columns)
    max_leaf = _by_column(ops.segment_max, jnp.where(is_leaf, facet_top, -jnp.inf), facet_column, num_columns)
    min_ground = _by_column(ops.segment_min, jnp.where(is_ground, facet_height, jnp.inf), facet_column, num_columns)
    ground = jnp.where(jnp.isfinite(min_ground), min_ground, jnp.asarray(scene_ground)[..., None])
    has_leaves = area > 0.0
    safe_area = jnp.where(has_leaves, area, 1.0)
    width = jnp.where(has_leaves, width_area / safe_area, s["param.aero.empty_column_leaf_width"])
    height = jnp.where(has_leaves, jnp.maximum(0.0, max_leaf - ground), 0.0)
    return FacetColumns(height, area / column_area, width, jnp.asarray(column_area))


def stability_side(is_ground, normal_y):
    """Select the upward ground face and side zero for each object facet."""
    return (jnp.asarray(is_ground, dtype=bool) & (jnp.asarray(normal_y) < 0.0)).astype(int)


def select_sensible_side(sensible_by_side, sunlit_by_side, heat_side):
    """Gather representative sensible flux and sunlit fraction for each facet.

    Inputs use final axes (facet, side, state) and (facet, side), respectively.
    Each side axis is (0, 1); the states are (sunlit, shaded).
    """
    sensible = jnp.asarray(sensible_by_side)
    sunlit = jnp.asarray(sunlit_by_side)
    side_one = jnp.asarray(heat_side) == 1
    wanted_sensible = jnp.where(side_one[..., None], sensible[..., 1, :], sensible[..., 0, :])
    wanted_sunlit = jnp.where(side_one, sunlit[..., 1], sunlit[..., 0])
    return wanted_sensible, wanted_sunlit


def column_sensible(sensible, sunlit_fraction, facet_area, facet_column, column_area, *, num_columns):
    """Column heating in W m^-2 of horizontal footprint, using one selected face per facet."""
    sensible = jnp.asarray(sensible)
    sunlit = jnp.asarray(sunlit_fraction)
    mixed = sunlit * sensible[..., 0] + (1.0 - sunlit) * sensible[..., 1]
    return _by_column(ops.segment_sum, jnp.asarray(facet_area) * mixed, facet_column, num_columns) / column_area


def stability_step(inverse_l, sensible, sunlit_fraction, facet_area, facet_column, columns, reference_height,
                   wind, rho, air_temperature, *, current_aero=None, enabled=None, advance=True, gust_speed=0.0,
                   variant="fe", settings=None) -> FacetStabilityStep:
    """Diagnose or apply a FacetEB column stability step.

    Column coordinates use the trailing axis. Meteorology is a scalar per scene
    or one scalar per leading batch. Sensible flux is (..., facet, sun/shade)
    after selecting the one representative face. Optional current_aero is the
    resistance and geometry evaluated at inverse_l and this node's wind.
    ``gust_speed`` is the w* used for this evaluation; the returned ``convective_velocity`` is the w* target (diagnosis)
    or, when advancing, the under-relaxed next w* (factor ``control.stability_relaxation``, engine 0.5).
    """
    s = resolve(variant, settings, ("fe",), "stability_step")
    current = jnp.asarray(inverse_l)
    zref, speed, density, ta = (jnp.asarray(v)[..., None] for v in (reference_height, wind, rho, air_temperature))
    gust = jnp.asarray(gust_speed)
    if current_aero is None:
        current_aero = canopy(zref, speed, columns.height, columns.lai, columns.leaf_width, current,
                              gust_speed=gust[..., None], settings=s)
    enabled = s["method.stabilityCorrection"] if enabled is None else enabled
    heating = column_sensible(sensible, sunlit_fraction, facet_area, facet_column, columns.area,
                              num_columns=current.shape[-1])
    area = jnp.asarray(columns.area)
    scene_heat = jnp.sum(heating * area, axis=-1) / jnp.maximum(jnp.sum(area, axis=-1), 1.0e-12)
    wstar = convective_velocity(scene_heat, density[..., 0], ta[..., 0])
    gust_change = jnp.abs(wstar - gust)     # engine: counted in maximumStabilityChange
    active = jnp.asarray(enabled, dtype=bool)[..., None]
    heating = jnp.where(active, heating, 0.0)
    target = inverse_obukhov(heating, density, ta, current_aero, settings=s)
    target = jnp.where(active, target, current)
    change = jnp.abs(target - current) * current_aero.effective_height
    maximum = jnp.maximum(jnp.max(change, axis=-1), gust_change)
    if advance is False:
        return FacetStabilityStep(current, current_aero, target, heating, change, maximum, wstar)
    # w* 欠松弛 0.5（facetrtcore.cpp：sceneConvectiveVelocity += 0.5·(target − w*)，不论 MOST 开关）
    advancing = jnp.asarray(advance, dtype=bool)
    next_gust = jnp.where(advancing, gust + s["control.stability_relaxation"] * (wstar - gust), gust)
    if enabled is False:
        next_aero = canopy(zref, speed, columns.height, columns.lai, columns.leaf_width, current,
                           gust_speed=next_gust[..., None], settings=s)
        next_aero = tree.map(lambda new, old: jnp.where(advancing, new, old), next_aero, current_aero)
        return FacetStabilityStep(current, next_aero, target, heating, change, maximum, next_gust)

    update = active & advancing[..., None]
    next_inverse = jnp.where(update, current + s["control.stability_relaxation"] * (target - current), current)
    next_aero = canopy(zref, speed, columns.height, columns.lai, columns.leaf_width, next_inverse,
                       gust_speed=next_gust[..., None], settings=s)
    next_aero = tree.map(lambda new, old: jnp.where(advancing[..., None], new, old), next_aero, current_aero)
    return FacetStabilityStep(next_inverse, next_aero, target, heating, change, maximum, next_gust)

