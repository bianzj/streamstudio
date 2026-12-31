"""FacetEB radiosity and incidence on a fixed engine visibility graph."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from streamjax.core.settings import resolve
from streamjax.optics.longwave import emission as longwave_emission


INACTIVE_SIDE = np.uint32(np.iinfo(np.uint32).max)


class FacetGraph(NamedTuple):
    """Visibility counts by receiver side, with one CSR edge per neighbor.

    Side IDs 2*f and 2*f+1 identify triangle f's front and back. ground_weight
    averages radiosity over the upward ground sides with positive area.
    """
    denominator: jnp.ndarray
    sky_count: jnp.ndarray
    ground_count: jnp.ndarray
    row_offsets: jnp.ndarray
    receiver: jnp.ndarray
    neighbor: jnp.ndarray
    edge_count: jnp.ndarray
    ground_side: jnp.ndarray
    ground_weight: jnp.ndarray


class Transfer(NamedTuple):
    """Radiosity and incident flux per side, with solver diagnostics over the leading batch shape."""
    radiosity: jnp.ndarray
    incident: jnp.ndarray
    ground_radiosity: jnp.ndarray
    iterations: jnp.ndarray
    max_delta: jnp.ndarray
    residual: jnp.ndarray
    converged: jnp.ndarray


# 校验图索引并转换为无符号 32 位向量。
def _uint_vector(value):
    raw = np.asarray(value)
    if raw.ndim != 1 or np.any(raw < 0) or np.any(raw > INACTIVE_SIDE) or np.any(raw != np.trunc(raw)):
        raise ValueError("graph indices and hit counts must be one-dimensional uint32 values")
    return raw.astype(np.uint32)


def make_facet_graph(denominator, sky_count, ground_count, row_offsets, neighbor, edge_count, *,
                     ground_sides=(), ground_areas=()) -> FacetGraph:
    """Prepare a fixed graph on the host, using local side order (2*f, 2*f+1)."""
    den, sky, ground, rows, nbr, counts, up = map(
        _uint_vector, (denominator, sky_count, ground_count, row_offsets, neighbor, edge_count, ground_sides)
    )
    sides = len(den)
    if not sides or sides % 2 or sides > np.iinfo(np.int32).max or len(sky) != sides or len(ground) != sides:
        raise ValueError("graph must contain one count per side, with two sides per facet")
    if (len(rows) != sides + 1 or rows[0] != 0 or rows[-1] != len(nbr) or len(nbr) != len(counts)
            or len(nbr) > np.iinfo(np.int32).max or np.any(rows[1:] < rows[:-1])):
        raise ValueError("invalid CSR row offsets or edge entries")
    if np.any(nbr >= sides) or np.any(up >= sides) or np.any(ground[up] == INACTIVE_SIDE) or len(np.unique(up)) != len(up):
        raise ValueError("invalid neighbor or upward-ground side")
    area = np.asarray(ground_areas, dtype=np.float64)
    if area.shape != up.shape or np.any(~np.isfinite(area)) or np.any(area < 0.0):
        raise ValueError("supply a finite nonnegative area per upward ground side")
    positive = area > 0.0
    up, area = up[positive], area[positive]
    weight = (area / area.sum()).astype(np.float32) if len(area) else area.astype(np.float32)
    receiver = np.repeat(np.arange(sides, dtype=np.int32), np.diff(rows))
    return FacetGraph(*map(jnp.asarray, (den, sky, ground, rows.astype(np.int32), receiver, nbr.astype(np.int32),
                                       counts, up.astype(np.int32), weight)))


def facet_areas_from_vertices(vertices):
    """Compute the host's geometric triangle areas from [facet, vertex, xyz] positions."""
    xyz = np.asarray(vertices, dtype=np.float32)
    if xyz.ndim != 3 or xyz.shape[1:] != (3, 3):
        raise ValueError("expected three xyz vertices per facet")
    edge1 = xyz[:, 1] - xyz[:, 0]
    edge2 = xyz[:, 2] - xyz[:, 0]
    normal = np.cross(edge1, edge2).astype(np.float64)
    return 0.5 * np.linalg.norm(normal, axis=-1)


def load_facet_graph(path, *, facet_areas=None) -> FacetGraph:
    """Load FacetrtVulkan::dumpGraph; supply one triangle area per facet if backs are marked inactive."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("graph file size is smaller than its header")
    sides, edges = (int(v) for v in np.frombuffer(raw, dtype="<u4", count=2))
    if len(raw) != 8 + 4 * (4 * sides + 1 + 2 * edges):
        raise ValueError("graph file size does not match its surface and edge counts")
    den, sky, ground, rows, pairs = np.split(np.frombuffer(raw, dtype="<u4", offset=8),
                                             [sides, 2 * sides, 3 * sides, 4 * sides + 1])
    up = np.flatnonzero(ground == INACTIVE_SIDE) ^ 1
    if len(up):
        if facet_areas is None or np.shape(facet_areas) != (sides // 2,):
            raise ValueError("triangle area per facet is required to reconstruct equivalent ground")
        area = np.asarray(facet_areas)[up // 2]
    else:
        area = ()
    return make_facet_graph(den, sky, ground, rows, pairs[::2], pairs[1::2], ground_sides=up, ground_areas=area)


def shortwave_transfer(graph, rho, tau, direct, sky, *, reference_irradiance=None, initial=None,
                       iterations=None, relaxation=None, mode="engine", variant="fe", settings=None) -> Transfer:
    """Transfer one or more shortwave windows. The last axis is side; sky broadcasts over windows.

    Engine mode uses the accelerated shortwave check when reference_irradiance
    is supplied (normal direct plus diffuse forcing), otherwise fixed sweeps.
    Exact mode iterates the stationary system to tolerance and uses implicit
    linear derivatives. For each unconverged batch entry it returns the last
    flux values with their gradients stopped; inspect Transfer.converged.
    """
    s = resolve(variant, settings, ("fe",), "shortwave_transfer")
    if iterations is None:
        key = "radiosity_exact_max_iterations" if mode == "exact" else "shortwave_radiosity_max_iterations"
        iterations = s["control." + key]
    batch = s["control.shortwave_radiosity_batch_iterations"] if reference_irradiance is not None else iterations
    return _transfer(graph, rho, tau, 0.0, direct, sky, initial, iterations, relaxation, mode, s,
                     reference_irradiance, batch)


def longwave_transfer(graph, rho, tau, temperature_sunlit, temperature_shaded, sunlit_fraction, sky, *,
                      initial=None, iterations=None, relaxation=None, mode="engine", variant="fe", settings=None) -> Transfer:
    """Transfer mixed-state longwave emission in W m⁻² on oriented facet sides.

    The engine can start its Jacobi sweeps from a previous radiosity field.
    Exact mode uses the same implicit derivative and convergence mask as
    shortwave_transfer. Temperatures are in kelvins.
    """
    s = resolve(variant, settings, ("fe",), "longwave_transfer")
    physical = (rho, tau, temperature_sunlit, temperature_shaded, sunlit_fraction)
    if mode == "engine":
        physical = tuple(jnp.asarray(v, dtype=jnp.float32) for v in physical)
    rho, tau, temperature_sunlit, temperature_shaded, sunlit_fraction = physical
    rho = jnp.clip(jnp.asarray(rho), 0.0, 1.0)
    tau = jnp.clip(jnp.asarray(tau), 0.0, 1.0 - rho)
    emitted = longwave_emission(rho, tau, temperature_sunlit, temperature_shaded, sunlit_fraction, settings=s)
    if iterations is None:
        if mode == "exact":
            key = "radiosity_exact_max_iterations"
        else:
            key = "longwave_radiosity_cold_iterations" if initial is None else "longwave_radiosity_warm_iterations"
        iterations = s["control." + key]
    return _transfer(graph, rho, tau, emitted, 0.0, sky, initial, iterations, relaxation,
                     mode, s, None, iterations)


# 按地面侧权重汇总辐射度。
def _ground_mean(graph, b, sky):
    if graph.ground_side.size == 0:
        return sky
    return jnp.sum(graph.ground_weight.astype(b.dtype) * b[graph.ground_side])


# 归一化有效入射量，无权重时回退到天空值。
def _incoming(graph, b, sky, ground):
    inactive = graph.ground_count == INACTIVE_SIDE
    diffuse = jax.ops.segment_sum(graph.edge_count.astype(b.dtype) * b[graph.neighbor], graph.receiver,
                                  num_segments=b.size, indices_are_sorted=True)
    ground_count = jnp.where(inactive, 0, graph.ground_count)
    value = graph.sky_count.astype(b.dtype) * sky + ground_count.astype(b.dtype) * ground + diffuse
    denominator = graph.denominator.astype(b.dtype)
    safe_den = jnp.where(denominator > 0.0, denominator, 1.0)
    return jnp.where(inactive, 0.0, jnp.where(denominator > 0.0, value / safe_den, sky))


def incident_radiation(graph, radiosity, direct, sky):
    """Incident pass for given radiosities; supports leading batches, without a Jacobi sweep."""
    shape = jnp.broadcast_shapes(graph.denominator.shape, jnp.shape(radiosity), jnp.shape(direct), jnp.shape(sky) + (1,))
    dtype = jnp.result_type(*(jnp.asarray(x) for x in (radiosity, direct, sky)), 1.0)
    b, beam = (jnp.broadcast_to(jnp.asarray(x, dtype), shape) for x in (radiosity, direct))
    skies = jnp.broadcast_to(jnp.asarray(sky, dtype), shape[:-1])
    sides = shape[-1]
    incident = jax.vmap(lambda r, d, sk: _incident(graph, r, d, sk, _ground_mean(graph, r, sk), engine=False))(
        b.reshape((-1, sides)), beam.reshape((-1, sides)), skies.reshape(-1))
    return incident.reshape(shape)


# 叠加直射并限制入射量非负。
def _incident(graph, b, direct, sky, ground, *, engine):
    if engine and jax.config.x64_enabled:
        incident = _incoming(graph, b.astype(jnp.float64), sky.astype(jnp.float64), ground.astype(jnp.float64))
        incident = incident.astype(b.dtype)
    else:
        incident = _incoming(graph, b, sky, ground)
    return jnp.maximum(0.0, incident + direct)


# 恢复批次与面元侧维度，诊断项不含侧轴。
def _transfer(graph, rho, tau, source, direct, sky, initial, iterations, relaxation, mode, s, reference, batch):
    if mode not in ("engine", "exact"):
        raise ValueError(f"unknown transfer mode {mode!r}")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    relaxation = s["control.radiosity_relaxation"] if relaxation is None else relaxation
    shape = jnp.broadcast_shapes(graph.denominator.shape, *(jnp.shape(v) for v in (rho, tau, source, direct)),
                                 jnp.shape(sky) + (1,), (() if reference is None else jnp.shape(reference)) + (1,),
                                 () if initial is None else jnp.shape(initial))
    precision = jnp.result_type(*(jnp.asarray(v) for v in (rho, tau, source, direct, sky)), 1.0)
    dtype = jnp.float32 if mode == "engine" else precision
    sides = shape[-1]
    seed = 0.0 if initial is None else initial
    sw_ref = 0.0 if reference is None else reference
    fields = tuple(jnp.broadcast_to(jnp.asarray(x, dtype), shape).reshape((-1, sides))
                   for x in (rho, tau, source, direct, seed))
    sky_fields = tuple(jnp.broadcast_to(jnp.asarray(x, dtype), shape[:-1]).reshape(-1) for x in (sky, sw_ref))
    # 把单组光学参数和边界值交给图求解器。
    def single(r, t, src, beam, start, sk, ref):
        return _single(graph, r, t, src, beam, start, sk, ref, iterations, relaxation, mode,
                       reference is not None, max(1, batch), s)

    if len(shape) == 1:
        return single(*(x[0] for x in (*fields, *sky_fields)))

    out = jax.vmap(single)(*fields, *sky_fields)
    return Transfer(out.radiosity.reshape(shape), out.incident.reshape(shape),
                    *(x.reshape(shape[:-1]) for x in out[2:]))


# 求单组辐射度、入射和地面项，并报告残差与收敛情况。
def _single(graph, rho, tau, source, beam, initial, sky, reference, iterations, relaxation, mode, adaptive, batch, s):
    opposite = jnp.arange(rho.size, dtype=jnp.int32) ^ 1

    # 本侧反射与对侧透射共同形成出射量。
    def optics(h):
        return rho * h + tau * h[opposite]

    # 用当前辐射度更新地面均值及图上传入量。
    def reflected(b, sk):
        return _incoming(graph, b, sk, _ground_mean(graph, b, sk))

    # 将自身源项与两侧散射组成不动点目标。
    def target(b):
        h = reflected(b, sky) + beam
        return source + rho * h + tau * h[opposite]

    if mode == "exact":
        zero = jnp.zeros_like(sky)
        right = source + optics(reflected(jnp.zeros_like(initial), sky) + beam)
        # 去掉外部天空驱动，构造恒等减散射的线性算子。
        def linear(b):
            return b - optics(reflected(b, zero))

        exact_tol = s["tol.radiosity_exact"]
        # 返回根及随根传递的迭代次数和变化量。
        def solve(_, start):
            value, (count, delta) = _solve_linear(linear, right, start, iterations, exact_tol)
            # custom_root requires floating-point auxiliary tangents. Carry
            # the integer count as bits to preserve its exact int32 value.
            return value, (lax.bitcast_convert_type(count, jnp.float32), delta)

        # 通过自定义线性求解同时支持正向与转置求导。
        def tangent_solve(operator, rhs):
            # 从零初值求解切向系统，只取解向量。
            def solve_tangent(matvec, value):
                return _solve_linear(matvec, value, jnp.zeros_like(value), iterations, exact_tol)[0]

            return lax.custom_linear_solve(operator, rhs, solve_tangent, transpose_solve=solve_tangent)

        # Keep the solver diagnostics outside the linear-solve primitive so
        # nested band batching and forward-mode batching can compose.
        b, (count_bits, delta) = lax.custom_root(
            lambda b: linear(b) - right, initial, solve, tangent_solve, has_aux=True
        )
        performed = lax.bitcast_convert_type(count_bits, jnp.int32)
        converged = delta <= _numerical_tolerance(right, exact_tol)
    else:
        fixed_tolerance = s["tol.radiosity_exact"]
        threshold = (jnp.maximum(s["tol.shortwave_radiosity_floor"], s["tol.shortwave_radiosity_relative"] * reference)
                     if adaptive else _numerical_tolerance(target(initial), fixed_tolerance))
        b, performed, delta = _jacobi(target, initial, iterations, relaxation, adaptive, batch, threshold)
        converged = delta <= threshold

    ground = _ground_mean(graph, b, sky)
    incident = _incident(graph, b, beam, sky, ground, engine=mode == "engine")
    residual = jnp.max(jnp.abs(b - target(b)))
    if mode == "engine":
        converged = jnp.where(performed > 0, delta, residual) <= threshold
    if mode == "exact":
        b, incident, ground = jax.tree.map(
            lambda x: jnp.where(converged, x, lax.stop_gradient(x)), (b, incident, ground)
        )
    return Transfer(b, incident, ground, performed, delta, residual, converged)


# 容差不能小于当前数据幅值对应的舍入尺度。
def _numerical_tolerance(rhs, requested):
    return jnp.maximum(requested, jnp.finfo(rhs.dtype).eps * jnp.max(jnp.abs(rhs)))


# 返回线性系统近似解、迭代次数和最大绝对残差。
def _solve_linear(matvec, rhs, initial, iterations, exact_tol, relaxation=1.0):
    tolerance = _numerical_tolerance(rhs, exact_tol)

    # 仅在残差超限且尚有预算时继续。
    def active(state):
        i, _, residual = state
        return (i < iterations) & (jnp.max(jnp.abs(residual)) > tolerance)

    # 更新近似解后用原始算子重新计算残差。
    def step(state):
        i, x, residual = state
        new = x + relaxation * residual
        return i + 1, new, rhs - matvec(new)

    i, value, residual = lax.while_loop(active, step, (jnp.int32(0), initial, rhs - matvec(initial)))
    return value, (i, jnp.max(jnp.abs(residual)))


# 执行 Jacobi 迭代并保留步数及末次变化量。
def _jacobi(target, initial, iterations, relax, adaptive, batch, threshold):
    # 冻结已停止的解，按检查间隔更新自适应停止标志。
    def step(i, state):
        b, count, delta, stopped = state
        updated = b * (1.0 - relax) + target(b) * relax
        change = jnp.max(jnp.abs(updated - b))
        count = count + jnp.int32(~stopped)
        check = ((i + 1) % batch == 0) | (i + 1 == iterations)
        return (jnp.where(stopped, b, updated), count, jnp.where(stopped, delta, change),
                stopped | (adaptive & check & (change <= threshold)))

    b, count, delta, _ = lax.fori_loop(0, iterations, step, (initial, jnp.int32(0), jnp.zeros((), initial.dtype), False))
    return b, count, delta
