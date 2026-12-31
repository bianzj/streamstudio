"""Building wall / roof column (``storage.wall``), JAX.

The backward-Euler solve in facetphysics::wallResponse
(models/engine/shared/physics/energyphysics.h) takes a prescribed outer
surface temperature and a Robin boundary at the indoor face. :func:`make_slab`
builds the :class:`WallSlab`. The cells of a layer are bounded by
``param.soil.wall_edge_fractions``.

The number of layers is static (it fixes the number of cells), the layer properties are traced numbers, so thickness,
conductivity and heat capacity of every layer are differentiable. The Thomas elimination differentiates exactly.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from streamjax.core.settings import default_settings, resolve


class EdgeFractions(tuple):
    """Cell-edge fractions of a layer, carried by :class:`WallSlab` as static data (a pytree node without leaves)."""


jax.tree_util.register_pytree_node(EdgeFractions, lambda x: ((), tuple(x)), lambda aux, _: EdgeFractions(aux))


# 从面元默认设置取得墙层内的分格边界比例。
def _default_fractions():
    return EdgeFractions(default_settings("fe")["param.soil.wall_edge_fractions"])


class WallSlab(NamedTuple):
    """Layer properties from the outer to the inner face. ``thickness``, ``conductivity``, ``capacity`` have shape (layers,).

    ``layers`` (the length of those arrays) is the static layer count. ``indoor_k`` (K) and ``indoor_coefficient``
    (W m-2 K-1, convection + radiation h_in) describe the indoor air. ``edge_fractions`` (static) are the cell edges of a
    layer; ``None`` means ``param.soil.wall_edge_fractions`` of the fe defaults.
    """
    thickness: jnp.ndarray
    conductivity: jnp.ndarray
    capacity: jnp.ndarray
    indoor_k: jnp.ndarray
    indoor_coefficient: jnp.ndarray
    edge_fractions: EdgeFractions | None = None

    # 优先选择墙体自定义分格，未指定时使用默认值。
    @property
    def fractions(self) -> tuple:
        return self.edge_fractions if self.edge_fractions is not None else _default_fractions()

    # 相邻分格边界组成一个计算单元。
    @property
    def cells_per_layer(self) -> int:
        return len(self.fractions) - 1

    # 按厚度数组首维确定材料层数。
    @property
    def layers(self) -> int:
        return int(self.thickness.shape[0])

    # 将材料层数乘每层网格数得到总单元数。
    @property
    def cells(self) -> int:
        return self.layers * self.cells_per_layer

    # 由全局单元号定位所属材料层。
    def _layer(self, i):
        return i // self.cells_per_layer

    # 按相邻边界的比例差分配当前层厚度。
    def width(self, i):
        fr = self.fractions
        j = i % self.cells_per_layer
        return self.thickness[self._layer(i)] * (fr[j + 1] - fr[j])

    # 查取单元所在材料层的导热率。
    def cell_conductivity(self, i):
        return self.conductivity[self._layer(i)]

    # 查取单元所在材料层的热容。
    def cell_capacity(self, i):
        return self.capacity[self._layer(i)]

    def inner_conductance(self, i):
        """Conductance between cells i-1 and i (0 < i < cells)."""
        if i % self.cells_per_layer:
            return self.cell_conductivity(i) / (0.5 * (self.width(i) + self.width(i - 1)))
        return 1.0 / (0.5 * self.width(i - 1) / self.cell_conductivity(i - 1) + 0.5 * self.width(i) / self.cell_conductivity(i))

    # 以首格半宽计算外表面的单位面积热导。
    def surface_conductance(self):
        return self.cell_conductivity(0) / (0.5 * self.width(0))

    # 将末格半宽热阻与室内对流热阻串联。
    def indoor_conductance(self):
        last = self.cells - 1
        return 1.0 / (0.5 * self.width(last) / self.cell_conductivity(last) + 1.0 / self.indoor_coefficient)

    def indoor_flux(self, profile):
        """Heat flux from the innermost cell to the indoor air (W m-2, towards the room positive)."""
        return self.indoor_conductance() * (profile[self.cells - 1] - self.indoor_k)

    # 用室内侧热通量反推内壁表面绝对温度。
    def inner_surface_k(self, profile):
        return self.indoor_k + self.indoor_flux(profile) / self.indoor_coefficient

    def heat(self, profile):
        """Heat content per wall area, sum(C_i w_i T_i) (J m-2, referenced to 0 K)."""
        return sum(self.cell_capacity(i) * self.width(i) * profile[i] for i in range(self.cells))

    def steady_profile(self, surface_k):
        """Steady conduction between the surface and the indoor air."""
        fr = self.fractions
        resistance = sum(self.thickness[l] / self.conductivity[l] for l in range(self.layers))
        total = resistance + 1.0 / self.indoor_coefficient
        out, before = [], 0.0
        for i in range(self.cells):
            j = i % self.cells_per_layer
            l = self._layer(i)
            if i and not j:
                before = before + self.thickness[l - 1] / self.conductivity[l - 1]
            depth = self.thickness[l] * 0.5 * (fr[j] + fr[j + 1])
            out.append(surface_k + (self.indoor_k - surface_k) * (before + depth / self.conductivity[l]) / total)
        return jnp.stack(out)


def make_slab(thickness, conductivity, capacity, indoor_k=None, indoor_coefficient=None, *, variant="fe",
              settings=None) -> WallSlab:
    """Wall slab from per-layer arrays (scalars broadcast). ``indoor_k`` / ``indoor_coefficient`` default to
    ``param.wall.indoor_temperature_default`` (297.15 K) / ``param.unified.indoor_convection`` (7.69 W m-2 K-1;
    2026-12-08 公式统一（规范 §1.18）：Robin 边界 h_in = 7.69，ISO 6946 Rsi = 0.13，原 8；2026-12-09 方法选项（决定 #14）：
    indoorHeatTransferCoefficient 的缺省只在共用库常数，原 param.wall.indoor_coefficient_default 已删除)."""
    s = resolve(variant, settings, ("fe",), "make_slab")
    if indoor_k is None:
        indoor_k = s["param.wall.indoor_temperature_default"]
    if indoor_coefficient is None:
        indoor_coefficient = s["param.unified.indoor_convection"]
    t = jnp.atleast_1d(jnp.asarray(thickness, dtype=float))
    return WallSlab(t, jnp.broadcast_to(jnp.atleast_1d(jnp.asarray(conductivity, dtype=float)), t.shape),
                    jnp.broadcast_to(jnp.atleast_1d(jnp.asarray(capacity, dtype=float)), t.shape),
                    jnp.asarray(indoor_k, dtype=float), jnp.asarray(indoor_coefficient, dtype=float),
                    EdgeFractions(s["param.soil.wall_edge_fractions"]))


class WallResponse(NamedTuple):
    """T_i(new) = offset_i + slope_i * T_surface(new); ``conductance`` is the surface-to-first-cell conductance."""
    offset: jnp.ndarray
    slope: jnp.ndarray
    conductance: jnp.ndarray

    # 由首格温度响应修正墙表面热导。
    def flux_slope(self):
        return self.conductance * (1.0 - self.slope[0])

    def flux(self, surface):
        """Heat flux into the wall (W m-2), positive inward."""
        return self.conductance * ((1.0 - self.slope[0]) * surface - self.offset[0])

    # 将外表温度代入各墙格的仿射响应。
    def profile(self, surface):
        return self.offset + self.slope * surface


def wall(previous, slab: WallSlab, dt, inner_source=0.0, *, variant="fe", settings=None) -> WallResponse:
    """Backward-Euler response of the wall column to its surface temperature (``facetphysics::wallResponse``).

    ``previous``: (cells,) profile at the previous step (K). ``inner_source`` (W m-2) is internal heat released in the
    innermost cell. Validity of the inputs (positive properties, thickness limits) is the caller's responsibility. The cell
    layout is the slab's own (see :func:`make_slab`).
    """
    resolve(variant, settings, ("fe",), "wall")
    return _wall_fe(previous, slab, dt, inner_source)


# 组装逐格温度响应和外表面热导。
def _wall_fe(previous, slab, dt, inner_source):
    n = slab.cells
    upper, diagonal, rhs, boundary = [None] * n, [None] * n, [None] * n, [None] * n
    for i in range(n):
        width = slab.width(i)
        up = slab.inner_conductance(i) if i else slab.surface_conductance()
        down = slab.inner_conductance(i + 1) if i + 1 < n else slab.indoor_conductance()
        storage = slab.cell_capacity(i) * width / dt
        diagonal[i] = storage + up + down
        upper[i] = -down if i + 1 < n else 0.0
        rhs[i] = storage * previous[i] + (down * slab.indoor_k if i + 1 == n else 0.0)
        if i + 1 == n:
            rhs[i] = rhs[i] + inner_source
        boundary[i] = up if i == 0 else 0.0
        if i:
            factor = -up / diagonal[i - 1]
            diagonal[i] = diagonal[i] - factor * upper[i - 1]
            rhs[i] = rhs[i] - factor * rhs[i - 1]
            boundary[i] = boundary[i] - factor * boundary[i - 1]
    offset, slope = [None] * n, [None] * n
    for i in range(n - 1, -1, -1):
        offset[i] = (rhs[i] - (upper[i] * offset[i + 1] if i + 1 < n else 0.0)) / diagonal[i]
        slope[i] = (boundary[i] - (upper[i] * slope[i + 1] if i + 1 < n else 0.0)) / diagonal[i]
    return WallResponse(jnp.stack(offset), jnp.stack(slope), jnp.asarray(slab.surface_conductance()))
