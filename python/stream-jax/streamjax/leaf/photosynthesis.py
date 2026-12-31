"""Leaf photosynthesis and stomatal resistance (``leaf.photosynthesis.*``), JAX.

Entry functions:

* :func:`collatz`   ``leaf.photosynthesis.collatz@fe``: whole-leaf stomatal resistance, Collatz C3/C4 + Ball-Berry with a
  self-consistent Ci (FacetEB ``leafStomatalResistance``, ``vegetationTemperatureMethod == 0``,
  ``H:shader/faceteb/energy_math.glsl:88-156``). Former ``diffinv.leaf.collatz_resistance``. STREAM uses explicit Ci and a conductance floor.
* :func:`farquhar`  ``leaf.photosynthesis.farquhar@fe`` / ``@ve``: Farquhar C3 / von Caemmerer C4 + Ball-Berry,
  ``(gross, net, ci_ppm, resistance)``. ``variant="fe"`` is ``facetrt/leafbiochemistry.h`` (residual conductance g0, clamp
  [rs_min, rs_max]); ``variant="ve"`` is ``shader/voxeleb/biochemical_m12.comp`` ``biochemicalResistance`` (no g0, rs_max
  whenever the net assimilation is not positive). Replaces ``resistance_model="facet" / "voxeleb"``.
* :class:`LeafParams` (C3/C4 static, ``facetbio::LeafBiochemistry`` defaults).

2026-12-08 公式统一（规范 §1.13，docs/param-audit/formula-spec.md）：st、fe、ve 的 Collatz（方法 0）与 Farquhar
（方法 1）都用同一个自洽 Ball–Berry（:func:`ball_berry` → ``ue.ball_berry_solve``）：叶面水汽压
e_s = (gb·ea + gs·ei)/(gb + gs)、RH_s = e_s/es(T_leaf)，叶面 CO2 Cs = Ca − 1.37A/gb，gs = g0 + m·A·RH_s/Cs，对 Ci 二分
（共用库缺省 40 次、Ci 容差 1e-6 ppm，``[common.param.unified]``，与 C++/GLSL 同值），JAX 下收敛点按隐函数定理传导数。原 st 的 RH = ea/es、Cs = Ca 显式 Ci 与 gs 下限、ve 的显式 Ci
与 g0 并联、fe 的叶面湿度外部迭代都已删除。gb 由调用方给的叶片整条空气动力阻抗换成摩尔（``boundary_resistance``）。
Farquhar：slope = m·stress，Ci 下限 C3 为 Γ*、C4 为 9.9 ppm（MD12 原值），g0 = ``ball_berry0``（fe、ve 相同）。

Conventions: temperatures K, pressures hPa, PAR in the engine's units, resistances s m-1, CO2 ppm. ``max`` / ``min`` /
``clip`` are kept as the engine has them (one-sided subgradients at kinks). Requires ``jax_enable_x64``.

The Ci solve: ``ci_mode="engine"`` uses the shared-library bisection controls (``ball_berry_max_iterations`` /
``ball_berry_tolerance``); ``"exact"`` uses ``tol.collatz_ci_ppm_exact`` / ``control.collatz_ci_max_iterations_exact``. The derivative is the implicit one of the converged equation in both cases.

Settings read: ``param.collatz.*``, ``param.leaf.o2_permil``, ``param.leaf.rs_min`` / ``rs_max``, ``const.molar_mass_air``
(molar ↔ velocity conductance with n_air = air_density/M_air; the air density is an argument), ``const.kelvin`` and the
vapour-pressure keys. The Farquhar temperature responses (activation energies, Q10 references, electron-transport
constants), the Q10 formalism (0.1 per K about 298.15 K) and the Ball-Berry ratio 1.6 / 0.625 are formula coefficients and
stay literal.
"""
from __future__ import annotations

from math import log
from struct import pack, unpack
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from streamjax.core.settings import default_settings, resolve
from streamjax.flux.vapor import _saturation, _saturation_st
from streamjax.leaf.depth_decline import _depth_decline
from streamjax.physics import unified_exchange as ue

_F = ("vcmax25", "ball_berry_slope", "ball_berry0", "rd_param", "kv", "stress", "temp_corr", "tparam",
      "annual_temperature", "beta", "qls", "sustained_npq")
CLOSED = default_settings("fe")["param.leaf.rs_max"]      # stomata closed: resistance cap (s m-1), 625000
sg = lax.stop_gradient


@jax.tree_util.register_pytree_node_class
class LeafParams:
    """facetbio::LeafBiochemistry. ``c4`` is static; every other field is a (traceable) number.

    Defaults are the engine's. ``temp_corr`` is the engine's ``temperatureCorrection`` (0/1, Collatz only) and ``tparam``
    its five Collatz temperature-response parameters.
    """

    # 记录光合途径和各项生化、气孔参数。
    def __init__(self, c4=False, vcmax25=60.0, ball_berry_slope=8.0, ball_berry0=0.01, rd_param=0.015, kv=0.6396,
                 stress=1.0, temp_corr=0.0, tparam=(0.2, 0.3, 288.0, 313.0, 328.0), annual_temperature=25.0,
                 beta=0.507, qls=1.0, sustained_npq=0.0):
        self.c4 = bool(c4)
        for k, v in dict(vcmax25=vcmax25, ball_berry_slope=ball_berry_slope, ball_berry0=ball_berry0, rd_param=rd_param,
                         kv=kv, stress=stress, temp_corr=temp_corr, tparam=tparam, annual_temperature=annual_temperature,
                         beta=beta, qls=qls, sustained_npq=sustained_npq).items():
            setattr(self, k, v)

    def tree_flatten(self):
        """Keep the C3/C4 pathway static and expose the numeric fields as PyTree children."""
        return tuple(getattr(self, k) for k in _F), self.c4

    @classmethod
    def tree_unflatten(cls, c4, children):
        """Restore the PyTree with its static pathway and original numeric fields."""
        obj = object.__new__(cls)
        obj.c4 = c4
        for k, v in zip(_F, children):
            setattr(obj, k, v)
        return obj

    def replace(self, **kw):
        """Return a copy with selected numeric fields replaced and the same pathway."""
        d = {k: getattr(self, k) for k in _F}
        d.update(kw)
        return LeafParams(self.c4, **d)

    # 按固定字段顺序显示叶参数，便于核查取值。
    def __repr__(self):
        return "LeafParams(c4=%s, %s)" % (self.c4, ", ".join(f"{k}={getattr(self, k)}" for k in _F))


# ------------------------------------------------------------------------------------------------ Collatz (method 0)
class StreamLeafParams(NamedTuple):
    """STREAM per-class photosynthesis parameters; Vcmax and pathway may be batched."""

    pathway: int
    vcmax25: float
    ball_berry_slope: float
    g0_mol: float
    respiration_ratio: float
    stress: float
    temperature_correction: bool
    temperature_params: tuple[float, ...]


def stream_leaf_params(pathway=3, *, settings=None) -> StreamLeafParams:
    """Create STREAM leaf parameters with the original native float defaults."""
    s = resolve("st", settings, ("st",), "stream_leaf_params")

    def native_float(value):
        """Round a configured default through the native float32 representation."""
        return unpack("f", pack("f", value))[0]

    c = s.section("param.class_defaults")
    return StreamLeafParams(
        pathway, native_float(c["vcmax25"]), native_float(c["ball_berry_slope"]), s["param.leaf.g0_mol"],
        native_float(c["respiration_ratio"]), native_float(c["stress"]), c["temperature_correction"],
        tuple(native_float(v) for v in c["temperature_params"]),
    )


def _quadratic_root(a, b, c, larger):
    """Smaller (larger=False) or larger root of a x^2 + b x + c, cancellation free; NaN where the discriminant is negative.

    ``a`` is a non-zero constant here. ``larger`` may be a traced boolean array.
    """
    disc = b * b - 4.0 * a * c
    bad = disc < -1.0e-12 * (b * b + jnp.abs(4.0 * a * c))
    pos = disc > 0
    radical = jnp.where(pos, jnp.sqrt(jnp.where(pos, disc, 1.0)), 0.0)
    q = -0.5 * (b + jnp.where(b < 0.0, -radical, radical))
    q_safe = jnp.where(q == 0.0, 1.0, q)
    r = jnp.where(larger == (b < 0.0), q / a, c / q_safe)
    r = jnp.where(radical == 0.0, -b / (2.0 * a), r)
    return jnp.where(bad, jnp.nan, r)


class _Collatz:
    """Everything the Collatz resistance needs, built once per argument set (single source of the formulas)."""

    # 将总同化函数与呼吸项组合成依赖胞间 CO₂ 的净同化函数。
    def __init__(self, leaf, T, par, vapor_pressure, pressure, rel_depth, co2, s=None, oxygen=None):
        s = default_settings("fe") if s is None else s
        k = lambda name: s["param.collatz." + name]
        c4 = self.c4 = leaf.c4
        vcmax25 = _depth_decline(leaf.vcmax25, leaf.kv, rel_depth)
        self.ppm2bar = 1.0e-6 * (pressure * 1.0e-3)
        oxygen = s["param.leaf.o2_permil"] if oxygen is None else oxygen
        o = 0.0 if c4 else oxygen * 1.0e-3 * (pressure * 1.0e-3)
        tc, tp = leaf.temp_corr, leaf.tparam
        qt = 0.1 * (T - 298.15) * tc
        th = 1.0 + tc * jnp.exp(tp[1] * (T - tp[3]))
        tl = 1.0 + tc * jnp.exp(tp[0] * (tp[2] - T))
        cache = {}

        # 缓存重复使用的 Q10 温度响应项。
        def q10(name):                                     # exp(ln(Q10) * qt), one evaluation per distinct Q10 value
            x = k(name)
            if x not in cache:
                cache[x] = jnp.exp(jnp.log(x) * qt)
            return cache[x]

        kc, ko = k("kc25") * q10("q10_kc"), k("ko25") * q10("q10_ko")
        kpep = vcmax25 / k("kpep_divisor") * 1.0e6 * q10("q10_kpep")
        vcmax = vcmax25 * q10("q10_vcmax") / (th * tl if c4 else th) * leaf.stress
        specificity = k("specificity25") * q10("q10_specificity")
        e_vs = q10("q10_kpep")
        self.rd = leaf.rd_param * vcmax25 * q10("q10_rd") / (1.0 + jnp.exp(k("rd_temperature_slope") * (T - tp[4])))
        kd = jnp.maximum(k("kd_floor"), k("kd_slope") * (T - s["const.kelvin"]) + k("kd_offset"))
        je = 0.5 * k("kp") / (k("kf") + kd + k("kp")) * jnp.maximum(0.0, par)
        gamma_star = 0.5 * o / specificity
        # 2026-12-08 公式统一（规范 §1.13）：湿度与叶面 CO2 在 ball_berry() 中自洽处理，这里只给 A(Ci)
        self.slope = leaf.ball_berry_slope
        self.co2 = co2
        self.min_ci_fraction = k("min_ci_c4") if c4 else k("min_ci_c3")
        self.min_ci = self.min_ci_fraction * co2
        self.intercept = jnp.maximum(0.0, leaf.ball_berry0)
        dark = (par <= 0.0) | (self.slope <= 0.0) | (leaf.stress <= 0.0)
        ppm2bar = self.ppm2bar
        theta_cv, theta_vs = k("theta_cv"), k("theta_vs")

        def gross(ci_ppm):
            """Evaluate gross assimilation at intercellular CO₂ supplied in ppm."""
            ci = ci_ppm * ppm2bar
            if c4:
                vc, vs, ve = vcmax, kpep * ci, je / 6.0
            else:
                michaelis = kc * (1.0 + o / ko)
                den_c = michaelis + ci
                vc = jnp.where(den_c > 0.0, vcmax * (ci - gamma_star) / jnp.where(den_c > 0.0, den_c, 1.0), 0.0)
                vs = vcmax25 / 2.0 * e_vs
                den_e = ci + 2.0 * gamma_star
                ve = jnp.where(den_e > 0.0, je * (ci - gamma_star) / jnp.where(den_e > 0.0, den_e, 1.0) / 5.0, 0.0)
            v = _quadratic_root(theta_cv, -(vc + ve), vc * ve, vc < 0.0)
            return jnp.where(dark, 0.0, _quadratic_root(theta_vs, -(v + vs), v * vs, False))

        self.gross = gross
        self.assimilation = lambda ci_ppm: gross(ci_ppm) - self.rd



def _boundary_molar(boundary_resistance, air_density):
    """gb (mol m-2 s-1) from the whole leaf aerodynamic resistance (s m-1, per one-sided leaf area); ``None`` means
    gb -> infinity (leaf surface = ambient air)."""
    if boundary_resistance is None:
        return 1.0e6
    r = jnp.maximum(jnp.asarray(boundary_resistance), 1.0e-6)
    return ue.velocity_to_molar(1.0 / r, air_density, xp=jnp)


def ball_berry(assimilation, co2, boundary_resistance, vapor_pressure, temperature, g0, slope, ci_min_fraction,
               air_density, *, tolerance=None, max_iterations=None, loop_unroll=0):
    """Self-consistent Ball-Berry (规范 §1.13, ``ue.ball_berry_solve``; one solver for st, fe and ve).

    ``assimilation(ci_ppm)`` is the net assimilation (umol m-2 s-1); ``vapor_pressure`` the ambient ea (hPa);
    ei = es(T_leaf) by the unified Tetens. Returns the ue result dict (ci, cs, gs [mol m-2 s-1], a, es, rhs, ...).
    """
    ei = ue.saturation_vapour_pressure(temperature, xp=jnp)
    gb = _boundary_molar(boundary_resistance, air_density)
    return ue.ball_berry_solve(assimilation, co2, gb, vapor_pressure, ei, g0, slope, ci_min_fraction,
                               max_iterations=max_iterations, tolerance=tolerance, xp=jnp, loop_unroll=loop_unroll)


def _molar_resistance(gs, air_density, rs_min, rs_max):
    """rs = 1/(gs M_air / rho) clipped to [rs_min, rs_max]; gs <= 0 gives rs_max."""
    conductance = ue.molar_to_velocity(gs, air_density, xp=jnp)
    positive = conductance > 0.0
    return jnp.where(positive, jnp.clip(1.0 / jnp.where(positive, conductance, 1.0), rs_min, rs_max), rs_max)


def collatz(leaf: LeafParams | StreamLeafParams, temperature, par, vapor_pressure, pressure, rel_depth, co2, air_density,
            ci_mode="engine", *, oxygen=None, boundary_resistance=None, variant="fe", settings=None):
    """Return stomatal resistance in s m-1 from Collatz C3/C4 and the self-consistent Ball-Berry (规范 §1.13).

    Temperature in K, PAR in umol photons m-2 s-1, pressures in hPa, CO2 in ppm. ``vapor_pressure`` is the ambient
    (local-air) vapour pressure and ``boundary_resistance`` the whole leaf aerodynamic resistance per one-sided leaf area
    (s m-1; fe: canopy().leaf_resistance; st: LAI x ground-area leaf resistance; ve: half the per-face resistance);
    ``None`` means gb -> infinity. ``ci_mode="exact"`` (fe) uses the ``*_exact`` bisection controls. STREAM takes
    StreamLeafParams and ignores rel_depth; VoxelEB takes the node oxygen (per mille).
    """
    s = resolve(variant, settings, ("fe", "ve", "st"), "collatz")
    if variant == "st":
        return _collatz_st(leaf, temperature, par, vapor_pressure, pressure, co2, air_density, s, boundary_resistance,
                           ci_mode)
    if variant == "ve":
        return _collatz_ve(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, air_density, oxygen, s,
                           boundary_resistance).resistance
    return _collatz_fe(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, air_density, ci_mode, s,
                       boundary_resistance)


class VoxelPhotosynthesis(NamedTuple):
    """Per-leaf assimilation rates, Ci in ppm, resistance in s m⁻¹ and validity.

    Gross and net rates are in µmol CO₂ m⁻² s⁻¹ per one-sided leaf area.
    """
    gross: jnp.ndarray
    net: jnp.ndarray
    ci_ppm: jnp.ndarray
    resistance: jnp.ndarray
    valid: jnp.ndarray


def voxel_collatz(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, air_density, *,
                  oxygen=None, boundary_resistance=None, settings=None) -> VoxelPhotosynthesis:
    """Return VoxelEB method-0 assimilation, resistance and elementwise validity."""
    s = resolve("ve", settings, ("ve",), "voxel_collatz")
    return _collatz_ve(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, air_density, oxygen, s,
                       boundary_resistance)


def _collatz_ve(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, air_density, oxygen, s,
                boundary_resistance=None):
    """Method 0 with the unified Ball-Berry; Ca is the local CO2 (规范 §1.13); per-element validity mask."""
    m = _Collatz(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, s, oxygen)
    r = ball_berry(m.assimilation, co2, boundary_resistance, vapor_pressure, temperature, m.intercept, m.slope,
                   m.min_ci_fraction, air_density, loop_unroll=s.get("control.ci_loop_unroll", 0))
    ci = r["ci"]
    gross = jnp.where(co2 == 0.0, 0.0, m.gross(ci))
    net = gross - m.rd
    resistance = _molar_resistance(r["gs"], air_density, s["param.leaf.rs_min"], s["param.leaf.rs_max"])
    density = air_density / (s["const.molar_mass_air"] * 1.0e-3)
    valid = (jnp.isfinite(gross) & jnp.isfinite(net) & jnp.isfinite(ci) & (ci >= 0.0)
             & jnp.isfinite(resistance) & (resistance >= 0.0) & (temperature > 0.0)
             & jnp.isfinite(pressure) & (pressure > 0.0) & jnp.isfinite(density) & (density > 0.0)
             & jnp.isfinite(par) & (par >= 0.0) & jnp.isfinite(vapor_pressure) & (vapor_pressure >= 0.0)
             & (leaf.vcmax25 >= 0.0) & (leaf.kv >= 0.0) & (leaf.ball_berry_slope >= 0.0)
             & (leaf.rd_param >= 0.0) & (leaf.stress >= 0.0) & (leaf.stress <= 1.0))
    if oxygen is not None:
        valid &= jnp.isfinite(oxygen) & (oxygen >= 0.0)
    return VoxelPhotosynthesis(gross, net, ci, resistance, valid)


def _smaller_root_st(a, b, c):
    """Use STREAM's smaller quadratic root with the radicand floored at zero."""
    discriminant = b * b - 4.0 * a * c
    positive = discriminant > 0.0
    root = jnp.where(positive, jnp.sqrt(jnp.where(positive, discriminant, 1.0)), 0.0)
    return (-b - root) / (2.0 * a)


def _collatz_st(leaf, temperature, par, vapor_pressure, pressure, co2, density, s, boundary_resistance=None,
                ci_mode="engine"):
    """Compute STREAM C3/C4 resistance from the class parameters and node air."""
    k = s.section("param.collatz")
    c4 = leaf.pathway == 4
    active = (leaf.pathway == 3) | c4
    p = jnp.maximum(pressure, s["limit.pressure_min"])
    ppm_to_bar = 1e-6 * (p * 1e-3)
    oxygen = jnp.where(c4, 0.0, s["param.leaf.o2_permil"] * 1e-3 * (p * 1e-3))
    co2 = s["param.leaf.co2_ppm"] if co2 is None else co2
    cs = co2 * ppm_to_bar

    slti, shti, thl, thh, trdm = leaf.temperature_params
    tc = leaf.temperature_correction
    qt = k["temperature_response_rate"] * (temperature - k["reference_temperature"]) * tc

    # 用指定系数的对数和温度指数计算 Q10 响应。
    def q10(name):
        return jnp.exp(log(k[name]) * qt)

    th = 1.0 + tc * jnp.exp(shti * (temperature - thh))
    tl = 1.0 + tc * jnp.exp(slti * (thl - temperature))
    vcmax25 = leaf.vcmax25
    vcmax = vcmax25 * q10("q10_vcmax") / jnp.where(c4, th * tl, th) * leaf.stress
    kc, ko = k["kc25"] * q10("q10_kc"), k["ko25"] * q10("q10_ko")
    michaelis = kc * (1.0 + oxygen / ko)
    kpep = vcmax25 / k["kpep_divisor"] * 1e6 * q10("q10_kpep")
    export_c3 = vcmax25 / 2.0 * q10("q10_kpep")
    specificity = k["specificity25"] * q10("q10_specificity")
    rd = leaf.respiration_ratio * vcmax25 * q10("q10_rd")
    rd /= 1.0 + jnp.exp(k["rd_temperature_slope"] * (temperature - trdm))

    kd = jnp.maximum(k["kd_floor"], k["kd_slope"] * (temperature - s["const.kelvin"]) + k["kd_offset"])
    po = k["kp"] / (k["kf"] + kd + k["kp"])
    je = 0.5 * po * par
    gamma = 0.5 * oxygen / specificity

    min_fraction = jnp.where(c4, k["min_ci_c4"], k["min_ci_c3"])

    def assimilation(ci_ppm):
        """Net assimilation (umol m-2 s-1) at Ci in ppm (STREAM Collatz, energy.cpp)."""
        ci = ci_ppm * ppm_to_bar
        vc = jnp.where(c4, vcmax, vcmax * (ci - gamma) / (michaelis + ci))
        vs = jnp.where(c4, kpep * ci, export_c3)
        ci_denominator = jnp.where(c4, 1.0, ci + 2.0 * gamma)
        ve_c3 = je * (ci - gamma) / ci_denominator * k["quantum_efficiency_c3"]
        ve = jnp.where(c4, je * k["quantum_efficiency_c4"], ve_c3)
        v = _smaller_root_st(k["theta_cv"], -(vc + ve), vc * ve)
        return _smaller_root_st(k["theta_vs"], -(v + vs), v * vs) - rd

    # 2026-12-08 公式统一（规范 §1.13）：原 RH = ea/es(Tl)、Cs = Ca 的显式 Ci 与 gs = max(1.6A/(Cs − Ci), g0) 改为统一自洽解
    # ci_mode="exact"（STREAM JAX 精确节点）收紧二分，使有限差分与隐函数导数一致；engine 用库缺省（40 次、1e-6 ppm）
    tol, n_iter = ((s["tol.collatz_ci_ppm_exact"], s["control.collatz_ci_max_iterations_exact"])
                   if ci_mode == "exact" else (None, None))
    result = ball_berry(assimilation, co2, boundary_resistance, vapor_pressure, temperature, leaf.g0_mol,
                        leaf.ball_berry_slope, min_fraction, density, tolerance=tol, max_iterations=n_iter)
    gs = result["gs"]
    molar_density = density / (s["const.molar_mass_air"] * 1e-3)
    usable = active & (gs > 0.0)
    return jnp.where(usable, molar_density / jnp.where(gs > 0.0, gs, 1.0), s["param.leaf.rs_no_photosynthesis"])


def _collatz_fe(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, air_density, ci_mode, s,
                boundary_resistance=None):
    """Collatz A(Ci) with the unified Ball-Berry; ``ci_mode="exact"`` tightens the bisection."""
    m = _Collatz(leaf, temperature, par, vapor_pressure, pressure, rel_depth, co2, s)
    if ci_mode == "engine":
        # 2026-12-08 公式统一（规范 §1.13）：二分控制用共用库缺省（[common.param.unified] ball_berry_max_iterations /
        # ball_berry_tolerance，40 次 / 1e-6 ppm，与 C++/GLSL 同值；原 fe 键 tol.collatz_ci_ppm / control.collatz_ci_max_iterations 已删）
        tol, n_iter = None, None
    else:
        tol, n_iter = s["tol.collatz_ci_ppm_exact"], s["control.collatz_ci_max_iterations_exact"]
    r = ball_berry(m.assimilation, co2, boundary_resistance, vapor_pressure, temperature, m.intercept, m.slope,
                   m.min_ci_fraction, air_density, tolerance=tol, max_iterations=n_iter)
    return _molar_resistance(r["gs"], air_density, s["param.leaf.rs_min"], s["param.leaf.rs_max"])


# ------------------------------------------------------------------------------------------------ Farquhar (method != 0)
def farquhar(leaf: LeafParams, temperature, par, relative_humidity, pressure, rel_depth, co2, air_density, *, oxygen=None,
             vapor_pressure=None, boundary_resistance=None, variant="fe", settings=None):
    """Farquhar C3 / von Caemmerer C4 + Ball-Berry. Returns ``(gross, net, ci_ppm, resistance)``.

    Temperature is in K, pressure in hPa, CO₂ in ppm, oxygen in per mille
    and relative humidity a fraction. Assimilation is in µmol CO₂ m⁻² s⁻¹
    and resistance in s m⁻¹.

    For illuminated C3 leaves the native rate formulas require a nonzero
    intercellular CO₂ concentration when the oxygen compensation point is zero.

    Closed form (no iteration): Ci follows from Ball-Berry directly. ``gross`` is floored at 0 like the engine's result.

    The same photosynthesis model exists twice in stream-engine: ``facetrt/leafbiochemistry.h`` (FacetEB, ``variant="fe"``) and
    ``shader/voxeleb/biochemical_m12.comp`` (VoxelEB, ``variant="ve"``). Their assimilation is identical (checked against
    both); they differ in how the stomatal resistance is formed from it: ``fe`` adds the residual conductance
    ``ball_berry0`` and returns ``1 / conductance`` clamped to [rs_min, rs_max]; ``ve`` is the shader's
    ``biochemicalResistance``: no residual conductance, resistance rs_max whenever the net assimilation is not positive.

    ``air_density`` (kg m-3) is the node's moist-air density (FacetEB: the node ``airDensity``; VoxelEB: ``RHOA`` computed
    from ``ubom.meteo``). Both variants convert with n_air = ρ/M_air (2026-11-28 unification B2.1/B2.2; before: g0 with
    R·T/p and the assimilation term with the constant 1.2047/28.96).
    """
    s = resolve(variant, settings, ("fe", "ve"), "farquhar")
    return _farquhar(leaf, temperature, par, relative_humidity, pressure, rel_depth, co2, air_density, variant, s, oxygen,
                     vapor_pressure, boundary_resistance)


def _farquhar(leaf, temperature, par, relative_humidity, pressure, rel_depth, co2, air_density, variant, s, oxygen=None,
              vapor_pressure=None, boundary_resistance=None):
    """Evaluate shared assimilation, then use the engine's resistance formula."""
    c4 = leaf.c4
    T = temperature
    ref, gas = 298.15, 8.31
    p_pa = pressure * 100.0
    ppm2bar = p_pa * 1.0e-11
    cs = co2 * ppm2bar
    oxygen = (s["param.leaf.o2_permil"] if oxygen is None else oxygen) * p_pa * 1.0e-8
    vcmo = _depth_decline(leaf.vcmax25, leaf.kv, rel_depth)
    rt = gas * T / 1000.0
    rt_ref = gas * ref / 1000.0
    arr = lambda ea: jnp.exp(ea * (T - ref) / (ref * rt))
    peaked = lambda ea, ed, s_: arr(ea) * (1.0 + jnp.exp((ref * s_ - ed) / rt_ref)) / (1.0 + jnp.exp((T * s_ - ed) / rt))
    rd = leaf.rd_param * vcmo * arr(46.39)
    specificity = 2862.0 / arr(37.83)
    ann = leaf.annual_temperature
    vcmax = vcmo * (peaked(67.29, 144.57, 0.472) if c4 else peaked(71.51, 200.0, (-1.07 * ann + 668.0) / 1000.0))
    jmax = vcmo * ((40.0 / 6.0) * peaked(77.9, 191.9, 0.627) if c4 else 2.68 * peaked(49.88, 200.0, (-0.75 * ann + 660.0) / 1000.0))
    qt = (T - ref) / 10.0
    kc = (944.0 * jnp.power(2.1, qt) if c4 else 404.9 * arr(79.43)) * ppm2bar
    ko = (633.0 * jnp.power(1.2, qt) if c4 else 278.4 * arr(36.38)) * p_pa * 1.0e-8

    kf, kd = 3.0e7, 1.0e8
    kpsii = (kd + kf) * 0.88 / 0.12
    kps = kpsii * leaf.qls
    denominator = kps + kf + kd + leaf.sustained_npq * (kf + kd)
    theta = (kps - 1.95e8 * leaf.qls) / denominator
    excitation = leaf.beta * par * kps / denominator
    capacity = jmax * leaf.qls
    sm = excitation + capacity
    disc = sm * sm - 4.0 * theta * excitation * capacity
    root = jnp.where(disc > 0.0, jnp.sqrt(jnp.where(disc > 0.0, disc, 1.0)), 0.0)
    den_et = jnp.where(sm > 0.0, sm + root, 1.0)
    electron = jnp.where(sm > 0.0, 2.0 * excitation * capacity / den_et, 0.0)

    gamma = 0.5 * oxygen / specificity
    lower_ci = 9.9 * ppm2bar if c4 else gamma
    slope = leaf.ball_berry_slope * leaf.stress
    active = (par > 0.0) & (electron > 0.0) & (slope > 0.0) & (cs > 0.0)

    def gross_of(ci):
        """Gross assimilation (umol m-2 s-1) at Ci in bar."""
        if not c4:
            ci_for_rates = jnp.where(active, jnp.maximum(ci, 1.0e-12), 1.0)
            rubisco = vcmax * ci_for_rates / (ci_for_rates + kc * (1.0 + oxygen / ko))
            light = electron * ci_for_rates / (4.5 * ci_for_rates + 10.5 * gamma)
            gross = (1.0 - gamma / ci_for_rates) * jnp.minimum(rubisco, light)
        else:
            vpmax = vcmo * 2.33 * peaked(70.37, 117.93, 0.376)
            kp = 82.0 * jnp.power(2.1, qt) * ppm2bar
            vp = jnp.minimum(vpmax * ci / (ci + kp), 80.0)
            gbs = (0.0207 * vcmo + 0.4806) * 1000.0
            gam = 0.5 / specificity
            supply = vp - 0.5 * rd + gbs * ci
            carboxylation = vcmax - rd
            michaelis = gbs * kc * (1.0 + oxygen / ko)
            light_supply = 0.2 * electron - 0.5 * rd + gbs * ci
            light_capacity = 0.2 * electron

            def smaller_root(b, c):
                """Compute the smaller C4 quadratic root with cancellation protection."""
                d = b * b - 4.0 * c
                bad = d < -1.0e-12 * (b * b + jnp.abs(4.0 * c))
                r = jnp.where(d > 0.0, jnp.sqrt(jnp.where(d > 0.0, d, 1.0)), 0.0)
                neg = b < 0.0
                den = jnp.where(neg, -b + r, 1.0)
                val = jnp.where(neg, jnp.where(b == r, 0.0, 2.0 * c / den), (-b - r) / 2.0)
                return jnp.where(bad, jnp.nan, val)

            ac = smaller_root(-(supply + carboxylation + michaelis),
                              carboxylation * supply - gam * vcmax * gbs * oxygen + rd * michaelis)
            aj = smaller_root(-(light_supply + light_capacity - rd + gbs * gam * oxygen * 7.0 / 3.0),
                              light_supply * (light_capacity - rd) - gbs * gam * oxygen * (light_capacity + rd * 7.0 / 3.0))
            gross = jnp.minimum(ac, aj) + rd
        return jnp.where(active, gross, 0.0)

    # 2026-12-08 公式统一（规范 §1.13）：Ci 由统一自洽 Ball–Berry 求得（原 Ci = Cs(1 − 1.6/(m·RH)) 闭式；
    # 原 ve 无 g0、fe g0 并联，现两者都用 ball_berry0 作 g0）
    if vapor_pressure is None:
        vapor_pressure = jnp.clip(relative_humidity, 0.0, 1.0) * ue.saturation_vapour_pressure(T, xp=jnp)
    ca = jnp.where(cs > 0.0, co2, 1.0)
    ci_min_fraction = (lower_ci / ppm2bar) / ca
    g0 = jnp.maximum(0.0, leaf.ball_berry0)
    result = ball_berry(lambda ci_ppm: gross_of(ci_ppm * ppm2bar) - rd, ca, boundary_resistance, vapor_pressure, T,
                        g0, slope, ci_min_fraction, air_density)
    ci = result["ci"] * ppm2bar
    gross = gross_of(ci)
    net = gross - rd
    resistance = _molar_resistance(jnp.where(active, result["gs"], g0), air_density,
                                   s["param.leaf.rs_min"], s["param.leaf.rs_max"])
    return jnp.maximum(0.0, gross), net, ci / ppm2bar, resistance
