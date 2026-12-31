"""Generate tests/unified/unified_exchange_vectors.txt from the Python unified exchange library.

2026-12-08 公式统一（规范 §0）：Python（numpy）计算参考值，C++ 检查程序 unified_exchange_check.cpp 逐行比对
（相对容差 1e-12）。改了任何一处公式/常数后重新运行：

    python models/engine/tests/unified/gen_unified_exchange_vectors.py

行格式：``name | in1 in2 ... | out1 out2 ...``（有限数使用 float 的 repr；nan/inf 原样）。不需要 JAX。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "python" / "stream-jax"))

from streamjax.physics import unified_exchange as u  # noqa: E402

NAN = float("nan")
INF = float("inf")


# 将标量结果按双精度转换为 Python 浮点数，避免把 NumPy 类型名写进向量。
def f(x) -> float:
    return float(np.asarray(x, dtype=np.float64))


# 固定光合参数，向 Ball–Berry 迭代提供仅依赖胞间 CO₂ 浓度的净同化函数。
def assim(vmax, gamma, k, rd):
    return lambda ci: vmax * (ci - gamma) / (ci + k) - rd


CASES: list[tuple[str, callable, list[tuple]]] = []


# 只登记算子及输入；所有参照值在通过跨语言常数核查后统一计算。
def case(name, func, inputs):
    CASES.append((name, func, inputs))


# §1.1 stability
case("zeta", lambda z, l: [u.zeta(z, l)], [(10, -0.1), (10, -2.0), (10, 0.5), (2, 0.0), (NAN, 0.1), (5, INF), (0.5, -20)])
zetas = [(-20.0,), (-5.0,), (-1.0,), (-0.01,), (0.0,), (0.3,), (1.0,), (3.0,), (NAN,), (-INF,)]
case("psim", lambda z: [u.psim(z)], zetas)
case("psih", lambda z: [u.psih(z)], zetas)
case("phih", lambda z: [u.phih(z)], zetas)
case("inverse_obukhov", lambda *a: [u.inverse_obukhov(*a)],
     [(200, 1.2, 300, 0.3, 10), (-50, 1.2, 280, 0.2, 10), (300, 1.2, 300, 1e-5, 10), (0, 1.2, 290, 0.3, 5),
      (100, 0, 290, 0.3, 5), (NAN, 1.2, 290, 0.3, 5), (-400, 1.25, 270, 0.05, 20)])
# §1.2 roughness sublayer
rsl = [(10, 25, 7, -0.05), (10, 25, 7, 0.0), (25, 25, 7, 0.02), (25, 25, 7, -1.0), (1, 2.5, 0.7, 2.0), (10, 25, 25, -0.1)]
case("phstar", lambda *a: [u.phstar(*a)], rsl)
rsl2 = [(0.4, 25, 10, 7, -0.05), (0.4, 25, 10, 7, 0.0), (0.4, 25, 10, 7, 0.02), (1e-6, 2.5, 1, 0.7, -0.3),
        (0.3, 2.5, 1, 0.7, 5.0), (NAN, 25, 10, 7, 0.0)]
case("roughness_sublayer_resistance", lambda *a: [u.roughness_sublayer_resistance(*a)], rsl2)
case("canopy_top_kh", lambda *a: [u.canopy_top_kh(*a)], rsl2)
# §1.3 gust
case("convective_velocity", lambda *a: [u.convective_velocity(*a)],
     [(300, 1.2, 300), (0, 1.2, 300), (-100, 1.2, 290), (50, 1.1, 310), (300, 0, 300), (NAN, 1.2, 300)])
case("effective_wind", lambda *a: [u.effective_wind(*a)], [(1, 2.04), (0, 0), (5, 0), (0.01, 1.0), (NAN, 1.0), (3, NAN)])
# §1.4 viscosity, kB
case("air_kinematic_viscosity", lambda *a: [u.air_kinematic_viscosity(*a)],
     [(293.15, 101325), (273.15, 101325), (313, 85000), (250, 70000), (-1, 101325), (300, 0), (NAN, 1e5)])
case("kb_yang2008", lambda *a: [u.kb_yang2008(*a)],
     [(0.01, 0.3, 200, 1.2, 1.46e-5), (0.01, 0.3, 0, 1.2, 1.46e-5), (0.01, 0.3, -50, 1.2, 1.46e-5),
      (0.01, 1e-6, 100, 1.2, 1.46e-5), (0.001, 0.05, 400, 1.15, 1.6e-5), (1e-5, 0.3, 0, 1.2, 1.46e-5),
      (0.05, 0.6, 500, 1.1, 1.7e-5), (0, 0.3, 200, 1.2, 1.46e-5), (0.01, NAN, 200, 1.2, 1.46e-5)])
case("kb_kanda2007", lambda *a: [u.kb_kanda2007(*a)],
     [(0.1, 0.2, 1.46e-5), (1.0, 0.4, 1.46e-5), (0.05, 0.2, 1.46e-5), (1e-4, 1e-6, 1.46e-5), (3.0, 1.0, 1.5e-5),
      (0.1, 0.2, 0), (NAN, 0.2, 1.46e-5)])
case("kb_brutsaert_smooth", lambda *a: [u.kb_brutsaert_smooth(*a)],
     [(2.75e-5, 0.094, 1.5e-5), (1e-3, 0.5, 1.5e-5), (1e-4, 0.3, 1.5e-5), (1e-5, 1e-6, 1.5e-5), (0.01, 1.0, 1.4e-5),
      (-1, 0.3, 1.5e-5), (1e-4, 0.01, 1e-3)])  # 2026-12-08：最后一例 z0h 被 0.01 m 上限截断（水面 kB⁻¹ 可为负）
case("heat_roughness_kb", lambda s, *a: [u.heat_roughness_kb(int(s), *a)],
     [(0, 0.01, 0.3, 200, 1.2, 1.46e-5, 0.0), (1, 0.1, 0.3, 200, 1.2, 1.46e-5, 0.0), (2, 1e-3, 0.5, 0, 1.2, 1.5e-5, 0.0),
      (0, 0.01, 0.3, 200, 1.2, 1.46e-5, 3.5), (1, 0.1, 0.3, 200, 1.2, 1.46e-5, -1.0), (7, 0.01, 0.3, 100, 1.2, 1.46e-5, 0.0)])
case("heat_roughness", lambda *a: [u.heat_roughness(*a)], [(0.01, 2.3), (0.01, 0), (1e-3, 25), (1e-12, 30)])
# §1.5 profile, bulk
case("friction_velocity", lambda *a: [u.friction_velocity(*a)],
     [(3, 10, 0.01, 0), (3, 10, 0.01, -0.1), (3, 10, 0.01, 0.05), (0, 10, 0.01, 0), (3, 0.5, 0.01, 0),
      (3, 10, 8.0, 0), (3, 10, 1e-7, 0), (3, 10, 0.5, -5.0), (NAN, 10, 0.01, 0), (3, NAN, NAN, NAN)])
case("wind_at_height", lambda *a: [u.wind_at_height(*a)],
     [(3, 30, 10, 0.5, 0), (3, 30, 10, 0.5, -0.02), (3, 30, 10, 0.5, 0.02), (5, 22, 7, 1.5, 0), (0, 30, 0.1, 0.5, 0),
      (3, NAN, 10, 0.5, 0), (3, 30, 10, NAN, 0)])
case("bulk_resistance", lambda *a: [u.bulk_resistance(*a)],
     [(2, 0.01, 2.3, 3, 0), (15, 0.01, 0, 3, 0), (15, 0.01, 5, 3, -0.05), (15, 0.01, 5, 3, 0.05), (15, 0.01, 5, 0, 0),
      (0.5, 0.01, 2.3, 3, 0), (15, 7.0, 2.3, 3, 0), (15, 1e-7, 2.3, 3, 0), (15, 0.01, NAN, 3, 0), (2, 0.9, 10, 3, -1.0),
      (15, 0.01, 25, 0.05, 2.0)])
# §1.6 urban
case("frontal_area_index", lambda *a: [u.frontal_area_index(*a)],
     [(1e-3, 15, 20, 15), (0, 15, 20, 15), (-1, 15, 20, 15), (2e-3, -5, 20, 10), (NAN, 15, 20, 15)])
case("macdonald_displacement", lambda *a: [u.macdonald_displacement(*a)],
     [(15, 0.0), (15, 0.2), (15, 0.3), (15, 0.5), (15, 1.2), (0.01, 0.3), (NAN, 0.3), (15, NAN)])
case("macdonald_roughness", lambda *a: [u.macdonald_roughness(*a)],
     [(15, 0.0, -1), (15, 0.2, -1), (15, 0.3, -1), (15, 0.5, -1), (15, 0.3, 0.45), (100, 0.2, 0.3), (15, 0.5, 0),
      (15, 0.3, NAN), (1, 0.99, -1)])
case("roof_wind", lambda *a: [u.roof_wind(*a)],
     [(5, 30, 15, 8.07, 1.6, 0), (5, 30, 15, 8.07, 1.6, -0.01), (5, 30, 15, 14.9, 0.01, 0), (0, 30, 15, 8, 1.6, 0)])
case("masson_canyon_wind", lambda *a: [u.masson_canyon_wind(*a)],
     [(5, 30, 15, 15, 8.07, 1.6, 0), (5, 30, 15, 15, 8.07, 1.6, 0.01), (5, 30, 15, 0, 8.07, 1.6, 0),
      (3, 50, 30, 10, 20, 2.5, -0.005), (5, 30, NAN, 15, 8, 1.6, 0)])
# §1.7 DOE-2
tarp = [(10, 0), (10, 1), (-10, 1), (10, -1), (-10, -1), (0, 1), (5, 0.5), (-5, -0.3), (NAN, 0), (10, 2)]
case("tarp_natural_convection", lambda *a: [u.tarp_natural_convection(*a)], tarp)
case("doe2_forced_term", lambda v, e: [u.doe2_forced_term(v, int(e))], [(0, 0), (2, 0), (5, 1), (2, 1), (NAN, 0)])
case("doe2_convection", lambda dt, c, v, rf, e: [u.doe2_convection(dt, c, v, rf, int(e))],
     [(10, 0, 0, 1.52, 0), (10, 0, 2, 1.52, 0), (10, 0, 5, 1.52, 0), (10, 0, 2, 1.52, 1), (10, 0, 2, 1.52, 2),
      (0, 0, 0, 1.52, 2), (0, 1, 3, 1.0, 0), (15, 1, 1, 1.11, 0), (-3, 1, 1, 1.13, 2), (10, 0, 2, -1, 2),
      (10, 0, 2, NAN, 2)])
# §1.8 cylinder
case("cylinder_nusselt", lambda re, pr: [u.cylinder_nusselt(re, pr)],
     [(0, 0.71), (100, 0.71), (1e4, 0.71), (5e5, 0.71), (1e4, 7.0), (-1, 0.71), (NAN, 0.71), (1e3, -1)])
case("cylinder_convection", lambda *a: [u.cylinder_convection(*a)],
     [(2, 0.02, 1.46e-5), (2, 0.1, 1.46e-5), (2, 0.3, 1.46e-5), (0, 0.1, 1.46e-5), (2, 0, 1.46e-5), (2, 1e-6, 1.46e-5),
      (2, 0.1, NAN)])
# §1.9/1.10 leaf and network
case("leaf_boundary_resistance", lambda *a: [u.leaf_boundary_resistance(*a)],
     [(0.05, 1), (0.05, 0), (0.1, 3), (0, 1), (NAN, 1), (0.05, NAN)])
case("canopy_leaf_boundary_resistance", lambda *a: [u.canopy_leaf_boundary_resistance(*a)],
     [(0.05, 1, 3), (0.05, 1, 0), (0.05, 1, NAN), (0.02, 0.5, 6)])
case("soil_path_resistance", lambda *a: [u.soil_path_resistance(*a)], [(50, 30, 10), (0, 0, 0), (-5, 1, 1)])
case("leaf_path_resistance_ground", lambda *a: [u.leaf_path_resistance_ground(*a)], [(50, 3, 0.05, 1), (20, 0.5, 0.1, 0.2)])
case("leaf_path_resistance_per_leaf", lambda *a: [u.leaf_path_resistance_per_leaf(*a)],
     [(50, 3, 0.05, 1), (20, 0, 0.1, 0.2), (20, NAN, 0.1, 0.2)])
# §1.11 longwave
case("prata_emissivity", lambda *a: [u.prata_emissivity(*a)], [(15, 293), (0, 293), (30, 303), (-1, 293), (15, 0), (NAN, 293)])
case("prata_longwave", lambda *a: [u.prata_longwave(*a)], [(15, 293), (5, 260), (25, 300)])
case("swinbank_longwave", lambda t: [u.swinbank_longwave(t)], [(293,), (250,), (-5,), (NAN,)])
case("clear_sky_longwave", lambda *a: [u.clear_sky_longwave(*a)], [(15, 293), (-1, 293), (NAN, 293), (0, 260)])
case("sky_temperature", lambda l: [u.sky_temperature(l)], [(340,), (221.4,), (0,), (-5,), (NAN,)])
case("sky_longwave", lambda t: [u.sky_longwave(t)], [(250,), (278,), (-1,), (NAN,)])
# §1.13 Ball–Berry
case("saturation_vapour_pressure", lambda t: [u.saturation_vapour_pressure(t)], [(273.15,), (293.15,), (303.15,), (250,)])
case("leaf_surface_vapour_pressure", lambda *a: [u.leaf_surface_vapour_pressure(*a)],
     [(1.0, 0.2, 15, 42.4), (2.0, 0, 15, 42.4), (0, 0.3, 15, 42.4), (1.0, 0.2, -3, 42.4)])
case("leaf_surface_co2", lambda *a: [u.leaf_surface_co2(*a)], [(400, 15, 1.0), (400, -2, 1.5), (400, 15, 0), (10, 30, 0.5)])
case("ball_berry_conductance", lambda *a: [u.ball_berry_conductance(*a)],
     [(15, 380, 0.6, 0.01, 9), (-1, 380, 0.6, 0.01, 9), (15, 0, 1.4, 0.01, 9)])
case("ball_berry_stomatal_conductance", lambda *a: [u.ball_berry_stomatal_conductance(*a)],
     [(15, 380, 1.0, 15, 42.4, 0.01, 9), (15, 380, 1.0, 15, 42.4, 0.0, 9), (15, 380, 1.0, 0, 42.4, 0.0, 9),
      (15, 380, 1.0, 50, 42.4, 0.01, 9), (-2, 380, 1.0, 15, 42.4, 0.01, 9), (25, 350, 0.2, 10, 42.4, 0.05, 4),
      (15, 380, 50.0, 15, 42.4, 0.01, 9), (NAN, 380, 1, 15, 42.4, 0.01, 9)])
case("ball_berry_ci_target", lambda *a: [u.ball_berry_ci_target(*a)],
     [(15, 400, 1.0, 15, 42.4, 0.01, 9, 120), (-1, 400, 1.0, 15, 42.4, 0.01, 9, 120), (-1, 400, 1.0, 15, 42.4, 0, 9, 120),
      (40, 400, 0.5, 15, 42.4, 0.01, 9, 120)])


# 按 C++ 校验器要求的顺序展开气孔求解结果，包括迭代次数与闭合标志。
def bb(ca, gb, ea, ei, g0, m, frac, vmax, gamma, k, rd):
    r = u.ball_berry_solve(assim(vmax, gamma, k, rd), ca, gb, ea, ei, g0, m, frac)
    return [r[key] for key in ("ci", "cs", "gs", "a", "es", "rhs", "iterations", "converged", "closed")]


es30 = f(u.saturation_vapour_pressure(303.15))
case("ball_berry_solve", bb,
     [(400, 1.0, 15, es30, 0.01, 9, 0.3, 60, 40, 400, 1.0), (400, 1.0, 15, es30, 0.0, 9, 0.3, 60, 40, 400, 1.0),
      (400, 0.3, 25, es30, 0.04, 8, 0.3, 80, 45, 350, 1.5), (400, 1.0, 15, es30, 0.01, 9, 0.3, 0.5, 40, 400, 1.0),
      (400, 1.0, 50, es30, 0.01, 9, 0.3, 60, 40, 400, 1.0), (380, 2.0, 10, es30, 0.08, 4, 0.1, 40, 5, 60, 0.8),
      (450, 0.05, 12, es30, 0.01, 12, 0.3, 120, 40, 300, 2.0)])
case("molar_to_velocity", lambda *a: [u.molar_to_velocity(*a)], [(0.3, 1.2), (0.3, 0)])
case("velocity_to_molar", lambda *a: [u.velocity_to_molar(*a)], [(0.01, 1.2)])
case("vapour_resistance", lambda *a: [u.vapour_resistance(*a)], [(50, 100, 15, 12), (50, 100, 10, 12), (50, -3, 10, 12)])
# §1.14/1.16/1.17/1.18/1.19
case("sellers_soil_resistance", lambda *a: [u.sellers_soil_resistance(*a)],
     [(0.1, 0.45), (0.3, 0.45), (0.0, 0.45), (0.6, 0.45), (0.2, 0), (NAN, 0.45)])
case("johansen_soil_thermal", lambda *a: list(u.johansen_soil_thermal(*a)),
     [(0.45, 0.1), (0.45, 0.3), (0.45, 0.0), (0.45, 0.01), (0.1, 0.05), (0.9, 0.8), (NAN, 0.2), (0.45, NAN)])
case("soil_column_layers", lambda *a: list(u.soil_column_layers(*a)), [(0.01, 1.3, 3.0), (0.01, 1.3, 2.0), (-1, 1.3, 3.0)])
case("indoor_surface_flux", lambda *a: [u.indoor_surface_flux(*a)], [(295, 297.15), (300, 297.15)])
case("charnock_roughness", lambda *a: [u.charnock_roughness(*a)], [(0.2, 1.5e-5), (1e-6, 1.5e-5), (0.6, NAN)])
case("charnock_solve", lambda *a: list(u.charnock_solve(*a)),
     [(3, 10, 0, 1.5e-5), (10, 10, 0, 1.5e-5), (0, 10, 0, 1.5e-5), (5, 2, -0.1, 1.4e-5), (8, 10, 0.05, 1.5e-5)])

# 2026-12-09 方法选项（method-options-decisions.md）：新函数。方法参数以整数编码传入（7 = 未知编码，测回退）。
case("constant_heat_roughness_kb", lambda v: list(u.constant_heat_roughness_kb(v)),
     [(2.0,), (5.0,), (25.0,), (30.0,), (0.0,), (-1.0,), (NAN,), (INF,)])
case("urban_roughness_rule_of_thumb", lambda h: list(u.urban_roughness_rule_of_thumb(h)),
     [(15,), (0.05,), (3,), (80,), (NAN,), (-2,)])
case("urban_displacement_roughness", lambda m, *a: list(u.urban_displacement_roughness(int(m), *a)),
     [(0, 15, 0.3, -1), (1, 15, 0.3, -1), (0, 100, 0.2, 0.3), (1, 100, 0.2, 0.3), (7, 15, 0.3, 0.45), (1, NAN, 0.3, -1)])
scope_soil = [(50, 3, 30, 10), (50, 0, 30, 10), (50, NAN, 30, 10), (20, -1, 5, 10), (0, 0, 0, 0), (40, 0.5, 12, 10)]
case("scope_soil_resistance", lambda *a: [u.scope_soil_resistance(*a)], scope_soil)
scope_leaf = [(50, 3, 0.05, 1), (50, 0, 0.05, 1), (20, 0.5, 0.1, 0.2), (20, NAN, 0.1, 0.2), (20, 6, 0.02, 0), (0, 3, 0.05, 1)]
case("scope_leaf_resistance", lambda *a: [u.scope_leaf_resistance(*a)], scope_leaf)
case("scope_leaf_resistance_ground", lambda *a: [u.scope_leaf_resistance_ground(*a)], scope_leaf)
case("canopy_soil_resistance", lambda n, *a: [u.canopy_soil_resistance(int(n), *a)],
     [(0, 50, 3, 30, 10), (1, 50, 3, 30, 10), (7, 50, 3, 30, 10)])
case("canopy_leaf_resistance_per_leaf", lambda n, *a: [u.canopy_leaf_resistance_per_leaf(int(n), *a)],
     [(0, 50, 3, 0.05, 1), (1, 50, 3, 0.05, 1), (7, 50, 3, 0.05, 1)])
case("canopy_leaf_resistance_ground", lambda n, *a: [u.canopy_leaf_resistance_ground(int(n), *a)],
     [(0, 50, 3, 0.05, 1), (1, 50, 3, 0.05, 1), (7, 50, 3, 0.05, 1)])
case("sky_emissivity_brutsaert1975", lambda *a: [u.sky_emissivity_brutsaert1975(*a)],
     [(15, 293), (0, 293), (0.005, 260), (30, 303), (-1, 293), (15, 0), (NAN, 293), (15, NAN)])
case("brutsaert_longwave", lambda *a: [u.brutsaert_longwave(*a)], [(15, 293), (5, 260), (25, 300), (15, NAN)])
case("clear_sky_longwave_method", lambda m, e, t: list(u.clear_sky_longwave_method(int(m), e, t)),
     [(m, e, t) for m in (0, 1, 2, 3, 7) for (e, t) in ((15, 293), (-1, 293), (NAN, 280), (0, 260))])
case("sky_angular_radiance", lambda l, c, m, t: [u.sky_angular_radiance(l, c, int(m), t)],
     [(340, c, m, t) for m in (0, 1) for t in (-1, 293) for c in (1.0, 0.5, 0.2, 0.1, 0.05, 0.0, -0.3)] +
     [(300, 0.7, 1, 250), (450, 0.7, 1, 280), (20, 0.5, 1, 300), (340, NAN, 1, 293), (0, 0.5, 1, 293),
      (-5, 0.5, 0, 293), (NAN, 0.5, 1, 293), (340, 0.5, 7, 293), (340, 0.5, 1, NAN)])


# 保留可往返的浮点表示，并显式区分正负无穷和缺失值。
def fmt(x: float) -> str:
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return repr(x)


ENGINE = HERE.parents[1]
SKIP_CONSTANTS = {"masson_factor", "kb_yang2008", "kb_kanda2007", "kb_brutsaert_smooth", "exposure_windward",
                  "exposure_leeward", "exposure_average", "bb_max_iterations", "bb_tolerance"}
GLSL_ALIASES = {"bb_max_iterations": "ball_berry_max_iterations", "bb_tolerance": "ball_berry_tolerance"}


# 将 C++ 常数名转成 Python 配置键，连续大写缩写不逐字拆开。
def _snake(camel: str) -> str:
    import re

    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", camel).lower()


def check_constants() -> list[str]:
    """Every numeric constant of the C++ header and the GLSL file must equal [common.param.unified]."""
    import re

    toml = vars(u.C)
    problems: list[str] = []
    header = (ENGINE / "shared" / "physics" / "unified_exchange.h").read_text(encoding="utf-8")
    glsl = (ENGINE / "shared" / "shader" / "histream" / "unified_exchange.glsl").read_text(encoding="utf-8")
    found = {"cpp": 0, "glsl": 0}
    for lang, pattern, convert in (
            ("cpp", r"constexpr\s+(?:double|int)\s+k(\w+)\s*=\s*([-+0-9.eE]+)\s*;", _snake),
            ("glsl", r"const\s+(?:float|int)\s+UE_(\w+)\s*=\s*([-+0-9.eE]+)\s*;", str.lower)):
        for name, literal in re.findall(pattern, header if lang == "cpp" else glsl):
            key = convert(name)
            key = GLSL_ALIASES.get(key, key) if lang == "glsl" else key
            if key in SKIP_CONSTANTS and key not in toml:
                continue
            found[lang] += 1
            if key not in toml:
                problems.append(f"{lang}: constant {name} has no [common.param.unified] key {key!r}")
                continue
            value = float(literal)
            reference = float(toml[key])
            # GLSL constants are float: compare at float precision.
            ok = value == reference if lang == "cpp" else np.float32(value) == np.float32(reference)
            if not ok:
                problems.append(f"{lang}: {name} = {literal} but defaults.toml {key} = {toml[key]!r}")
    print(f"constants checked: C++ {found['cpp']}, GLSL {found['glsl']} against {len(toml)} TOML keys")
    return problems


def check_option_codes() -> list[str]:
    """2026-12-09 方法选项：GLSL #define UE_* must equal Python OPTIONS codes (C++ enum codes are checked via the
    ``option`` vector lines in unified_exchange_check.cpp)."""
    import re

    glsl = (ENGINE / "shared" / "shader" / "histream" / "unified_exchange.glsl").read_text(encoding="utf-8")
    defines = {name: int(value) for name, value in re.findall(r"^#define\s+(UE_\w+)\s+(-?\d+)\b", glsl, flags=re.M)}
    problems: list[str] = []
    count = 0
    for key, spec in u.OPTIONS.items():
        if set(spec["names"]) != set(spec["codes"]) or len(set(spec["codes"].values())) != len(spec["codes"]):
            problems.append(f"option {key}: names/codes table inconsistent")
        for alias, name in spec["aliases"].items():
            if name not in spec["codes"]:
                problems.append(f"option {key}: alias {alias!r} -> unknown value {name!r}")
        for name, macro in spec["glsl"].items():
            count += 1
            if macro not in defines:
                problems.append(f"option {key}={name}: GLSL macro {macro} missing")
            elif defines[macro] != spec["codes"][name]:
                problems.append(f"option {key}={name}: GLSL {macro} = {defines[macro]} but Python code {spec['codes'][name]}")
    print(f"option codes checked: {len(u.OPTIONS)} keys, {count} values against GLSL #define")
    return problems


def check_sky_normalization() -> list[str]:
    """∫ L(θ) cosθ dΩ = 2π ∫₀¹ L(μ) μ dμ must equal L↓ (angular model); split at μ = 1/S where the secant cap starts."""
    problems: list[str] = []
    mu_c = 1.0 / u.C.sky_secant_max
    x, w = np.polynomial.legendre.leggauss(64)
    for lw, t in ((340.0, None), (340.0, 293.0), (300.0, 250.0), (450.0, 280.0), (20.0, 300.0), (250.0, 260.0)):
        low = 2.0 * np.pi * f(u.sky_angular_radiance(lw, 0.5 * mu_c, "angular", t)) * mu_c * mu_c / 2.0
        # [mu_c, 1]: composite Gauss–Legendre (64 points on each of 200 panels)
        edges = np.linspace(mu_c, 1.0, 201)
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        mu = (mid[:, None] + half[:, None] * x[None, :]).ravel()
        wt = (half[:, None] * w[None, :]).ravel()
        high = 2.0 * np.pi * float(np.sum(wt * mu * u.sky_angular_radiance(lw, mu, "angular", t)))
        total = low + high
        if abs(total - lw) > 1e-10 * lw:
            problems.append(f"sky_angular_radiance normalisation L={lw} T={t}: integral {total!r}")
    print("sky angular normalisation checked (6 cases, tolerance 1e-10)")
    return problems


def option_lines() -> list[str]:
    """``option | key value | code fell_back alias`` for every canonical name, alias, case variant and an unknown value."""
    lines = []
    for key, spec in u.OPTIONS.items():
        values = list(spec["names"]) + list(spec["aliases"]) + [spec["names"][0].capitalize(), spec["names"][-1].upper(),
                                                                 "noSuchValue", '""']
        for value in values:
            name, fell_back, alias = u.parse_option(key, "" if value == '""' else value)
            lines.append(f"option | {key} {value} | {u.option_code(key, name)} {int(fell_back)} {int(alias)}")
    lines.append("option | noSuchKey prata | -1 1 0")
    return lines


# 先检查常数、方法编码与天空长波积分；失败时不覆盖原有基准向量。
def main() -> int:
    problems = check_constants() + check_option_codes() + check_sky_normalization()
    for p in problems:
        print("CONSTANT MISMATCH:", p)
    if problems:
        return 1
    out = HERE / "unified_exchange_vectors.txt"
    lines = ["# unified_exchange test vectors (generated by gen_unified_exchange_vectors.py; do not edit)",
             "# name | inputs | expected outputs (Python numpy reference)"]
    count = 0
    for name, func, inputs in CASES:
        for args in inputs:
            values = [f(v) for v in func(*[float(a) for a in args])]
            lines.append(f"{name} | {' '.join(fmt(a) for a in args)} | {' '.join(fmt(v) for v in values)}")
            count += 1
    # 2026-12-09 方法选项：取值解析（字符串输入；C++ 用 parseOptionByKey 比对编码与两个标志）。
    options = option_lines()
    lines.append("# option | key value | code fellBack alias  (value \"\" = empty string)")
    lines.extend(options)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {count} vectors ({len(CASES)} functions) and {len(options)} option lines to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
