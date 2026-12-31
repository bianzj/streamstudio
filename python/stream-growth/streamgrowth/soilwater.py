# -*- coding: utf-8 -*-
"""根区水桶（作物分支、果园分支共用；StreamStudio 自有，按 WOFOST 经典水量平衡与 FAO-56 编写）。

两层：根区（深度 rd，随根系下扎）与根区之下到可扎根深度 rdm 的下层。单位：含水量体积分数，水量 cm，通量 mm d⁻¹。
- 蒸腾：潜在蒸腾按 WOFOST 的临界含水量（抗旱组 DEPNR）减少；
- 土壤蒸发：入水 ≥ 1 cm 当天取潜在值，否则按距上次湿润天数 DSLR 以 √t 规律递减（WOFOST 经典水量平衡）；
- 超过田间持水量下渗（每日上限 SOPE cm），超过饱和产流；下层超过田间持水量深层渗漏；根系下扎时带入下层的水；
- 灌溉：自动（根区可用水比例低于阈值时灌到田间持水量）与定时事件。
水分管理：rainfed、irrigated 计算水量平衡；paddy、potential 不计算（无水分胁迫；paddy 的含水量报告为饱和）。
"""
from __future__ import annotations

import numpy as np

WATER_REGIMES = ("rainfed", "irrigated", "paddy", "potential")


def critical_soil_moisture(et0, depnr, smw, smfc):
    """WOFOST 的临界含水量（低于它蒸腾开始减少）。"""
    sweaf = 1.0 / (0.76 + 1.5 * et0) - 0.10 * (5.0 - depnr)
    if depnr < 3.0:
        sweaf += (et0 - 0.6) / (depnr * (depnr + 3.0))
    sweaf = min(max(sweaf, 0.10), 0.95)
    return (1.0 - sweaf) * (smfc - smw) + smw


class CanopyWater:
    """逐日单点冠层水库（mm）。雨先经过冠层；灌溉仍直接入根区。"""

    FIELDS = ("canopy_water_mm", "throughfall_mm", "wet_evaporation_mm", "observation_delta_mm",
              "drainage_mm", "runoff_mm", "water_balance_error_mm")

    # 初始化单位叶面积截留容量、单点冠层蓄水和日水量账本。
    def __init__(self, capacity_per_lai):
        self.capacity_per_lai = capacity_per_lai
        self.store = np.zeros(1)
        self.rows = []

    # 保存校正前的日初总水量，将根区观测增量与自然通量分开记账。
    def begin(self, water, observed, *, obs_weight: float = 1.0, obs_depth_cm: float | None = None):
        # 根区观测代表日初剖面均值。支持置信权重与探头深度折减；外部改变量单列，不当作降雨或灌溉。
        self.previous = (water.w_root + water.w_low) * 10 + self.store
        self.drainage = water.totals["drainage"].copy()
        self.runoff = water.totals["runoff"].copy()
        self.delta = np.zeros(1)
        self.voxel_delta = np.zeros(1)
        if observed is not None:
            w = max(0.0, min(1.0, float(obs_weight)))
            if obs_depth_cm is not None and obs_depth_cm > 0:
                w *= min(1.0, float(obs_depth_cm) / max(float(water.rd[0]), 1e-6))
            if w > 0.0:
                if w >= 1.0:
                    corrected = observed * water.rd
                else:
                    sm_now = water.w_root / water.rd
                    corrected = (sm_now + w * (observed - sm_now)) * water.rd
                self.delta = (corrected - water.w_root) * 10
                water.w_root[:] = corrected

    def apply_voxel_moisture(self, water, target_sm: float | None, *, weight: float = 1.0):
        """日末吸收 3D VoxelEB 根区含水量反馈，改变量单独记入 voxel_delta 保持水量账闭合。"""
        if target_sm is None or not water.on:
            return
        w = max(0.0, min(1.0, float(weight)))
        if w <= 0.0:
            return
        sm_now = water.w_root / water.rd
        corrected = (sm_now + w * (float(target_sm) - sm_now)) * water.rd
        self.voxel_delta = (corrected - water.w_root) * 10
        water.w_root[:] = corrected

    # 将降水与冠层存水分配给截留、穿透和蒸发，返回穿透水及剩余蒸发需求。
    def partition(self, rain, lai, potential):
        # 日初绿叶面积约束蓄水；叶面积减少时超额水随穿透雨返回地面。
        incoming = self.store + rain
        retained = np.minimum(incoming, self.capacity_per_lai * lai)
        self.through = incoming - retained
        # 湿冠层蒸发优先占用冠层潜在蒸散，不叠加第二份能量预算。
        self.evap = np.minimum(retained, potential)
        self.store[:] = retained - self.evap
        return self.through, potential - self.evap

    # 补记截留部分的降雨，按日差分排水和径流，记录收支闭合误差。
    def finish(self, water, rain, irr, tra, evs):
        # Bucket 内部 drainage 是 cm，runoff 已是 mm。累计降雨仍按冠层上方记录。
        water.totals["rain"] += rain - self.through
        drain = (water.totals["drainage"] - self.drainage) * 10
        runoff = water.totals["runoff"] - self.runoff
        current = (water.w_root + water.w_low) * 10 + self.store
        error = self.previous + rain + irr + self.delta + self.voxel_delta - current - drain - runoff - tra - evs - self.evap
        self.rows.append({key: float(value[0]) for key, value in zip(self.FIELDS, (
            self.store, self.through, self.evap, self.delta, drain, runoff, error))})


# 同时追踪根区和下层土壤蓄水，并累计供水和损失通量。
class Bucket:
    # 按根深与持水参数设置各层初始水量，清零累计收支。
    def __init__(self, n, *, smw, smfc, sm0, rd, rdm, initial_fraction, regime, sope=10.0, infiltration_loss=0.0):
        self.n = n
        self.smw, self.smfc, self.sm0 = smw, smfc, sm0
        self.rd, self.rdm = rd, rdm
        self.regime = regime
        self.on = regime in ("rainfed", "irrigated")
        self.sope = float(sope)
        self.infiltration_loss = float(infiltration_loss)
        avail0 = np.clip(initial_fraction, 0.0, 1.0)
        sm_init = smw + avail0 * (smfc - smw)
        self.w_root = sm_init * rd
        self.w_low = sm_init * np.maximum(rdm - rd, 0.0)
        self.dslr = np.full(n, 1.0)  # 距上次湿润（入水 ≥ 1 cm）的天数
        self.totals = {k: np.zeros(n) for k in ("tra", "evs", "irrigation", "rain", "drainage", "runoff")}

    @property
    def sm(self):
        """报告用的根区含水量：计算水量平衡时为根区平均；水田为饱和；potential 为 NaN。"""
        if self.on:
            return self.w_root / self.rd
        if self.regime == "paddy":
            return self.sm0.copy()
        return np.full(self.n, np.nan)

    # 以萎蔫点至田间持水量的间距归一化根区含水量，不在此处截断。
    def relative_available(self):
        return (self.w_root / self.rd - self.smw) / np.maximum(self.smfc - self.smw, 1e-6)

    def irrigate(self, active, auto_threshold=None, event_mm=0.0):
        """灌溉（用当天开始时的含水量判断），返回灌水 mm。active：在季 / 需要灌溉的格点。"""
        irr = np.zeros(self.n)
        if not self.on:
            return irr
        if self.regime == "irrigated" and auto_threshold is not None:
            sm_now = self.w_root / self.rd
            rel = (sm_now - self.smw) / np.maximum(self.smfc - self.smw, 1e-6)
            need = active & (rel < auto_threshold)
            irr = np.where(need, np.maximum(self.smfc * self.rd - self.w_root, 0.0) * 10.0, 0.0)
        if event_mm:
            irr = irr + np.where(active, float(event_mm), 0.0)
        self.w_root += irr / 10.0
        return irr

    def fluxes(self, et0, tramx, evsmx, depnr, rain_mm, irr):
        """实际蒸腾与土壤蒸发 mm d⁻¹（受根区可用水限制）。"""
        if not self.on:
            return tramx.copy(), evsmx.copy()
        sm = self.w_root / self.rd
        smcr = critical_soil_moisture(et0, depnr, self.smw, self.smfc)
        rwu = np.clip((sm - self.smw) / np.maximum(smcr - self.smw, 1e-6), 0.0, 1.0)
        tra = tramx * rwu
        smad = self.smw / 3.0
        rin_mm = rain_mm * (1.0 - self.infiltration_loss) + irr
        wet = rin_mm >= 10.0
        self.dslr = np.where(wet, 1.0, self.dslr + 1.0)
        evs = np.where(wet, evsmx, np.minimum(evsmx, evsmx * (np.sqrt(self.dslr) - np.sqrt(self.dslr - 1.0)) + rin_mm))
        evs = np.where(sm > smad, evs, 0.0)
        avail_cm = np.maximum(self.w_root - smad * self.rd, 0.0)
        demand = (tra + evs) / 10.0
        scale = np.where(demand > avail_cm, avail_cm / np.maximum(demand, 1e-12), 1.0)
        return tra * scale, evs * scale

    def update(self, rain_mm, tra, evs, irr, drd):
        """积分一天的水量平衡，然后根区加深 drd cm。"""
        if self.on:
            inflow = rain_mm * (1.0 - self.infiltration_loss) / 10.0
            self.w_root += inflow - (tra + evs) / 10.0
            cap = self.smfc * self.rd
            drain = np.minimum(np.maximum(self.w_root - cap, 0.0), self.sope)
            self.w_root -= drain
            runoff = np.maximum(self.w_root - self.sm0 * self.rd, 0.0)
            self.w_root -= runoff
            self.w_low += drain
            low_cap = self.smfc * np.maximum(self.rdm - self.rd, 0.0)
            perc = np.maximum(self.w_low - low_cap, 0.0)
            self.w_low -= perc
            take = np.where(self.rdm - self.rd > 1e-9, self.w_low * drd / np.maximum(self.rdm - self.rd, 1e-9), 0.0)
            self.w_low -= take
            self.w_root += take
            self.totals["drainage"] += perc
            self.totals["runoff"] += runoff * 10.0
        self.rd = self.rd + drd
        self.totals["tra"] += tra
        self.totals["evs"] += evs
        self.totals["irrigation"] += irr
        self.totals["rain"] += rain_mm

    def repair(self, bad):
        """格点失败时把非有限的水量恢复到田间持水量，避免影响后续统计。"""
        self.w_root[bad] = np.where(np.isfinite(self.w_root[bad]), self.w_root[bad], self.smfc[bad] * self.rd[bad])
