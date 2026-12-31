// 体元叶片生理的单精度共享核：C++ 调用模板函数，GLSL 将求解体嵌入主函数。
// Shared FP32 VoxelEB physiology. C++ includes this once via cpu_leaf_bio.h.
// GLSL deliberately includes two sections: helpers at file scope and the
// solve block *inside main*. Moving the latter into a struct-returning helper
// changes SPIR-V control flow and the last bits of the thermal regression.
#ifdef __cplusplus
#define VLB_FN inline
#define VLB_OUT_FLOAT float&
struct LeafBioInput
{
    int method;                         // vegetationTemperatureMethod: 0 Collatz, otherwise MD12
    bool sunlit;                        // voxelAirs.ci[sunlit ? 1 : 0]
    int energyIteration;                // Collatz: damp rcw only after iteration 0
    float heightM, canopyHeightM;       // (voxelId.y + 0.5) * scale, canopy.height
    float leafTemperatureK;             // voxelTempes; accepts legacy Celsius values < 100
    float airTemperatureC, vaporPressureHpa, co2Ppm; // local air, not leaf surface
    float oxygenMmolMol, pressureHpa;    // meteo.Oa, meteo.p
    float raa;                          // aerodynamic resistance per face (s m-1)
    float diffusePar, directPar;        // absorbed Pnet, µmol photons m-2 s-1
    float diffuseAbsorbed, directAbsorbed; // Vrad + Trad, W m-2, both faces per one-sided area
    float emissivity, previousRcw;      // 1 - reflectance - transmittance, previous voxelRsss
    float airDensity = 0.0f;            // kg m-3, node RHOA; 0 computes from uncoupled local air
    float rootStress = 1.0f;            // root-zone water factor; 1 when uncoupled
};

#else
#define VLB_FN
#define VLB_OUT_FLOAT out float
#endif

#if defined(__cplusplus) || defined(VLB_COLLATZ_HELPERS)
// Sunlit foliage is resolved into orientation classes inside the physiology:
// a single mean sunlit leaf closes its stomata all at once under heat stress,
// whereas leaves at grazing sun angles stay cool and keep transpiring.
// 阳叶朝向类数：均值阳叶会在高温时一次性关闭气孔，而掠射角的叶片仍保持较低温度和蒸腾，
// 故把阳叶按朝向分类分别求解；LEAF_TEMPERATURE_STEPS 为每类叶温牛顿迭代步数。
#define SUNLIT_CLASSES 8
#define LEAF_TEMPERATURE_STEPS 6

// 叶片生化参数：type 3=C3、4=C4；vcmax25 25°C 最大羧化速率；slope Ball–Berry 斜率 m；
// rdPerVcmax25 暗呼吸/Vcmax25；intercept Ball–Berry 截距 g0；stress 水分胁迫因子 [0,1]；
// slti/shti/thl/thh 低/高温抑制参数；trdm 呼吸温度参数；tcor 温度修正开关；
// oxygen 为空气中氧的摩尔分数（mmol/mol）；pressure 为气压（hPa）。
struct LeafParameters
{
    float type, vcmax25, slope, rdPerVcmax25, intercept, stress;
    float slti, shti, thl, thh, trdm;
    int tcor;
    float oxygen, pressure;
#ifdef __cplusplus
    float rhoa;
#endif
};

// Per-leaf assimilation, intercellular CO2 and whole-leaf stomatal resistance.
#ifdef __cplusplus
struct LeafBioResult
#else
struct LeafState
#endif
{
    float gross, net, ciPpm, rcw;       // GPP/NPP (µmol CO2 m-2 s-1), Ci (ppm), rss (s m-1)
    bool valid;
};

#ifdef __cplusplus
using LeafState = LeafBioResult;
// 返回带缺失标记的生理结果，避免把求解失败误当成零同化量。
VLB_FN LeafBioResult invalidLeafBio()
{
    LeafBioResult leaf;
    leaf.gross = leaf.net = leaf.ciPpm = leaf.rcw = biochemicalMissing();
    leaf.valid = false;
    return leaf;
}
#endif

// 作用：Ball–Berry/Collatz 叶片光合与气孔阻力（对应 SCOPE biochemical.m 的光合部分）。
// 2026-12-08 公式统一（规范 §1.13）：气孔导度改为与 STREAM、FacetEB 同一 Ball–Berry 自洽求解（共用库）：
//   叶面水汽压 e_s = (gb·ea + gs·ei)/(gb + gs)、叶面 CO2 Cs = Ca − 1.37A/gb、gs = g0 + m·A·RH_s/Cs，
//   对 Ci 在 [Ci_min, Ca] 上二分（ue_bbCiTarget / ue_bbBisectUpdate，最多 UE_BB_MAX_ITERATIONS 次，容差 UE_BB_TOLERANCE），
//   Ca 为体元局地 CO2（localAmbientCo2Ppm），gb 为叶片到参考空气的整条交换导度（mol m-2 s-1）。
//   原为：RH = 调用方给的叶面水汽压/es、Cs = evapo 更新的叶面 CO2，Ci = Cs(1 − 1.6/(m·RH)) 闭式，g0 并联。
// 输入：叶温 Tc（K）、吸收 PAR Q、局地 CO2 ca（ppm）、空气水汽压 ea（hPa）、叶片整条交换导度 gb（mol m-2 s-1）、参数 P。
// 输出：LeafBioResult；任何中间量非有限/越界时 valid=false，由调用方写入缺测标记。
struct CollatzTerms
{
    float Vcmax, Je, gammaStar, mmConst, vsC3, kpep, rd, effcon, ppm2bar;
    bool c3, photosynthesizing;
};

// 作用：Collatz 总光合 Ag(Ci)（umol m-2 s-1），Ci 单位 ppm。
VLB_FN float collatzGross(CollatzTerms t, float ciPpm)
{
    if(!t.photosynthesizing) return 0.0f;
    float Ci = max(ciPpm, 0.0f) * t.ppm2bar;
    float Vc, Ve, Vs;
    if(t.c3) {
        Vs = t.vsC3;
        Vc = t.mmConst + Ci > 0.0f ? t.Vcmax*(Ci-t.gammaStar)/(t.mmConst + Ci) : 0.0f;
        float co2PerElectron = Ci+2.0f*t.gammaStar > 0.0f
            ? (Ci-t.gammaStar)/(Ci+2.0f*t.gammaStar) * t.effcon : 0.0f;
        Ve = t.Je * co2PerElectron;
    } else {
        Vc = t.Vcmax;
        Vs = t.kpep * Ci;
        Ve = t.Je * t.effcon;
    }
    float V = biochemicalQuadraticRoot(0.8f, -(Vc+Ve), Vc*Ve, sign(-Vc));
    float Ag = biochemicalQuadraticRoot(0.98f, -(V+Vs), V*Vs, -1.0f);
    return biochemicalFinite(Ag) ? Ag : 0.0f;
}

// 结合吸收光量和叶温，联立 Collatz 光合与 Ball–Berry 气孔交换求叶片状态。
VLB_FN LeafState ballBerryLeaf(LeafParameters P, float Tc, float Q, float ca, float ea, float gb)
{
    LeafState leaf;
    // 步骤 1：单位换算（ppm → bar；氧分压；C4 不考虑氧抑制故 O=0）及 SCOPE 默认常数。
    CollatzTerms t;
    t.ppm2bar = 1E-6f * (P.pressure * 1E-3f);
    float O = (P.oxygen * 1E-3f) * (P.pressure * 1E-3f);
    if(P.type > 3.5f) O = 0.0f;
    t.effcon = P.type <= 3.5f ? 1.0f/5.0f : 1.0f/6.0f;
    float Tref = 25.0f + 273.15f;
    float Kc25 = 350.0f * 1e-6f;
    float Ko25 = 450.0f * 1e-3f;
    float spfy25 = 2600.0f;
    float Kpep25 = (P.vcmax25/56.0f)*1e6f;
    float Kf = 0.05f;
    float Kd = max(0.8738f, 0.0301f*(Tc-273.15f)+0.0773f);
    float Kp = 4.0f;
#ifdef __cplusplus
    float rhoa = P.rhoa;
#else
    float rhoa = RHOA;
#endif
    float Mair = MAIR;

    // 步骤 2：温度修正：Q10 型指数（qt）调整 Kc、Ko、Vcmax、Rd 等，高/低温抑制项 TH、TL。
    float qt = 0.1f*(Tc-Tref)*float(P.tcor);
    float TH = 1.0f + float(P.tcor) * exp(P.shti*(Tc-P.thh));
    float TL = 1.0f + float(P.tcor) * exp(P.slti*(P.thl-Tc));
    float Kc = Kc25 * exp(log(2.1f)*qt);
    float Ko = Ko25 * exp(log(1.2f)*qt);
    t.kpep = Kpep25 * exp(log(1.8f)*qt);
    t.Vcmax = P.type < 3.5f
        ? P.vcmax25 * exp(log(2.1f)*qt)/TH*P.stress
        : P.vcmax25 * exp(log(2.1f)*qt)/(TH*TL)*P.stress;
    float spfy = spfy25 * exp(log(0.75f)*qt);
    t.rd = P.rdPerVcmax25 * P.vcmax25 * exp(log(1.8f)*qt) / (1.0f + exp(1.3f*(Tc-P.trdm)));
    float po0 = Kp / (Kf+Kd+Kp);
    t.Je = 0.5f * po0 * Q;
    t.gammaStar = 0.5f * O / spfy;
    t.mmConst = P.type < 3.5f ? Kc*(1.0f+O/Ko) : 0.0f;
    t.vsC3 = P.type < 3.5f ? (P.vcmax25/2.0f) * exp(log(1.8f)*qt) : 0.0f;
    t.c3 = P.type < 3.5f;
    // 光、CO2、斜率、胁迫任一为 0 时不光合（只剩 g0）。
    t.photosynthesizing = Q > 0.0f && ca > 0.0f && P.slope > 0.0f && P.stress > 0.0f;
    float minCi = P.type < 3.5f ? 0.3f : 0.1f;

    // 步骤 3：Ball–Berry 自洽求解（Ci ppm）。
    float caPpm = max(ca, 1.0e-3f);
    float ciMin = minCi * caPpm;
    float ei = es_fun(Tc - 273.15f);
    float g0 = max(P.intercept, 0.0f), m = max(P.slope, 0.0f);
    float Ci = caPpm;
    float aCa = collatzGross(t, caPpm) - t.rd;
    if(aCa > 0.0f) {
        float lower = ciMin, upper = caPpm;
        for(int i = 0; i < UE_BB_MAX_ITERATIONS; ++i) {
            Ci = 0.5f * (lower + upper);
            float a = collatzGross(t, Ci) - t.rd;
            if(ue_bbBisectUpdate(Ci, ue_bbCiTarget(a, caPpm, gb, ea, ei, g0, m, ciMin), lower, upper)) break;
        }
    }
    float Ag = collatzGross(t, Ci);
    float A = Ag - t.rd;
    // 收尾（与 C++ ballBerrySolve 相同）：Cs = Ca − 1.37A/gb，gs 为与叶面湿度自洽的正根，A > 0 时 gs ≥ 1.6A/(Cs − Ci_min)。
    float cs = ue_leafSurfaceCO2(caPpm, A, gb);
    float gs = ue_bbStomatalConductance(A, cs, gb, ea, ei, g0, m);
    if(A > 0.0f) gs = max(gs, 1.6f * A / max(cs - ciMin, 1.0e-3f));
    gs = max(gs, 0.0f);
    // 步骤 4：摩尔导度 → 速度导度 → 气孔阻力（限幅 [1, 625000] s m-1）。
    float conductance = gs * (Mair * 1.0e-3f) / rhoa;
    float rcw = conductance > 0.0f ? clamp(1.0f / conductance, 1.0f, 625000.0f) : 625000.0f;
    // 步骤 5：有效性检查。
    bool ratesValid = biochemicalFinite(t.Vcmax) && t.Vcmax >= 0.0f &&
        biochemicalFinite(t.ppm2bar) && t.ppm2bar > 0.0f &&
        biochemicalFinite(TH) && TH > 0.0f && biochemicalFinite(TL) && TL > 0.0f &&
        biochemicalFinite(Kc) && Kc > 0.0f && biochemicalFinite(Ko) && Ko > 0.0f &&
        biochemicalFinite(t.kpep) && t.kpep >= 0.0f &&
        biochemicalFinite(spfy) && spfy > 0.0f && biochemicalFinite(po0) &&
        biochemicalFinite(t.Je) && t.Je >= 0.0f && biochemicalFinite(gb) && gb > 0.0f;
    leaf.valid = ratesValid && biochemicalFinite(Ag) && biochemicalFinite(A) &&
        biochemicalFinite(t.rd) && biochemicalFinite(Ci) && Ci >= 0.0f &&
        biochemicalFinite(rcw) && rcw >= 0.0f;
    leaf.gross = Ag;
    leaf.net = A;
    leaf.ciPpm = Ci;
    leaf.rcw = rcw;
    return leaf;
}

// 叶片整条交换导度 gb（mol m-2 s-1）：VoxelEB 的 raa 为每个叶面（2 × 单叶面积阻抗），整叶为 raa/2。
#ifdef __cplusplus
// 主机端显式传入当前气象节点的空气密度。
inline float leafBoundaryMolar(float raa, float rhoa)
#else
// 着色器使用节点常量 RHOA 将速度导度换算为摩尔导度。
float leafBoundaryMolar(float raa)
#endif
{
#ifdef __cplusplus
    return ue_velocityToMolar(2.0f / max(raa, 1.0f), rhoa);
#else
    return ue_velocityToMolar(2.0f / max(raa, 1.0f), RHOA);
#endif
}

// 作用：对新气孔阻力与上一轮能量迭代的阻力取几何平均（仅在 energyIteration>0 且
//   两者都有效时），抑制湿度–气孔阻力的振荡；第一轮直接用新值。
// Leaf-surface relaxation of a new resistance toward the previous energy
// iteration damps the humidity/stomata oscillation; each node starts afresh.
#ifdef __cplusplus
// 主机端由调用者指定本节点的能量迭代序号。
VLB_FN float dampedResistance(float rcw, float previousRcw, int energyIteration)
{
    if(energyIteration > 0
#else
// 着色器从推送常量读取迭代序号，首轮不使用旧阻力。
float dampedResistance(float rcw, float previousRcw)
{
    if(setting.energyIteration > 0
#endif
       && biochemicalFinite(previousRcw) && previousRcw > 0.0f && previousRcw <= 625000.0f
       && biochemicalFinite(rcw) && rcw > 0.0f)
        return sqrt(previousRcw * rcw);
    return rcw;
}
#endif

#if defined(__cplusplus) || defined(VLB_MD12_HELPERS)
// 2026-12-08 公式统一（规范 §1.13）：MD12 光合在给定 Ci 下的净同化 A（umol m-2 s-1）。
// 从 main 的 C3（Farquhar）/C4（von Caemmerer 完整模型）原样搬出，供 Ball–Berry 自洽二分反复求值。
// Ci 单位 bar；Ag、Ja 为总同化与实际电子传输速率。C4 的根无效时返回 biochemicalMissing()。
struct M12State
{
    bool c3;
    float Vcmax, Kc, Ko, O, J, Rd, gstar, Vpmax, Kp, gbs, gam, x, alpha, Vpr;
};

// 按胞间 CO₂ 浓度评估 MD12 净同化速率，并回传总同化与电子传递项。
VLB_FN float m12Net(M12State s, float Ci, VLB_OUT_FLOAT Ag, VLB_OUT_FLOAT Ja)
{
    float A;
    if (s.c3)
    {
        float Cc = Ci;
        float Wc = Cc > 0.0f ? s.Vcmax * Cc / (Cc + s.Kc * (1 + s.O / s.Ko)) : 0.0f;
        float Wj = Cc > 0.0f ? s.J*Cc / (4.5f*Cc + 10.5f*s.gstar) : 0.0f;
        float W = min(Wc, Wj);
        Ag = Cc > 0.0f ? (1 - s.gstar / Cc) * W : 0.0f;
        A = Ag - s.Rd;
        Ja = Wj > 0.0f ? clamp(s.J*W / Wj, 0.0f, s.J) : 0.0f;
        return A;
    }
    float Cm = Ci;
    float Rm = 0.5f * s.Rd;
    float Vpc = s.Vpmax * Cm / (Cm + s.Kp);
    float Vp = min(Vpc, s.Vpr);
    float dum1 = s.alpha / 0.047f;
    float dum2 = s.Kc / s.Ko;
    float dum3 = Vp - Rm + s.gbs*Cm;
    float dum4 = s.Vcmax - s.Rd;
    float dum5 = s.gbs*s.Kc*(1 + s.O / s.Ko);
    float dum6 = s.gam*s.Vcmax;
    float dum7 = s.x*s.J / 2.0f - Rm + s.gbs*Cm;
    float dum8 = (1.0f - s.x)*s.J / 3.0f;
    float dum9 = dum8 - s.Rd;
    float dum10 = dum8 + s.Rd * 7 / 3;
    float a = 1.0f - dum1 * dum2;
    float b = -(dum3 + dum4 + dum5 + dum1*(dum6 + s.Rd*dum2));
    float c = dum4*dum3 - dum6*s.gbs*s.O + s.Rd*dum5;
    float Ac = biochemicalQuadraticRoot(a, b, c, -1.0f);
    a = 1.0f - 7.0f / 3.0f * s.gam*dum1;
    b = -(dum7 + dum9 + s.gbs*s.gam*s.O * 7 / 3.0f + dum1*s.gam*dum10);
    c = dum7*dum9 - s.gbs*s.gam*s.O*dum10;
    float Aj = biochemicalQuadraticRoot(a, b, c, -1.0f);
    A = biochemicalFinite(Ac) && biochemicalFinite(Aj) ? min(Ac, Aj) : biochemicalMissing();
    Ag = A + s.Rd;
    Ja = s.J;
    // 若 A 受 Ac 限制，由二次方程反求实际电子传输速率 Ja（系数整体乘 A，避免补偿点附近 1/A 奇异）。
    if (biochemicalFinite(A) && A == Ac && s.J > 0.0f)
    {
        a = s.x*(1 - s.x) / 6.0f;
        b = (1 - s.x) / 3.0f * (s.gbs*Cm - Rm - s.gbs*s.gam*s.O - A*(1 + s.alpha*s.gam / 0.047f)) - s.x / 2.0f * (A + s.Rd);
        c = (A + s.Rd)*(Rm - s.gbs*Cm - 7.0f*s.gbs*s.gam*s.O / 3.0f) + A*(s.Rd + A)*(1 - 7.0f*s.alpha*s.gam / 3.0f / 0.047f);
        Ja = clamp(biochemicalQuadraticRoot(a, b, c, A < 0.0f ? -1.0f : 1.0f), 0.0f, s.J);
    }
    return A;
}
#endif

#if defined(__cplusplus) || defined(VLB_COLLATZ_BODY) || defined(VLB_MD12_BODY)
// Map storage without extra GLSL locals or rounded intermediate quantities.
#ifdef __cplusplus
#define VLB_MATERIAL bio
#define VLB_SLOPE bio.m
#define VLB_ROOT_STRESS env.rootStress
#define VLB_OXYGEN env.oxygenMmolMol
#define VLB_PRESSURE env.pressureHpa
#define VLB_DIRECT_PAR env.directPar
#define VLB_DIFFUSE_PAR env.diffusePar
#define VLB_RAA env.raa
#define VLB_DENSITY env.airDensity
#else
#define VLB_MATERIAL leafBios[bioId]
#define VLB_SLOPE leafBios[bioId].leafM
#define VLB_ROOT_STRESS voxelAirs[bufferId0].rootStress
#define VLB_OXYGEN ubom.meteo.Oa
#define VLB_PRESSURE ubom.meteo.p
#define VLB_DIRECT_PAR voxelPnets[bufferId0].directPnet
#define VLB_DIFFUSE_PAR voxelPnets[bufferId0].diffusePnet
#define VLB_RAA voxelRaas[bufferId0].raa
#define VLB_DENSITY RHOA
#endif

#if defined(__cplusplus) || defined(VLB_COLLATZ_BODY)
#ifdef __cplusplus
// 从冠层相对深度和日照状态推算 Collatz 叶片光合与气孔阻力。
template<class Bio>
inline LeafBioResult collatzLeaf(const Bio& bio, LeafBioInput env)
{
    float hcmax = env.canopyHeightM;
    float xl = clamp(hcmax > 0.0f ? -(hcmax - env.heightM)/hcmax : 0.0f, -1.0f, 0.0f);
#else
    // xl = 体元相对冠层顶的深度（0 为冠顶，−1 为冠底）；Vcmax25 随深度按 exp(kV·xl) 衰减。
    // xl: relative depth below the canopy top, [0,-1]
    float xl = clamp(hcmax > 0.0f ? -(hcmax - voxelPos.y*scale)/hcmax : 0.0f, -1.0f, 0.0f);
#endif
    LeafParameters P;
    // 步骤 4：装配叶片参数 P（Vcmax 随冠层深度衰减，其余来自 leafBios 与气象强迫）。
    P.type = VLB_MATERIAL.Type;
    float kV = VLB_MATERIAL.kV;
    // Vertical decline of the carboxylation capacity.
    P.vcmax25 = VLB_MATERIAL.Vcmax * exp(kV * xl);
#ifndef __cplusplus
    // 2026-12-16：逐体元 Vcmax 倍数（control.voxelSensitivity 的 vcmax 组；占位缓冲只有一个 1，> 0 且 ≠ 1 才乘，逐位不变）。
    //   原生 CPU 在 physiology 里把同一倍数乘到材质副本的 Vcmax 上（cpu_canopy_balance.h）。
    if (uint(bufferId0) < uint(voxelVcmaxScales.length())) {
        float vcmaxScale = voxelVcmaxScales[bufferId0];
        if (vcmaxScale > 0.0 && vcmaxScale != 1.0) P.vcmax25 *= vcmaxScale;
    }
#endif
    P.slope = VLB_SLOPE;
    P.rdPerVcmax25 = VLB_MATERIAL.Rdparam;
    // 2026-12-08 参数统一：同像元 vcmaxG0，根系 β 同时缩放 Vcmax 和 g0；材质胁迫不缩放 g0。
    float waterFactor = VLB_ROOT_STRESS < 0.0f ? 1.0f : VLB_ROOT_STRESS;
    P.intercept = max(VLB_MATERIAL.BallBerry, 0.0f) * waterFactor;
    P.stress = VLB_MATERIAL.stressfactor * waterFactor;
    P.slti = VLB_MATERIAL.Tparam[0];
    P.shti = VLB_MATERIAL.Tparam[1];
    P.thl = VLB_MATERIAL.Tparam[2];
    P.thh = VLB_MATERIAL.Tparam[3];
    P.trdm = VLB_MATERIAL.Tparam[4];
    P.tcor = VLB_MATERIAL.Tcor;
    P.oxygen = VLB_OXYGEN;
    P.pressure = VLB_PRESSURE;
#ifdef __cplusplus
    P.rhoa = env.airDensity;
#endif

    // 步骤 5：取体元吸收的直射/漫射 PAR，并统一检查所有参数的有限性与取值范围。
    //   任一不合法则 parametersValid=false，后面的叶片求解全部输出缺测标记。
    float directPar = VLB_DIRECT_PAR;
    float diffusePar = VLB_DIFFUSE_PAR;
    bool parametersValid =
        biochemicalFinite(P.oxygen) && P.oxygen >= 0.0f &&
        biochemicalFinite(P.pressure) && P.pressure > 0.0f &&
        biochemicalFinite(P.pressure * 100.0f) &&
        biochemicalFinite(directPar) && directPar >= 0.0f &&
        biochemicalFinite(diffusePar) && diffusePar >= 0.0f &&
        (P.type == 3.0f || P.type == 4.0f) &&
        biochemicalFinite(P.vcmax25) && P.vcmax25 >= 0.0f &&
        biochemicalFinite(P.slope) && P.slope >= 0.0f &&
        biochemicalFinite(P.rdPerVcmax25) && P.rdPerVcmax25 >= 0.0f &&
        biochemicalFinite(kV) && kV >= 0.0f &&
        biochemicalFinite(P.stress) && P.stress >= 0.0f && P.stress <= 1.0f &&
        biochemicalFinite(hcmax) && hcmax > 0.0f && (P.tcor == 0 || P.tcor == 1) &&
        biochemicalFinite(P.slti) && P.slti >= 0.0f && biochemicalFinite(P.shti) && P.shti >= 0.0f &&
        biochemicalFinite(P.thl) && P.thl > 0.0f && biochemicalFinite(P.thh) && P.thh > P.thl &&
        biochemicalFinite(P.trdm) && P.trdm > 0.0f;
#ifdef __cplusplus
    float previousRcw = env.previousRcw;
    if(!env.sunlit)
#else
    float missing = biochemicalMissing();
#endif
    {
#ifdef __cplusplus
        float Tc = env.leafTemperatureK;
        float Ca = env.co2Ppm;
        float ea = env.vaporPressureHpa;
        float gb = leafBoundaryMolar(VLB_RAA, env.airDensity);
        if(Tc < 100.0f) Tc += 273.15f;
#else
        float Tc = voxelTempes[bufferId0].shaded;
        if(Tc < 100.0f) Tc += 273.15f;
        // 2026-12-08 公式统一（规范 §1.13）：Ball–Berry 用局地 CO2 与空气水汽压，叶面湿度/叶面 CO2 在求解内部自洽
        // （gb 来自本体元 raa）；不再读取 evapo 更新的叶面 es/cs。
        float Ca = localAmbientCo2Ppm(bufferId0);
        float ea = localVaporPressureHpa(bufferId0);
        float gb = leafBoundaryMolar(voxelRaas[bufferId0].raa);
#endif
        LeafState leaf;
        leaf.valid = false;
        if(parametersValid && biochemicalFinite(Tc) && Tc > 0.0f &&
           biochemicalFinite(Ca) && Ca >= 0.0f && biochemicalFinite(ea) && ea >= 0.0f)
            leaf = ballBerryLeaf(P, Tc, diffusePar, Ca, ea, gb);
#ifdef __cplusplus
        if(!leaf.valid) return invalidLeafBio();
        leaf.gross = max(0.0f, leaf.gross);
        leaf.rcw = dampedResistance(leaf.rcw, previousRcw, env.energyIteration);
        return leaf;
#else
        if(leaf.valid) {
            voxelHeatFlux[bufferId0].GPPshaded = max(0.0f, leaf.gross);
            voxelHeatFlux[bufferId0].NPPshaded = leaf.net;
            voxelRsss[bufferId0].shaded = dampedResistance(leaf.rcw, voxelRsss[bufferId0].shaded);
            voxelAirs[bufferId0].ci[0] = leaf.ciPpm;
        } else {
            voxelHeatFlux[bufferId0].GPPshaded = missing;
            voxelHeatFlux[bufferId0].NPPshaded = missing;
            voxelRsss[bufferId0].shaded = missing;
            voxelAirs[bufferId0].ci[0] = missing;
        }
#endif
    }

    // 步骤 7：阳叶：分 SUNLIT_CLASSES 个朝向类。球形叶角分布下 |cos(叶法线, 太阳)| 在 [0,1]
    //   均匀，第 k 类获得的直射为平均阳叶直射的 2(k+0.5)/N 倍（exposure）。
    {
#ifdef __cplusplus
        float Tclass = env.leafTemperatureK;
        if(Tclass < 100.0f) Tclass += 273.15f;
        float Ca = env.co2Ppm;
#else
        float Tclass = voxelTempes[bufferId0].sunlit;
        if(Tclass < 100.0f) Tclass += 273.15f;
        // 2026-12-08 公式统一（规范 §1.13）：局地 CO2（Ball–Berry 自洽求解内部算叶面 CO2）。
        float Ca = localAmbientCo2Ppm(bufferId0);
#endif
        bool valid = parametersValid && biochemicalFinite(Tclass) && Tclass > 0.0f &&
            biochemicalFinite(Ca) && Ca >= 0.0f;
        // 准备叶片能量平衡输入：空气动力阻抗 raa（下限 1 s m-1）、气温、水汽压、热红外发射率 emis。
        float raa = max(VLB_RAA, 1.0f);
#ifdef __cplusplus
        float Ta = env.airTemperatureC;
        float ea = env.vaporPressureHpa;
        float gb = leafBoundaryMolar(raa, env.airDensity);
        float eToQ = MH20 / MAIR / VLB_PRESSURE;
        float emis = clamp(env.emissivity, 0.0f, 1.0f);
        float diffuseAbsorbed = env.diffuseAbsorbed;
        float directAbsorbed = env.directAbsorbed;
#else
        float Ta = localAirTemperatureC(bufferId0);
        float ea = localVaporPressureHpa(bufferId0);
        float gb = leafBoundaryMolar(raa);
        float eToQ = MH20 / MAIR / ubom.meteo.p;
        SpectralMaterial thermal = spectralMaterials[spectralId*NBAND + NUM_VNIR];
        float emis = clamp(1.0f - thermal.reflectance - thermal.transmittance, 0.0f, 1.0f);
        // Absorbed by both faces per one-sided leaf area, as in budget.comp.
        // 吸收辐射 = 短波（V）+ 热红外（T），按单侧叶面积记（与 budget.comp 一致）。
        float diffuseAbsorbed = voxelNetRads[bufferId0].diffuseVrad + voxelNetRads[bufferId0].diffuseTrad;
        float directAbsorbed = voxelNetRads[bufferId0].directVrad + voxelNetRads[bufferId0].directTrad;
        float previousRcw = voxelRsss[bufferId0].sunlit;
        // 迭代起始阻力：沿用上一次有效值，否则取缺省 300 s m-1。
        float startRcw = biochemicalFinite(previousRcw) && previousRcw > 0.0f && previousRcw <= 625000.0f
            ? previousRcw : 300.0f;
#endif
        float gross = 0.0f, net = 0.0f, ci = 0.0f, conductance = 0.0f, vapourFlux = 0.0f;
        // 步骤 8：逐朝向类求解：该类吸收辐射与 PAR 按 exposure 缩放，
        //   从类平均叶温出发做 LEAF_TEMPERATURE_STEPS 步叶温–气孔阻力联合迭代。
        for(int k = 0; k < SUNLIT_CLASSES && valid; ++k)
        {
            float exposure = 2.0f * (float(k) + 0.5f) / float(SUNLIT_CLASSES);
            float Q = diffusePar + directPar * exposure;
            float absorbed = diffuseAbsorbed + directAbsorbed * exposure;
            float T = Tclass;
#ifndef __cplusplus
            float rcw = startRcw;
#endif
            LeafState leaf;
            leaf.valid = false;
            for(int step = 0; step < LEAF_TEMPERATURE_STEPS; ++step)
            {
                float TC = T - 273.15f;
                float ei = es_fun(TC);
                leaf = ballBerryLeaf(P, T, Q, Ca, max(ea, 0.0f), gb);
                if(!leaf.valid) break;
#ifdef __cplusplus
                float rcw = leaf.rcw;
#else
                rcw = leaf.rcw;
#endif
                // Both faces emit and exchange: H and LE per face with the
                // aerodynamic raa and stomatal 2*rcw (evapo.comp convention);
                // 2026-12-08 公式统一（§1.15）：凝露（ea ≥ ei）时绕过气孔阻抗。
                float g = 1.0f / ue_vapourResistance(raa, 2.0f * rcw, ea, ei);
                float lambda = (2.501f - 0.002361f * TC) * 1E6f;
                // 叶片能量平衡残差 = 吸收辐射 − 长波发射 − 显热 − 潜热（两面各一份，故系数 2）；
                //   derivative 为残差对 T 的导数（符号取为正，用于牛顿更新）。
                float residual = absorbed - 2.0f * Stefen_Boltzmann(T, emis)
                    - 2.0f * VLB_DENSITY * CP * (TC - Ta) / raa
                    - 2.0f * VLB_DENSITY * lambda * eToQ * (ei - ea) * g;
                float derivative = 8.0f * emis * SIGMASB * T * T * T + 2.0f * VLB_DENSITY * CP / raa
                    + 2.0f * VLB_DENSITY * lambda * eToQ * max(s_fun(ei, TC), 0.0f) * g;
                // 牛顿更新：单步温度改变限幅 ±5 K，结果限制在 [TMIN_THRESHOLD, TMAX_THRESHOLD]。
                T = clamp(T + clamp(residual / derivative, -5.0f, 5.0f),
                          float(TMIN_THRESHOLD), float(TMAX_THRESHOLD));
            }
            // 汇总各朝向类的结果（总光合限幅为非负；conductance、vapourFlux 用于有效阻力）。
            valid = valid && leaf.valid;
            gross += max(0.0f, leaf.gross);
            net += leaf.net;
            ci += leaf.ciPpm;
            float g = 1.0f / (raa + 2.0f * leaf.rcw);
            conductance += g;
            vapourFlux += g * (es_fun(T - 273.15f) - ea);
        }
        if(valid)
        {
            float n = float(SUNLIT_CLASSES);
            // 步骤 9：合成阳叶平均量。有水汽亏缺时，取使类平均蒸腾等于各类平均蒸腾的有效阻力，
            //   否则退化为导度平均；再换算成单面 classRcw，经 dampedResistance 阻尼后写出。
            // Effective class resistance reproducing the mean class
            // transpiration at the class temperature; the conductance mean
            // where there is no vapour deficit.
            float deficit = es_fun(Tclass - 273.15f) - ea;
            float total = deficit > 0.01f && vapourFlux > 1.0e-9f
                ? deficit / (vapourFlux / n) : n / conductance;
            float classRcw = clamp(0.5f * (total - raa), 1.0f, 625000.0f);
#ifdef __cplusplus
            LeafBioResult result;
            result.gross = gross / n;
            result.net = net / n;
            result.rcw = dampedResistance(classRcw, previousRcw, env.energyIteration);
            result.ciPpm = ci / n;
            result.valid = true;
            return result;
        }
        return invalidLeafBio();
    }
}
#else
            voxelHeatFlux[bufferId0].GPPsunlit = gross / n;
            voxelHeatFlux[bufferId0].NPPsunlit = net / n;
            voxelRsss[bufferId0].sunlit = dampedResistance(classRcw, previousRcw);
            voxelAirs[bufferId0].ci[1] = ci / n;
        } else {
            voxelHeatFlux[bufferId0].GPPsunlit = missing;
            voxelHeatFlux[bufferId0].NPPsunlit = missing;
            voxelRsss[bufferId0].sunlit = missing;
            voxelAirs[bufferId0].ci[1] = missing;
        }
    }
#endif
#undef SUNLIT_CLASSES
#undef LEAF_TEMPERATURE_STEPS
#endif

#if defined(__cplusplus) || defined(VLB_MD12_BODY)
#ifdef __cplusplus
// 按 MD12 模型求解生理状态，与 Collatz 分支共用叶片输入和返回结构。
template<class Bio>
inline LeafBioResult m12Leaf(const Bio& bio, LeafBioInput env)
{
    float RH, O, SCOOP, Rdopt, Jmo, Vpmo, Tyear, Vpr, gbs, x, alpha;
    float TREF, HARD, CRD, HAGSTAR, CGSTAR, HAJ, HDJ, DELTASJ, HAVCM, HDVC, DELTASVC;
    float KCOP, HAKC, KOOP, HAKO, HAVPM, HDVP, DELTASVP, Q10KC, Q10KO, KPOP, Q10KP;
    float dum1, dum2, Rd, SCO, Jmax, Vcmax, CKC, Kc, CKO, Ko, Vpmax, Kp;
    float kf, kD, po0max, kPSII, kps, qLs, kd, NPQs, kds, kDs, Jms, po0, THETA, Q2, J;
    float Ci, Ag, Ja, vcmax, cs, A, Q, xl, Vcmo, Rdparam, Type, kNPQs, beta, leafM;
    float stress, kv, rss, hcmax;
    float rhoa = env.airDensity;
    float p = VLB_PRESSURE * 100;  // hPa → Pa
#endif
    qLs = VLB_MATERIAL.qLs;
    NPQs = VLB_MATERIAL.kNPQs;
    vcmax = VLB_MATERIAL.Vcmax;
    Rdparam = VLB_MATERIAL.Rdparam;
    Type = VLB_MATERIAL.Type;
    beta = VLB_MATERIAL.beta;
    leafM = VLB_SLOPE;
    Tyear = VLB_MATERIAL.Tyear;
    kv = VLB_MATERIAL.kV;
    // MD12 的胁迫作用于斜率而非 Vcmax；仅根系 β 另乘 g0，未启用时保留材质值。
    float waterFactor = VLB_ROOT_STRESS < 0.0f ? 1.0f : VLB_ROOT_STRESS;
    stress = VLB_MATERIAL.stressfactor * waterFactor;
#ifndef __cplusplus
    // 2026-12-16：逐体元 Vcmax 倍数（同 collatzLeaf；占位 1 不乘，逐位不变）。
    if (uint(bufferId0) < uint(voxelVcmaxScales.length())) {
        float vcmaxScale = voxelVcmaxScales[bufferId0];
        if (vcmaxScale > 0.0 && vcmaxScale != 1.0) vcmax *= vcmaxScale;
    }
#endif
#ifdef __cplusplus
    hcmax = env.canopyHeightM;
#else
    hcmax = canopy.height;
#endif

    // 步骤 5：检查叶片生化参数的有效性（有限值、范围、光合途径 Type 只能为 3 或 4）。
    // 任何一项无效都会让后面该体元的输出写成缺测值（biochemicalMissing），而不是带着坏参数计算。
    bool leafParametersValid = biochemicalFinite(qLs) && qLs >= 0.0f && qLs <= 1.0f &&
        biochemicalFinite(NPQs) && NPQs >= 0.0f &&
        biochemicalFinite(vcmax) && vcmax >= 0.0f &&
        biochemicalFinite(Rdparam) && Rdparam >= 0.0f &&
        biochemicalFinite(beta) && beta >= 0.0f && beta <= 1.0f &&
        biochemicalFinite(leafM) && leafM >= 0.0f &&
        biochemicalFinite(kv) && kv >= 0.0f && biochemicalFinite(Tyear) &&
        biochemicalFinite(stress) && stress >= 0.0f && stress <= 1.0f &&
        biochemicalFinite(hcmax) && hcmax > 0.0f && (Type == 3.0f || Type == 4.0f);

    // 步骤 6：冠层内 Vcmax 随深度指数衰减：xl = -(冠层顶深度)/冠高 ∈ [-1,0]，
    // xl: relative depth below the canopy top, [0,-1].
#ifdef __cplusplus
    xl = leafParametersValid ? (hcmax - env.heightM)*(-1.0f)/hcmax : 0.0f;
#else
    xl = leafParametersValid ? (hcmax - voxelPos0.y*scale)*(-1.0f)/hcmax : 0.0f;
#endif
    xl = clamp(xl,-1.0f,0.0f);
    Vcmo = vcmax * exp(kv*xl);
#ifdef __cplusplus
    float Tc = env.leafTemperatureK;
    if(Tc < 100.0f) Tc += 273.15f;
    float esLeaf = env.vaporPressureHpa;
    float csLeaf = env.co2Ppm;
    RH = clamp(esLeaf / es_fun(Tc-273.15f), 0.0f, 1.0f);
    float ppmToBar = p * 1e-11f;
    O = VLB_OXYGEN * p * 1e-8f;
    Q = VLB_DIFFUSE_PAR;
    if(env.sunlit) Q += VLB_DIRECT_PAR;
#else
    // 步骤 7：取受阳/阴叶温。数值 < 100 判为摄氏度并加 273.15 转成 K（兼容两种单位的输入）。
    float Tsunlit,Tshaded;
    Tsunlit = voxelTempes[bufferId0].sunlit < 100.0f ?
        voxelTempes[bufferId0].sunlit + 273.15f : voxelTempes[bufferId0].sunlit;
    Tshaded = voxelTempes[bufferId0].shaded < 100.0f ?
        voxelTempes[bufferId0].shaded + 273.15f : voxelTempes[bufferId0].shaded;

    // 步骤 8：对两个节点循环：kt=0 受阳叶，kt=1 阴叶。
    for(int kt = 0;kt<2;kt++)
    {

        if(kt ==0 )
        {
            Tc = Tsunlit;
        }else
        {
            Tc = Tshaded;
        }

        // kt = 0 is sunlit; VoxelAir indexes [0] shaded, [1] sunlit.
        // voxelAirs 的状态下标与 kt 相反：[0] 阴、[1] 阳，故 state = 1 - kt。
        int state = 1 - kt;
        // 2026-12-08 公式统一（规范 §1.13）：Ball–Berry 自洽求解用空气水汽压与局地 CO2（叶面值在求解内部自洽），
        // 不再读取 evapo 更新的叶面 es/cs。
        float esLeaf = localVaporPressureHpa(bufferId0);
        float csLeaf = localAmbientCo2Ppm(bufferId0);
        RH = clamp(esLeaf / es_fun(Tc-273.15f), 0.0f, 1.0f);
        // 单位换算：p(Pa)·1e-6 为 ppm 折算的分压(Pa)，再 ×1e-5 得 bar，合 p·1e-11（ppm → bar）。
        float ppmToBar = p * 1e-11f;
        cs = csLeaf * ppmToBar;

        O = ubom.meteo.Oa;
        // O2 浓度（meteo.Oa，单位应为 mmol/mol）折算成分压（bar）。
        O = O * p * 1e-8f;
        // 吸收 PAR 光子通量 Q（µmol m-2 s-1）：阴叶只接受散射部分，阳叶额外加上直射部分。
        Q = voxelPnets[bufferId0].diffusePnet;
        if(kt == 0) Q += voxelPnets[bufferId0].directPnet;
#endif
    if(!leafParametersValid || !biochemicalFinite(Tc) || Tc <= 0.0f ||
       !biochemicalFinite(p) || p <= 0.0f ||
       !biochemicalFinite(ppmToBar) || ppmToBar <= 0.0f ||
       !biochemicalFinite(esLeaf) || esLeaf < 0.0f ||
       !biochemicalFinite(csLeaf) || csLeaf < 0.0f ||
       !biochemicalFinite(O) || O < 0.0f || !biochemicalFinite(RH) ||
       !biochemicalFinite(VLB_DIRECT_PAR) || VLB_DIRECT_PAR < 0.0f ||
       !biochemicalFinite(VLB_DIFFUSE_PAR) || VLB_DIFFUSE_PAR < 0.0f ||
       !biochemicalFinite(Q) || Q < 0.0f)
#ifdef __cplusplus
        return invalidLeafBio();
#else
    {
        float missing = biochemicalMissing();
        if(kt == 0)
        {
            voxelHeatFlux[bufferId0].GPPsunlit = missing;
            voxelHeatFlux[bufferId0].NPPsunlit = missing;
            atomicStore(voxelRsss[bufferId0].sunlit, missing, gl_ScopeDevice,gl_StorageSemanticsBuffer,gl_SemanticsRelaxed);
        }
        else
        {
            voxelHeatFlux[bufferId0].GPPshaded = missing;
            voxelHeatFlux[bufferId0].NPPshaded = missing;
            atomicStore(voxelRsss[bufferId0].shaded, missing, gl_ScopeDevice,gl_StorageSemanticsBuffer,gl_SemanticsRelaxed);
        }
        atomicStore(voxelAirs[bufferId0].ci[state], missing, gl_ScopeDevice,gl_StorageSemanticsBuffer,gl_SemanticsRelaxed);
        continue;
    }
#endif

    // 步骤 10：设定参考温度（25°C）下的光合参数：呼吸 Rdopt 为 Vcmo 的比例；
    // C3 的 Jmo = 2.68·Vcmo；C4 的 Jmo = 40/6·Vcmo，另有 PEP 羧化 Vpmo 与 bundle sheath 导度 gbs。
    // SCOOP 是 Rubisco 对 CO₂/O₂ 的无量纲基准特异性比；温度校正后的 SCO 用于 gstar = 0.5·O/SCO。
    SCOOP = 2862;
    Rdopt = Rdparam * Vcmo;
    if(Type < 3.5f)
    {
        Jmo = Vcmo * 2.68f;
    }else{
        Jmo = Vcmo * 40 / 6.0f;
        Vpmo = Vcmo * 2.33f;
        Vpr = 80;
        gbs = (0.0207f * Vcmo + 0.4806f) * 1000.0f;
        x = 0.4f;
        alpha = 0;
    }

    //---------------------------------------------------------------------------------------------------------
    //% Parameters for voxelTempe corrections
    // 步骤 11：温度响应参数。各 HA*/HD* 为活化/失活能（kJ/mol），DELTAS* 为熵项（kJ/mol/K），
    // C3 取 Kattge & Knorr (2007)、Bernacchi et al. (2001)，C4 取 Massad et al. (2007)、Chen et al. (1994)。
    // Tyear 用于熵项的温度驯化（仅 C3）。
    TREF = 25 + 273.15f;                             // [K]            reference voxelTempe for photosynthetic processes

    HARD = 46.39f;                                 // [kJ/mol]       activation energy of Rd
    CRD = 1000 * HARD / (R*TREF);                   // []             scaling factor in RD response to voxelTempe

    HAGSTAR = 37.83f;                                 // [kJ/mol]       activation energy of Gamma_star
    CGSTAR = 1000 * HAGSTAR / (R*TREF);                // []             scaling factor in GSTAR response to voxelTempe

    if (Type < 3.5f)
    {
        // C3 species
        HAJ = 49.88f;                                 // [kJ/mol]       activation energy of Jm (Kattge & Knorr 2007)
        HDJ = 200;                                   // [kJ/mol]       deactivation energy of Jm (Kattge & Knorr 2007)
        DELTASJ = (-0.75f*Tyear + 660) / 1000;                // [kJ/mol/K]     entropy term for J  (Kattge and Knorr 2007)

        HAVCM = 71.51f;                                 // [kJ/mol]       activation energy of Vcm (Kattge and Knorr 2007)
        HDVC = 200;                                   // [kJ/mol]       deactivation energy of Vcm (Kattge & Knorr 2007)
        DELTASVC = (-1.07f*Tyear + 668) / 1000;                // [kJ/mol/K]     entropy term for Vcmax (Kattge and Knorr 2007)

        KCOP = 404.9f;                                 // [umol/mol]     Michaelis-Menten constant for CO2 at ref temp (Bernacchi et al 2001)
        HAKC = 79.43f;                                 // [kJ/mol]       activation energy of Kc (Bernacchi et al 2001)

        KOOP = 278.4f;                                 // [mmol/mol]     Michaelis-Menten constant for O2  at ref temp (Bernacchi et al 2001)
        HAKO = 36.38f;                                 // [kJ/mol]       activation energy of Ko (Bernacchi et al 2001)

    }
    else
    {
        // C4 species (values can be different as noted by von Caemmerer 2000)
        HAJ = 77.9f;                                   // [kJ/mol]       activation energy of Jm  (Massad et al 2007)
        HDJ = 191.9f;                                 // [kJ/mol]       deactivation energy of Jm (Massad et al 2007)
        DELTASJ = 0.627f;                                 // [kJ/mol/K]     entropy term for Jm (Massad et al 2007). No data available on acclimation to voxelTempe.

        HAVCM = 67.29f;                                 // [kJ/mol]       activation energy of Vcm (Massad et al 2007)
        HDVC = 144.57f;                                // [kJ/mol]       deactivation energy of Vcm (Massad et al 2007)
        DELTASVC = 0.472f;                                 // [kJ/mol/K]     entropy term for Vcm (Massad et al 2007). No data available on acclimation to voxelTempe.

        HAVPM = 70.37f;                                 // [kJ/mol]       activation energy of Vpm  (Massad et al 2007)
        HDVP = 117.93f;                                // [kJ/mol]       deactivation energy of Vpm (Massad et al 2007)
        DELTASVP = 0.376f;                                 // [kJ/mol/K]     entropy term for Vpm (Massad et al 2007). No data available on acclimation to voxelTempe.

        KCOP = 944.0f;                                  // [umol/mol]     Michaelis-Menten constant for CO2 at ref temp (Chen et al 1994; Massad et al 2007)
        Q10KC = 2.1f;                                   // []             Q10 for voxelTempe response of Kc (Chen et al 1994; Massad et al 2007)

        KOOP = 633.0f;                                  // [mmol/mol]     Michaelis-Menten constant for O2 at ref temp (Chen et al 1994; Massad et al 2007)
        Q10KO = 1.2f;                                   // []             Q10 for voxelTempe response of Ko (Chen et al 1994; Massad et al 2007)

        KPOP = 82.0f;                                   // [umol/mol]     Michaelis-Menten constant of PEP carboxylase at ref temp (Chen et al 1994; Massad et al 2007)
        Q10KP = 2.1f;                                   // []             Q10 for voxelTempe response of Kp (Chen et al 1994; Massad et al 2007)

    }

    //---------------------------------------------------------------------------------------------------------
    //% Corrections for effects of voxelTempe and non-stomatal limitations
    // 步骤 12：温度订正。dum1 = R·Tc、dum2 = R·TREF（kJ/mol，R 为气体常数 J/mol/K）。
    // Rd 用 Arrhenius 形式；SCO（Rubisco 对 CO2 特异性）随叶温订正（Bernacchi et al. 2001）。
    dum1 = R / 1000 * Tc;                                  // [kJ/mol]
    dum2 = R / 1000 * TREF;                               // [kJ/mol]

    Rd = Rdopt*exp(CRD - HARD / dum1);                  // [umol/m2/s]    mitochondrial respiration rates adjusted for voxelTempe (Bernacchi et al. 2001)
    SCO = SCOOP / exp(CGSTAR - HAGSTAR / dum1);            // []             Rubisco specificity for CO2 adjusted for voxelTempe (Bernacchi et al. 2001)

    // Jmax / Vcmax：Arrhenius 活化项 × 高温失活的峰值型修正（Kattge & Knorr 2007；Massad et al. 2007），
    // 乘 (1+exp(..TREF..)) 再除 (1+exp(..Tc..)) 保证 Tc=TREF 时回到参考值 Jmo / Vcmo。
    Jmax = Jmo * exp(HAJ*(Tc - TREF) / (TREF*dum1));
    Jmax = Jmax*(1.0f + exp((TREF*DELTASJ - HDJ) / dum2));
    Jmax = Jmax / (1.0f + exp((Tc*DELTASJ - HDJ) / dum1));     // [umol e-/m2/s] max electron transport rate at leaf voxelTempe (Kattge and Knorr 2007; Massad et al. 2007)

    Vcmax = Vcmo * exp(HAVCM*(Tc - TREF) / (TREF*dum1));
    Vcmax = Vcmax*(1 + exp((TREF*DELTASVC - HDVC) / dum2));
    Vcmax = Vcmax / (1 + exp((Tc*DELTASVC - HDVC) / dum1));    // [umol/m2/s]    max carboxylation rate at leaf voxelTempe (Kattge and Knorr 2007; Massad et al. 2007)

    if (Type < 3.5f)
    {
        // C3// species
        // 步骤 13：Michaelis 常数订正。C3 用 Arrhenius（Kc、Ko），Kc/Ko 先乘 1e-11·p、1e-8·p
        // 由 µmol/mol、mmol/mol 折算为 bar；C4 另算 PEP 羧化酶最大速率 Vpmax，
        // Kc、Ko、Kp 用 Q10 形式（pow(Q10, (Tc-TREF)/10)）。
        CKC = 1000 * HAKC / (R*TREF);                     // []             scaling factor in KC response to voxelTempe
        Kc = KCOP*exp(CKC - HAKC / dum1)*1e-11f*p;     // [bar]          Michaelis constant of carboxylation adjusted for voxelTempe (Bernacchi et al. 2001)

        CKO = 1000 * HAKO / (R*TREF);                     // []             scaling factor in KO response to voxelTempe
        Ko = KOOP*exp(CKO - HAKO / dum1)*1e-8f*p;      // [bar]          Michaelis constant of oxygenation adjusted for voxelTempe (Bernacchi et al. 2001)

    }
    else                                              // C4 species
    {
        Vpmax = Vpmo * exp(HAVPM*(Tc - TREF) / (TREF*dum1));
        Vpmax = Vpmax*(1 + exp((TREF*DELTASVP - HDVP) / dum2));
        Vpmax = Vpmax / (1 + exp((Tc*DELTASVP - HDVP) / dum1));//% [umol/m2/s]    max carboxylation rate at leaf voxelTempe (Massad et al. 2007)
        float temp = ((Tc - TREF) / 10.0f);
        Kc = KCOP*pow(Q10KC, temp)*1e-11f*p;    // [bar]          Michaelis constant of carboxylation voxelTempe corrected (Chen et al 1994; Massad et al 2007)
        temp = ((Tc - TREF) / 10.0f);
        Ko = KOOP*pow(Q10KO, temp)*1e-8f*p;     // [bar]          Michaelis constant of oxygenation  voxelTempe corrected (Chen et al 1994; Massad et al 2007)
        temp = ((Tc - TREF) / 10.0f);
        Kp = KPOP*pow(Q10KP, temp)*1e-11f*p;    // [bar]          Michaelis constant of PEP carboxyl voxelTempe corrected (Chen et al 1994; Massad et al 2007)

    }

    //---------------------------------------------------------------------------------------------------------
    //% Define electron transport and fluorescence parameters
    // 步骤 14：PSII 电子传递与荧光参数（速率常数 s-1）。qLs（开放反应中心比例）与 NPQs
    // 把胁迫情景下的光化学速率 kps、热耗散 kDs、潜在电子传输上限 Jms 都折减；
    // THETA 为光响应曲线的凸度（Genty et al. 1989；Porcar-Castell 2011）。
    kf = 3.0E7f;                                    // [s-1]         rate constant for fluorescence
    kD = 1.0E8f;                                   // [s-1]         rate constant for thermal deactivation at Fm
    kd = 1.95E8f;                                    // [s-1]         rate constant of energy dissipation in closed RCs (for theta=0.7 under un-stressed conditions)
    po0max = 0.88f;                                     // [mol e-/E]    maximum PSII quantum yield, dark-acclimated in the absence of stress (Pfundel 1998)
    kPSII = (kD + kf) * po0max / (1.0f - po0max);             // [s-1]         rate constant for photochemisty (Genty et al. 1989)
#ifndef __cplusplus
    fo0 = kf / (kf + kPSII + kD);                        // [E/E]         reference dark-adapted PSII fluorescence yield under un-stressed conditions
#endif

    kps = kPSII * qLs;                              // [s-1]         rate constant for photochemisty under stressed conditions (Porcar-Castell 2011)
    kNPQs = NPQs * (kf + kD);                           // [s-1]         rate constant of sustained thermal dissipation (Porcar-Castell 2011)
    kds = kd * qLs;
    kDs = kD + kNPQs;
    Jms = Jmax * qLs;                               // [umol e-/m2/s] potential e-transport rate reduced for PSII photodamage
    po0 = kps / (kps + kf + kDs);                       // [mol e-/E]    maximum PSII quantum yield, dark-acclimated in the presence of stress
    THETA = (kps - kds) / (kps + kf + kDs);                  // []            convexity factor in J response to PAR

    // 步骤 15：电子传输速率 J：Q2 为被 PSII 吸收并转化的激发（beta 为 PSII 分配比例，po0 为量子产额），
    // J 取 theta·J² - (Q2+Jms)·J + Q2·Jms = 0 的较小根（数值稳定实现见 functions.glsl）。
    Q2 = beta * Q * po0;
    J = biochemicalElectronTransport(Q2, Jms, THETA);

    // 步骤 16（2026-12-08 公式统一，规范 §1.13）：Ball–Berry 自洽求解，与 Collatz 路径、FacetEB MD12、STREAM 同一做法：
    //   叶面水汽压 e_s = (gb·ea + gs·ei)/(gb + gs)、叶面 CO2 Cs = Ca − 1.37A/gb、gs = g0 + m·胁迫·A·RH_s/Cs，
    //   对 Ci（ppm）在 [Ci_min, Ca] 上二分（共用库 ue_bbCiTarget / ue_bbBisectUpdate，最多 UE_BB_MAX_ITERATIONS 次）；
    //   Ci 下限保持 MD12 原值（C3：Γ*；C4：9.9 ppm），g0 = leafBio.BallBerry（原 MD12 路径无 g0）。
    //   原为 Ci = Cs(1 − 1.6/(m·RH·胁迫)) 闭式，Cs、RH 取 evapo 更新的叶面值。
    M12State m12;
    m12.c3 = Type < 3.5f;
    m12.Vcmax = Vcmax; m12.Kc = Kc; m12.Ko = Ko; m12.O = O; m12.J = J; m12.Rd = Rd;
    m12.gstar = 0.5f*O / SCO;
    m12.Vpmax = Type < 3.5f ? 0.0f : Vpmax; m12.Kp = Type < 3.5f ? 1.0f : Kp;
    m12.gbs = Type < 3.5f ? 0.0f : gbs; m12.gam = 0.5f / SCO;
    m12.x = Type < 3.5f ? 0.0f : x; m12.alpha = Type < 3.5f ? 0.0f : alpha; m12.Vpr = Type < 3.5f ? 0.0f : Vpr;
    float caPpm = max(csLeaf, 1.0e-3f);
    float lowerPpm = Type < 3.5f ? m12.gstar / ppmToBar : 9.9f;
    float ciMinPpm = clamp(lowerPpm / caPpm, 0.0f, 0.99f) * caPpm;
    float slopeBB = leafM * stress;
    float g0 = max(VLB_MATERIAL.BallBerry, 0.0f) * waterFactor;
    float eiLeaf = es_fun(Tc - 273.15f);
    float gbLeaf = ue_velocityToMolar(2.0f / max(VLB_RAA, 1.0f), rhoa);
    bool photosynthesizing = !(Q == 0.0f || J == 0.0f || leafM == 0.0f || stress == 0.0f || csLeaf == 0.0f);
    float ciPpmSolve = caPpm;
    if (photosynthesizing) {
        float aCa = m12Net(m12, caPpm * ppmToBar, Ag, Ja);
        if (biochemicalFinite(aCa) && aCa > 0.0f) {
            float lower = ciMinPpm, upper = caPpm;
            for (int i = 0; i < UE_BB_MAX_ITERATIONS; ++i) {
                ciPpmSolve = 0.5f * (lower + upper);
                float aTry = m12Net(m12, ciPpmSolve * ppmToBar, Ag, Ja);
                if (!biochemicalFinite(aTry)) aTry = 0.0f;
                if (ue_bbBisectUpdate(ciPpmSolve, ue_bbCiTarget(aTry, caPpm, gbLeaf, esLeaf, eiLeaf, g0, slopeBB, ciMinPpm),
                                      lower, upper)) break;
            }
        }
    }
    Ci = ciPpmSolve * ppmToBar;
    A = m12Net(m12, Ci, Ag, Ja);
#ifndef __cplusplus
    GSTAR = m12.gstar;
#endif

    // Closed stomata and darkness have zero gross assimilation while
    // mitochondrial respiration continues. This also covers qLs=0.
    // 步骤 17：黑暗或气孔关闭等极端情形的统一处理：总同化为 0、净同化 = -Rd（呼吸仍进行）。
    if(!photosynthesizing)
    {
        Ag = 0.0f;
        A = -Rd;
        Ja = 0.0f;
    }
    // 步骤 18：自洽求解的收尾（Cs、gs，A > 0 时 gs ≥ 1.6A/(Cs − Ci_min)），摩尔导度 → 阻抗 [1, 625000] s m-1。
    cs = ue_leafSurfaceCO2(caPpm, biochemicalFinite(A) ? A : 0.0f, gbLeaf);
    float gsLeaf = ue_bbStomatalConductance(biochemicalFinite(A) ? A : 0.0f, cs, gbLeaf, esLeaf, eiLeaf, g0, slopeBB);
    if (biochemicalFinite(A) && A > 0.0f) gsLeaf = max(gsLeaf, 1.6f * A / max(cs - ciMinPpm, 1.0e-3f));
    float velocity = ue_molarToVelocity(max(gsLeaf, 0.0f), rhoa);
    rss = velocity > 0.0f ? clamp(1.0f / velocity, 1.0f, 625000.0f) : 625000.0f;
    float ciPpm = Ci / ppmToBar;
    // 步骤 19：结果有效性检查：先检查中间速率（ratesValid），再检查输出（resultValid）。
    // 任何一项非有限或越界，Ag、A、Ci、ciPpm、rss 全部置缺测（NaN），避免把假的碳通量传给下游。
    bool ratesValid = biochemicalFinite(Vcmo) && Vcmo >= 0.0f &&
        biochemicalFinite(Vcmax) && Vcmax >= 0.0f &&
        biochemicalFinite(Jmax) && Jmax >= 0.0f &&
        biochemicalFinite(po0) && po0 >= 0.0f && po0 <= 1.0f &&
        biochemicalFinite(THETA) && THETA >= 0.0f && THETA <= 1.0f &&
        biochemicalFinite(cs) && cs >= 0.0f && biochemicalFinite(RH) &&
        biochemicalFinite(SCO) && SCO > 0.0f &&
        biochemicalFinite(Kc) && Kc > 0.0f && biochemicalFinite(Ko) && Ko > 0.0f &&
        biochemicalFinite(kNPQs) && biochemicalFinite(kDs) &&
        (Type == 3.0f || (biochemicalFinite(Vpmax) && Vpmax >= 0.0f &&
                         biochemicalFinite(Kp) && Kp > 0.0f));
    bool resultValid = ratesValid && biochemicalFinite(Ag) && biochemicalFinite(A) &&
        biochemicalFinite(Ci) && biochemicalFinite(ciPpm) && ciPpm >= 0.0f &&
        biochemicalFinite(rss) && rss >= 0.0f &&
        biochemicalFinite(Rd) && Rd >= 0.0f && biochemicalFinite(J) && biochemicalFinite(Ja);
#ifdef __cplusplus
    if(!resultValid) return invalidLeafBio();
    LeafBioResult result;
    result.gross = max(0.0f, Ag);
    result.net = A;
    result.ciPpm = ciPpm;
    result.rcw = rss;
    result.valid = true;
    return result;
}
#else
    if(!resultValid)
    {
        Ag = biochemicalMissing();
        A = biochemicalMissing();
        Ci = biochemicalMissing();
        ciPpm = biochemicalMissing();
        rss = biochemicalMissing();
    }

        if(kt == 0)
        {
            voxelHeatFlux[bufferId0].GPPsunlit = resultValid ? max(0.0, Ag) : biochemicalMissing();
            voxelHeatFlux[bufferId0].NPPsunlit = A;
        }else
        {
            voxelHeatFlux[bufferId0].GPPshaded = resultValid ? max(0.0, Ag) : biochemicalMissing();
            voxelHeatFlux[bufferId0].NPPshaded = A;
        }

        //---------------------------------------------------------------------------------------------------------
        //% Calculation of PSII quantum yield and fluorescence
        // PSII 实际量子产额 ps（当前只算出，后面荧光产额 fs 的计算已被注释掉，未写出）。
        ps = beta*Q > 0.0 ? Ja / (beta*Q) : 0.0;
        if(kt == 0)
        {
            atomicStore( voxelRsss[bufferId0].sunlit,rss, gl_ScopeDevice,gl_StorageSemanticsBuffer,gl_SemanticsRelaxed);
        }else
        {
            atomicStore( voxelRsss[bufferId0].shaded,rss, gl_ScopeDevice,gl_StorageSemanticsBuffer,gl_SemanticsRelaxed);
        }
        // 步骤 20：上方已按 kt 写入向阳或背阴阻抗，供 evapo.comp 和 budget.comp 读取。
        // 此处按 state 保存胞间 CO₂ 浓度 Ci（ppm），不是叶面浓度 Cs。
        atomicStore( voxelAirs[bufferId0].ci[state],ciPpm, gl_ScopeDevice,gl_StorageSemanticsBuffer,gl_SemanticsRelaxed);

    }
#endif
#endif

#undef VLB_MATERIAL
#undef VLB_SLOPE
#undef VLB_ROOT_STRESS
#undef VLB_OXYGEN
#undef VLB_PRESSURE
#undef VLB_DIRECT_PAR
#undef VLB_DIFFUSE_PAR
#undef VLB_RAA
#undef VLB_DENSITY
#endif

#undef VLB_FN
#undef VLB_OUT_FLOAT
