// ==========================================================================
// 文件：faceteb/energy_math.glsl（FacetEB 面元能量平衡的 GPU 数学/物理函数库）
// 功能：被 energy.comp 以 #include 引入（依赖其中的 P、pc、SIGMA）；提供 FP64 初等函数、
//   饱和水汽压与潜热、叶片气孔模型（Collatz / Farquhar）、叶温求解和地面自由对流修正。
//   与 CPU 参考实现 facetrt/energyphysics.h 逐项对应（文件首行原注释：Keep aligned）。
// 主要模块：
//   1. 常量与 FP64 初等函数 dexp/dlog/dpow（GLSL 超越函数只有 float，故自行实现）
//   2. 二次方程稳定求根 quadratic / smallerRoot
//   3. 饱和水汽压 saturation 与潜热通量 latent（及对温度的斜率）
//   4. collatz：Ball–Berry + Collatz C3/C4 光合 → 气孔阻力（vegetationTemperatureMethod = 0）
//   5. farquhar：Farquhar/von Caemmerer 光合 + Ball–Berry → 气孔阻力（method != 0）
//   6. physiology：由叶面水汽条件分派到 collatz/farquhar；thermal：给定气孔阻力的叶温求解
//   7. groundExchange：地面侧在比空气暖时附加自由对流导度
// 数据流：energy.comp 在叶片分支对气孔阻力二分、对叶温调用 thermal、physiology 返回目标气孔阻力。
// 约定：温度 K；气压 pc.pressure hPa；水汽压 pc.vapor hPa；阻力 s m-1（上限 625000，下限 1）；
//   通量 W m-2；CO2 为 ppm；P 为每面元 32 个 float 的参数表（P[p+k] 的含义见 energy.comp 文件头）。
// 注意：分支条件和数值容差刻意与 CPU 一致（含 NaN 传播与无效输入拒绝），改动需同步 CPU 版本。
// ==========================================================================

// Keep aligned with facetrt/energyphysics.h.
// 2026-12-08 公式统一（规范 §0）：共用公式库（GLSL 版），FP64 Ball–Berry 辅助式需要 UE_FP64。
#define UE_FP64
#include "../unified_exchange.glsl"
// 常量：叶片气孔阻力二分的最大迭代数、ln(rs) 收敛容差、叶温收敛容差（K）。
const int LEAF_STOMATAL_MAX_ITERATIONS=24;
const double LEAF_STOMATAL_LOG_TOLERANCE=0.01lf;
const double LEAF_THERMAL_TOLERANCE_K=0.01lf;
// 模块 1：FP64 初等函数。
// FP64 elementary functions: GLSL's transcendental intrinsics are float-only.
// Range reduction and convergent series retain the CPU solver's double roots.
// 作用：双精度 exp(x)。x = k·ln2 + r（|r| ≤ ln2/2），r 用 16 项泰勒级数，再用 ldexp 乘 2^k。
//   x 超过 709.78 返回 +Inf，低于 −745.13 返回 0，NaN 原样返回。
double dexp(double x) {
    if (isnan(x)) return x;
    if (x > 709.782712893384lf) return double(uintBitsToFloat(0x7f800000u));
    if (x < -745.133219101941lf) return 0.0lf;
    int k = int(floor(x / 0.693147180559945309417lf + 0.5lf));
    double r = x - double(k) * 0.693147180559945309417lf;
    double term = 1.0lf, sum = 1.0lf;
    for (int i = 1; i <= 16; ++i) { term *= r / double(i); sum += term; }
    return ldexp(sum, k);
}
// 作用：双精度 ln(x)。frexp 分解 x = m·2^k，m 调整到 [0.7071, 1.4142)；
//   ln m = 2·atanh((m−1)/(m+1)) 用奇次幂级数（到 z^31），再加 k·ln2。
//   x=0 返回 −Inf，x<0 返回 NaN。
double dlog(double x) {
    if (isnan(x) || isinf(x)) return x;
    if (x <= 0.0lf) return double(uintBitsToFloat(x == 0.0lf ? 0xff800000u : 0x7fc00000u));
    int k; double m = frexp(x, k);
    if (m < 0.7071067811865475244lf) { m *= 2.0lf; --k; }
    double z = (m - 1.0lf) / (m + 1.0lf), zz = z * z, term = z, sum = z;
    for (int i = 3; i <= 31; i += 2) { term *= zz; sum += term / double(i); }
    return 2.0lf * sum + double(k) * 0.693147180559945309417lf;
}
// x^y = exp(y·ln x)，仅适用于 x > 0。
double dpow(double x, double y) { return dexp(y * dlog(x)); }
double fourth(double x) { return x*x*x*x; }
// 作用：稳定求解 a x² + b x + c = 0 的一个实根（避免相减抵消），larger=true 取较大根。
//   判别式为明显负值（超出相对容差 1e-12）时返回 NaN，由调用方判定无效。
double quadratic(double a, double b, double c, bool larger) {
    if (a == 0.0lf) return b != 0.0lf ? -c/b : double(uintBitsToFloat(0x7fc00000u));
    double d=b*b-4.0lf*a*c;
    if (d < -1.e-12lf*(b*b+abs(4.0lf*a*c))) return double(uintBitsToFloat(0x7fc00000u));
    double r=sqrt(max(d,0.0lf));
    if(r==0.0lf) return -b/(2.0lf*a);
    double q=-0.5lf*(b+(b<0.0lf?-r:r));
    return larger==(b<0.0lf)?q/a:c/q;
}
// 作用：饱和水汽压（hPa），Tetens 公式 6.107·10^(7.5·c/(237.3+c))，c 为 °C 并限幅到单元温度范围 [T_SURFACE_MIN, T_SURFACE_MAX] K（2026-11-28 前为 ±80 °C）。
float saturation(float t) { float c=clamp(t-273.15,T_SURFACE_MIN-273.15,T_SURFACE_MAX-273.15); return 6.107*pow(10.0,7.5*c/(237.3+c)); }
// 作用：饱和水汽压对温度的导数 des/dT（hPa K-1），即 es·ln10·7.5·237.3/(237.3+c)²。
// 2026-12-08 参数统一：ln10 由近似 2.3026 改为精确值 2.302585093。
float saturationSlope(float t) { float c=clamp(t-273.15,T_SURFACE_MIN-273.15,T_SURFACE_MAX-273.15); return saturation(t)*2.302585093*7.5*237.3/pow(237.3+c,2.0); }
// 作用：单个面的潜热通量 LE（W m-2）= ρ·L·q 亏缺 / r。
//   输入：表面温度 t（K）、边界层/空气动力阻力 rb、气孔/表面阻力 rs（s m-1）。
//   L = (2.501 − 0.002361·T°C)·1e6 J kg-1；比湿亏缺 = ε·(es(T) − e_air)/p，ε = VAPOR_RATIO = 18/28.96（energy.comp）。
// 2026-12-08 公式统一（规范 §1.15）：允许凝露——亏缺带符号（原 max(0, es − e)）；e_air ≥ es(T) 时绕过 rs，r = rb，
//   否则 r = rb + rs；r 下限 1（与 CPU latentHeatFlux 相同）。
float latentResistance(float t,float rb,float rs) {
    return pc.vapor>=saturation(t)?rb:rb+max(0.0,rs);
}
float latent(float t,float rb,float rs) {
    float L=(2.501-0.002361*(t-273.15))*1.e6;
    float deficit=VAPOR_RATIO*(saturation(t)-pc.vapor)/max(100.0,pc.pressure);
    return pc.rho*L*deficit/max(1.0,latentResistance(t,rb,rs));
}
// 作用：dLE/dT（W m-2 K-1）= ρ/r·(−2361·亏缺 + L·ε·des/dT / p)，下限 0（同一凝露分支）。
float latentSlope(float t,float rb,float rs) {
    float L=(2.501-0.002361*(t-273.15))*1.e6;
    float deficit=VAPOR_RATIO*(saturation(t)-pc.vapor)/max(100.0,pc.pressure);
    return max(0.0,pc.rho/max(1.0,latentResistance(t,rb,rs))*(-2361.0*deficit+L*VAPOR_RATIO*saturationSlope(t)/max(100.0,pc.pressure)));
}
// 作用：Collatz C3/C4 净同化速率 A = Ag − Rd（umol m-2 s-1）。
//   输入：胞间 CO2、C3/C4 标志、Vcmax、PEP 羧化系数、电子传输 Je、Michaelis 常数、
//   Γ*、C3 输出限制 sink、暗呼吸 rd、是否在光合（否则返回 −rd）。
//   Ag 由 Rubisco 限制 Vc 与光限制 Ve 的非直角双曲线（θ=0.8）再与 Vs（θ=0.98）合成。
double collatzAssimilation(double ci,bool c4,double vcmax,double kpep,double je,
                          double michaelis,double gamma,double sink,double rd,bool photosynthesizing) {
    if(!photosynthesizing) return -rd;
    double vc,ve,vs;
    if(c4) {vc=vcmax; vs=kpep*ci; ve=je/6.0lf;}
    else {vc=michaelis+ci>0.0lf?vcmax*(ci-gamma)/(michaelis+ci):0.0lf;
        vs=sink; ve=ci+2.0lf*gamma>0.0lf?je*(ci-gamma)/(ci+2.0lf*gamma)/5.0lf:0.0lf;}
    double v=quadratic(.8lf,-(vc+ve),vc*ve,vc<0.0lf);
    return quadratic(.98lf,-(v+vs),v*vs,false)-rd;
}
// 2026-12-08 公式统一（规范 §1.13）：Ball–Berry 自洽求解的收尾（C++ ballBerrySolve 的 finish）：
//   Cs = Ca − 1.37A/gb，gs 为与叶面湿度自洽的正根，A > 0 时 gs ≥ 1.6A/(Cs − Ci_min)。返回 gs（mol m-2 s-1）。
double bbFinishConductance(double a,double ca,double gb,double ea,double ei,double g0,double m,double ciMin) {
    double cs=ue_leafSurfaceCO2_d(ca,a,gb);
    double gs=ue_bbStomatalConductance_d(a,cs,gb,ea,ei,g0,m);
    if(a>0.0lf) gs=max(gs,1.6lf*a/max(cs-ciMin,1.0e-3lf));
    return max(gs,0.0lf);
}
// 叶片整条交换阻抗 rb（s m-1）→ 摩尔导度 gb = (1/rb)·ρ/M_air（与 C++ velocityToMolar 相同）。
double bbBoundaryConductance(float rb) { return (1.0lf/double(max(1.0e-3,rb)))*max(double(pc.rho),1.0e-6lf)/0.02896lf; }
// 作用：Collatz 路径的叶片气孔阻力（s m-1），对应 CPU 的 leafStomatalResistance。
//   输入：面元号 f、叶温 t（K）、吸收 PAR par、叶片整条交换阻抗 rb（s m-1）、冠层相对深度 depth ∈ [−1,0]。
// 步骤：1 读参数并换算单位；2 温度修正各动力学常数；3 求 Je、Γ*；
//   4（2026-12-08 公式统一，规范 §1.13）Ball–Berry 自洽求解：叶面湿度 e_s = (gb·ea + gs·ei)/(gb + gs)、
//     叶面 CO2 Cs = Ca − 1.37A/gb，对 Ci 二分（共用库 ue_bbCiTarget_d / ue_bbBisectUpdate_d，最多 40 次，容差 1e-6 ppm（共用库常数））；
//     原为 RH = 调用方给的叶面水汽压/es、Cs = Ca；
//   5 摩尔导度 → m s-1 → 阻力，限幅 [1, 625000]。
float collatz(uint f,float t,float par,float rb,float depth) {
    // P 参数表偏移（每面元 32 个 float）：[10] Vcmax25，[11] Ball–Berry 斜率 m，
    //   [12] 截距 g0，[13] Rd/Vcmax，[14] kV（Vcmax 随深度的衰减），[15] 胁迫因子，
    //   [16] 光合类型（>3.5 为 C4），[17] 温度修正开关，[18..22] 温度响应参数。
    uint p=f*32u;
    bool c4=P[p+16u]>3.5;
    double tc=double(t), corr=double(P[p+17u]);
    double vmax=double(P[p+10u])*dexp(double(P[p+14u]*clamp(depth,-1.0,0.0)));
    double ppm=1.e-6lf*double(pc.pressure*1.e-3);
    double o=c4?0.0lf:209.0lf*1.e-3lf*double(pc.pressure*1.e-3);
    double qt=.1lf*(tc-298.15lf)*corr;
    double th=1.0lf+corr*dexp(double(P[p+19u])*(tc-double(P[p+21u])));
    double tl=1.0lf+corr*dexp(double(P[p+18u])*(double(P[p+20u])-tc));
    double kc=350.e-6lf*dexp(dlog(2.1lf)*qt), ko=450.e-3lf*dexp(dlog(1.2lf)*qt);
    double kpep=vmax/56.0lf*1.e6lf*dexp(dlog(1.8lf)*qt);
    double vcmax=vmax*dexp(dlog(2.1lf)*qt)/(c4?th*tl:th)*double(P[p+15u]);
    double specificity=2600.0lf*dexp(dlog(.75lf)*qt);
    double rd=double(P[p+13u])*vmax*dexp(dlog(1.8lf)*qt)/(1.0lf+dexp(1.3lf*(tc-double(P[p+22u]))));
    double kd=max(.8738lf,.0301lf*(tc-273.15lf)+.0773lf);
    double je=.5lf*4.0lf/(.05lf+kd+4.0lf)*double(max(0.0,par));
    double gamma=.5lf*o/specificity;
    double mm=kc*(1.0lf+o/ko), sink=vmax/2.0lf*dexp(dlog(1.8lf)*qt);
    bool photosynthesizing=par>0.0&&P[p+11u]>0.0&&P[p+15u]>0.0;
    double g0=double(max(0.0,P[p+12u])), m=double(max(0.0,P[p+11u]));
    double ea=double(max(0.0,pc.vapor)), ei=double(saturation(t)), gb=bbBoundaryConductance(rb);
    double molarConductance=g0;
    if(pc.co2>0.0) {
        double ca=max(double(pc.co2),1.0e-3lf), ciMin=(c4?.1lf:.3lf)*ca;
        double aCa=collatzAssimilation(ca*ppm,c4,vcmax,kpep,je,mm,gamma,sink,rd,photosynthesizing);
        if(isnan(aCa)||isinf(aCa)) aCa=0.0lf;
        if(!(aCa>0.0lf)) molarConductance=bbFinishConductance(aCa,ca,gb,ea,ei,g0,m,ciMin);
        else {
            double lower=ciMin,upper=ca,ci=upper;
            for(int i=0;i<UE_BB_MAX_ITERATIONS;++i) {
                ci=.5lf*(lower+upper);
                double a=collatzAssimilation(ci*ppm,c4,vcmax,kpep,je,mm,gamma,sink,rd,photosynthesizing);
                if(isnan(a)||isinf(a)) a=0.0lf;
                if(ue_bbBisectUpdate_d(ci,ue_bbCiTarget_d(a,ca,gb,ea,ei,g0,m,ciMin),lower,upper)) break;
            }
            double a=collatzAssimilation(ci*ppm,c4,vcmax,kpep,je,mm,gamma,sink,rd,photosynthesizing);
            if(isnan(a)||isinf(a)) a=0.0lf;
            molarConductance=bbFinishConductance(a,ca,gb,ea,ei,g0,m,ciMin);
        }
    }
    // 摩尔导度（mol m-2 s-1）→ 速度导度（m s-1）：除以空气摩尔浓度 n_air = ρ_air/M_air；其倒数即气孔阻力。
    double conductance=molarConductance*0.02896lf/double(pc.rho);
    return conductance>0.0lf?float(clamp(1.0lf/conductance,1.0lf,625000.0lf)):625000.0;
}
// 作用：Arrhenius 温度函数（相对 25°C=298.15 K），activation 单位 kJ mol-1，R=8.31 J mol-1 K-1。
double arrhenius(double activation,double t) { return dexp(activation*(t-298.15lf)/(298.15lf*(8.31lf*t/1000.0lf))); }
// 作用：带高温失活的峰值 Arrhenius 函数（Medlyn 型），entropy 为熵项（kJ mol-1 K-1）。
double peaked(double activation,double deactivation,double entropy,double t) {
    return arrhenius(activation,t)*(1.0lf+dexp((298.15lf*entropy-deactivation)/(8.31lf*298.15lf/1000.0lf)))/(1.0lf+dexp((t*entropy-deactivation)/(8.31lf*t/1000.0lf)));
}
// 作用：x² + b x + c = 0 的较小实根（稳定形式）；判别式明显为负返回 NaN。
double smallerRoot(double b,double c) {
    double disc=b*b-4.0lf*c;
    if(disc < -1.e-12lf*(b*b+abs(4.0lf*c))) return double(uintBitsToFloat(0x7fc00000u));
    double r=sqrt(max(0.0lf,disc)); return b<0.0lf?(b==r?0.0lf:2.0lf*c/(-b+r)):(-b-r)/2.0lf;
}
// MD12 的温度相关系数（一次算好，二分时只算 A(Ci)）。
struct Md12 { bool c4,photosynthesizing; double ppm,oxygen,vmax,rd,specificity,vcmax,kc,ko,electron,gamma,qt,vpmax,kp,gbs,gam; };
// 作用：MD12 总同化 Ag(Ci)（Ci 单位 bar），与 CPU leafbiochemistry.h 的 gross 相同。
double md12Gross(Md12 s,double ci) {
    if(!(s.photosynthesizing&&ci>0.0lf)) return 0.0lf;
    if(!s.c4) return (1.0lf-s.gamma/ci)*min(s.vcmax*ci/(ci+s.kc*(1.0lf+s.oxygen/s.ko)),s.electron*ci/(4.5lf*ci+10.5lf*s.gamma));
    double vp=min(s.vpmax*ci/(ci+s.kp),80.0lf);
    double supply=vp-.5lf*s.rd+s.gbs*ci, carbox=s.vcmax-s.rd, mm=s.gbs*s.kc*(1.0lf+s.oxygen/s.ko);
    double ls=.2lf*s.electron-.5lf*s.rd+s.gbs*ci, lc=.2lf*s.electron;
    double ac=smallerRoot(-(supply+carbox+mm),carbox*supply-s.gam*s.vcmax*s.gbs*s.oxygen+s.rd*mm);
    double aj=smallerRoot(-(ls+lc-s.rd+s.gbs*s.gam*s.oxygen*7.0lf/3.0lf),ls*(lc-s.rd)-s.gbs*s.gam*s.oxygen*(lc+s.rd*7.0lf/3.0lf));
    return min(ac,aj)+s.rd;
}
double md12Net(Md12 s,double ciPpm) { double a=md12Gross(s,ciPpm*s.ppm)-s.rd; return (isnan(a)||isinf(a))?0.0lf:a; }
// 作用：Farquhar（C3）/von Caemmerer（C4）光合 + Ball–Berry 的气孔阻力（s m-1）。
//   输入：叶温 t（K）、吸收 PAR、叶片整条交换阻抗 rb（s m-1）、冠层相对深度。
//   输出：气孔阻力（限幅 [1, 625000]）；任何同化/导度非有限则返回 NaN（由主程序报错）。
//   P[23..26] 在叶片上依次为年均温（熵项）、beta、qLs、sustainedNPQ。
// 2026-12-08 公式统一（规范 §1.13）：Ci 不再用闭式 Cs(1 − 1.6/(m·RH·胁迫))（Cs = Ca），改为与 Collatz 同一个
//   Ball–Berry 自洽二分（斜率 m·胁迫，Ci 下限保持 MD12 的 Γ* / 9.9 ppm），与 CPU facetbio::farquhar 相同。
float farquhar(uint f,double t,float par,float rb,float depth) {
    uint p=f*32u; Md12 s; s.c4=P[p+16u]>3.5;
    double pressure=double(pc.pressure), pa=pressure*100.0lf; s.ppm=pa*1.e-11lf; s.oxygen=209.0lf*pa*1.e-8lf;
    s.vmax=double(P[p+10u])*dexp(double(P[p+14u])*clamp(double(depth),-1.0lf,0.0lf));
    s.rd=double(P[p+13u])*s.vmax*arrhenius(46.39lf,t); s.specificity=2862.0lf/arrhenius(37.83lf,t);
    s.vcmax=s.vmax*(s.c4?peaked(67.29lf,144.57lf,.472lf,t):peaked(71.51lf,200.0lf,(-1.07lf*double(P[p+23u])+668.0lf)/1000.0lf,t));
    double jmax=s.vmax*(s.c4?(40.0lf/6.0lf)*peaked(77.9lf,191.9lf,.627lf,t):2.68lf*peaked(49.88lf,200.0lf,(-.75lf*double(P[p+23u])+660.0lf)/1000.0lf,t));
    s.qt=(t-298.15lf)/10.0lf;
    s.kc=(s.c4?944.0lf*dpow(2.1lf,s.qt):404.9lf*arrhenius(79.43lf,t))*s.ppm;
    s.ko=(s.c4?633.0lf*dpow(1.2lf,s.qt):278.4lf*arrhenius(36.38lf,t))*pa*1.e-8lf;
    double kps=(1.e8lf+3.e7lf)*.88lf/.12lf*double(P[p+25u]);
    double denominator=kps+3.e7lf+1.e8lf+double(P[p+26u])*(3.e7lf+1.e8lf);
    double theta=(kps-1.95e8lf*double(P[p+25u]))/denominator;
    double excitation=double(P[p+24u])*double(par)*kps/denominator, capacity=jmax*double(P[p+25u]), sum=excitation+capacity;
    // 电子传输速率：激发项 excitation 与光合容量 capacity 的非直角双曲线（曲率 theta）。
    s.electron=sum>0.0lf?2.0lf*excitation*capacity/(sum+sqrt(max(0.0lf,sum*sum-4.0lf*theta*excitation*capacity))):0.0lf;
    s.gamma=.5lf*s.oxygen/s.specificity;
    double slope=double(P[p+11u])*double(P[p+15u]);
    s.photosynthesizing=par>0.0&&s.electron>0.0lf&&slope>0.0lf;
    s.vpmax=s.vmax*2.33lf*peaked(70.37lf,117.93lf,.376lf,t); s.kp=82.0lf*dpow(2.1lf,s.qt)*s.ppm;
    s.gbs=(.0207lf*s.vmax+.4806lf)*1000.0lf; s.gam=.5lf/s.specificity;
    // Ball–Berry 自洽求解（Ci ppm）。
    double ca=double(pc.co2), lowerPpm=s.c4?9.9lf:s.gamma/s.ppm;
    double fraction=ca>0.0lf?clamp(lowerPpm/ca,0.0lf,0.99lf):0.3lf;
    ca=max(ca,1.0e-3lf);
    double ciMin=fraction*ca, g0=double(P[p+12u]);
    double ea=double(max(0.0,pc.vapor)), ei=double(saturation(float(t))), gb=bbBoundaryConductance(rb);
    double ci=ca, gs;
    double aCa=md12Net(s,ca);
    if(!(aCa>0.0lf)) gs=bbFinishConductance(aCa,ca,gb,ea,ei,g0,slope,ciMin);
    else {
        double lower=ciMin,upper=ca;
        for(int i=0;i<UE_BB_MAX_ITERATIONS;++i) {
            ci=.5lf*(lower+upper);
            if(ue_bbBisectUpdate_d(ci,ue_bbCiTarget_d(md12Net(s,ci),ca,gb,ea,ei,g0,slope,ciMin),lower,upper)) break;
        }
        gs=bbFinishConductance(md12Net(s,ci),ca,gb,ea,ei,g0,slope,ciMin);
    }
    double gross=md12Gross(s,ci*s.ppm), g=gs*0.02896lf/double(pc.rho);
    // MD12 rejects invalid assimilation; do not turn a NaN root into g0-only exchange.
    if (isnan(gross)||isinf(gross)||isnan(g)||isinf(g)||g<0.0lf)
        return uintBitsToFloat(0x7fc00000u);
    return g>0.0lf?float(clamp(1.0lf/g,1.0lf,625000.0lf)):625000.0;
}
// 作用：给定叶温 t，求“生理所要求的”气孔阻力（目标值）。pc.method==0 用 Collatz，否则 Farquhar。
// 2026-12-08 公式统一（规范 §1.13）：叶面湿度在 Ball–Berry 求解内部与 gs 自洽（rb 为叶片整条交换阻抗），
//   目标值不再依赖试探 rs（参数 rs 保留以与 energy.comp 的二分接口一致）。
float physiology(uint f,double t,double rs,float par,float rb,float depth) {
    return pc.method==0u?collatz(f,float(t),par,rb,depth):farquhar(f,t,par,rb,depth);
}
// 作用：给定气孔阻力 rs，求叶片温度（K）。方程：
//   net − εσ(T⁴ − T0⁴) − g(T − Tair) − LE(T) − storage·(T − Tprev) = 0，T0 = initial 为
//   计算 net 时所用温度。用带区间 [T_SURFACE_MIN, T_SURFACE_MAX] = [175, 380] K（energy.comp）的牛顿法，牛顿步越界则二分，最多 32 步，
//   步长 ≤ 0.01 K 即收敛。eps 为两面发射率之和（叶片两面各发射），conductance 为显热导度，
//   air 为显热的参考空气温度（缺省 pc.air；城市街谷内的叶片为街谷空气温度）。
double thermal(float initial,double rs,float rb,float net,double eps,float conductance,float storage,float previous,float air) {
    double lower=double(T_SURFACE_MIN),upper=double(T_SURFACE_MAX),t=clamp(double(initial),lower,upper);
    for(int i=0;i<32;++i) {
        double residual=double(net)-eps*double(SIGMA)*(fourth(t)-fourth(double(initial)))-double(conductance)*(t-double(air))-
            double(latent(float(t),rb,float(rs)))-double(storage)*(t-double(previous));
        double response=4.0lf*eps*double(SIGMA)*t*t*t+double(conductance)+double(storage)+double(latentSlope(float(t),rb,float(rs)));
        double correction=residual/max(1.0lf,response);
        if(abs(correction)<=LEAF_THERMAL_TOLERANCE_K)
            return clamp(t+correction,lower,upper);
        if(upper-lower<=LEAF_THERMAL_TOLERANCE_K) break;
        if(residual>0.0lf) lower=t; else upper=t;
        double trial=t+residual/max(1.0lf,response);
        t=trial>lower&&trial<upper?trial:.5lf*(lower+upper);
    }
    return t;
}
// 2026-12-08 公式统一（规范 §1.3）：删除 Kondo & Ishida 地面自由对流（groundFreeConductance / groundExchange）；
//   低风/对流增强改为主机传入的 Deardorff w* 有效风速（已并入柱阻抗 I[5]）。
// 2026-12-08 公式统一（规范 §1.7）：非叶物体的 DOE-2 外表面对流（与 CPU facetphysics::doe2Exchange 相同）。
//   deltaT = T − 参考气温，cosTilt 为换热面（faces = 2 时为第 0 面）的倾角余弦，wind = 面心局地风 V，rf = R_f；
//   风向未知（fe 气象无风向）取迎/背风平均。返回 h，slope 输出 d(h·ΔT)/dT = h + dh/dh_n·h_n/3。
float doe2Exchange(float deltaT,float cosTilt,float wind,float rf,int faces,out float slope) {
    // A2-5：与 ue_doe2Convection 用同一规则清洗 R_f，避免非法 R_f 时 h 与斜率不一致。
    float rfc = (ue_finite(rf) && rf > 0.0) ? rf : UE_ROUGHNESS_MEDIUM_ROUGH;
    float h=0.0; slope=0.0;
    for(int face=0;face<faces;++face) {
        float c=face==0?cosTilt:-cosTilt;
        float hc=ue_doe2Convection(deltaT,c,wind,rfc,UE_EXPOSURE_AVERAGE);
        float hn=ue_tarpNaturalConvection(deltaT,c);
        float fw=ue_doe2ForcedTerm(wind,UE_EXPOSURE_WINDWARD), fl=ue_doe2ForcedTerm(wind,UE_EXPOSURE_LEEWARD);
        float rw=sqrt(hn*hn+fw*fw), rl=sqrt(hn*hn+fl*fl);
        float pw=1.0+rfc*((rw>0.0?hn/rw:0.0)-1.0), pl=1.0+rfc*((rl>0.0?hn/rl:0.0)-1.0);
        h+=hc; slope+=hc+0.5*(pw+pl)*hn/3.0;
    }
    return h;
}