// ==========================================================================
// 文件：lidar_config.h
// 功能：三维激光雷达（LiDAR）点云模拟的配置结构（configuration.lidar），纯 STL，不含 JSON 头
//   （与 microwave_3d.h 同样的约定，避免与 structs.h 的 N1/N2 宏冲突）。解析见 ProjectJson::lidarConfig。
// 平台：
//   airborne    机载/无人机线扫（摆镜往复 oscillating、旋转多面镜单向 line、圆锥 conic），按航线与脉冲频率生成脉冲；
//   terrestrial 地基站点全景扫描（方位 × 高度角栅格），可多站；
//   spaceborne  星载大光斑全波形（GEDI 类），按沿轨/跨轨间距在场景上布设光斑。
// 物理（实现见 lidar.cpp）：单次散射激光雷达方程。光斑按高斯光束分成若干子射线，子射线穿过叶片按激光波长的
//   透射率继续前进（双程衰减），每次命中按朗伯后向 ρ·cosθ 贡献回波；全部子射线回波与高斯脉冲卷积得到全波形，
//   超过探测阈值的局部峰为离散回波（最多 maxReturns 个）。不含多次散射与镜面回波。
// 缺省关闭；配置级能力，当前不在桌面界面显式展示。
// ==========================================================================

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace histream::lidar {

enum class Platform : uint8_t { Airborne = 0, Terrestrial = 1, Spaceborne = 2 };
enum class ScanPattern : uint8_t { Oscillating = 0, Line = 1, Conic = 2 };

// 机载/无人机：缺省为常见无人机 LiDAR（60 m 航高、8 m/s、50 kHz、±30° 摆镜、40 线/s）。
struct AirborneConfig {
    double altitudeM{60.0};       // 航高：相对场景中心地面（m）
    double speedMs{8.0};          // 地速（m/s）
    double pulseRateHz{50000.0};  // 脉冲重复频率（Hz）
    double scanRateHz{40.0};      // 扫描线/秒（摆镜与多面镜为单向扫描线数；圆锥为每秒圈数）
    double scanAngleDeg{30.0};    // 摆镜/多面镜为 ±半视场；圆锥为离天底角
    ScanPattern pattern{ScanPattern::Oscillating};
    double headingDeg{0.0};       // 航向：自北顺时针（度）
    double overlap{0.3};          // 相邻航带重叠率（0–0.9），自动布线时使用
    // 显式航线：每条 [north0, east0, north1, east1]（工程坐标，m）；为空时按场景范围自动布设平行航带（蛇形往返）。
    std::vector<std::array<double, 4>> lines;
};

// 地基：缺省场景中心 1.5 m 高的一个站点，方位 0–360°、高度角 −60–90°、角分辨率 0.2°。
struct TerrestrialConfig {
    std::vector<std::array<double, 3>> stations;  // [north, east, 离地高度]（m）；为空 = 场景中心 1.5 m
    double azimuthStartDeg{0.0};
    double azimuthEndDeg{360.0};
    double elevationMinDeg{-60.0};
    double elevationMaxDeg{90.0};
    double angularStepDeg{0.2};
    double pulseRateHz{100000.0};  // 只用于 GPS 时间
};

// 星载：缺省 GEDI 类（500 km、25 m 光斑），光斑按 60 m × 60 m 网格布满场景。
struct SpaceborneConfig {
    double altitudeM{500000.0};
    double footprintDiameterM{25.0};  // 1/e² 直径；光束发散角由它与轨道高度换算
    double alongTrackSpacingM{60.0};
    double crossTrackSpacingM{60.0};
    double headingDeg{0.0};
    double offNadirDeg{0.0};          // 跨轨侧摆角（向航向右侧为正）
};

struct Config {
    bool enabled{false};
    Platform platform{Platform::Airborne};
    double wavelengthNm{1064.0};      // 激光波长；材质反射率/透射率按此波长从材质光谱取值
    double beamDivergenceMrad{-1.0};  // 1/e² 全角；≤0 取平台缺省（机载 0.5、地基 0.35；星载由光斑直径换算）
    double pulseWidthNs{-1.0};        // 脉冲半高全宽；≤0 取平台缺省（机载/地基 4 ns、星载 14 ns）
    int footprintSamples{-1};         // 每个脉冲的子射线数；≤0 取平台缺省（机载 16、地基 4、星载 400）
    int maxReturns{5};                // 每个脉冲最多离散回波（1–7，LAS 1.2 的 3 位回波号）
    double detectionThreshold{-1.0};  // 探测阈值：以参考距离处、法向入射、充满光斑的 100% 朗伯目标峰值为 1；
                                      // ≤0 取平台缺省（机载/地基 0.02、星载 0.005，大光斑冠层回波分散）
    double referenceRangeM{-1.0};     // 参考距离；≤0 取平台缺省（机载航高、地基 100 m、星载轨道高度）
    double maxRangeM{-1.0};           // 最大量程；≤0 取平台缺省
    double rangeNoiseM{0.02};         // 测距噪声（高斯 1σ，m）
    double binNs{0.5};                // 波形数字化采样间隔（ns）
    double atmosphereTransmittance{1.0};  // 单程大气透过率（0–1）
    bool leafTransmission{true};      // 子射线按材质透射率穿过叶片继续前进
    int maxInteractions{32};          // 单条子射线最多命中次数
    uint32_t seed{1};                 // 随机种子（测距噪声、光斑子射线旋转）
    int waveform{-1};                 // 是否写全波形：-1 平台缺省（星载写、其余不写），0 否，1 是
    long long maxPulses{20000000};    // 脉冲总数上限；超过时按比例降低脉冲频率/角分辨率并写 warning
    // 输出坐标：LAS 的 X=东、Y=北、Z=高 = 工程局部坐标 + origin*；epsg > 0 时写 GeoKey（须为米制投影坐标系）。
    double originEast{0.0};
    double originNorth{0.0};
    double originHeight{0.0};
    int epsg{0};
    std::string fileName{"lidar"};    // 输出文件名前缀（<fileName>.las 等）
    AirborneConfig airborne;
    TerrestrialConfig terrestrial;
    SpaceborneConfig spaceborne;
    std::vector<std::string> warnings;  // 解析阶段的回退说明（写入 summary）
};

// 将平台映射到工程名称，默认采用机载平台。
inline const char* platformName(Platform p)
{
    switch (p) {
    case Platform::Terrestrial: return "terrestrial";
    case Platform::Spaceborne: return "spaceborne";
    default: return "airborne";
    }
}

// 输出扫描方式名称，未命中线扫或锥扫时采用摆扫。
inline const char* scanPatternName(ScanPattern p)
{
    switch (p) {
    case ScanPattern::Line: return "line";
    case ScanPattern::Conic: return "conic";
    default: return "oscillating";
    }
}

}  // namespace histream::lidar
