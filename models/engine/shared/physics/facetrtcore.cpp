// ==========================================================================
// 文件：facetrtcore.cpp（histream / facetrt）
// 功能：FacetRT（面元辐射）与 FacetEB（面元能量平衡）两种模式的核心实现。
//       本文件把“场景/参数读取 → 面元可见性图 → 辐射求解 → 能量平衡 → 结果输出”
//       全部放在一个翻译单元里；对外只暴露 facetrtcore.h 中的 runFacetRTCore / runFacetEBCore。
// 主要模块/步骤（按文件先后顺序）：
//   1. 公共基础（匿名命名空间开头）：线程数与 OpenMP 并行、UTC 时间戳、FacetRunIndex
//      （faceteb_run.json 运行索引）、常量（光栅尺寸/层数、迭代数、Stefan-Boltzmann 等）、
//      2.5–6 um 反射太阳光谱形状 mwirSolarShape（与 shader/mwir_solar.glsl 保持一致）。
//   2. 数据结构：SurfaceParameters（单个材质的光学/热学/生理/船体/车辆参数）、
//      FacetRTParameters、Scene（三角面元顶点、材质索引、太阳角、光栅设置、周期邻域）、
//      CpuGraph（CPU 稀疏可见性图）、RunResult（一次辐射运行的结果与耗时）。
//   3. 向量小工具与 OBJ 三角形读取/按域裁剪（appendTriangle、clipPolygonToPlane、
//      loadTreeWithSoil）；半球方向、太阳方向、Planck 辐亮度、波段取值。
//   4. 背景（地面/土壤）Hapke 双向反射与红外方向发射率（含 Gauss-Legendre 积分表、
//      反照率表），以及反射率纹理方差因子 finalizeReflectanceTextureFactors。
//   5. 能量平衡用的辅助物理：饱和水汽压、潜热通量及其导数、叶片气孔阻抗（调用
//      leafbiochemistry.h）、土壤储热系数与历史记忆模态。
//   6. 光学参数组装：makeOptics / makeEnergyShortwaveOptics / makeEnergyLongwaveOptics /
//      makeSpectralOptics / makeStateSpectralOptics（把材质参数变成每个面元的反射/透射/发射）。
//   7. CPU 光栅化后端：CpuRasterizer（正交投影 + 每像素定长片元列表 A-buffer）→ buildCpuGraph（可见性图）→
//      computeCpuSunlit（受光比例）→ solveCpu / incidentIrradianceCpu（Jacobi 辐射迭代）→ runCpu。
//   8. GPU 后端：prepareGpuSpectral / runGpuSpectral / runGpu（经 facetrt_vulkan.h 的
//      FacetrtVulkan），并在 CPU/GPU 间做谱带一致性自检；writeWebResult 输出 facetrt.json。
//   9. 项目输入解析（第二个匿名命名空间）：XML/JSON 文本读取、标签/属性提取、材质与光学系数、
//      土壤与光源（太阳/天空光谱）、OBJ 几何与 DEM 地面、放置变换、loadProjectScene。
//  10. runFacetRTCore：读场景 → 选后端（cpu/gpu/auto，GPU 失败回退 CPU）→ 求解 → 写结果。
//  11. runFacetEBCore（文件最后的巨型函数）：读气象与控制参数 → 建共享可见性图 →
//      选择 GPU/CPU 能量后端 → 初始化冠层柱/土壤/墙体/水体/船体/车辆状态 →
//      逐时间节点循环：太阳位置与受光比例 → 阳光/阴影状态迁移 → 短波窗口辐射求解 →
//      辐射-能量耦合迭代（残差判据收敛）→ 车辆舱室等附加模型 → 波段图像与过程/诊断产品输出。
// 数据流：project.json 与 OBJ/DEM/气象文件 → Scene + SurfaceParameters → 可见性图（GPU 或
//       CPU）→ 逐波段辐射求解 →（EB 模式）逐节点能量平衡 → faceteb.json / facetrt.json、
//       *.bin、diagnostics、PROGRESS/RESULT 标准输出行（由 Node 服务端解析进度）。
// 与其他文件的关系：
//   - 入口：facetrt/command.cpp 调 runFacetRTCore；faceteb/command.cpp 调 runFacetEBCore。
//   - 依赖：facetrt_vulkan.h（GPU 可见性/求解/能量内核）、energyphysics.h（EB 物理公式）、
//     leafbiochemistry.h（叶片光合/气孔）、lumpedthermal.h（集总热体）、
//     ../base/*（projectjson、compo、土壤 TIR 发射率、反射率纹理、shortwave_split）、
//     ../thirdparty/spa.h（太阳位置）；着色器见 models/histream/shader。
// 约定：温度 K；辐照/通量 W m-2；波长在输入中可为 nm 或 um（>50 视为 nm，见 mwirSolarShape）；
//       时间步 dTime 单位 s；每个面元有两侧（side = facet*2 + 0/1），每侧再分
//       受光(0)/阴影(1)两个状态；坐标系 y 向上、+X 为北、+Z 为东（SPA 方位角自北顺时针，见 sunDirection）；
//       Vec3 为 float[3]。
// 注意：本文件位于匿名命名空间内的函数多为内部实现；大量开关来自 HISTREAM_* 环境变量与
//       project.json 的 control/light 设置，缺省值用于兼容旧工程。
// ==========================================================================

#include "../io/engine_environment.h"
#include "facetrtcore.h"
#include "facet_backend.h"
#include "../shader/histream/facet_thermal_shared.h"
#include "../shader/physical_budget.h"
#include "physical_flow.h"
#include "../compute/cpu_executor.h"
#include "../io/projectjson.h"
#include "../io/scene_defaults.h"
#include "../io/water_thermal_input.h"
#include "../io/method_options.h"  // 2026-12-09 方法选项：新键 + 旧键别名（共用库 parseOption）
#include "../io/seproject.h"
#include "facetrt_vulkan.h"
#include "facet_image.h"
#include "lidar.h"
#include "mmwave_radar.h"
#include "../io/fileio.h"
#include "leafbiochemistry.h"
#include "lumpedthermal.h"
#include "energyphysics.h"
#include "../io/soil_temperature_profile.h"
#include "energy_convergence.h"
#include "../histream/compo.h"
#include "soil_tir_emissivity.h"
#include "../histream/reflectance_texture.h"
#include "../histream/utils.h"
#include "shortwave_split.h"
#include "../imaging/physics/spa.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <map>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gdal_priv.h>
#include <omp.h>

// 模块：匿名命名空间 1（文件内部实现，至 `} // namespace` 为止）。
// 顺序：基础工具与常量 → 数据结构 → OBJ 读取 → Hapke/反射率纹理 → 能量平衡辅助物理 →
// 光学参数组装 → CPU 光栅化后端 → GPU 后端 → writeWebResult。
// 第 2 个匿名命名空间是项目输入（project.json / XML）解析，再后是两个对外入口。
namespace {

using Clock = std::chrono::steady_clock;
using Vec3 = std::array<float, 3>;
using histream::facet::Backend;

// Engine::input sets STREAM_ENGINE_CPU_THREADS from control.cpuThreads (default 32,
// at most the machine's logical processors).
int cpuThreadCount()
{
    if (const char* value = stream_engine::environment("STREAM_ENGINE_CPU_THREADS")) {
        const int requested = std::atoi(value);
        if (requested > 0) return requested;
    }
    return std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 32);
}

// Runs body(begin, end) over [0, count) in chunks on the CPU worker threads;
// the first exception thrown by any chunk is rethrown on the calling thread.
template <typename Body>
void parallelRanges(size_t count, size_t grain, Body&& body)
{
    histream::cpu::parallelRanges(count, grain, cpuThreadCount(), std::forward<Body>(body));
}

// 作用：当前 UTC 时间的 ISO-8601 字符串（秒精度，如 2026-01-01T00:00:00Z）。
// 用途：faceteb_run.json 的 startedAt / finishedAt。
std::string utcTimestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    std::ostringstream text;
    text << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return text.str();
}

// A1-1（2026-12-14）：严格 UTF-8 校验（与 nlohmann::json dump 的校验同样严格：拒绝过长编码、代理区与
// > U+10FFFF），供 jsonUtf8 判断字符串是否需要转码。
bool isValidUtf8(const std::string& text)
{
    const size_t size = text.size();
    for (size_t i = 0; i < size;) {
        const unsigned char lead = static_cast<unsigned char>(text[i]);
        if (lead < 0x80U) { ++i; continue; }
        size_t length = 0;
        unsigned char low = 0x80U, high = 0xBFU;  // 第二个字节的允许范围
        if (lead >= 0xC2U && lead <= 0xDFU) length = 2;
        else if (lead >= 0xE0U && lead <= 0xEFU) {
            length = 3;
            if (lead == 0xE0U) low = 0xA0U; else if (lead == 0xEDU) high = 0x9FU;
        } else if (lead >= 0xF0U && lead <= 0xF4U) {
            length = 4;
            if (lead == 0xF0U) low = 0x90U; else if (lead == 0xF4U) high = 0x8FU;
        } else return false;
        if (size - i < length) return false;
        for (size_t k = 1; k < length; ++k) {
            const unsigned char next = static_cast<unsigned char>(text[i + k]);
            if (next < (k == 1 ? low : 0x80U) || next > (k == 1 ? high : 0xBFU)) return false;
        }
        i += length;
    }
    return true;
}

// A1-1（2026-12-14）：三维模式的命令参数在 engine_main.cpp 里被转成本地代码页（CP_ACP），由它派生的
// 路径与异常文字（含 GDAL/文件错误里的路径）原样写进 nlohmann JSON 时，路径含中文就会让 dump 抛
// type_error.316、整次运行失败。写 JSON 前统一经此转成 UTF-8：已是合法 UTF-8（含纯 ASCII）则原样返回；
// Windows 上否则按本地代码页解码再编码为 UTF-8。这里借 std::filesystem::path 完成转换——MSVC 对窄字符
// path 用的正是 CP_ACP（文件 API 代码页）做 MultiByteToWideChar，u8string() 再做 WideCharToMultiByte(CP_UTF8)，
// 与引擎打开这些路径时的解释一致，且无需在本文件引入 <windows.h>（其宏易与本文件标识符冲突）。
// 转换失败时返回原文，由 jsonDump 的 replace 兜底，不再抛错。
std::string jsonUtf8(const std::string& text)
{
    if (isValidUtf8(text)) return text;
#ifdef _WIN32
    try {
        const auto utf8 = std::filesystem::path(text).u8string();  // C++17: std::string；C++20: std::u8string
        std::string converted(utf8.begin(), utf8.end());
        if (isValidUtf8(converted)) return converted;
    } catch (...) {}
#endif
    return text;
}

// A1-1：可能含外部文字（路径、异常信息）的 JSON 一律经此输出；遇非法 UTF-8 时替换为 U+FFFD，
// 不再因编码抛 type_error.316 让整次运行失败（jsonUtf8 是首选，这里只是兜底）。
std::string jsonDump(const ProjectJson::Json& value, int indent = -1)
{
    return value.dump(indent, ' ', false, ProjectJson::Json::error_handler_t::replace);
}

// This index references only the current invocation. A stopped CLI run may
// leave older node files beside it; consumers must not infer completion from
// the directory's contents.
struct FacetRunIndex {
    std::filesystem::path path;
    ProjectJson::Json value;
    // 先写临时文件再改名（被占用时短暂重试），读取方不会读到半截文件（2026-12-05）。
    void write() {
        const std::filesystem::path temporary = path.string() + ".tmp";
        {
            std::ofstream stream(temporary, std::ios::trunc);
            stream << jsonDump(value, 2) << '\n';  // A1-1：编码兜底，见 jsonDump
            stream.close();
            if (!stream) throw std::runtime_error("FacetEB cannot write run index");
        }
        std::error_code error;
        for (int attempt = 0; attempt < 6; ++attempt) {
            std::filesystem::rename(temporary, path, error);
            if (!error) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(50 << attempt));
        }
        std::filesystem::remove(temporary, error);
        throw std::runtime_error("FacetEB cannot replace run index: " + path.string());
    }
    // 节点循环内使用：写不进去只警告一次（下一个节点或运行结束时会再写），不中止计算。
    void writeOrWarn() {
        try { write(); }
        catch (const std::exception& error) {
            if (!warned) std::cerr << "faceteb: warning: " << error.what() << "; continuing\n";
            warned = true;
        }
    }
    bool warned = false;
    // 析构保护：运行中途抛异常或被中断而 status 仍为 running 时，改写为 failed 并记录
    // finishedAt；写盘失败被吞掉，避免在析构中再抛异常。
    ~FacetRunIndex() {
        if (value.value("status", "") == "running") {
            value["status"] = "failed";
            value["finishedAt"] = utcTimestamp();
            try { write(); } catch (...) {}
        }
    }
};
// 常量说明：
//   - kRasterSize/kRasterLayers：可见性光栅默认 1024×1024，每像素最多 64 个片元层（A-buffer）；
//     场景水平范围 >= kLargeSceneExtent 时改用 2048×2048 且只保留 16 层，使片元缓冲总量
//     不变（见 loadProjectScene）。kMaximumRasterLayers 是自适应层数的上限。
//   - kSkyDirectionCount：建可见性图时使用的半球方向数（见 makeHemisphereDirections）。
//   - kIterations：辐射 Jacobi 迭代的默认次数上限。
//   - kStandaloneSoilGridResolution：独立 OBJ 无地形时自动补的地面每边格数（48）。
//   - kBeamNormalIrradiance / kSkyDiffuseIrradiance：FacetRT 历史缺省光照（W m-2），
//     Scene 中水平天空散射缺省取 kSkyDiffuseIrradiance 的一半（即 50 W m-2）。
constexpr float kPi = 3.14159265358979323846f;
constexpr uint32_t kRasterSize = 1024;
constexpr uint32_t kRasterLayers = 64;
constexpr uint32_t kLargeSceneRasterSize = 2048;
constexpr uint32_t kLargeSceneRasterLayers = 16;
constexpr uint32_t kMaximumRasterLayers = 64;
// The retained CPU rasterizer and the GPU shaders can both resolve 256 layers;
// a run that overflows doubles the reserved depth (see growCpuRasterLayers and
// FacetrtVulkan::growRasterLayers) instead of failing.
constexpr uint32_t kMaximumCpuRasterLayers = 128;
constexpr uint64_t kMaximumCpuFragmentBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr float kLargeSceneExtent = 1000.0f;
constexpr uint32_t kSkyDirectionCount = 40;
constexpr uint32_t kIterations = 64;
constexpr uint32_t kStandaloneSoilGridResolution = 48;
constexpr float kBeamNormalIrradiance = 700.0f;
constexpr float kSkyDiffuseIrradiance = 100.0f;
using facetphysics::kStefanBoltzmann;
// 2026-11-28 stream-engine / STREAM 统一（src/base/physical_constants.h）：cp 由 1005 改为 1004，
// 水汽/干空气分子量比由 0.622 改为 18/28.96，PAR 光子换算由 119.7117122 改为 CODATA 2018 的 N_A·h·c。
constexpr float kAirCp = static_cast<float>(physconst::kAirHeatCapacity);
constexpr float kVaporRatio = 0.6215469613259669f;  // = physconst::kVaporMassRatio; same literal as shader/faceteb/energy.comp
constexpr float kPhotonDivisor = static_cast<float>(physconst::kPhotonDivisor);
constexpr float kSurfaceTemperatureMin = static_cast<float>(facetphysics::surfaceTemperatureMinK);
constexpr float kSurfaceTemperatureMax = static_cast<float>(facetphysics::surfaceTemperatureMaxK);

// Reflected sunlight in thermal bands between 2.5 and 6 um: the same table
// and sky ratio as shader/mwir_solar.glsl (keep both identical). The table is
// the bundled Esun_.dat on its 2500-6000 nm, 100 nm grid divided by its
// 400-2400 nm integral in um, so (shortwave total, W m-2) x shape is the
// spectral irradiance in W m-2 um-1. Exactly 0 at <= 2.5 um and >= 6 um.
constexpr std::array<float, 36> kMwirSolarShape = {
    1.7800e-02f, 1.3376e-03f, 6.2215e-09f, 3.8114e-04f, 2.7788e-03f, 4.6614e-03f,
    6.4018e-03f, 6.2056e-03f, 7.0701e-03f, 1.1103e-02f, 1.3684e-02f, 1.3498e-02f,
    1.2362e-02f, 1.1301e-02f, 1.0473e-02f, 9.0935e-03f, 6.4206e-03f, 3.2183e-03f,
    1.2786e-04f, 1.4780e-04f, 1.0580e-03f, 2.4357e-03f, 3.0036e-03f, 2.3447e-03f,
    1.7338e-03f, 1.3681e-03f, 7.3824e-04f, 2.0866e-04f, 6.5639e-05f, 1.2040e-05f,
    1.1073e-06f, 3.5406e-08f, 9.0807e-14f, 0.0f, 0.0f, 0.0f};
constexpr float kMwirSkySolarRatio = 0.0847f;

// 2026-12-08 参数统一：未给 light.shortwaveIrradiance 时的水平面总短波改用 Haurwitz 晴空公式
// G = 1098·cosθs·exp(−0.057/cosθs)（与 shader/histream/mwir_solar.glsl 的 clearSkyGlobalShortwave 同式；
// 原 FacetRT 用历史值 700·cosθs + 50 W m-2）。太阳在地平线或以下时为 0。
float clearSkyGlobalShortwave(float cosSolarZenith)
{
    return cosSolarZenith > 0.0f
        ? 1098.0f * cosSolarZenith * std::exp(-0.057f / cosSolarZenith) : 0.0f;
}

// 作用：2.5–6 um 反射太阳光谱形状（kMwirSolarShape，100 nm 间隔）的线性插值。
// 输入：波长（>50 视为 nm，否则 um）；输出：um-1，乘以水平总短波（W m-2）得 W m-2 um-1。
// 区间 (2.5, 6) um 之外恒为 0。
float mwirSolarShape(float wavelength)
{
    const float um = wavelength > 50.0f ? wavelength * 0.001f : wavelength;
    if (!(um > 2.5f) || !(um < 6.0f)) return 0.0f;
    const float x = (um - 2.5f) * 10.0f;
    const int index = std::clamp(static_cast<int>(std::floor(x)), 0,
                                 static_cast<int>(kMwirSolarShape.size()) - 2);
    const float t = std::clamp(x - static_cast<float>(index), 0.0f, 1.0f);
    return std::max(kMwirSolarShape[index] +
                        (kMwirSolarShape[index + 1] - kMwirSolarShape[index]) * t,
                    0.0f);
}

using facetbio::LeafBiochemistry;

// 模块：一种材质（面元类别）的全部参数，既用于 FacetRT 也用于 FacetEB。
// 分组：光学（逐波段 reflectance / transmittance、热红外 tir*、energy* 能量窗口用）；
// 热学与土壤（比热/密度/导热、heatCapacityPerArea、soilTemperatureMethod）；
// 植被（leaf 生理参数、leafWidth、surfaceResistance）；光伏 pv*；水体 water*；
// 建筑墙体 wallSlab；船体 ship*/waterline*；车辆 vehicle*/cabin*/engine* 等。
// 缺省值多为兼容旧工程的历史值；各字段旁的注释说明了开关语义。
struct SurfaceParameters {
    std::vector<float> reflectance{0.10f};
    std::vector<float> transmittance{0.05f};
    // 2026-12-08 参数统一（缺字段时的回退值，与 classes.json / canonical.md 一致）：
    //   热红外反射率 0.03 → 0.025；受光/背光温度 300/296 → 305/295 K（工程 JSON 缺省）；
    //   土壤表面阻抗 rss 120 → 200 s m-1；体积热容 1180×1800=2.124e6 → 1.298e6 J m-3 K-1
    //   （拆分为比热 1180 × 密度 1100，与 JS/VoxelEB 回退一致）；导热率 1.55 不变。
    float tirReflectance{0.025f};
    float tirTransmittance{};
    float sunlitTemperature{305.0f};
    float shadedTemperature{295.0f};
    float surfaceResistance{200.0f};
    float specificHeat{1180.0f};
    float density{1100.0f};
    float thermalConductivity{1.55f};
    float soilMoisture{0.25f};
    // 2026-12-08 公式统一：地面土壤的饱和含水量 θs（Sellers rss 与 Johansen 用，缺省 0.45，与 VoxelEB Satwater 同键）；
    // soilResistanceSellers（规范 §1.14，缺省 true，soilSet rssMethod = constant 时用常数 rss）；
    // soilThermalJohansen（规范 §1.16，缺省 true，soilSet thermalMethod = constant 时用材质 λ、c·ρ）。
    float saturatedMoisture{0.45f};
    bool soilResistanceSellers{true};
    bool soilThermalJohansen{true};
    // 2026-12-08 公式统一（规范 §1.7）：DOE-2 外表面粗糙度系数 R_f（≤0 按材质类别取缺省：一般 1.52、玻璃/光伏 1.00、金属 1.11）。
    float roughnessMultiplier{0.0f};
    float heatCapacityPerArea{60000.0f};
    std::string lumpedGroup;
    facetphysics::LumpedThermalParameters lumped;
    double lumpedWeight{1};
    double lumpedMaxSurfaceK{500};
    int soilTemperatureMethod{1};
    // 2026-12-09 方法选项（决定 #7）：soilSet 的 Tsoil 换算成 K（soilBottomBoundary = fixedTemperature 的底温；< 0 = 未给出）。
    double deepSoilTemperatureK{-1.0};
    std::vector<float> energyReflectance;
    std::vector<float> energyTransmittance;
    std::shared_ptr<const ReflectanceVarianceTexture> reflectanceTexture;
    float reflectanceTextureStrength{};
    float reflectanceTextureRelativeStd{};
    float reflectanceTextureRepeatSize{1.0f};
    bool photovoltaic{false};
    bool vegetation{true};
    float pvEta25{0.22f}, pvGamma{-0.0035f}, pvBifaciality{0.0f};
    float convectiveScale{1.0f};
    bool mobileSolid{false};
    // Water mixed layer (componentType Water): heatCapacityPerArea holds
    // rho_w c_w h_mix, one face exchanges with the air, LE uses surfaceResistance.
    bool water{false};
    float evaporationCoefficient{1.0f};
    // Water start temperature: 0 first-node air (default), 1 mean air
    // temperature of the first 24 h from the start node, 2 waterInitialK.
    int waterInitialMode{0};
    float waterInitialK{293.15f};
    // Water surface optics (2026-12-11, same parameters as the voxel WaterSet):
    // brdfModel 1 = Fresnel/Cox-Munk, 0 = Lambert; slope variance <= 0 = from
    // the wind. FacetRT/FacetEB solve with the Lambert albedo; the server adds
    // the view-dependent glint and Fresnel emissivity when it draws the image
    // (server/water-optics.mjs, the same formulas as water_brdf.glsl).
    int waterBrdfModel{0};
    float waterRefractiveIndex{1.333f};
    float waterSlopeVariance{0.0f};
    float waterDiffuseFraction{0.02f};
    // Building wall/roof slab (wallMode "wall"); false keeps the thin shell.
    bool wall{false};
    facetphysics::WallSlab wallSlab;
    // 建筑分层室内气温（docs/building-indoor.md；材料 params.indoor，缺省关闭 = 恒温室内）。
    // 单位：层高 m；窗墙比、太阳得热系数无量纲；U 值 W m-2 K-1；通风 h-1；内部散热 W m-2（楼面）；
    // 蓄热 J m-2 K-1（楼面）；空气与蓄热体换热 W m-2 K-1（楼面）。
    bool indoorFloors{false};
    double floorHeight{3.0}, windowRatio{0.3}, windowSHGC{0.5}, windowU{2.8}, indoorAch{1.0}, indoorGain{4.0};
    double indoorCapacity{150000.0}, indoorExchange{15.0}, floorSlabU{2.5}, groundFloorU{0.5};
    double indoorOpenAch{0.0};   // 室外比室内凉时开窗的换气次数（h-1）；0 = 不开窗，全天用 indoorAch
    double indoorGroundC{std::numeric_limits<double>::quiet_NaN()};   // 底层地下温度（℃）；NaN = 起始 24 h 平均气温
    // Ship hull (material type Ship): speed through the air (m/s) added to the
    // wind for forced convection, u_rel = sqrt(u^2 + speed^2); facets whose
    // centre lies below waterlineHeight (world y) exchange heat with the water
    // (coefficient waterCoefficient, temperature waterK or the scene water).
    float shipSpeed{0.0f};
    bool waterline{false};
    float waterlineHeight{0.0f};
    float waterCoefficient{500.0f};
    float waterK{-1.0f};
    // Ship hull extras (all default off). shipWindCosine: cosine of the angle
    // between the ship course and the direction the wind blows from, so the
    // relative wind is |u_wind - v_ship|^2 = u^2 + v^2 + 2 u v cos (0 = old
    // quadrature sum). waterlineFromWater: the waterline is the scene water
    // surface (+ waterlineOffset) and the wetted fraction of every facet is the
    // exact triangle part below it. waterShield: submerged facets receive no sun
    // or sky radiation. waterFeedback: the hull heat flux warms/cools the scene
    // water. internalFlux (W m-2 facet area) and internalPower (W, spread over
    // the area of the material's facets): internal heat sources.
    float shipWindCosine{0.0f};
    bool waterlineFromWater{false};
    float waterlineOffset{0.0f};
    bool waterShield{false};
    bool waterFeedback{false};
    float internalFlux{0.0f};
    float internalPower{0.0f};
    // Vehicle (FacetEB car cabin, material type Vehicle). vehiclePart: 0 none,
    // 1 body (carries the cabin parameters), 2 glass (transmits sun into the
    // cabin), 3 underbody/engine bay (thin shell, engine heat). Cabin parameters
    // are read from the body material of each vehicle instance.
    int vehiclePart{0};
    bool vehicleHasParams{false};
    bool cabinEnabled{false};
    int occupants{0};
    double metabolicW{100}, cabinVolume{2.8}, interiorCapacity{80000}, interiorArea{8}, interiorH{8};
    double absorbedFraction{0.8}, ventilationAch{0.5}, crackedAch{10};
    bool windowCracked{false}, acOn{false}, engineOn{false};
    double acPower{3500}, acSetpointC{24}, acBandK{2}, enginePowerW{15000}, engineShare{0.3};
    float vehicleSpeed{0.0f}, vehicleWindCosine{0.0f};
    // Vehicle parts model (docs/vehicle-thermal.md section 3/4). Absent tags keep the
    // lumped interior node and the engine heat spread over the underbody (old results).
    // vehiclePart 4 = bonnet (wall slab whose indoor side is the engine-bay air).
    std::string meshName;                       // OBJ group of this material (per-window output)
    bool interiorMulti{false};                  // dashboard / seat / wheel / lining nodes
    std::array<double, 4> intShare{0.3, 0.35, 0.05, 0.3}, intCapacity{10000, 40000, 2000, 60000},
        intHcA{8, 24, 2, 40}, intRadArea{1, 3, 0.25, 8};
    double shellRadFraction{0.45}, seatEffusivity{300};
    bool engineMulti{false}, engineWarm{false};
    double engineWarmC{90}, engineBlockCapacity{70000}, engineBayCapacity{15000}, engineBlockBay{40}, bayVent0{0.04}, bayVentK{0.004}, firewallG{2};
    std::array<double, 3> engineSplit{0.5, 0.3, 0.2}; // radiator -> bay air, block, exhaust -> underbody
    float leafWidth{0.1f};
    LeafBiochemistry leaf;
    uint8_t outputComponent{0}; // 0 unknown, 1 soil/background, 2 vegetation, 3 building, 4 PV, 5 water
    bool microwaveMetal{false}; // Ship / Vehicle / 金属材质标记（配置级三维被动微波介电分类用）

};

// 模块：FacetRT/FacetEB 的辐射参数。wavelengths 为波长（nm，缺省 550）；object / ground 为
// 物体与地面材质参数（ground 缺省 ρ=0.20、热红外反射率 0.025、sunlit 305 K、shaded 295 K）；skyTemperature（K）；
// bandBeamNormal / bandSkyDiffuse 为逐波段光照，为空时回退到 Scene 的宽带缺省。
struct FacetRTParameters {
    std::vector<float> wavelengths{550.0f};
    SurfaceParameters object;
    // 2026-12-08 参数统一：地面（土壤）热红外反射率回退 0.05 → 0.045（土壤干端发射率 0.955）。
    SurfaceParameters ground{{0.20f}, {0.0f}, 0.045f, 0.0f, 305.0f, 295.0f};
    float skyTemperature{250.0f};
    bool acceleratedSolver{};
    // FacetRT per-band illumination (beam-normal direct and horizontal sky
    // diffuse) from the light settings; empty = Scene broadband defaults.
    std::vector<float> bandBeamNormal;
    std::vector<float> bandSkyDiffuse;
};

// 模块：面元场景。vertices 每 3 个顶点为一个三角面元（含几何法向），materialIndices 指向 materials。
// 前 leafFacetCount 个是物体面元，包含非叶片材质；地面网格在对象装配完成后追加。
// 每个面元有两侧：side = facet*2 + 0（法向侧）/ +1（反法向侧）。
// sunZenith / sunAzimuth 单位为度；minimum / maximum 为域包围盒（长度单位，通常 m）；
// visibilityRaster* 为可见性光栅分辨率与层数；periodic* 为周期边界邻域副本（个数与平铺尺寸）。
struct Scene {
    std::vector<facetvk::Vertex> vertices;
    std::vector<uint32_t> materialIndices;
    std::vector<SurfaceParameters> materials;
    std::vector<float> reflectanceTextureFactors;
    uint32_t leafFacetCount{};
    // Vehicle instance (1-based) of every facet; empty without vehicles.
    std::vector<uint32_t> facetInstance;
    std::vector<std::string> vehicleNames;
    // 建筑分层室内区：facetZone 为逐面元的区编号（1 起，0 = 无），同一栋楼的各层在 indoorZones 中连续存放。
    struct IndoorZone {
        std::string building;
        int floor{0}, floors{1};       // 层号（0 起）与总层数
        float base{0}, height{3};      // 本层底部高度与层高（m）
        uint32_t material{0};          // 携带 indoor 参数的材料
    };
    std::vector<uint32_t> facetZone;
    std::vector<IndoorZone> indoorZones;
    Vec3 minimum{};
    Vec3 maximum{};
    float sunZenith{30.0f};
    float sunAzimuth{135.0f};
    float backgroundAngularStrength{};
    // FacetRT broadband illumination. Defaults are the historical values
    // (700 W m-2 beam normal, 50 W m-2 horizontal sky); configureFacetRTLight
    // replaces them from the project light settings when present.
    float beamNormalIrradiance{kBeamNormalIrradiance};
    float skyDiffuseIrradiance{kSkyDiffuseIrradiance * 0.5f};
    // Configured horizontal global shortwave (light.shortwaveIrradiance,
    // W m-2) for the FacetRT 2.5-6 um solar term; 0 = Haurwitz clear sky (2026-12-08，原 700 cos + 50).
    float shortwaveIrradiance{};
    uint32_t visibilityRasterSize{kRasterSize};
    uint32_t visibilityRasterLayers{kRasterLayers};
    uint32_t periodicNeighborCount{};
    float periodicSizeX{1.0f};
    float periodicSizeZ{1.0f};
    // control.facetVisibility (auto | raster | rayquery); STREAM_ENGINE_FACET_VISIBILITY overrides it.
    facetvk::VisibilityBackend visibilityBackend{facetvk::VisibilityBackend::Auto};

    // 根据每三个顶点组成一个三角形的布局计算面元数。
    uint32_t facetCount() const { return static_cast<uint32_t>(vertices.size() / 3U); }
};

// 作用：取第 band 个波段的法向直射辐照（bandBeamIrradiance）或水平天空散射辐照
// （bandSkyIrradiance），单位 W m-2；没有逐波段值时回退到 Scene 的宽带缺省。
float bandBeamIrradiance(const Scene& scene, const FacetRTParameters& parameters, size_t band)
{
    return band < parameters.bandBeamNormal.size()
        ? parameters.bandBeamNormal[band] : scene.beamNormalIrradiance;
}

// 读取指定波段的天空散射辐照度，波段表不足时采用备用值。
float bandSkyIrradiance(const Scene& scene, const FacetRTParameters& parameters, size_t band)
{
    return band < parameters.bandSkyDiffuse.size()
        ? parameters.bandSkyDiffuse[band] : scene.skyDiffuseIrradiance;
}

// 作用：按面元密度自适应选择可见性光栅每像素的片元层数。
// 输出：从 scene.visibilityRasterLayers 起翻倍，直到覆盖估计层数或达到 kMaximumRasterLayers。
uint32_t adaptiveVisibilityRasterLayers(const Scene& scene)
{
    const double pixelCount = static_cast<double>(scene.visibilityRasterSize) *
                              scene.visibilityRasterSize;
    if (pixelCount <= 0.0) return scene.visibilityRasterLayers;

    // Triangle projections are highly non-uniform in vegetation and urban
    // scenes. Reserve sixteen times the scene-wide average depth and round to
    // a power of two. This keeps sparse large scenes at 16 layers while dense
    // canopies automatically expand to 32 or 64 layers.
    const double averageFragments =
        static_cast<double>(scene.facetCount()) *
        static_cast<double>(scene.periodicNeighborCount + 1U) / pixelCount;
    const uint32_t estimatedLayers = static_cast<uint32_t>(std::ceil(
        std::max(1.0, averageFragments * 16.0)));
    uint32_t layers = scene.visibilityRasterLayers;
    while (layers < estimatedLayers && layers < kMaximumRasterLayers) {
        layers = std::min(kMaximumRasterLayers, layers * 2U);
    }
    return layers;
}

// 可见性图的一条边：neighbor 为被看到的面侧（side）索引，count 为该方向上看到它的光栅样本数
// （权重）。同一面侧的所有 count 与天空/地面计数之和等于该侧的 denominator。
using Edge = facetvk::CsrEdge;

// The retained CPU rasterizer fails on a full per-pixel fragment list and the
// run cannot resume afterwards, so grow the reserved depth and repeat the pass.
bool isCpuRasterOverflow(const std::exception& error)
{
    const std::string message = error.what();
    return message == "CPU A-buffer overflow" ||
           message == "CPU sunlight A-buffer overflow";
}

// 按当前容量与上限调整 CPU 光栅片元层数，为溢出重试做准备。
bool growCpuRasterLayers(Scene& scene)
{
    const uint32_t current = std::max(1U, scene.visibilityRasterLayers);
    if (current >= kMaximumCpuRasterLayers) {
        return false;
    }
    const uint64_t pixels = uint64_t(scene.visibilityRasterSize) *
                            uint64_t(scene.visibilityRasterSize);
    if (pixels == 0) {
        return false;
    }
    // Fragment is 12 bytes on the CPU rasterizer.
    // 优先翻倍扩层；若翻倍超出 2 GB 上限，则按内存预算取最大可行层数（只要大于 current），
    // 避免 2048² 等大栅格从 64 直接跳 128 超限后提前放弃。
    const uint64_t maxLayersByBudget = kMaximumCpuFragmentBytes / (pixels * 12ULL);
    const uint32_t cap = static_cast<uint32_t>(std::min<uint64_t>(kMaximumCpuRasterLayers, maxLayersByBudget));
    if (cap <= current) {
        return false;
    }
    const uint32_t next = std::min(cap, current * 2U);
    scene.visibilityRasterLayers = next;
    std::cout << "facetrt: CPU A-buffer overflow at " << current
              << " layers; reserving " << next << " layers per pixel" << std::endl;
    return true;
}

// Lower-boundary (downward escape) diagnostics of a visibility graph.
ProjectJson::Json groundEscapeJson(const facetvk::GraphDiagnostics& graph)
{
    return {{"groundFacets", graph.groundFacets},
            {"inactiveGroundSides", graph.inactiveGroundSides},
            {"groundEscapeSides", graph.groundEscapeSides},
            {"groundEscapeFraction", graph.groundEscapeFraction},
            {"groundEscapeAreaFraction", graph.groundEscapeAreaFraction},
            {"groundEscapeMaxFraction", graph.groundEscapeMaxFraction},
            {"groundEscapeGroundFraction", graph.groundEscapeGroundFraction},
            {"objectSkyFraction", graph.skyFraction}};
}

// 作用：把下边界（物体侧向下逃逸）诊断格式化成中文日志行，写入 PROGRESS 标准输出。
std::string groundEscapeLog(const facetvk::GraphDiagnostics& graph)
{
    std::ostringstream text;
    text << std::setprecision(4) << "下边界：物体侧向下逃逸 " << 100.0 * graph.groundEscapeFraction
         << "%（面积加权 " << 100.0 * graph.groundEscapeAreaFraction << "%，单侧最大 "
         << 100.0 * graph.groundEscapeMaxFraction << "%，" << graph.groundEscapeSides
         << " 侧），按等效地面计；地面背面 " << graph.inactiveGroundSides << " 侧不参与求解";
    return text.str();
}

// 模块：CPU 可见性图（CSR 稀疏格式）。rowOffsets/edges：每个面侧可见的其他面侧；
// denominators：该侧总采样数；skyCounts / groundCounts：看到天空 / 等效地面的采样数
// （groundCounts == kInactiveSide 表示该侧不参与求解，如地面背面）；
// ground：下边界等效地面信息；diagnostics：图的统计与诊断。
struct CpuGraph {
    std::vector<uint32_t> rowOffsets;
    std::vector<Edge> edges;
    std::vector<uint32_t> denominators;
    std::vector<uint32_t> skyCounts;
    std::vector<uint32_t> groundCounts;
    facetvk::GroundBoundary ground;
    facetvk::GraphDiagnostics diagnostics;
};

// 模块：一次 FacetRT 辐射运行的结果与耗时（writeWebResult 据此写 facetrt.json）。
// solution 为宽带辐射度；bandRadiosity / bandStates 为逐波段结果；*Ms 为各阶段毫秒数；
// spectral*Error 分别记录光谱审计中光学量、原始辐射度、亮阴状态、输出与迭代次数相对参考路径的最大绝对差。
struct RunResult {
    std::string backend;
    facetvk::GraphDiagnostics graph;
    facetvk::SolveResult solution;
    std::vector<float> sunlit;
    std::vector<float> lightEnhancement;
    std::vector<float> wavelengths;
    std::vector<float> bandRadiosity;
    // Per band and facet: front lit, front shaded, back lit, back shaded.
    std::vector<float> bandStates;
    std::string quantity{"hemispherical radiosity"};
    std::string units{"W m-2"};
    double visibilityMs{};
    double sunlightMs{};
    double solveMs{};
    double totalMs{};
    // Stage timing (ms) for facetrt.json "timing": setup = project/OBJ read + instance expansion
    // (before the backend starts); gpuInit = Vulkan device + geometry upload (+ acceleration structure);
    // opticsPrep = CPU packing/upload of the spectral inputs; outputRead = spectral output readback.
    double setupMs{};
    double gpuInitMs{};
    double opticsPrepMs{};
    double outputReadMs{};
    double outputWriteMs{};
    struct BandTiming {
        uint32_t band{};
        bool thermal{};
        bool warmStart{};
        uint32_t iterations{};
        double ms{};
    };
    std::vector<BandTiming> bandTimings;
    double diffuseBaselineMs{};
    bool gpuSpectral{};
    uint32_t spectralBandsChecked{};
    float spectralOpticsError{}, spectralRawError{}, spectralStatesError{}, spectralOutputError{};
    uint32_t spectralIterationError{};
    std::vector<uint32_t> spectralIterations;
    // GPU 后端保留的 Vulkan 模型（2026-12-11）：求解完成后传感器成像（renderFacetImage）还要用同一设备、
    // 几何与加速结构；CPU 后端为空。
    std::shared_ptr<facetvk::FacetrtVulkan> gpuModel;
};

// 小型 Vec3（float[3]）向量工具：add / subtract / multiply / dot / cross（右手系）/ normalized。
// normalized 对零长度向量抛异常（用于发现退化三角形）。
Vec3 add(const Vec3& a, const Vec3& b)
{
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

// 由三维坐标差构造有向边。
Vec3 subtract(const Vec3& a, const Vec3& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

// 用一项标量缩放全部坐标分量。
Vec3 multiply(const Vec3& value, float scale)
{
    return {value[0] * scale, value[1] * scale, value[2] * scale};
}

// 作用：周期边界副本的平铺偏移（X、Z 方向的格数）。index 0 为中心块（0,0）；
// 1–20 依次为 4 个边邻、4 个角邻、4 个二阶边邻、8 个“马步”邻，对应
// Scene.periodicNeighborCount 取 0/4/8/12/20；平移量 = 偏移 × periodicSizeX / periodicSizeZ。
std::array<int, 2> periodicTileOffset(uint32_t index)
{
    static constexpr std::array<std::array<int, 2>, 20> offsets{{
        {{-1, 0}}, {{1, 0}}, {{0, -1}}, {{0, 1}},
        {{-1, -1}}, {{-1, 1}}, {{1, -1}}, {{1, 1}},
        {{-2, 0}}, {{2, 0}}, {{0, -2}}, {{0, 2}},
        {{-2, -1}}, {{-2, 1}}, {{2, -1}}, {{2, 1}},
        {{-1, -2}}, {{1, -2}}, {{-1, 2}}, {{1, 2}}
    }};
    return index == 0U ? std::array<int, 2>{0, 0}
                       : offsets[std::min<uint32_t>(index - 1U, 19U)];
}

// 计算几何投影和长度所需的三维内积。
float dot(const Vec3& a, const Vec3& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// 由两条边的右手叉积得到有向面积向量。
Vec3 cross(const Vec3& a, const Vec3& b)
{
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

// 检查模长后归一化方向；近零或非法向量拒绝参与求解。
Vec3 normalized(const Vec3& value)
{
    const float length = std::sqrt(dot(value, value));
    if (!(length > 1.0e-8f)) {
        throw std::runtime_error("Zero-length direction or degenerate triangle");
    }
    return multiply(value, 1.0f / length);
}

// 将两个计时点之间的持续时间转换为浮点毫秒。
double milliseconds(Clock::time_point begin, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

// Scene-loading sub-stage times (ms), filled by loadProjectScene and reported in the result timing.
struct SetupStages {
    double objReadMs{};
    double expandMs{};
    double groundMs{};
    double finalizeMs{};
    uint64_t placements{};
};
SetupStages g_setupStages;

// 作用：解析 OBJ 面记录中 v/vt/vn 的顶点位置索引，支持负数相对索引（-1 为最后一个顶点）。
// 输出：0 基索引；缺失或越界时抛异常。
int parsePositionIndex(const std::string& token, size_t vertexCount)
{
    const std::string text = token.substr(0, token.find('/'));
    if (text.empty()) {
        throw std::runtime_error("OBJ face has no position index");
    }
    const int raw = std::stoi(text);
    const int index = raw > 0 ? raw - 1 : static_cast<int>(vertexCount) + raw;
    if (index < 0 || static_cast<size_t>(index) >= vertexCount) {
        throw std::runtime_error("OBJ position index is out of range");
    }
    return index;
}

// 作用：向场景追加一个三角面元（3 个顶点 + 几何法向 (b-a)×(c-a) 归一化 + 材质索引）。
// 退化三角形（法向模长平方 <= 1e-16）被丢弃并返回 false。
bool appendTriangle(Scene& scene,
                    const Vec3& a,
                    const Vec3& b,
                    const Vec3& c,
                    uint32_t materialIndex = 0U)
{
    const Vec3 normalVector = cross(subtract(b, a), subtract(c, a));
    if (dot(normalVector, normalVector) <= 1.0e-16f) {
        return false;
    }
    const Vec3 normal = normalized(normalVector);
    for (const Vec3& position : {a, b, c}) {
        facetvk::Vertex vertex{};
        std::copy(position.begin(), position.end(), vertex.position);
        std::copy(normal.begin(), normal.end(), vertex.normal);
        scene.vertices.push_back(vertex);
    }
    scene.materialIndices.push_back(materialIndex);
    return true;
}

// 作用：Sutherland–Hodgman 单平面裁剪。保留坐标 axis 上 >= plane（keepGreater）或 <= plane
// 的部分，容差 1e-6；返回裁剪后的多边形顶点（可能为空）。
std::vector<Vec3> clipPolygonToPlane(const std::vector<Vec3>& source,
                                     size_t axis,
                                     float plane,
                                     bool keepGreater)
{
    std::vector<Vec3> result;
    if (source.empty()) return result;
    const auto inside = [axis, plane, keepGreater](const Vec3& point) {
        return keepGreater ? point[axis] >= plane - 1.0e-6f
                           : point[axis] <= plane + 1.0e-6f;
    };
    Vec3 previous = source.back();
    bool previousInside = inside(previous);
    for (const Vec3& current : source) {
        const bool currentInside = inside(current);
        if (currentInside != previousInside) {
            const float denominator = current[axis] - previous[axis];
            if (std::abs(denominator) > 1.0e-8f) {
                const float amount = std::clamp(
                    (plane - previous[axis]) / denominator, 0.0f, 1.0f);
                Vec3 intersection{};
                for (size_t component = 0; component < 3; ++component) {
                    intersection[component] = previous[component] + amount *
                        (current[component] - previous[component]);
                }
                result.push_back(intersection);
            }
        }
        if (currentInside) result.push_back(current);
        previous = current;
        previousInside = currentInside;
    }
    return result;
}

// 作用：把三角形依次对域盒 [minimum, maximum] 的 6 个面裁剪，剩余多边形按扇形剖分后写入场景，
// 保证面元不超出模拟域。
void appendTriangleInsideDomain(Scene& scene,
                                const Vec3& a,
                                const Vec3& b,
                                const Vec3& c,
                                const Vec3& minimum,
                                const Vec3& maximum,
                                uint32_t materialIndex)
{
    // Fast path (identical result): a triangle whose vertices are all inside the domain (same 1e-6
    // tolerance as clipPolygonToPlane) is not changed by the six clips, so skip the polygon
    // allocations that dominate large forest scenes.
    const auto inside = [&](const Vec3& p) {
        for (size_t axis = 0; axis < 3; ++axis)
            if (!(p[axis] >= minimum[axis] - 1.0e-6f && p[axis] <= maximum[axis] + 1.0e-6f)) return false;
        return true;
    };
    if (inside(a) && inside(b) && inside(c)) {
        appendTriangle(scene, a, b, c, materialIndex);
        return;
    }
    std::vector<Vec3> polygon{a, b, c};
    for (size_t axis = 0; axis < 3 && polygon.size() >= 3U; ++axis) {
        polygon = clipPolygonToPlane(polygon, axis, minimum[axis], true);
        polygon = clipPolygonToPlane(polygon, axis, maximum[axis], false);
    }
    for (size_t index = 1; index + 1U < polygon.size(); ++index) {
        appendTriangle(scene, polygon[0], polygon[index], polygon[index + 1U],
                       materialIndex);
    }
}

// 模块：读取单个 OBJ（输入不是 project.json 而是 .obj 时的独立模式）。
// 输入：OBJ 文件，可含名为 HISTREAM_TERRAIN 的对象（其后的三角形视为地形）。
// 输出：Scene，材质 0 = 物体缺省，材质 1 = 地面（ρ=0.20）；leafFacetCount 为物体面元数。
// 说明：高度整体平移使最低点 y = 0；无地形时在 y = -0.01 处补一块方形土壤。
Scene loadTreeWithSoil(const std::string& fileName)
{
    std::ifstream input(fileName);
    if (!input) {
        throw std::runtime_error("Cannot open tree OBJ: " + fileName);
    }

    // 步骤 1：逐行解析 o / v / f 记录；多边形面按扇形拆成三角形，记录地形三角形的起点。
    std::vector<Vec3> positions;
    std::vector<std::array<int, 3>> triangles;
    size_t terrainTriangleStart = std::numeric_limits<size_t>::max();
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream stream(line);
        std::string record;
        stream >> record;
        if (record == "o") {
            std::string name;
            stream >> name;
            if (name == "HISTREAM_TERRAIN" && terrainTriangleStart == std::numeric_limits<size_t>::max()) {
                terrainTriangleStart = triangles.size();
            }
        } else if (record == "v") {
            Vec3 position{};
            if (!(stream >> position[0] >> position[1] >> position[2])) {
                throw std::runtime_error("Invalid OBJ vertex");
            }
            positions.push_back(position);
        } else if (record == "f") {
            std::vector<int> face;
            std::string token;
            while (stream >> token) {
                face.push_back(parsePositionIndex(token, positions.size()));
            }
            for (size_t i = 1; i + 1 < face.size(); ++i) {
                triangles.push_back({face[0], face[i], face[i + 1]});
            }
        }
    }
    if (positions.empty() || triangles.empty()) {
        throw std::runtime_error("Tree OBJ contains no usable geometry");
    }

    // 步骤 2：求包围盒，并把所有顶点沿 y 平移使最低点为 0。
    Vec3 minimum{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                 std::numeric_limits<float>::max()};
    Vec3 maximum{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                 std::numeric_limits<float>::lowest()};
    for (const Vec3& position : positions) {
        for (size_t axis = 0; axis < 3; ++axis) {
            minimum[axis] = std::min(minimum[axis], position[axis]);
            maximum[axis] = std::max(maximum[axis], position[axis]);
        }
    }
    for (Vec3& position : positions) {
        position[1] -= minimum[1];
    }

    // 步骤 3：先写入物体三角形（计入 leafFacetCount），地形三角形使用材质 1。
    const bool hasTerrain = terrainTriangleStart != std::numeric_limits<size_t>::max() &&
                            terrainTriangleStart < triangles.size();
    Scene scene;
    // 2026-12-08 参数统一：地面（土壤）热红外反射率回退 0.05 → 0.045（土壤干端发射率 0.955）。
    scene.materials = {
        SurfaceParameters{},
        SurfaceParameters{{0.20f}, {0.0f}, 0.045f, 0.0f, 305.0f, 295.0f}
    };
    const uint32_t soilFacetCount = hasTerrain ? 0U :
        2U * kStandaloneSoilGridResolution * kStandaloneSoilGridResolution;
    scene.vertices.reserve((triangles.size() + soilFacetCount) * 3U);
    uint32_t leafFacetCount = 0;
    for (size_t triangleIndex = 0; triangleIndex < triangles.size(); ++triangleIndex) {
        const auto& triangle = triangles[triangleIndex];
        const uint32_t materialIndex =
            hasTerrain && triangleIndex >= terrainTriangleStart ? 1U : 0U;
        if (appendTriangle(scene, positions[triangle[0]], positions[triangle[1]],
                           positions[triangle[2]], materialIndex) &&
            (!hasTerrain || triangleIndex < terrainTriangleStart)) {
            ++leafFacetCount;
        }
    }
    scene.leafFacetCount = hasTerrain ? leafFacetCount : scene.facetCount();

    // 步骤 4：无地形时，在包围盒四周各外扩 0.5×最大水平边长，用
    // kStandaloneSoilGridResolution² 个方格（每格 2 个三角形）铺一块地面，y = -0.01。
    float x0 = minimum[0];
    float x1 = maximum[0];
    float z0 = minimum[2];
    float z1 = maximum[2];
    if (!hasTerrain) {
        const float margin = 0.5f * std::max(maximum[0] - minimum[0],
                                             maximum[2] - minimum[2]);
        x0 -= margin;
        x1 += margin;
        z0 -= margin;
        z1 += margin;
        for (uint32_t row = 0; row < kStandaloneSoilGridResolution; ++row) {
            const float za = z0 + (z1 - z0) * static_cast<float>(row) /
                                      static_cast<float>(kStandaloneSoilGridResolution);
            const float zb = z0 + (z1 - z0) * static_cast<float>(row + 1U) /
                                      static_cast<float>(kStandaloneSoilGridResolution);
            for (uint32_t column = 0; column < kStandaloneSoilGridResolution; ++column) {
                const float xa = x0 + (x1 - x0) * static_cast<float>(column) /
                                          static_cast<float>(kStandaloneSoilGridResolution);
                const float xb = x0 + (x1 - x0) * static_cast<float>(column + 1U) /
                                          static_cast<float>(kStandaloneSoilGridResolution);
                appendTriangle(scene, {xa, -0.01f, za}, {xb, -0.01f, zb},
                               {xb, -0.01f, za}, 1U);
                appendTriangle(scene, {xa, -0.01f, za}, {xa, -0.01f, zb},
                               {xb, -0.01f, zb}, 1U);
            }
        }
    }

    scene.minimum = {x0, hasTerrain ? 0.0f : -0.01f, z0};
    scene.maximum = {x1, maximum[1] - minimum[1], z1};
    return scene;
}

// 作用：生成 kSkyDirectionCount（40）个上半球方向，供建可见性图使用。
// 方法：黄金角螺旋，y = (i+0.5)/N 在高度上均匀（近似等立体角分布）。
std::vector<facetvk::Direction> makeHemisphereDirections()
{
    constexpr float goldenAngle = 2.39996322972865332f;
    std::vector<facetvk::Direction> directions;
    directions.reserve(kSkyDirectionCount);
    for (uint32_t i = 0; i < kSkyDirectionCount; ++i) {
        const float y = (static_cast<float>(i) + 0.5f) /
                        static_cast<float>(kSkyDirectionCount);
        const float radius = std::sqrt(std::max(0.0f, 1.0f - y * y));
        const float azimuth = goldenAngle * static_cast<float>(i);
        directions.push_back({radius * std::cos(azimuth), y,
                              radius * std::sin(azimuth)});
    }
    return directions;
}

// 作用：太阳天顶角/方位角（度）→ 指向太阳的单位向量（y 向上）。
facetvk::Direction sunDirection(const Scene& scene)
{
    const float zenith = scene.sunZenith * kPi / 180.0f;
    const float azimuth = scene.sunAzimuth * kPi / 180.0f;
    // SPA azimuth is clockwise from north: +X is north and +Z is east.
    return {std::sin(zenith) * std::cos(azimuth), std::cos(zenith),
            std::sin(zenith) * std::sin(azimuth)};
}

// FacetRT thermal-band solar sources in the thermal solver's radiance units
// (W m-2 sr-1 um-1, i.e. irradiance / pi): [0] beam normal to the sun, used
// like the optical beam (sunlit part x cos), [1] scattered sky added to the
// Planck sky. The FacetRT illumination split (beamNormalIrradiance,
// skyDiffuseIrradiance, from the light settings or the historical defaults)
// is scaled to the horizontal shortwave total: light.shortwaveIrradiance when
// set, otherwise the Haurwitz clear-sky value (2026-12-08 参数统一，原 700 cos + 50 W m-2).
// Exactly 0 outside 2.5-6 um and with the sun at or below the horizon.
std::array<float, 2> facetRtThermalSolar(const Scene& scene, float wavelength)
{
    const float shape = mwirSolarShape(wavelength);
    const float cosine = sunDirection(scene).y;
    if (!(shape > 0.0f) || !(cosine > 0.0f)) return {0.0f, 0.0f};
    const float total = scene.shortwaveIrradiance > 0.0f
        ? scene.shortwaveIrradiance
        : clearSkyGlobalShortwave(cosine);
    const float reference =
        scene.beamNormalIrradiance * cosine + scene.skyDiffuseIrradiance;
    if (!(reference > 1.0e-6f)) return {0.0f, 0.0f};
    const float scale = total / reference * shape / kPi;
    return {scale * scene.beamNormalIrradiance,
            scale * scene.skyDiffuseIrradiance * kMwirSkySolarRatio};
}

// 作用：最简宽带光学参数：物体 ρ=0.10、τ=0.05，地面 ρ=0.20、τ=0；
// directIrradiance = 受光比例 × max(0, n·s) × 法向直射辐照（W m-2）。
// side 的法向：偶数侧为几何法向，奇数侧取反。
std::vector<facetvk::SurfaceOptics> makeOptics(const Scene& scene,
                                                const std::vector<float>& sunlit)
{
    const facetvk::Direction direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    std::vector<facetvk::SurfaceOptics> optics(scene.facetCount() * 2U);
    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
        const bool leaf = facet < scene.leafFacetCount;
        const facetvk::Vertex& vertex = scene.vertices[facet * 3U];
        const Vec3 normal{vertex.normal[0], vertex.normal[1], vertex.normal[2]};
        for (uint32_t localSide = 0; localSide < 2U; ++localSide) {
            const uint32_t side = facet * 2U + localSide;
            const float sign = localSide == 0U ? 1.0f : -1.0f;
            const Vec3 sideNormal = multiply(normal, sign);
            optics[side].reflectance = leaf ? 0.10f : 0.20f;
            optics[side].transmittance = leaf ? 0.05f : 0.0f;
            optics[side].directIrradiance =
                sunlit[side] * std::max(0.0f, dot(sideNormal, sun)) *
                scene.beamNormalIrradiance;
        }
    }
    return optics;
}

// 作用：Planck 黑体光谱辐亮度，单位 W m-2 sr-1 um-1。
// 输入：波长（>50 视为 nm，否则 um）、温度 K（下限 1 K）。
// 常数：c1 = 2hc² = 1.19104297e8 W um4 m-2 sr-1，c2 = hc/k = 14387.7688 um K（CODATA 2018，2026-11-28 与 STREAM 统一）。
float planckRadiance(float wavelengthNanometers, float temperature)
{
    constexpr double c1 = 1.19104297239718841e8;
    constexpr double c2 = 14387.768775039338;
    const double wavelengthMicrometers = wavelengthNanometers > 50.0f
        ? static_cast<double>(wavelengthNanometers) / 1000.0
        : static_cast<double>(wavelengthNanometers);
    const double exponent = c2 /
        (std::max(1.0, static_cast<double>(temperature)) *
         std::max(1.0e-6, wavelengthMicrometers));
    return static_cast<float>(c1 /
        (std::pow(wavelengthMicrometers, 5.0) * std::expm1(exponent)));
}

// 作用：取逐波段数组的第 band 项；索引超出时取最后一项，数组为空时返回 fallback。
float bandValue(const std::vector<float>& values, size_t band, float fallback)
{
    if (values.empty()) {
        return fallback;
    }
    return values[std::min(band, values.size() - 1U)];
}

// Irradiance-weighted mean over the trapezoid window [first, last] so a
// window absorbs what its samples absorb (a centre sample misses the red edge).
float windowBandValue(const std::vector<float>& values, size_t firstSample,
                      size_t lastSample, const std::vector<float>& weight,
                      float fallback)
{
    if (values.empty()) return fallback;
    double weighted = 0.0;
    double weightSum = 0.0;
    for (size_t sample = firstSample; sample <= lastSample; ++sample) {
        const double edge = sample == firstSample || sample == lastSample ? 0.5 : 1.0;
        const double w = sample < weight.size()
            ? edge * std::max(0.0f, weight[sample]) : 0.0;
        weighted += w * bandValue(values, sample, fallback);
        weightSum += w;
    }
    return weightSum > 0.0
        ? static_cast<float>(weighted / weightSum)
        : bandValue(values, (firstSample + lastSample) / 2U, fallback);
}

// 模块：背景（非植被地表，backgroundHeterogeneity = Hapke）的 Hapke 双向反射模型。
// facetHapkeH：Hapke 多次散射 H 函数的近似 (1+2μ)/(1+2μγ)，γ = sqrt(1-w)，w 为单次散射反照率。
// facetHapkeKernel：w/(4π)·μ0/(μ0+μ)·[1 + B(g) + H(μ0)H(μ) - 1]，相函数取各向同性，
// B(g) 为反向散射（opposition）峰，幅度 1、宽度 0.1，g 为相位角（rad）；μ0、μ 分别为
// 入射与出射方向与法向夹角的余弦。
// 2026-12-11：公式本体在单源核 shared/shader/histream/facet_view_optics.h（fvoHapke*），影像的观测方向换算也用它；
// 这里只是 C++ 名字的转发。
float facetHapkeH(float mu, float singleScatteringAlbedo)
{
    return fvo::fvoHapkeH(mu, singleScatteringAlbedo);
}

// 将入射和观测余弦、相位角及单次散射反照率交给共享 Hapke 核。
float facetHapkeKernel(float mu0, float mu, float phaseAngle,
                       float singleScatteringAlbedo)
{
    return fvo::fvoHapkeKernel(mu0, mu, phaseAngle, singleScatteringAlbedo);
}

// Full-strength (strength 1) Hapke reflectance factor of the heterogeneous
// background, clamped to [0,1]; `base` is the already clamped Lambert value.
// 由 Lambert 基准反射率 base 反解单次散射反照率：base 取作半无限介质的法向反射率
// r0 = (1-γ)/(1+γ)，即 w = 4·base/(1+base)²。Hapke's r is per beam irradiance normal to the
// beam; direct irradiance is already projected onto the facet, so use the BRF r/mu0.
float hapkeClampedFactor(float base, float mu0, float mu, float phaseAngle)
{
    return fvo::fvoHapkeClampedFactor(base, mu0, mu, phaseAngle);
}

// Raw (unclamped, unnormalized) Hapke directional emission shape of the
// thermal background, emission angle cosine mu; see Emissivity_Hapke.
// 2026-12-08 公式统一（规范 §1.22）：Hapke 热红外粗糙度/孔隙参数 K 统一为 st 的 1.0（原 1.5）。
constexpr float kHapkeThermalK = 1.0f;
static_assert(kHapkeThermalK == float(FVO_HAPKE_THERMAL_K), "Hapke thermal K must match facet_view_optics.h");
// 复用成像核的热红外 Hapke 方向形状函数。
float infraredHapkeShape(float base, float mu)
{
    return fvo::fvoInfraredHapkeShape(base, mu);
}

// Former image factor, normalized at nadir. Its hemispherical albedo exceeds
// the Lambert value; it is kept only for Hapke-off bitwise compatibility of
// the radiosity solve (strength 0) and documents the former convention.
float backgroundHapkeReflectance(float reflectance, Vec3 incoming, Vec3 outgoing,
                                 const Vec3& surfaceNormal, float strength)
{
    const Vec3 normal = normalized(surfaceNormal);
    incoming = normalized(incoming);
    outgoing = normalized(outgoing);
    if (dot(incoming, normal) < 0.0f) incoming = multiply(incoming, -1.0f);
    if (dot(outgoing, normal) < 0.0f) outgoing = multiply(outgoing, -1.0f);
    const float mu0 = std::max(dot(normal, incoming), 1.0e-4f);
    const float mu = std::max(dot(normal, outgoing), 1.0e-4f);
    const float phaseAngle = std::acos(std::clamp(dot(incoming, outgoing), -1.0f, 1.0f));
    const float base = std::clamp(reflectance, 0.0f, 0.999f);
    const float hapke = hapkeClampedFactor(base, mu0, mu, phaseAngle);
    return base + (hapke - base) * std::clamp(strength, 0.0f, 1.0f);
}

// Image products observe the background from the zenith (nadir sensor): the
// optical reflectance factor and the thermal directional emissivity both use
// this viewing direction, folded into the hemisphere of the receiving side.
// The engine receives no sensor direction; for oblique or perspective sensors
// the zenith-view value is an approximation.
const Vec3 kImageViewDirection{0.0f, 1.0f, 0.0f};

// 16-point Gauss-Legendre rule on [0,1], used for the hemispherical integrals.
struct UnitGaussLegendre {
    std::array<double, 16> node{}, weight{};
    // 构造单位区间的 16 点 Gauss–Legendre 求积节点与权重。
    UnitGaussLegendre()
    {
        constexpr int n = 16;
        for (int i = 0; i < n; ++i) {
            // 对第 i 个 Legendre 多项式根：用经验初值做牛顿迭代（最多 100 次，|步长| < 1e-15 停止），
            // 再把 [-1,1] 上的根映射到 [0,1]。
            double x = std::cos(3.14159265358979323846 * (i + 0.75) / (n + 0.5));
            double derivative = 1.0;
            for (int iteration = 0; iteration < 100; ++iteration) {
                double p0 = 1.0, p1 = x;
                for (int k = 2; k <= n; ++k) {
                    const double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                    p0 = p1; p1 = p2;
                }
                derivative = n * (x * p1 - p0) / (x * x - 1.0);
                const double step = p1 / derivative;
                x -= step;
                if (std::abs(step) < 1.0e-15) break;
            }
            node[size_t(i)] = 0.5 * (x + 1.0);
            weight[size_t(i)] = 1.0 / ((1.0 - x * x) * derivative * derivative);
        }
    }
};

// 复用静态求积规则，避免重复求解正交多项式的根。
const UnitGaussLegendre& unitGaussLegendre()
{
    static const UnitGaussLegendre rule;
    return rule;
}

// Directional-hemispherical albedo A(mu0) = (1/pi) Int BRF mu dOmega of the
// clamped full-strength Hapke factor, tabulated in Lambert base and mu0, and the
// bihemispherical albedo 2 Int A(mu0) mu0 dmu0 for diffuse illumination.
struct HapkeAlbedoTable {
    static constexpr int kBaseCount = 101;
    static constexpr int kMuCount = 65;
    static constexpr int kAzimuthCount = 32;
    static_assert(kBaseCount == FVO_HAPKE_BASES && kMuCount == FVO_HAPKE_MUS,
                  "Hapke table size must match facet_view_optics.h");
    std::vector<float> directional;
    std::vector<float> bihemispherical;
    // Thermal: hemispherical mean 2 Int shape(e, mu) mu dmu of the directional
    // emission shape, tabulated at e = i / (kBaseCount - 1).
    std::vector<float> thermalHemispherical;

    // 将表格索引均匀映射到 [0, 0.999] 的基准参数范围。
    static float baseAt(int index) { return 0.999f * index / (kBaseCount - 1); }

    // 作用：方向-半球反照率 A(μ0) = (1/π)∫BRF·μ dΩ。出射天顶方向用 16 点 Gauss-Legendre，
    // 相对方位角用 32 点中点法（被积函数对称，只积 [0,π]）。
    static double albedo(float base, double mu0)
    {
        const auto& rule = unitGaussLegendre();
        mu0 = std::clamp(mu0, 1.0e-4, 1.0);
        const double sin0 = std::sqrt(std::max(0.0, 1.0 - mu0 * mu0));
        double sum = 0.0;
        for (size_t m = 0; m < rule.node.size(); ++m) {
            const double mu = rule.node[m];
            const double sinMu = std::sqrt(std::max(0.0, 1.0 - mu * mu));
            double azimuthal = 0.0;
            // The integrand is symmetric in relative azimuth: midpoints on [0,pi].
            for (int a = 0; a < kAzimuthCount; ++a) {
                const double phi = 3.14159265358979323846 * (a + 0.5) / kAzimuthCount;
                const double cosPhase = std::clamp(
                    mu0 * mu + sin0 * sinMu * std::cos(phi), -1.0, 1.0);
                azimuthal += hapkeClampedFactor(
                    base, static_cast<float>(std::max(mu0, 1.0e-4)),
                    static_cast<float>(std::max(mu, 1.0e-4)),
                    static_cast<float>(std::acos(cosPhase)));
            }
            sum += rule.weight[m] * mu * azimuthal / kAzimuthCount;
        }
        return 2.0 * sum;
    }

    // 构造：预计算 101 个 base × 65 个 μ0 的 A(μ0)、101 个 base 的双半球反照率，以及
    // 101 个发射率的热红外半球均值。开销较大，由 hapkeAlbedoTable() 以静态局部变量只算一次。
    HapkeAlbedoTable()
        : directional(size_t(kBaseCount) * kMuCount), bihemispherical(kBaseCount),
          thermalHemispherical(kBaseCount)
    {
        const auto& rule = unitGaussLegendre();
        for (int b = 0; b < kBaseCount; ++b) {
            for (int m = 0; m < kMuCount; ++m) {
                directional[size_t(b) * kMuCount + m] = static_cast<float>(
                    albedo(baseAt(b), double(m) / (kMuCount - 1)));
            }
            double sum = 0.0;
            for (size_t m = 0; m < rule.node.size(); ++m)
                sum += rule.weight[m] * rule.node[m] * albedo(baseAt(b), rule.node[m]);
            bihemispherical[size_t(b)] = static_cast<float>(2.0 * sum);
            double thermal = 0.0;
            const float emissivity = float(b) / float(kBaseCount - 1);
            for (size_t m = 0; m < rule.node.size(); ++m)
                thermal += rule.weight[m] * rule.node[m] *
                    infraredHapkeShape(emissivity, static_cast<float>(rule.node[m]));
            thermalHemispherical[size_t(b)] = static_cast<float>(2.0 * thermal);
        }
    }

    // GPU copy (spectral.comp, appended after the facet records): directional
    // [base][mu], bihemispherical [base], thermal hemispherical [emissivity].
    void append(std::vector<float>& out) const
    {
        out.insert(out.end(), directional.begin(), directional.end());
        out.insert(out.end(), bihemispherical.begin(), bihemispherical.end());
        out.insert(out.end(), thermalHemispherical.begin(), thermalHemispherical.end());
    }

    // sampleThermal / sampleDirectional / sampleBihemispherical：对上面的表做线性或双线性插值；
    // base 归一到 [0, 0.999]，μ0 归一到 [0, 1]。
    float sampleThermal(float emissivity) const
    {
        const float x = std::clamp(emissivity, 0.0f, 1.0f) * (kBaseCount - 1);
        const int b0 = std::min(static_cast<int>(x), kBaseCount - 2);
        const float fx = x - b0;
        return (1.0f - fx) * thermalHemispherical[size_t(b0)] +
            fx * thermalHemispherical[size_t(b0) + 1U];
    }

    // 按基准参数与方向余弦插值方向反照率。
    float sampleDirectional(float base, float mu0) const
    {
        const float x = std::clamp(base / 0.999f, 0.0f, 1.0f) * (kBaseCount - 1);
        const float y = std::clamp(mu0, 0.0f, 1.0f) * (kMuCount - 1);
        const int b0 = std::min(static_cast<int>(x), kBaseCount - 2);
        const int m0 = std::min(static_cast<int>(y), kMuCount - 2);
        const float fx = x - b0, fy = y - m0;
        const auto at = [&](int b, int m) { return directional[size_t(b) * kMuCount + m]; };
        return (1.0f - fx) * ((1.0f - fy) * at(b0, m0) + fy * at(b0, m0 + 1)) +
               fx * ((1.0f - fy) * at(b0 + 1, m0) + fy * at(b0 + 1, m0 + 1));
    }

    // 沿基准参数轴插值双半球反照率。
    float sampleBihemispherical(float base) const
    {
        const float x = std::clamp(base / 0.999f, 0.0f, 1.0f) * (kBaseCount - 1);
        const int b0 = std::min(static_cast<int>(x), kBaseCount - 2);
        const float fx = x - b0;
        return (1.0f - fx) * bihemispherical[size_t(b0)] + fx * bihemispherical[size_t(b0) + 1U];
    }
};

// 共享只读的 Hapke 预积分表，首次调用时构建。
const HapkeAlbedoTable& hapkeAlbedoTable()
{
    static const HapkeAlbedoTable table;
    return table;
}

// Energy-balance reflectance of a background side. The Hapke factor above is
// normalized at nadir without the opposition peak, so its hemispherical albedo
// exceeds the Lambert value (about 1.3-2.5x for base 0.2); using the factor or
// its raw albedo would create energy. The energy balance therefore keeps the
// Lambert value as the white-sky (bihemispherical) albedo and only takes the
// sun-angle dependence from Hapke: diffuse light sees `base`, the direct beam
// base * A(mu0) / A_bihemispherical, weighted by the two incident fluxes.
// strength 0 returns the Lambert value unchanged.
float backgroundHapkeEnergyReflectance(float reflectance, float mu0,
                                       float directIrradiance,
                                       float diffuseIrradiance, float strength)
{
    const float base = std::clamp(reflectance, 0.0f, 0.999f);
    const float s = std::clamp(strength, 0.0f, 1.0f);
    if (!(s > 0.0f) || !(base > 0.0f)) return base;
    const HapkeAlbedoTable& table = hapkeAlbedoTable();
    const float direct = std::max(0.0f, directIrradiance);
    const float diffuse = std::max(0.0f, diffuseIrradiance);
    const float bihemispherical = std::max(table.sampleBihemispherical(base), 1.0e-6f);
    const float beamAlbedo = base * table.sampleDirectional(base, mu0) / bihemispherical;
    const float hapke = direct + diffuse > 0.0f
        ? (direct * beamAlbedo + diffuse * base) / (direct + diffuse)
        : base;
    return base + (std::clamp(hapke, 0.0f, 0.999f) - base) * s;
}

// 作用：热红外方向发射率因子 base·shape(cosine)/shape(1)，以天顶（μ=1）归一并限幅到 [0,1]。
// 与下面 infraredHapkeImageEmissivity 的“半球均值归一”新约定不同。
float infraredHapkeDirectionalFactor(float base, float cosine)
{
    return std::clamp(
        base * infraredHapkeShape(base, std::clamp(cosine, 1.0e-4f, 1.0f)) /
            std::max(infraredHapkeShape(base, 1.0f), 1.0e-6f),
        0.0f, 1.0f);
}

// Directional emissivity toward one viewing cosine (image products).
float infraredHapkeEmissivity(float baseEmissivity, float cosine,
                              float strength)
{
    const float base = std::clamp(baseEmissivity, 0.0f, 1.0f);
    const float hapke = infraredHapkeDirectionalFactor(base, cosine);
    return base + (hapke - base) * std::clamp(strength, 0.0f, 1.0f);
}

// Spectral (image) optics of a Hapke background side, strength > 0. The
// radiosity solve is hemispherical and follows the energy-balance convention:
// diffuse light (sky and every scene reflection) sees the white-sky albedo
// `diffuse` = Lambert base, the beam the directional-hemispherical albedo
// `beam` = base*A(mu0)/A_bh. The image (zenith view) uses the BRF normalized
// to the same albedo: beam factor*base/A_bh (its hemispherical integral is
// `beam`), diffuse light base*A(mu)/A_bh (the reflectance for isotropic
// incidence, by reciprocity; its hemispherical integral is base).
// spectral.comp backgroundHapke() mirrors this function.
struct BackgroundHapkeOptics {
    float diffuse{}, beam{}, imageBeam{}, imageDiffuse{};
};

// 利用预积分表将背景光谱参数换算为 Hapke 光学量。
BackgroundHapkeOptics backgroundHapkeSpectral(float reflectance, float mu0, float mu,
                                              float phaseAngle, float strength)
{
    const HapkeAlbedoTable& table = hapkeAlbedoTable();
    const float base = std::clamp(reflectance, 0.0f, 0.999f);
    const float s = std::clamp(strength, 0.0f, 1.0f);
    const float factor = hapkeClampedFactor(base, mu0, mu, phaseAngle);
    const float bihemispherical = std::max(table.sampleBihemispherical(base), 1.0e-6f);
    const float beamAlbedo = std::clamp(
        base * table.sampleDirectional(base, mu0) / bihemispherical, 0.0f, 0.999f);
    BackgroundHapkeOptics optics;
    optics.diffuse = base;
    optics.beam = base + (beamAlbedo - base) * s;
    optics.imageBeam = base + (factor * base / bihemispherical - base) * s;
    optics.imageDiffuse = base +
        (base * table.sampleDirectional(base, mu) / bihemispherical - base) * s;
    return optics;
}

// Image emissivity of a thermal Hapke background toward the zenith view: the
// directional shape normalized to its hemispherical mean, so the hemispherical
// emissivity stays the Lambert value used by the solve (formerly normalized at
// nadir, which lowered the hemispherical emissivity on every slope).
float infraredHapkeImageEmissivity(float baseEmissivity, float cosine, float strength)
{
    const float base = std::clamp(baseEmissivity, 0.0f, 1.0f);
    const float hapke = std::clamp(
        base * infraredHapkeShape(base, std::clamp(cosine, 1.0e-4f, 1.0f)) /
            std::max(hapkeAlbedoTable().sampleThermal(base), 1.0e-6f),
        0.0f, 1.0f);
    return base + (hapke - base) * std::clamp(strength, 0.0f, 1.0f);
}

// Image reflection of one side for the sunlit/shaded image states: the
// reflectance applied to the beam, and the factor applied to the solved
// diffuse part (reflected scene + sky light). beam < 0: same as the solve.
struct ImageReflection {
    float beam{-1.0f};
    float diffuseScale{1.0f};
};

// Geometry shared with prepareGpuSpectral(): the sun and the zenith view
// folded into the hemisphere of the facet normal.
struct BackgroundViewGeometry {
    float mu0{}, mu{}, phase{};
};

// 作用：把太阳方向与天顶视线翻折到面元法向所在半球后，求 mu0（太阳）、mu（视线）与法向
// 夹角的余弦（下限 1e-4），以及两者的相位角 phase（rad）。
BackgroundViewGeometry backgroundViewGeometry(const Vec3& rawNormal, const Vec3& sun)
{
    const Vec3 normal = normalized(rawNormal);
    Vec3 incoming = normalized(sun);
    if (dot(incoming, normal) < 0.0f) incoming = multiply(incoming, -1.0f);
    Vec3 outgoing = kImageViewDirection;
    if (dot(outgoing, normal) < 0.0f) outgoing = multiply(outgoing, -1.0f);
    BackgroundViewGeometry geometry;
    geometry.mu0 = std::max(dot(normal, incoming), 1.0e-4f);
    geometry.mu = std::max(dot(normal, outgoing), 1.0e-4f);
    geometry.phase = std::acos(std::clamp(dot(incoming, outgoing), -1.0f, 1.0f));
    return geometry;
}

// 作用：取面元所属材质参数；材质索引缺失或越界时按前 leafFacetCount 个面元为物体、
// 其余为地面，回退到默认物体/地面材质（兼容没有材质表的旧场景）。
const SurfaceParameters& surfaceForFacet(const Scene& scene, uint32_t facet)
{
    const uint32_t materialIndex =
        facet < scene.materialIndices.size()
        ? scene.materialIndices[facet]
        : std::numeric_limits<uint32_t>::max();
    if (materialIndex < scene.materials.size()) {
        return scene.materials[materialIndex];
    }
    static const SurfaceParameters objectFallback{};
    static const SurfaceParameters groundFallback{
        {0.20f}, {0.0f}, 0.045f, 0.0f, 305.0f, 295.0f};  // 2026-12-08 参数统一：土壤热红外反射率 0.05 → 0.045（干端发射率 0.955）
    return facet < scene.leafFacetCount
        ? objectFallback : groundFallback;
}


// 作用：三角面元面积 0.5·|AB×AC|（场景长度单位的平方，通常 m2）。
float facetArea(const Scene& scene, uint32_t facet)
{
    const facetvk::Vertex& a = scene.vertices[facet * 3U];
    const facetvk::Vertex& b = scene.vertices[facet * 3U + 1U];
    const facetvk::Vertex& c = scene.vertices[facet * 3U + 2U];
    const Vec3 edgeA{b.position[0] - a.position[0],
                     b.position[1] - a.position[1],
                     b.position[2] - a.position[2]};
    const Vec3 edgeB{c.position[0] - a.position[0],
                     c.position[1] - a.position[1],
                     c.position[2] - a.position[2]};
    return 0.5f * std::sqrt(dot(cross(edgeA, edgeB), cross(edgeA, edgeB)));
}

// 作用：在面元重心处对反射率扰动纹理做世界坐标三平面采样（按 |法向| 加权，
// repeatSize 为纹理重复尺寸），返回零均值偏差；材质没有纹理时返回 0。
float sampledReflectanceVariance(const Scene& scene, uint32_t facet,
                                 const SurfaceParameters& surface)
{
    if (!surface.reflectanceTexture) return 0.0f;
    const facetvk::Vertex& a = scene.vertices[facet * 3U];
    const facetvk::Vertex& b = scene.vertices[facet * 3U + 1U];
    const facetvk::Vertex& c = scene.vertices[facet * 3U + 2U];
    const Vec3 center{
        (a.position[0] + b.position[0] + c.position[0]) / 3.0f,
        (a.position[1] + b.position[1] + c.position[1]) / 3.0f,
        (a.position[2] + b.position[2] + c.position[2]) / 3.0f};
    const Vec3 normal{std::abs(a.normal[0]), std::abs(a.normal[1]),
                      std::abs(a.normal[2])};
    return sampleReflectanceVarianceTriplanar(
        *surface.reflectanceTexture, center, normal,
        surface.reflectanceTextureRepeatSize);
}

// 作用：该材质允许的反射率缩放因子上限，保证 ρ·f + τ <= 1，即 f <= (1-τ)/ρ；
// 对 reflectance 与 energyReflectance 各波段取最小值，没有有效波段时为 +inf。
float maximumMeanPreservingFactor(const SurfaceParameters& surface)
{
    float maximumFactor = std::numeric_limits<float>::infinity();
    const auto includeBands = [&maximumFactor](
        const std::vector<float>& reflectance,
        const std::vector<float>& transmittance) {
        for (size_t band = 0; band < reflectance.size(); ++band) {
            const float base = std::clamp(reflectance[band], 0.0f, 1.0f);
            if (!(base > 1.0e-6f)) continue;
            const float tau = transmittance.empty() ? 0.0f : std::clamp(
                transmittance[std::min(band, transmittance.size() - 1U)],
                0.0f, 1.0f - base);
            maximumFactor = std::min(maximumFactor, (1.0f - tau) / base);
        }
    };
    includeBands(surface.reflectance, surface.transmittance);
    includeBands(surface.energyReflectance, surface.energyTransmittance);
    return maximumFactor;
}

// 模块：反射率纹理扰动因子。每个面元的因子 f = 1 + scale × 偏差，其中偏差先在材质内按面积
// 去均值，所以每种材质的面积加权平均因子保持为 1（不改变平均反射率）。
// 输出：scene.reflectanceTextureFactors（无纹理或强度为 0 的面元为 1），并向日志打印
// 各材质因子的均值、变异系数与范围。
// scale 由 physicalTextureScale 给出，受 maximumMeanPreservingFactor 限制。
void finalizeReflectanceTextureFactors(Scene& scene)
{
    const uint32_t facetCount = scene.facetCount();
    scene.reflectanceTextureFactors.assign(facetCount, 1.0f);
    if (facetCount == 0U || scene.materials.empty()) return;

    struct MaterialStatistics {
        double area{};
        double areaWeightedSample{};
        TextureDeviationStatistics deviation{};
        float scale{};
        double areaWeightedFactor{};
        double areaWeightedFactorSquare{};
        float minimumFactor{std::numeric_limits<float>::infinity()};
        float maximumFactor{std::numeric_limits<float>::lowest()};
    };
    std::vector<MaterialStatistics> statistics(scene.materials.size());
    std::vector<float> samples(facetCount, 0.0f);
    std::vector<float> areas(facetCount, 0.0f);
    // 步骤 1：逐面元采样偏差（只处理有纹理且 strength 或 relativeStd > 0 的材质），
    // 并按材质累计面积与面积加权和。
    for (uint32_t facet = 0; facet < facetCount; ++facet) {
        if (facet >= scene.materialIndices.size()) continue;
        const uint32_t materialIndex = scene.materialIndices[facet];
        if (materialIndex >= scene.materials.size()) continue;
        const SurfaceParameters& surface = scene.materials[materialIndex];
        if (!surface.reflectanceTexture ||
            !(surface.reflectanceTextureStrength > 0.0f ||
              surface.reflectanceTextureRelativeStd > 0.0f)) continue;
        areas[facet] = facetArea(scene, facet);
        samples[facet] = sampledReflectanceVariance(scene, facet, surface);
        statistics[materialIndex].area += areas[facet];
        statistics[materialIndex].areaWeightedSample +=
            static_cast<double>(areas[facet]) * samples[facet];
    }
    // 步骤 2：减去材质面积加权均值得到零均值偏差，并累计面积加权平方和与偏差极值，
    // 供 physicalTextureScale 换算缩放系数。
    for (uint32_t facet = 0; facet < facetCount; ++facet) {
        if (facet >= scene.materialIndices.size() || !(areas[facet] > 0.0f)) continue;
        const uint32_t materialIndex = scene.materialIndices[facet];
        MaterialStatistics& stats = statistics[materialIndex];
        const float mean = stats.area > 0.0
            ? static_cast<float>(stats.areaWeightedSample / stats.area) : 0.0f;
        const float deviation = samples[facet] - mean;
        samples[facet] = deviation;
        stats.deviation.area += areas[facet];
        stats.deviation.areaWeightedSquare +=
            static_cast<double>(areas[facet]) * deviation * deviation;
        stats.deviation.minimumDeviation = std::min(stats.deviation.minimumDeviation, deviation);
        stats.deviation.maximumDeviation = std::max(stats.deviation.maximumDeviation, deviation);
    }
    // 步骤 3：每种材质由 strength / relativeStd 求缩放系数 scale（受反射率上限约束）。
    for (size_t materialIndex = 0;
         materialIndex < scene.materials.size(); ++materialIndex) {
        MaterialStatistics& stats = statistics[materialIndex];
        if (!(stats.area > 0.0)) continue;
        const SurfaceParameters& surface = scene.materials[materialIndex];
        stats.scale = physicalTextureScale(
            surface.reflectanceTextureStrength,
            surface.reflectanceTextureRelativeStd, stats.deviation,
            maximumMeanPreservingFactor(surface));
    }
    // 步骤 4：因子 = 1 + scale × 偏差，写入 scene.reflectanceTextureFactors，同时统计均值与范围。
    for (uint32_t facet = 0; facet < facetCount; ++facet) {
        if (facet >= scene.materialIndices.size() || !(areas[facet] > 0.0f)) continue;
        const uint32_t materialIndex = scene.materialIndices[facet];
        const float factor =
            1.0f + statistics[materialIndex].scale * samples[facet];
        scene.reflectanceTextureFactors[facet] = factor;
        MaterialStatistics& stats = statistics[materialIndex];
        stats.areaWeightedFactor += static_cast<double>(areas[facet]) * factor;
        stats.areaWeightedFactorSquare += static_cast<double>(areas[facet]) * factor * factor;
        stats.minimumFactor = std::min(stats.minimumFactor, factor);
        stats.maximumFactor = std::max(stats.maximumFactor, factor);
    }
    // 步骤 5：逐材质打印因子的面积加权均值、变异系数 cv 与取值范围，便于核对纹理强度。
    for (size_t materialIndex = 0;
         materialIndex < statistics.size(); ++materialIndex) {
        const MaterialStatistics& stats = statistics[materialIndex];
        if (!(stats.area > 0.0)) continue;
        const double mean = stats.areaWeightedFactor / stats.area;
        std::cout << "facetrt: physical texture material " << materialIndex
                  << ", area-weighted factor mean=" << mean
                  << ", cv=" << std::sqrt(std::max(0.0, stats.areaWeightedFactorSquare / stats.area - mean * mean))
                  << ", range=[" << stats.minimumFactor << ','
                  << stats.maximumFactor << "]" << std::endl;
    }
}

// 读取面元纹理调制系数，缺少逐面元数据时使用中性倍率。
float reflectanceTextureFactor(const Scene& scene, uint32_t facet)
{
    return facet < scene.reflectanceTextureFactors.size()
        ? scene.reflectanceTextureFactors[facet] : 1.0f;
}

// 作用：饱和水汽压 e_s（hPa），Tetens 型公式 6.107·10^(7.5·T/(237.3+T))，T 为摄氏度。
// 输入：温度 K，内部限幅到单元温度范围 [175, 380] K（2026-11-28 前为 [-80, 80] °C）；saturationVaporPressureSlope 为其对 T 的解析导数
// （hPa K-1，ln10 取精确值，2026-12-08 参数统一，原近似 2.3026）。
float saturationVaporPressure(float temperature)
{
    // 2026-11-28 统一：温度范围取单元温度限幅 [175, 380] K（原 ±80 °C 会把 353 K 以上热表面的 e_s 压低；STREAM、VoxelEB 本来就不限幅）。
    const float celsius = std::clamp(temperature - 273.15f, kSurfaceTemperatureMin - 273.15f, kSurfaceTemperatureMax - 273.15f);
    return 6.107f * std::pow(10.0f, 7.5f * celsius / (237.3f + celsius));
}

// 将开尔文温度转成受限摄氏温度后计算饱和水汽压温度导数。
float saturationVaporPressureSlope(float temperature)
{
    const float celsius = std::clamp(temperature - 273.15f, kSurfaceTemperatureMin - 273.15f, kSurfaceTemperatureMax - 273.15f);
    const float saturation = saturationVaporPressure(temperature);
    return saturation * static_cast<float>(physconst::kLn10) * 7.5f * 237.3f /
        std::pow(237.3f + celsius, 2.0f);
}

// 作用：潜热通量 LE = ρ_air·λ·ε·(e_s(T)-e)/p / r，ε = M_H2O/M_air，单位 W m-2。
// 输入：温度 K、空气密度 kg m-3、气压 hPa（下限 100）、水汽压 hPa、
// 空气动力阻抗 ra 与表面阻抗 rs（s m-1）。λ = (2.501 - 0.002361·T_C)×1e6 J kg-1。
// 2026-12-08 公式统一（规范 §1.15）：允许凝露（负潜热）。原来亏缺截断为 max(0, e_s − e)；现为带符号的 e_s − e，
// 凝露（e ≥ e_s(T)）时绕过气孔/土壤表面阻抗，r = ra（共用库 vapourResistance），否则 r = ra + rs；r 下限 1。
float latentHeatFlux(float temperature,
                     float airDensity,
                     float airPressure,
                     float vaporPressure,
                     float aerodynamicResistance,
                     float surfaceResistance)
{
    const float celsius = temperature - 273.15f;
    const float vaporizationHeat =
        (2.501f - 0.002361f * celsius) * 1.0e6f;
    const float saturation = saturationVaporPressure(temperature);
    const float humidityDeficit = kVaporRatio * (saturation - vaporPressure) /
        std::max(100.0f, airPressure);
    const float resistance = vaporPressure >= saturation ? aerodynamicResistance
        : aerodynamicResistance + std::max(0.0f, surfaceResistance);
    return airDensity * vaporizationHeat * humidityDeficit / std::max(1.0f, resistance);
}

// 作用：latentHeatFlux 对温度的导数（W m-2 K-1），包含饱和水汽压斜率项和 λ 随温度变化项
// （-2361 J kg-1 K-1）；结果下限 0，用于能量残差对温度的斜率（与 latentHeatFlux 同一凝露分支）。
float latentHeatFluxDerivative(float temperature,
                               float airDensity,
                               float airPressure,
                               float vaporPressure,
                               float aerodynamicResistance,
                               float surfaceResistance)
{
    const float celsius = temperature - 273.15f;
    const float saturation = saturationVaporPressure(temperature);
    const float slope = saturationVaporPressureSlope(temperature);
    const float vaporizationHeat =
        (2.501f - 0.002361f * celsius) * 1.0e6f;
    const float humidityDeficit = kVaporRatio * (saturation - vaporPressure) /
        std::max(100.0f, airPressure);
    const float resistance = vaporPressure >= saturation ? aerodynamicResistance
        : aerodynamicResistance + std::max(0.0f, surfaceResistance);
    const float derivative = airDensity / std::max(1.0f, resistance) *
        (-2361.0f * humidityDeficit +
         vaporizationHeat * kVaporRatio * slope /
             std::max(100.0f, airPressure));
    return std::max(0.0f, derivative);
}
using CanopyAerodynamics = facetphysics::Aerodynamics;
using facetphysics::aerodynamics;

// Smaller (design <= 0) or larger root of a*x^2 + b*x + c, cancellation-free.
double quadraticRoot(double a, double b, double c, bool larger)
{
    if (a == 0.0) return b != 0.0 ? -c / b : std::numeric_limits<double>::quiet_NaN();
    const double discriminant = b * b - 4.0 * a * c;
    if (discriminant < -1.0e-12 * (b * b + std::abs(4.0 * a * c))) return std::numeric_limits<double>::quiet_NaN();
    const double radical = std::sqrt(std::max(discriminant, 0.0));
    if (radical == 0.0) return -b / (2.0 * a);
    const double q = -0.5 * (b + (b < 0.0 ? -radical : radical));
    return larger == (b < 0.0) ? q / a : c / q;
}

// 作用：整叶气孔阻抗 rs（s m-1）：Collatz 型 C3/C4 光合 + Ball-Berry 气孔导度，Ci 自洽求解。
// 输入：leaf 生理参数、叶温 K、吸收 PAR 光子通量（µmol m-2 s-1）、水汽压 hPa、气压 hPa、
// 冠层相对深度（限幅 [-1, 0]，用于 vcmax25 随深度衰减）、环境 CO2 ppm、空气密度 kg m-3（导度换算用）。
// 输出：rs，限幅在 [1, 625000] s m-1（625000 为气孔关闭时的上限）。
// Whole-leaf Collatz resistance [s m-1]. A(Ci), Ball-Berry and CO2 diffusion
// must use the SAME Ci, including the nonzero Ball-Berry intercept.
// 2026-12-08 公式统一（规范 §1.13）：气孔导度改为共用库 ballBerrySolve——叶面水汽压 e_s = (gb·ea + gs·ei)/(gb + gs)、
// 叶面 CO2 Cs = Ca − 1.37A/gb 与 gs = g0 + m·A·RH_s/Cs 自洽（对 Ci 二分最多 40 次，容差 1e-6 ppm（共用库常数）；Ci 下限 0.3/0.1·Ca）。
// 原来由调用方给叶面水汽压、Cs = Ca。vaporPressure 现为空气水汽压 ea，saturation 为叶温饱和水汽压 ei，
// boundaryResistance 为叶片整条交换阻抗（s m-1，换成摩尔 gb）。
float leafStomatalResistance(const LeafBiochemistry& leaf, float temperature,
                             float absorbedPar, float vaporPressure, float saturation, float pressure,
                             float relativeDepth, float co2Ppm, float airDensity, float boundaryResistance)
{
    namespace ue = stream::unified;
    // 步骤 1：温度与深度修正的光合参数：vcmax25 随深度指数衰减；qt 为 0.1·(T-298.15)·修正系数，
    // 各酶动力学参数（kc、ko、kpep、vcmax、比选择性、暗呼吸 rd）按 Q10 型因子随温度变化；
    // je 为光限制的电子传输速率；gammaStar 为 C3 的 CO2 补偿点。
    constexpr double closed = 625000.0, o2Permil = 209.0;
    const double tc = temperature;
    const bool c4 = leaf.type > 3.5f;
    const double vcmax25 = leaf.vcmax25 * std::exp(leaf.kV * std::clamp(relativeDepth, -1.0f, 0.0f));
    // Keep the configured temperature-response option unchanged.
    const double ppm2bar = 1.0e-6 * (pressure * 1.0e-3);
    const double cs = co2Ppm * ppm2bar;
    const double o = c4 ? 0.0 : o2Permil * 1.0e-3 * (pressure * 1.0e-3);
    const double qt = 0.1 * (tc - 298.15) * leaf.temperatureCorrection;
    const double th = 1.0 + leaf.temperatureCorrection * std::exp(leaf.tparam[1] * (tc - leaf.tparam[3]));
    const double tl = 1.0 + leaf.temperatureCorrection * std::exp(leaf.tparam[0] * (leaf.tparam[2] - tc));
    const double kc = 350.0e-6 * std::exp(std::log(2.1) * qt);
    const double ko = 450.0e-3 * std::exp(std::log(1.2) * qt);
    const double kpep = vcmax25 / 56.0 * 1.0e6 * std::exp(std::log(1.8) * qt);
    const double vcmax = vcmax25 * std::exp(std::log(2.1) * qt) / (c4 ? th * tl : th) * leaf.stressFactor;
    const double specificity = 2600.0 * std::exp(std::log(0.75) * qt);
    const double rd = leaf.rdParam * vcmax25 * std::exp(std::log(1.8) * qt) /
        (1.0 + std::exp(1.3 * (tc - leaf.tparam[4])));
    const double kd = std::max(0.8738, 0.0301 * (tc - 273.15) + 0.0773);
    const double je = 0.5 * 4.0 / (0.05 + kd + 4.0) * std::max(0.0f, absorbedPar);
    const double gammaStar = 0.5 * o / specificity;
    const double minCiFraction = c4 ? 0.1 : 0.3;
    // 步骤 2：净同化 A(Ci) = 总同化 - rd。C4：vc = vcmax、vs = kpep·Ci、ve = je/6；
    // C3：Rubisco 限制 vc、光限制 ve、产物限制 vs；总同化由两次非直角双曲线（曲率 0.8、0.98）
    // 平滑取最小。无光、无 Ball-Berry 斜率或胁迫因子 <= 0 时总同化为 0。
    const auto assimilation = [&](double ciPpm) {
        const double ci = ciPpm * ppm2bar;
        double vc, ve, vs;
        if (c4) { vc = vcmax; vs = kpep * ci; ve = je / 6.0; }
        else {
            const double michaelis = kc * (1.0 + o / ko);
            vc = michaelis + ci > 0.0 ? vcmax * (ci - gammaStar) / (michaelis + ci) : 0.0;
            vs = vcmax25 / 2.0 * std::exp(std::log(1.8) * qt);
            ve = ci + 2.0 * gammaStar > 0.0 ? je * (ci - gammaStar) / (ci + 2.0 * gammaStar) / 5.0 : 0.0;
        }
        const double v = quadraticRoot(0.8, -(vc + ve), vc * ve, vc < 0.0);
        double ag = quadraticRoot(0.98, -(v + vs), v * vs, false);
        if (absorbedPar <= 0.0f || !(leaf.ballBerrySlope > 0.0f) || leaf.stressFactor <= 0.0f) ag = 0.0;
        return ag - rd;
    };
    // 步骤 3：Ball–Berry 自洽求解（共用库）。
    (void)cs;
    ue::BallBerryParams<double> params;
    params.ca = co2Ppm;
    params.gb = ue::velocityToMolar(1.0 / std::max(1.0e-3f, boundaryResistance), static_cast<double>(airDensity));
    params.ea = std::max(0.0f, vaporPressure);
    params.ei = saturation;
    params.g0 = std::max(0.0f, leaf.ballBerry0);
    params.slope = std::max(0.0f, leaf.ballBerrySlope);
    params.ciMinFraction = minCiFraction;
    const double molarConductance = co2Ppm > 0.0f ? ue::ballBerrySolve(assimilation, params).gs : params.g0;
    // 步骤 4：摩尔导度 → 速度导度：g[m s-1] = g[mol m-2 s-1] / n_air，n_air = ρ_air / M_air 为空气摩尔浓度；
    // 阻抗取倒数并限幅；导度非正时按关闭处理。
    // 2026-11-28 stream-engine / STREAM 统一：原为 R·T/P（干空气理想气体，R = 8.314），改为与 STREAM、
    // FacetEB Farquhar、VoxelEB 相同的 ρ_air/M_air（ρ_air 为节点湿空气密度）。
    const double conductance = molarConductance * (physconst::kMolarMassAir * 1.0e-3) / airDensity;
    return conductance > 0.0
        ? static_cast<float>(std::clamp(1.0 / conductance, 1.0, closed)) : static_cast<float>(closed);
}

// 作用：土壤储热系数 = 2·sqrt(c·ρ·k)/sqrt(π·dTime)，单位 W m-2 K-1，其中 sqrt(c·ρ·k) 为热惯量；
// dTime 为时间步长（s，下限 1 s）；该系数作为地表温度响应斜率写入 CPU 的 storageSlope 和 GPU 输入槽 7。
float soilStorageCoefficient(const SurfaceParameters& surface, float dTime)
{
    const float thermalInertia = std::sqrt(std::max(
        0.0f, surface.specificHeat * surface.density *
                  surface.thermalConductivity));
    return 2.0f * thermalInertia /
        std::sqrt(kPi * std::max(1.0f, dTime));
}

// Soil method 1 history older than the explicit nodes (control.soilInertiaHistory
// = "full"), the double-precision twin of soilMemoryMode in shader/functions.glsl:
// tau^-1/2 = pi^-1/2 int s^-1/2 e^(-s tau) ds as a trapezoid sum over
// kSoilMemoryModes rates, geometric from 1/(10 years) to 30/(nodes dt), half
// weights at both ends, the part below s_min lumped into the slowest mode.
// Mode j keeps S_j = sum_{k > nodes} dT_k exp(-s_j (k - nodes - 1) dt) and is
// updated S_j <- decay_j S_j + (T_{n-7} - T_{n-8}); weight_j S_j adds to the
// normalised sum sum_k dT_k (sqrt(k) - sqrt(k-1)) of the flux evaluation.
constexpr size_t kSoilMemoryModes = 12U;
struct SoilMemoryModes {
    std::array<double, kSoilMemoryModes> weight{};
    std::array<double, kSoilMemoryModes> decay{};
};
// 根据时间步长和显式历史节点数构造远期土壤储热模态。
SoilMemoryModes soilMemoryModes(float dTime, size_t explicitNodes)
{
    SoilMemoryModes modes;
    const double dt = std::max(1.0, static_cast<double>(dTime));
    const double logMin = -std::log(3.15e8);
    const double logMax = std::log(30.0 / (static_cast<double>(explicitNodes) * dt));
    const double h = (logMax - logMin) / static_cast<double>(kSoilMemoryModes - 1U);
    for (size_t j = 0; j < kSoilMemoryModes; ++j) {
        const double s = std::exp(logMin + h * static_cast<double>(j));
        const double coefficient = j == 0 ? 0.5 * h + 2.0 : (j == kSoilMemoryModes - 1U ? 0.5 * h : h);
        const double x = s * dt;
        modes.decay[j] = std::exp(-x);
        modes.weight[j] = coefficient * 0.5 / std::sqrt(kPi * s) * -std::expm1(-x) *
            std::exp(-static_cast<double>(explicitNodes) * x) / std::sqrt(dt);
    }
    return modes;
}

// 作用：把材质的逐波段值压成一个宽带短波值（材质没有 1 nm 的 energy* 数据时的回退）。
// 1 个值直接使用；2 个值视为可见光/近红外两个宽带，权重 0.43/0.57；3 个以上假设在
// 400–2400 nm 等距，以 5778 K 黑体（近似太阳光谱）为权重做加权平均；非有限值跳过或取 fallback。
float shortwaveWeightedBandValue(
    const std::vector<float>& values, float fallback)
{
    if (values.empty()) {
        return fallback;
    }
    if (values.size() == 1U) {
        return std::isfinite(values.front()) ? values.front() : fallback;
    }
    // Two-value materials represent visible and NIR/SWIR broad bands.
    if (values.size() == 2U) {
        const float visible = std::isfinite(values[0]) ? values[0] : fallback;
        const float infrared = std::isfinite(values[1]) ? values[1] : visible;
        return 0.43f * visible + 0.57f * infrared;
    }

    double weightedValue = 0.0;
    double weightSum = 0.0;
    // DEFERRED[中] 物理: 这里假设 values 在 400–2400 nm 上等距分布，但传入的 surface.reflectance 是按传感器 controlBand 波长解析的（可能只有几个任意波段），把波段序号映射为 400+2000*i/(n-1) nm 会给出错误的太阳光谱加权宽带反射率；建议：传入真实波长数组按其插值加权，或始终使用 energyReflectance（1 nm 网格）。
    for (size_t band = 0; band < values.size(); ++band) {
        if (!std::isfinite(values[band])) {
            continue;
        }
        const float wavelength = 400.0f + 2000.0f *
            static_cast<float>(band) /
            static_cast<float>(values.size() - 1U);
        const double weight = std::max(
            0.0f, planckRadiance(wavelength, 5778.0f));
        weightedValue += weight * static_cast<double>(values[band]);
        weightSum += weight;
    }
    return weightSum > 0.0
        ? static_cast<float>(weightedValue / weightSum)
        : fallback;
}

// 模块：FacetEB 一个短波能量窗口（1 nm 样本区间 [firstSample, lastSample]，spectralWeight
// 为窗口内太阳光谱权重）的面元光学参数。
// 输入：每侧受光比例 sunlit、法向直射辐照 directNormalIrradiance 与水平散射 diffuseIrradiance
// （W m-2）。输出：每侧 reflectance / transmittance / directIrradiance。
// 说明：窗口平均 ρ、τ 只与材质有关，先按材质算一次；反射率乘纹理因子并限幅，τ <= 1-ρ；
// 背景面元用 backgroundHapkeEnergyReflectance 保证半球能量守恒，物体面元不用 Hapke。
std::vector<facetvk::SurfaceOptics> makeEnergyShortwaveOptics(
    const Scene& scene,
    const std::vector<float>& sunlit,
    float directNormalIrradiance,
    float diffuseIrradiance,
    size_t firstSample,
    size_t lastSample,
    const std::vector<float>& spectralWeight)
{
    const facetvk::Direction direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    std::vector<facetvk::SurfaceOptics> optics(scene.facetCount() * 2U);
    // 步骤 1：按材质预计算窗口平均 ρ/τ：有 energyReflectance 时按太阳权重做梯形平均，
    // 否则回退到 shortwaveWeightedBandValue；末尾一项存放回退材质。
    // Window-mean reflectance/transmittance depend only on the material (and
    // the leaf/ground fallback), not on the facet: evaluate the ~100-sample
    // window integral once per material instead of twice per facet.
    const auto windowOptics = [&](const SurfaceParameters& surface, bool leaf) {
        const float meanReflectance =
            surface.energyReflectance.empty()
                ? shortwaveWeightedBandValue(
                    surface.reflectance, leaf ? 0.10f : 0.20f)
                : windowBandValue(
                    surface.energyReflectance, firstSample, lastSample,
                    spectralWeight, leaf ? 0.10f : 0.20f);
        const float meanTransmittance =
            surface.energyTransmittance.empty()
                ? shortwaveWeightedBandValue(
                    surface.transmittance, leaf ? 0.05f : 0.0f)
                : windowBandValue(
                    surface.energyTransmittance, firstSample, lastSample,
                    spectralWeight, leaf ? 0.05f : 0.0f);
        return std::array<float, 2>{meanReflectance, meanTransmittance};
    };
    const size_t materialCount = scene.materials.size();
    // [material][leaf] ; index materialCount holds the fallback surfaces.
    std::vector<std::array<std::array<float, 2>, 2>> materialWindow(materialCount + 1U);
    for (size_t material = 0; material < materialCount; ++material)
        for (int leaf = 0; leaf < 2; ++leaf)
            materialWindow[material][leaf] = windowOptics(scene.materials[material], leaf != 0);
    // Same fallbacks as surfaceForFacet(): default object surface, and the
    // ground fallback returned for an out-of-range non-leaf facet index.
    materialWindow[materialCount][1] = windowOptics(SurfaceParameters{}, true);
    materialWindow[materialCount][0] = windowOptics(
        surfaceForFacet(scene, std::numeric_limits<uint32_t>::max()), false);
    // 步骤 2：并行逐面元：取材质窗口值 → 乘纹理因子 → 逐侧计算直射辐照与反射率/透射率。
    parallelRanges(scene.facetCount(), 4096U, [&](size_t begin, size_t end) {
    for (uint32_t facet = static_cast<uint32_t>(begin); facet < end; ++facet) {
        const bool leaf = facet < scene.leafFacetCount;
        const uint32_t materialIndex =
            facet < scene.materialIndices.size()
            ? scene.materialIndices[facet]
            : std::numeric_limits<uint32_t>::max();
        const auto& window = materialIndex < materialCount
            ? materialWindow[materialIndex][leaf ? 1 : 0]
            : materialWindow[materialCount][leaf ? 1 : 0];
        const float meanReflectance = window[0];
        const float reflectance = std::clamp(
            meanReflectance * reflectanceTextureFactor(scene, facet),
            0.0f, 1.0f);
        const float transmittance = std::clamp(
            window[1], 0.0f, 1.0f - reflectance);
        const facetvk::Vertex& vertex = scene.vertices[facet * 3U];
        const Vec3 normal{
            vertex.normal[0], vertex.normal[1], vertex.normal[2]};
        for (uint32_t localSide = 0; localSide < 2U; ++localSide) {
            const uint32_t side = facet * 2U + localSide;
            const float sign = localSide == 0U ? 1.0f : -1.0f;
            const Vec3 sideNormal = multiply(normal, sign);
            const float cosIncidence = dot(sideNormal, sun);
            const float directIrradiance =
                std::clamp(sunlit[side], 0.0f, 1.0f) *
                std::max(0.0f, cosIncidence) * directNormalIrradiance;
            // The radiosity solve is hemispherical: the background uses its
            // directional-hemispherical (beam) and bihemispherical (sky)
            // albedo, not the directional factor of one viewing direction.
            const float sideReflectance = leaf ? reflectance :
                backgroundHapkeEnergyReflectance(
                    reflectance, std::max(cosIncidence, 0.0f),
                    directIrradiance, diffuseIrradiance,
                    scene.backgroundAngularStrength);
            optics[side].reflectance = sideReflectance;
            optics[side].transmittance = std::min(
                transmittance, 1.0f - sideReflectance);
            optics[side].directIrradiance = directIrradiance;
        }
    }
    });
    return optics;
}

// 作用：FacetEB 长波（热红外宽带）面元光学参数。ρ = tirReflectance、τ = tirTransmittance，
// 半球发射率 ε = 1-ρ-τ（背景 Hapke 方向发射率只用于图像，不改变这里的 ε）。
// emission = ε·σ·[f·T_sunlit⁴ + (1-f)·T_shaded⁴]，f 为受光比例，温度限幅 [1, 1000] K。
// 输入：受光/阴影两个状态的逐侧温度 stateTemperature（K）与受光比例 sunlitPart。
std::vector<facetvk::SurfaceOptics> makeEnergyLongwaveOptics(
    const Scene& scene,
    const std::array<std::vector<float>, 2>& stateTemperature,
    const std::vector<float>& sunlitPart)
{
    std::vector<facetvk::SurfaceOptics> optics(scene.facetCount() * 2U);
    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
        const SurfaceParameters& surface = surfaceForFacet(scene, facet);
        const float reflectance =
            std::clamp(surface.tirReflectance, 0.0f, 1.0f);
        const float transmittance = std::clamp(
            surface.tirTransmittance, 0.0f, 1.0f - reflectance);
        const float emissivity =
            std::max(0.0f, 1.0f - reflectance - transmittance);
        for (uint32_t localSide = 0; localSide < 2U; ++localSide) {
            const uint32_t side = facet * 2U + localSide;
            // Energy exchange is hemispherical. As for the shortwave albedo,
            // the Lambert value is kept as the hemispherical emissivity; the
            // Hapke directional emissivity (normalized at nadir) only shapes
            // image products. Previously sloped ground used its zenith-view
            // directional value here.
            const float sideEmissivity = emissivity;
            optics[side].reflectance = std::clamp(
                1.0f - transmittance - sideEmissivity, 0.0f, 1.0f);
            optics[side].transmittance = transmittance;
            const auto blackbody = [&](int state) {
                return kStefanBoltzmann * std::pow(
                    std::clamp(stateTemperature[state][side], 1.0f, 1000.0f), 4.0f);
            };
            optics[side].emission = sideEmissivity *
                (sunlitPart[side] * blackbody(0) + (1.0f - sunlitPart[side]) * blackbody(1));
        }
    }
    return optics;
}

// 作用：把短波与长波两次辐射求解的辐射度逐侧相加，得到总辐射度；迭代次数与 maxDelta
// 取两者较大值；清空 incident 缓存（它只对应未混合的解）。两者尺寸不一致时抛异常。
facetvk::SolveResult combineRadiativeSolutions(
    const facetvk::SolveResult& shortwave,
    const facetvk::SolveResult& longwave)
{
    if (shortwave.radiosity.size() != longwave.radiosity.size()) {
        throw std::runtime_error(
            "Shortwave and longwave radiosity size mismatch");
    }
    facetvk::SolveResult combined = longwave;
    combined.incident.clear(); // The cached field belongs to the unmixed solve.
    for (size_t side = 0; side < combined.radiosity.size(); ++side) {
        combined.radiosity[side] += shortwave.radiosity[side];
    }
    combined.iterations = std::max(
        shortwave.iterations, longwave.iterations);
    combined.maxDelta = std::max(
        shortwave.maxDelta, longwave.maxDelta);
    return combined;
}

// 模块：FacetRT 第 band 个波段的面元光学参数（反射、透射、发射、直射辐照）。
// 波长 > 2500 nm 视为热红外：ρ/τ 取 tir*，发射 = ε·Planck(T)，按受光比例在材质的
// sunlitTemperature / shadedTemperature（K）之间混合，并反射 2.5–6 um 的太阳光；
// 否则为光学波段：ρ/τ 取逐波段值（ρ 乘纹理因子），directIrradiance = 受光 × cos × 波段法向直射。
// 输出：每侧 SurfaceOptics；可选输出 stateEmission（受光点/阴影点发射）与 image（图像反射）。
// stateEmission (optional): per side, the emission of a sunlit and of a shaded
// point of that facet, for the sunlit/shaded image states.
std::vector<facetvk::SurfaceOptics> makeSpectralOptics(
    const Scene& scene,
    const std::vector<float>& sunlit,
    const FacetRTParameters& parameters,
    size_t band,
    std::vector<std::array<float, 2>>* stateEmission = nullptr,
    std::vector<ImageReflection>* image = nullptr)
{
    const float wavelength = parameters.wavelengths[band];
    const bool thermal = wavelength > 2500.0f;
    const facetvk::Direction direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    // Thermal bands below 6 um also reflect the absolute solar beam (radiance
    // units, see facetRtThermalSolar); 0 elsewhere.
    const float thermalBeam = thermal ? facetRtThermalSolar(scene, wavelength)[0] : 0.0f;
    const bool hapke = scene.backgroundAngularStrength > 0.0f;
    std::vector<facetvk::SurfaceOptics> optics(scene.facetCount() * 2U);
    if (stateEmission) stateEmission->assign(optics.size(), {0.0f, 0.0f});
    if (image) image->assign(optics.size(), ImageReflection{});
    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
        const bool object = facet < scene.leafFacetCount;
        // A thin facet has one temperature: it is sunlit when either face is.
        const float facetIlluminated = std::clamp(
            sunlit[facet * 2U] + sunlit[facet * 2U + 1U], 0.0f, 1.0f);
        const uint32_t materialIndex =
            facet < scene.materialIndices.size()
            ? scene.materialIndices[facet] : std::numeric_limits<uint32_t>::max();
        const SurfaceParameters& surface =
            materialIndex < scene.materials.size()
            ? scene.materials[materialIndex]
            : (object ? parameters.object : parameters.ground);
        const facetvk::Vertex& vertex = scene.vertices[facet * 3U];
        const Vec3 normal{vertex.normal[0], vertex.normal[1], vertex.normal[2]};
        for (uint32_t localSide = 0; localSide < 2U; ++localSide) {
            const uint32_t side = facet * 2U + localSide;
            const float meanReflectance = thermal
                ? surface.tirReflectance
                : bandValue(surface.reflectance, band,
                            object ? 0.10f : 0.20f);
            float reflectance = std::clamp(
                meanReflectance * (thermal
                    ? 1.0f : reflectanceTextureFactor(scene, facet)),
                0.0f, 1.0f);
            const float transmittance = std::clamp(
                thermal ? surface.tirTransmittance
                        : bandValue(surface.transmittance, band, object ? 0.05f : 0.0f),
                0.0f, 1.0f - reflectance);
            const float sign = localSide == 0U ? 1.0f : -1.0f;
            const Vec3 sideNormal = multiply(normal, sign);
            float emissivity = std::max(0.0f, 1.0f - reflectance - transmittance);
            // Hapke on: the solve keeps the hemispherical (Lambert) emissivity
            // and the conserving albedos; the zenith-view shape only enters the
            // image states (imageEmissivity, ImageReflection).
            float imageEmissivity = emissivity;
            float beamReflectance = -1.0f;
            ImageReflection sideImage;
            // 背景（非物体）面元的 Hapke 处理，四种情形：
            //   1. Hapke + 热红外：求解保持 Lambert 半球发射率，图像用按半球均值归一的方向发射率；
            //   2. Hapke + 光学：漫射用 base，光束用方向-半球反照率 beamReflectance，图像用 BRF；
            //   3、4. Hapke 关闭（strength = 0）：旧公式，数值上等于 Lambert 值，保留以与旧结果一致。
            if (!object && hapke && thermal) {
                reflectance = std::clamp(
                    1.0f - transmittance - emissivity, 0.0f, 1.0f);
                imageEmissivity = infraredHapkeImageEmissivity(
                    emissivity, std::abs(sideNormal[1]),
                    scene.backgroundAngularStrength);
                sideImage.beam = std::clamp(
                    1.0f - transmittance - imageEmissivity, 0.0f, 1.0f);
                sideImage.diffuseScale = reflectance > 0.0f
                    ? sideImage.beam / reflectance : 1.0f;
            } else if (!object && hapke) {
                const BackgroundViewGeometry geometry = backgroundViewGeometry(normal, sun);
                const BackgroundHapkeOptics h = backgroundHapkeSpectral(
                    reflectance, geometry.mu0, geometry.mu, geometry.phase,
                    scene.backgroundAngularStrength);
                reflectance = h.diffuse;
                beamReflectance = h.beam;
                sideImage.beam = h.imageBeam;
                sideImage.diffuseScale = h.diffuse > 0.0f
                    ? h.imageDiffuse / h.diffuse : 1.0f;
            } else if (!object && thermal) {
                emissivity = infraredHapkeEmissivity(
                    emissivity, std::abs(sideNormal[1]),
                    scene.backgroundAngularStrength);
                imageEmissivity = emissivity;
                reflectance = std::clamp(
                    1.0f - transmittance - emissivity, 0.0f, 1.0f);
            } else if (!object) {
                reflectance = backgroundHapkeReflectance(
                    reflectance, sun, kImageViewDirection, sideNormal,
                    scene.backgroundAngularStrength);
            }
            if (image) (*image)[side] = sideImage;
            optics[side].reflectance = reflectance;
            optics[side].transmittance = std::min(
                transmittance, 1.0f - reflectance);
            if (thermal) {
                // 热红外：发射 = ε·B(λ, T)，按 facetIlluminated 混合受光/阴影温度；stateEmission 另存
                // 受光点与阴影点各自的图像发射；directIrradiance 为反射的太阳光（辐亮度单位）。
                const float sunlitBlackbody = planckRadiance(wavelength, surface.sunlitTemperature);
                const float shadedBlackbody = planckRadiance(wavelength, surface.shadedTemperature);
                const float sunlitEmission = emissivity * sunlitBlackbody;
                const float shadedEmission = emissivity * shadedBlackbody;
                optics[side].emission = facetIlluminated * sunlitEmission +
                    (1.0f - facetIlluminated) * shadedEmission;
                optics[side].directIrradiance =
                    sunlit[side] * std::max(0.0f, dot(sideNormal, sun)) * thermalBeam;
                if (stateEmission) (*stateEmission)[side] = {
                    imageEmissivity * sunlitBlackbody, imageEmissivity * shadedBlackbody};
            } else {
                optics[side].directIrradiance =
                    sunlit[side] * std::max(0.0f, dot(sideNormal, sun)) *
                    bandBeamIrradiance(scene, parameters, band);
                // Beam reflected with its own albedo: the solve adds
                // (beam - diffuse) * E as a source term (optical emission is
                // otherwise 0; spectral diffuse baselines remove it).
                if (beamReflectance >= 0.0f)
                    optics[side].emission =
                        (beamReflectance - reflectance) * optics[side].directIrradiance;
            }
        }
    }
    return optics;
}

// Splits the solved, facet-averaged radiosity of each side into the radiance of
// a sunlit point and of a shaded point. The solve used the facet's mean direct
// irradiance and mean emission; removing both leaves the diffuse and multiple
// scattering part shared by every point of the side. A sunlit point receives
// the full beam on the sun-facing side (reflected there, transmitted to the
// other side) and emits at the sunlit temperature on both sides.
// Output per facet: front lit, front shaded, back lit, back shaded.
void appendSurfaceStates(const Scene& scene,
                         const std::vector<facetvk::SurfaceOptics>& optics,
                         const std::vector<std::array<float, 2>>& stateEmission,
                         const std::vector<float>& radiosity,
                         float beamIrradiance,
                         float outputScale,
                         bool clampUnit,
                         std::vector<float>& states,
                         const std::vector<ImageReflection>* image = nullptr)
{
    const facetvk::Direction direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    const auto finish = [&](float value) {
        // Apparent reflectance above 1 is physical on sun-facing facets; the
        // historical clampUnit flag no longer caps it (GPU spectral.comp
        // finish() matches). Only negative values are removed.
        (void)clampUnit;
        return std::max(0.0f, value * outputScale);
    };
    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
        const facetvk::Vertex& vertex = scene.vertices[facet * 3U];
        const Vec3 normal{vertex.normal[0], vertex.normal[1], vertex.normal[2]};
        const float frontDirect = std::max(0.0f, dot(normal, sun)) * beamIrradiance;
        const float backDirect = std::max(0.0f, -dot(normal, sun)) * beamIrradiance;
        for (uint32_t localSide = 0; localSide < 2U; ++localSide) {
            const uint32_t side = facet * 2U + localSide;
            const uint32_t opposite = facet * 2U + (1U - localSide);
            const facetvk::SurfaceOptics& surface = optics[side];
            // shared：辐射度中扣除本侧直射反射、对侧直射透射与发射后剩下的漫射 + 多次散射部分，
            // 受光点与阴影点共用。
            const float shared = radiosity[side]
                - surface.reflectance * surface.directIrradiance
                - surface.transmittance * optics[opposite].directIrradiance
                - surface.emission;
            const float ownDirect = localSide == 0U ? frontDirect : backDirect;
            const float otherDirect = localSide == 0U ? backDirect : frontDirect;
            if (image && (*image)[side].beam >= 0.0f) {
                // Hapke background: the image sees the zenith-view reflection
                // of the solved diffuse field and of the beam (spectral.comp).
                const ImageReflection& view = (*image)[side];
                const float diffuse = shared * view.diffuseScale;
                const float lit = diffuse + view.beam * ownDirect
                    + surface.transmittance * otherDirect + stateEmission[side][0];
                const float shaded = diffuse + stateEmission[side][1];
                states.push_back(finish(lit));
                states.push_back(finish(shaded));
                continue;
            }
            const float lit = shared + surface.reflectance * ownDirect
                + surface.transmittance * otherDirect + stateEmission[side][0];
            const float shaded = shared + stateEmission[side][1];
            states.push_back(finish(lit));
            states.push_back(finish(shaded));
        }
    }
}

// DEFERRED[中] Bug: 波长单位推断规则不一致：此处 >2.5 视为 nm，planckRadiance 却把 <=50 视为 µm，makeSpectralOptics/prepareGpuSpectral 又用 wavelength>2500 判断热红外；若用户以 µm 给出热红外波段（如 10.5），这里会被当成 10.5 nm 的光学波段，GPU 光谱路径与 CPU 审计路径的判定也互不一致；建议：在解析 controlBand 时统一换算为 nm 一次，并删除各处的启发式判断。
bool isOpticalWavelength(float wavelength)
{
    const float wavelengthNanometers = wavelength <= 2.5f
        ? wavelength * 1000.0f : wavelength;
    return wavelengthNanometers <= 2500.0f;
}

// 作用：把 FacetRT 逐波段谱段求解所需的数据一次性上传到 GPU（model.beginSpectral）。
// 输入：场景、每侧受光比例 sunlit、波段参数 parameters；副作用：GPU 端保存面元记录与材质谱表。
// 说明：材质数 = scene.materials + 2（末尾两个为默认物体 / 默认地面回退材质）。
// 数据布局与 shader/spectral.comp 对应，修改时需同步。
void prepareGpuSpectral(facetvk::FacetrtVulkan& model, const Scene& scene, const std::vector<float>& sunlit,
                        const FacetRTParameters& parameters)
{
    const auto direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    const uint32_t materials = static_cast<uint32_t>(scene.materials.size()) + 2U;
    // 步骤 1：每个面元 12 个 float：[0..2] 原始法向，[3] 反射率纹理因子，[4] 材质索引，
    // [5] 是否物体面元，[6..7] 两侧受光比例，[8] 太阳入射余弦 mu0，[9] 反向散射峰因子
    // 1/(1+tan(g/2)/0.1)（与 facetHapkeKernel 同参数），[10] |法向 y|，[11] 天顶视线余弦 mu。
    std::vector<float> facets(size_t(scene.facetCount()) * 12U);
    for (uint32_t f = 0; f < scene.facetCount(); ++f) {
        float* p = facets.data() + size_t(f) * 12U;
        const auto& v = scene.vertices[f * 3U];
        const Vec3 rawNormal{v.normal[0], v.normal[1], v.normal[2]};
        const Vec3 normal = normalized(rawNormal);
        Vec3 incoming = normalized(sun);
        if (dot(incoming, normal) < 0) incoming = multiply(incoming, -1.0f);
        p[0] = rawNormal[0]; p[1] = rawNormal[1]; p[2] = rawNormal[2];
        p[3] = reflectanceTextureFactor(scene, f);
        const bool object = f < scene.leafFacetCount;
        p[4] = float(f < scene.materialIndices.size() && scene.materialIndices[f] < scene.materials.size()
            ? scene.materialIndices[f] : materials - (object ? 2U : 1U));
        p[5] = object ? 1.0f : 0.0f;
        p[6] = sunlit[2U * f]; p[7] = sunlit[2U * f + 1U];
        p[8] = std::max(dot(normal, incoming), 1.0e-4f);
        // Image view direction (zenith) folded into this facet's hemisphere,
        // exactly as backgroundHapkeReflectance does on the CPU path. Flipping
        // both directions for the back side leaves mu and the phase unchanged.
        Vec3 outgoing = kImageViewDirection;
        if (dot(outgoing, normal) < 0) outgoing = multiply(outgoing, -1.0f);
        const float phase = std::acos(std::clamp(dot(incoming, outgoing), -1.0f, 1.0f));
        p[9] = 1.0f / (1.0f + std::tan(0.5f * phase) / 0.1f);
        p[10] = std::abs(rawNormal[1]);
        p[11] = std::max(dot(normal, outgoing), 1.0e-4f);
    }
    // Hapke background: the albedo tables follow the facet records (see
    // HapkeAlbedoTable::append and spectral.comp); not built otherwise.
    if (scene.backgroundAngularStrength > 0.0f) hapkeAlbedoTable().append(facets);
    // 步骤 2：逐波段 × 材质预计算 4 个值：ρ、τ、受光温度 Planck 辐亮度、阴影温度 Planck 辐亮度
    // （热红外波段 > 2500 nm 才有后两项），然后调用 beginSpectral 上传。
    // Spectral tables and blackbody radiance are material properties: evaluate
    // once per material/band instead of repeating expm1 for every oriented side.
    std::vector<float> materialBands(parameters.wavelengths.size() * materials * 4U);
    for (size_t b = 0; b < parameters.wavelengths.size(); ++b) {
        const float wavelength = parameters.wavelengths[b];
        const bool thermal = wavelength > 2500.0f;
        for (uint32_t m = 0; m < materials; ++m) {
            const bool object = m != materials - 1U;
            const SurfaceParameters& surface = m < scene.materials.size() ? scene.materials[m]
                : object ? parameters.object : parameters.ground;
            float* p = materialBands.data() + (b * materials + m) * 4U;
            p[0] = thermal ? surface.tirReflectance : bandValue(surface.reflectance, b, object ? 0.10f : 0.20f);
            p[1] = thermal ? surface.tirTransmittance : bandValue(surface.transmittance, b, object ? 0.05f : 0.0f);
            p[2] = thermal ? planckRadiance(wavelength, surface.sunlitTemperature) : 0.0f;
            p[3] = thermal ? planckRadiance(wavelength, surface.shadedTemperature) : 0.0f;
        }
    }
    model.beginSpectral(facets, materialBands, static_cast<uint32_t>(parameters.wavelengths.size()), materials,
                        direction, scene.backgroundAngularStrength,
                        bandBeamIrradiance(scene, parameters, 0));
}

// 作用：FacetEB 逐波段图像（光学与热红外）的面元光学参数，构造方式与 makeSpectralOptics
// 相同，区别是温度来自 stateTemperature（逐侧受光/阴影两个状态，K，限幅 [1, 2000]），
// 波段类型用 isOpticalWavelength 判断，directIrradiance 用传入的 directNormalIrradiance
// （光学波段为归一光束，热红外为 2.5–6 um 太阳光辐亮度，其余为 0）。
// 输出：每侧 SurfaceOptics；stateEmission 为受光/阴影点的图像发射；image 为 Hapke 背景的图像反射。
std::vector<facetvk::SurfaceOptics> makeStateSpectralOptics(
    const Scene& scene,
    const std::vector<float>& sunlit,
    const FacetRTParameters& parameters,
    size_t band,
    const std::array<std::vector<float>, 2>& stateTemperature,
    const std::vector<float>& sunlitPart,
    float directNormalIrradiance,
    std::vector<std::array<float, 2>>& stateEmission,
    std::vector<ImageReflection>* image = nullptr)
{
    const float wavelength = parameters.wavelengths[band];
    const bool optical = isOpticalWavelength(wavelength);
    const facetvk::Direction direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    const bool hapke = scene.backgroundAngularStrength > 0.0f;
    std::vector<facetvk::SurfaceOptics> optics(scene.facetCount() * 2U);
    stateEmission.assign(optics.size(), {0.0f, 0.0f});
    if (image) image->assign(optics.size(), ImageReflection{});
    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
        const bool object = facet < scene.leafFacetCount;
        const SurfaceParameters& surface = surfaceForFacet(scene, facet);
        const facetvk::Vertex& vertex = scene.vertices[facet * 3U];
        const Vec3 normal{vertex.normal[0], vertex.normal[1], vertex.normal[2]};
        for (uint32_t localSide = 0; localSide < 2U; ++localSide) {
            const uint32_t side = facet * 2U + localSide;
            const float meanReflectance = optical
                ? bandValue(surface.reflectance, band,
                            object ? 0.10f : 0.20f)
                : surface.tirReflectance;
            float reflectance = std::clamp(
                meanReflectance * (optical
                    ? reflectanceTextureFactor(scene, facet) : 1.0f),
                0.0f, 1.0f);
            const float transmittance = std::clamp(
                optical
                    ? bandValue(surface.transmittance, band,
                                object ? 0.05f : 0.0f)
                    : surface.tirTransmittance,
                0.0f, 1.0f - reflectance);
            const float sign = localSide == 0U ? 1.0f : -1.0f;
            const Vec3 sideNormal = multiply(normal, sign);
            float emissivity = std::max(0.0f, 1.0f - reflectance - transmittance);
            // Hapke on: same split as makeSpectralOptics (conserving solve,
            // zenith-view shape only in the image states).
            float imageEmissivity = emissivity;
            float beamReflectance = -1.0f;
            ImageReflection sideImage;
            if (!object && hapke && optical) {
                const BackgroundViewGeometry geometry = backgroundViewGeometry(normal, sun);
                const BackgroundHapkeOptics h = backgroundHapkeSpectral(
                    reflectance, geometry.mu0, geometry.mu, geometry.phase,
                    scene.backgroundAngularStrength);
                reflectance = h.diffuse;
                beamReflectance = h.beam;
                sideImage.beam = h.imageBeam;
                sideImage.diffuseScale = h.diffuse > 0.0f
                    ? h.imageDiffuse / h.diffuse : 1.0f;
            } else if (!object && hapke) {
                reflectance = std::clamp(
                    1.0f - transmittance - emissivity, 0.0f, 1.0f);
                imageEmissivity = infraredHapkeImageEmissivity(
                    emissivity, std::abs(sideNormal[1]),
                    scene.backgroundAngularStrength);
                sideImage.beam = std::clamp(
                    1.0f - transmittance - imageEmissivity, 0.0f, 1.0f);
                sideImage.diffuseScale = reflectance > 0.0f
                    ? sideImage.beam / reflectance : 1.0f;
            } else if (!object && optical) {
                reflectance = backgroundHapkeReflectance(
                    reflectance, sun, kImageViewDirection, sideNormal,
                    scene.backgroundAngularStrength);
            } else if (!object) {
                emissivity = infraredHapkeEmissivity(
                    emissivity, std::abs(sideNormal[1]),
                    scene.backgroundAngularStrength);
                imageEmissivity = emissivity;
                reflectance = std::clamp(
                    1.0f - transmittance - emissivity, 0.0f, 1.0f);
            }
            if (image) (*image)[side] = sideImage;
            optics[side].reflectance = reflectance;
            optics[side].transmittance = std::min(
                transmittance, 1.0f - reflectance);
            // Optical bands: the normalized-to-W m-2 nm-1 beam; thermal bands:
            // the 2.5-6 um solar beam in radiance units (0 elsewhere).
            optics[side].directIrradiance =
                std::clamp(sunlit[side], 0.0f, 1.0f) *
                std::max(0.0f, dot(sideNormal, sun)) *
                directNormalIrradiance;
            if (optical && beamReflectance >= 0.0f) {
                optics[side].emission =
                    (beamReflectance - reflectance) * optics[side].directIrradiance;
            }
            if (!optical) {
                const auto blackbody = [&](int state) {
                    return planckRadiance(
                        wavelength,
                        std::clamp(stateTemperature[state][side], 1.0f, 2000.0f));
                };
                const float sunlitBlackbody = blackbody(0), shadedBlackbody = blackbody(1);
                optics[side].emission = sunlitPart[side] * (emissivity * sunlitBlackbody) +
                    (1.0f - sunlitPart[side]) * (emissivity * shadedBlackbody);
                stateEmission[side] = {imageEmissivity * sunlitBlackbody,
                                       imageEmissivity * shadedBlackbody};
            }
        }
    }
    return optics;
}

// 投影后顶点：x、y 为像素坐标（浮点），depth 为归一化深度 [0,1]（0 为离观察点最近）。
struct ProjectedVertex {
    float x{};
    float y{};
    float depth{};
};

// A-buffer 片元：depth 同上；cameraSide 为面元朝向观察点的那一侧的 side 索引；
// central 表示来自中心块（false 为周期副本，只遮挡和发射，不作接收者）。
struct Fragment {
    float depth{};
    uint32_t cameraSide{};
    // Periodic replicas occlude and emit but are never receivers.
    bool central{true};
};

// 模块：保留的 CPU 光栅化器（GPU 后端之外的参考/回退实现）。
// 对一个方向做正交投影：每个三角形（含周期副本）按像素光栅化，把片元写入该像素的定长列表
// （A-buffer，层由原子计数分配）；超出 layers 的片元只计入溢出数，由调用方加深层数后重来
// （见 growCpuRasterLayers）。深度按包含全部周期副本的包围球归一，x/y 开窗只含中心块。
class CpuRasterizer {
public:
    // 构造：分配每像素计数器与片元数组；计算两个包围球：m_center / m_radius 含全部周期副本
    // （用于深度归一），m_windowCenter / m_windowRadius 只含中心块（用于 x/y 开窗）；
    // 半径放大 1.001 倍并设下限，避免边缘面元落到窗口外。
    CpuRasterizer(const Scene& scene, uint32_t width, uint32_t height, uint32_t layers)
        : m_scene(scene),
          m_width(width),
          m_height(height),
          m_layers(layers),
          m_pixelCount(static_cast<size_t>(width) * height),
          m_counts(new std::atomic<uint32_t>[m_pixelCount]()),
          m_fragments(m_pixelCount * layers)
    {
        Vec3 extendedMinimum = scene.minimum;
        Vec3 extendedMaximum = scene.maximum;
        for (uint32_t tileIndex = 1U;
             tileIndex <= scene.periodicNeighborCount; ++tileIndex) {
            const auto tile = periodicTileOffset(tileIndex);
            const float offsetX = tile[0] * scene.periodicSizeX;
            const float offsetZ = tile[1] * scene.periodicSizeZ;
            extendedMinimum[0] = std::min(
                extendedMinimum[0], scene.minimum[0] + offsetX);
            extendedMaximum[0] = std::max(
                extendedMaximum[0], scene.maximum[0] + offsetX);
            extendedMinimum[2] = std::min(
                extendedMinimum[2], scene.minimum[2] + offsetZ);
            extendedMaximum[2] = std::max(
                extendedMaximum[2], scene.maximum[2] + offsetZ);
        }
        const Vec3 diagonal = subtract(extendedMaximum, extendedMinimum);
        m_center = multiply(add(extendedMinimum, extendedMaximum), 0.5f);
        m_radius = std::max(0.5f * std::sqrt(dot(diagonal, diagonal)) * 1.001f,
                            1.0e-4f);
        // x/y window over the central block only (see makeProjection in
        // facetrt_vulkan.cpp); depth keeps the replica-wide sphere.
        const Vec3 centralDiagonal = subtract(scene.maximum, scene.minimum);
        m_windowCenter = multiply(add(scene.minimum, scene.maximum), 0.5f);
        m_windowRadius = std::max(
            0.5f * std::sqrt(dot(centralDiagonal, centralDiagonal)) * 1.001f, 1.0e-4f);
    }

    // 作用：沿 inputDirection 对整个场景（含周期复制块）做一次正交投影的 CPU 软光栅化，
    //       把每个像素上覆盖到的所有三角形片元（深度 + 面元侧 id）存入 A-buffer（多层）。
    // 输入：inputDirection 为指向“相机/观察点”一侧的单位方向；jitterX/Y 为亚像素抖动（像素）。
    // 输出：返回超出层数上限 m_layers 而被丢弃的片元数（非 0 表示 A-buffer 溢出）。
    // 说明：深度归一化到 [0,1]（越小越靠近相机）；cameraSide = 2*facet + (法线朝向相机 ? 0 : 1)。
    // 作用：沿 inputDirection（指向观察点的方向）做一次正交光栅化；jitterX/jitterY 为像素偏移。
    // 输出：溢出片元数（> 0 表示层数不够）。结果保存在 count() / fragments() 中。
    uint32_t rasterize(const facetvk::Direction& inputDirection,
                       float jitterX = 0.0f, float jitterY = 0.0f)
    {
        // 步骤 1：清零每个像素的片元计数，上一方向的结果不能带入本方向。
        // 步骤 1：清零每像素片元计数。
        parallelRanges(m_pixelCount, 1U << 16U, [&](size_t begin, size_t end) {
            for (size_t pixel = begin; pixel < end; ++pixel)
                m_counts[pixel].store(0U, std::memory_order_relaxed);
        });
        // 步骤 2：由视线方向构造正交基（right, up）；参考轴在视线接近竖直时改用 y 轴，避免叉积退化。
        // 步骤 2：建立正交相机基 (right, up, view)；参考向量避开与 view 近平行的方向。
        const Vec3 view = normalized({inputDirection.x, inputDirection.y, inputDirection.z});
        const Vec3 reference = std::abs(view[2]) < 0.9f ? Vec3{0.0f, 0.0f, 1.0f}
                                                        : Vec3{0.0f, 1.0f, 0.0f};
        const Vec3 right = normalized(cross(reference, view));
        const Vec3 up = cross(view, right);
        std::atomic<uint32_t> overflow{0U};
        const size_t facetCount = m_scene.facetCount();
        const size_t triangleCount = facetCount * (m_scene.periodicNeighborCount + 1U);

        // 步骤 3：并行遍历“中心块 + 周期邻块”的全部三角形：按 tileIndex 平移顶点，
        //         x/y 用中心块窗口（m_windowCenter/Radius）映射到像素，深度用整体外接球（m_center/Radius）。
        // 步骤 3：并行遍历所有三角形（triangle = tile × facetCount + facet；tile 0 为中心块，
        // 其余为周期副本，平移 tile 偏移 × periodicSize），投影后逐三角形光栅化。
        // cameraSide 取面元朝向观察点的那一侧（法向与 view 同向为 side0，否则为 side1）。
        parallelRanges(triangleCount, 512U, [&](size_t begin, size_t end) {
          for (size_t triangle = begin; triangle < end; ++triangle) {
            const uint32_t tileIndex = static_cast<uint32_t>(triangle / facetCount);
            const uint32_t facet = static_cast<uint32_t>(triangle % facetCount);
            const auto tile = periodicTileOffset(tileIndex);
            const Vec3 tileTranslation{
                tile[0] * m_scene.periodicSizeX, 0.0f,
                tile[1] * m_scene.periodicSizeZ};
            ProjectedVertex projected[3];
            for (uint32_t corner = 0; corner < 3U; ++corner) {
                const facetvk::Vertex& vertex = m_scene.vertices[facet * 3U + corner];
                const Vec3 position{
                    vertex.position[0] + tileTranslation[0], vertex.position[1],
                    vertex.position[2] + tileTranslation[2]};
                const Vec3 relative = subtract(position, m_center);
                const Vec3 windowRelative = subtract(position, m_windowCenter);
                projected[corner].x =
                    (0.5f + 0.5f * dot(windowRelative, right) / m_windowRadius) * m_width - jitterX;
                projected[corner].y =
                    (0.5f + 0.5f * dot(windowRelative, up) / m_windowRadius) * m_height - jitterY;
                projected[corner].depth =
                    0.5f - dot(relative, view) / (2.0f * m_radius);
            }
            // 该面元的几何法线与视线同向则相机看到的是 side 0（正面），否则是 side 1（背面）；
            // tileIndex == 0 才是中心块，周期副本只作遮挡/发射、不作为接收者。
            const facetvk::Vertex& first = m_scene.vertices[facet * 3U];
            const Vec3 normal{first.normal[0], first.normal[1], first.normal[2]};
            const uint32_t cameraSide = facet * 2U + (dot(normal, view) >= 0.0f ? 0U : 1U);
            rasterTriangle(projected, cameraSide, tileIndex == 0U, overflow);
          }
        });
        return overflow.load();
    }

    // 只读访问器：某像素实际可用的片元层数（计数可能因溢出超过 m_layers，这里截断到 m_layers）。
    // 访问器：count 为像素已写入的片元数（被 layers 截断）；fragments 为 [pixel*layers + layer]
    // 排布的扁平数组，片元顺序与线程调度有关，使用前须按 fragmentBefore 排序。
    uint32_t count(size_t pixel) const
    {
        return std::min(m_counts[pixel].load(std::memory_order_relaxed), m_layers);
    }
    // 返回当前正交投影栅格的总像素数。
    size_t pixelCount() const { return m_pixelCount; }
    // 只读访问按像素和深度层存储的片元数组。
    const std::vector<Fragment>& fragments() const { return m_fragments; }
    // 返回每个像素允许保存的最大片元层数。
    uint32_t layers() const { return m_layers; }

private:
    // 边函数：(a→b) 边与点 p 的二维叉积（带符号的两倍三角形面积），用于重心坐标与内外判定。
    // 边函数：点 p 相对有向边 a→b 的叉积（两倍三角形有向面积，用于重心坐标与内外判定）。
    static float edge(float ax, float ay, float bx, float by, float px, float py)
    {
        return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
    }

    // 作用：把一个已投影到像素坐标的三角形光栅化，向覆盖到的每个像素追加一个片元。
    // 输入：p 为三个顶点的像素坐标与归一化深度；side 为 cameraSide；central 标记是否中心块。
    // 说明：像素中心采样；用原子计数 fetch_add 分配层号，故可被多线程并行调用；
    //       层号 >= m_layers 时只累加 overflow，不写入片元。
    // 作用：用边函数光栅化一个投影三角形：遍历包围盒内的像素，像素中心（+0.5）落入三角形内
    // 则在该像素原子地取一层，写入重心插值的深度、side 与 central；层数不够时只累加溢出数。
    // 面积接近 0（< 1e-8）的退化投影直接跳过。
    void rasterTriangle(const ProjectedVertex (&p)[3], uint32_t side, bool central,
                        std::atomic<uint32_t>& overflow)
    {
        // 步骤 1：投影后面积接近 0 的退化三角形（与视线几乎平行）直接跳过。
        const float area = edge(p[0].x, p[0].y, p[1].x, p[1].y, p[2].x, p[2].y);
        if (std::abs(area) < 1.0e-8f) {
            return;
        }
        // 步骤 2：求三角形的像素包围盒，并裁剪到图像范围内。
        const int x0 = std::max(0, static_cast<int>(std::floor(
                                       std::min({p[0].x, p[1].x, p[2].x}))));
        const int x1 = std::min(static_cast<int>(m_width) - 1,
                                static_cast<int>(std::ceil(
                                    std::max({p[0].x, p[1].x, p[2].x}))));
        const int y0 = std::max(0, static_cast<int>(std::floor(
                                       std::min({p[0].y, p[1].y, p[2].y}))));
        const int y1 = std::min(static_cast<int>(m_height) - 1,
                                static_cast<int>(std::ceil(
                                    std::max({p[0].y, p[1].y, p[2].y}))));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                // 步骤 3：对包围盒内每个像素中心，用三条边函数得到（未归一化的）重心坐标 w0/w1/w2，
                //         并按三角形朝向（area 的符号）判断是否在内部。
                const float px = static_cast<float>(x) + 0.5f;
                const float py = static_cast<float>(y) + 0.5f;
                const float w0 = edge(p[1].x, p[1].y, p[2].x, p[2].y, px, py);
                const float w1 = edge(p[2].x, p[2].y, p[0].x, p[0].y, px, py);
                const float w2 = edge(p[0].x, p[0].y, p[1].x, p[1].y, px, py);
                // DEFERRED[中] 数值: 内部测试对三条边都用闭区间（>=0/<=0），没有 top-left 填充规则；像素中心恰落在共享边上时相邻两个三角形都会写片元（同深度），产生虚假的相邻面元可见边并重复计入 denominator，与 GPU 光栅化（遵循 top-left 规则）结果不一致；建议：实现 top-left 规则（对非 top/left 边用严格不等式）。
                const bool inside = area > 0.0f ? (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f)
                                               : (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f);
                if (!inside) {
                    continue;
                }
                // 步骤 4：分配层号；超出层数上限则只计入溢出；否则用重心坐标插值深度并写入片元。
                const size_t pixel = static_cast<size_t>(y) * m_width + x;
                const uint32_t layer = m_counts[pixel].fetch_add(1U, std::memory_order_relaxed);
                if (layer >= m_layers) {
                    overflow.fetch_add(1U, std::memory_order_relaxed);
                    continue;
                }
                const float invArea = 1.0f / area;
                m_fragments[pixel * m_layers + layer] = {
                    (w0 * p[0].depth + w1 * p[1].depth + w2 * p[2].depth) * invArea,
                    side, central};
            }
        }
    }

    // 成员：场景引用、A-buffer 尺寸、深度球（m_center/m_radius，覆盖周期副本）、
    //       x/y 窗口球（m_windowCenter/m_windowRadius，仅覆盖中心块）、每像素原子计数与片元数组
    //       （第 pixel 个像素的第 layer 层在 m_fragments[pixel * m_layers + layer]）。
    const Scene& m_scene;
    uint32_t m_width{};
    uint32_t m_height{};
    uint32_t m_layers{};
    Vec3 m_center{};
    float m_radius{};
    Vec3 m_windowCenter{};
    float m_windowRadius{};
    size_t m_pixelCount{};
    std::unique_ptr<std::atomic<uint32_t>[]> m_counts;
    std::vector<Fragment> m_fragments;
};

// Fragments of one pixel arrive in thread-dependent order; this total order
// keeps the depth sort, and so the visibility graph, reproducible. Equal depths
// use the GPU key (visibility_resolve/direct_resolve.comp compare cameraSide
// with the replica bit 0x80000000 set): central fragments first, then side id.
bool fragmentBefore(const Fragment& a, const Fragment& b)
{
    if (a.depth != b.depth) return a.depth < b.depth;
    if (a.central != b.central) return a.central;
    return a.cameraSide < b.cameraSide;
}

using Progress = std::function<void(int, const std::string&)>;

// 模块：CPU 版可见性图构建（与 GPU 的 visibility_resolve 流程对应的参考实现）。
// 作用：对半球方向集合逐方向光栅化，按像素深度排序后统计每个“面元侧”（side）的
//       接收分母 denominators、直达天空计数 skyCounts、向下逃逸计数 groundCounts，
//       以及面元侧之间的可见边（CSR 稀疏图：rowOffsets + edges{neighbor,count}）。
// 输入：场景 scene、进度回调 progress（进度区间约 5–70%）。
// 输出：CpuGraph；若 A-buffer 层数溢出则抛出 runtime_error（结果不可信）。
// 约定：side = 2*facet + {0,1}；计数里的“2”是权重，使两侧各计一次（见下方各处说明）。
CpuGraph buildCpuGraph(const Scene& scene, const Progress& progress)
{
    // 步骤 1：创建光栅器与各类计数器（原子计数，供多线程像素循环并发累加）。
    CpuRasterizer raster(scene, scene.visibilityRasterSize,
                         scene.visibilityRasterSize,
                         scene.visibilityRasterLayers);
    const uint32_t surfaceCount = scene.facetCount() * 2U;
    CpuGraph graph;
    std::unique_ptr<std::atomic<uint32_t>[]> denominators(new std::atomic<uint32_t>[surfaceCount]());
    std::unique_ptr<std::atomic<uint32_t>[]> skyCounts(new std::atomic<uint32_t>[surfaceCount]());
    std::unique_ptr<std::atomic<uint32_t>[]> groundCounts(new std::atomic<uint32_t>[surfaceCount]());
    using EdgeMap = std::unordered_map<uint64_t, uint32_t>;
    // Thread maps hold one direction only and are folded into key-sharded totals after
    // each direction, so peak memory does not grow with the thread count.
    constexpr size_t edgeShardCount = 64U;
    // 按 key 的乘法哈希高 6 位分到 64 个分片（与 edgeShardCount 对应），便于分片并行合并。
    const auto edgeShard = [](uint64_t key) {
        return static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> 58U);
    };
    std::vector<std::vector<EdgeMap>> threadEdgeCounts(
        static_cast<size_t>(cpuThreadCount()), std::vector<EdgeMap>(edgeShardCount));
    std::vector<EdgeMap> mergedShards(edgeShardCount);
    uint32_t overflow = 0;
    const std::vector<facetvk::Direction> directions = makeHemisphereDirections();
    const uint32_t layers = raster.layers();
    const auto& fragments = raster.fragments();

    // 步骤 2：逐个半球方向：先光栅化，再并行处理每个像素的片元链。
    for (uint32_t directionIndex = 0; directionIndex < directions.size(); ++directionIndex) {
        overflow += raster.rasterize(directions[directionIndex]);
        parallelRanges(raster.pixelCount(), 4096U, [&](size_t begin, size_t end) {
        auto& edgeCounts = threadEdgeCounts[static_cast<size_t>(omp_get_thread_num())];
        std::vector<Fragment> local;
        local.reserve(layers);
        for (size_t pixel = begin; pixel < end; ++pixel) {
            const uint32_t count = raster.count(pixel);
            if (count == 0U) {
                continue;
            }
            local.assign(fragments.begin() + pixel * layers,
                         fragments.begin() + pixel * layers + count);
            // 该像素的片元按深度由近到远排序（相机侧在前），相邻片元之间即为互相可见的一对。
            std::sort(local.begin(), local.end(), fragmentBefore);
            // Same weighting as visibility_resolve.comp: central fragments
            // receive with weight 2, a depth-adjacent pair weighs its number
            // of central members, so replica-truncated tiles never receive.
            for (const Fragment& fragment : local) {
                if (!fragment.central) continue;
                denominators[fragment.cameraSide].fetch_add(2U, std::memory_order_relaxed);
                denominators[fragment.cameraSide ^ 1U].fetch_add(2U, std::memory_order_relaxed);
            }
            // 最靠近相机的中心片元，其朝向相机的一侧沿视线方向直接看到天空。
            if (local.front().central)
                skyCounts[local.front().cameraSide].fetch_add(2U, std::memory_order_relaxed);
            // Downward escape: the lower boundary, not the sky.
            if (local.back().central)
                groundCounts[local.back().cameraSide ^ 1U].fetch_add(2U, std::memory_order_relaxed);
            // 相邻片元对：前一片元背向相机的一侧（cameraSide ^ 1）与后一片元朝向相机的一侧互相可见；
            // 累加到无向边 (lo, hi)，权重为这一对中的中心片元数（0 表示两者都是周期副本，忽略）。
            for (uint32_t i = 0; i + 1U < count; ++i) {
                const uint32_t sideA = local[i].cameraSide ^ 1U;
                const uint32_t sideB = local[i + 1U].cameraSide;
                const uint32_t weight = (local[i].central ? 1U : 0U) +
                                        (local[i + 1U].central ? 1U : 0U);
                // Same rule as visibility_resolve.comp: a periodic self-replica
                // edge (2f, 2f+1) is kept; only an identical side pair is skipped.
                if (weight == 0U || sideA == sideB) {
                    continue;
                }
                const uint32_t lo = std::min(sideA, sideB);
                const uint32_t hi = std::max(sideA, sideB);
                const uint64_t key = (uint64_t(lo) << 32U) | hi;
                edgeCounts[edgeShard(key)][key] += weight;
            }
        }
        });
        // 本方向处理完后，把各线程的边计数并入按 key 分片的总表并清空线程表，
        // 避免线程表的内存随方向数累积。
        parallelRanges(edgeShardCount, 1U, [&](size_t begin, size_t end) {
            for (size_t shard = begin; shard < end; ++shard) {
                EdgeMap& merged = mergedShards[shard];
                for (auto& perThread : threadEdgeCounts) {
                    for (const auto& entry : perThread[shard]) merged[entry.first] += entry.second;
                    perThread[shard].clear();
                }
            }
        });
        progress(5 + static_cast<int>(65U * (directionIndex + 1U) / directions.size()),
                 "CPU visibility raster " + std::to_string(directionIndex + 1U) + "/" +
                     std::to_string(directions.size()));
    }
    threadEdgeCounts = {};

    // 步骤 3：原子计数拷贝到 graph，并施加下边界（地面面元的下表面置为无效，
    //         向下逃逸的射线记为“等效地面”）；同时填写 graph.diagnostics 的地面逃逸统计。
    graph.denominators.resize(surfaceCount);
    graph.skyCounts.resize(surfaceCount);
    graph.groundCounts.resize(surfaceCount);
    for (uint32_t side = 0; side < surfaceCount; ++side) {
        graph.denominators[side] = denominators[side].load();
        graph.skyCounts[side] = skyCounts[side].load();
        graph.groundCounts[side] = groundCounts[side].load();
    }
    graph.ground = facetvk::applyGroundBoundary(scene.vertices, scene.leafFacetCount, graph.denominators,
                                                graph.skyCounts, graph.groundCounts, graph.diagnostics);
    // 步骤 4：把分片表摊平成 (key, count) 数组并按 key 排序，保证图的构造与线程数无关、可复现。
    size_t edgeTotal = 0;
    for (const EdgeMap& shard : mergedShards) edgeTotal += shard.size();
    std::vector<std::pair<uint64_t, uint32_t>> edgeCounts;
    edgeCounts.reserve(edgeTotal);
    for (EdgeMap& shard : mergedShards) {
        edgeCounts.insert(edgeCounts.end(), shard.begin(), shard.end());
        shard = {};
    }
    std::sort(edgeCounts.begin(), edgeCounts.end());

    // 步骤 5：由无向边生成对称的 CSR 邻接表：先统计每个顶点的度，前缀和得 rowOffsets，
    //         再把每条边 (a,b) 同时写入 a 与 b 的行，count 相同。
    graph.rowOffsets.assign(surfaceCount + 1U, 0U);
    for (const auto& entry : edgeCounts) {
        ++graph.rowOffsets[static_cast<uint32_t>(entry.first >> 32U) + 1U];
        ++graph.rowOffsets[static_cast<uint32_t>(entry.first) + 1U];
    }
    std::partial_sum(graph.rowOffsets.begin(), graph.rowOffsets.end(),
                     graph.rowOffsets.begin());
    graph.edges.resize(graph.rowOffsets.back());
    std::vector<uint32_t> cursor = graph.rowOffsets;
    for (const auto& entry : edgeCounts) {
        const uint32_t a = static_cast<uint32_t>(entry.first >> 32U);
        const uint32_t b = static_cast<uint32_t>(entry.first);
        graph.edges[cursor[a]++] = {b, entry.second};
        graph.edges[cursor[b]++] = {a, entry.second};
    }

    for (uint32_t side = 0; side < surfaceCount; ++side) {
        if (graph.groundCounts[side] == facetvk::kInactiveSide) continue;
        ++graph.diagnostics.receivingSides;
        if (graph.denominators[side] == 0U) ++graph.diagnostics.zeroSampleSides;
    }
    if (graph.diagnostics.zeroSampleSides != 0U) {
        facetvk::Config config;
        config.periodicNeighborCount = scene.periodicNeighborCount;
        config.periodicSizeX = scene.periodicSizeX;
        config.periodicSizeZ = scene.periodicSizeZ;
        facetvk::ResampleStats resample;
        graph.diagnostics.resampledSides = facetvk::completeMissingVisibility(
            scene.vertices, config, graph.denominators, graph.skyCounts, graph.groundCounts,
            graph.rowOffsets, graph.edges, std::numeric_limits<uint32_t>::max(), &resample);
        graph.diagnostics.resampleRaysPerSide = resample.raysPerSide;
        graph.diagnostics.resampleSkippedSides = resample.capacitySkippedSides;
    }
    if (std::none_of(graph.denominators.begin(), graph.denominators.end(), [](uint32_t n) { return n > 0U; }))
        throw std::runtime_error("Facet visibility graph has no receiving samples");

    // 步骤 6：闭合性检验：对每个有效 side，(sky + ground + 全部邻边 count) / denominator 理论上应为 1，
    //         取最大偏差记入 diagnostics.maxClosureError（仅诊断，不修正图）。
    float closureError = 0.0f;
    for (uint32_t side = 0; side < surfaceCount; ++side) {
        if (graph.groundCounts[side] == facetvk::kInactiveSide) continue;
        uint64_t visible = uint64_t(graph.skyCounts[side]) + graph.groundCounts[side];
        for (uint32_t edgeIndex = graph.rowOffsets[side];
             edgeIndex < graph.rowOffsets[side + 1U]; ++edgeIndex) {
            visible += graph.edges[edgeIndex].count;
        }
        if (graph.denominators[side] != 0U) {
            const float closure = static_cast<float>(visible) /
                                  static_cast<float>(graph.denominators[side]);
            closureError = std::max(closureError, std::abs(closure - 1.0f));
        }
    }
    graph.diagnostics.facetCount = scene.facetCount();
    graph.diagnostics.surfaceCount = surfaceCount;
    graph.diagnostics.directedEdgeCount = static_cast<uint32_t>(graph.edges.size());
    graph.diagnostics.fragmentOverflow = overflow;
    graph.diagnostics.maxClosureError = closureError;
    graph.diagnostics.visibilityBackend = "cpu-raster";
    // A-buffer 层数不够会丢片元、破坏闭合性，这里直接报错而不是静默返回错误的图。
    if (overflow != 0U) {
        throw std::runtime_error("CPU A-buffer overflow");
    }
    return graph;
}

// 模块：CPU 版受太阳直射比例（sunlit fraction）计算。
// 作用：从太阳方向光栅化，每像素最近的中心片元视为被太阳照亮，
//       统计每个 side 的“被照亮样本数 / 总样本数”。亚像素抖动 4×4 共 16 次以降低混叠。
// 输出：长度 2*facetCount 的数组；没有任何样本的 side 为 NaN（由 fillUnsampledSunlit 补全）。
std::vector<float> computeCpuSunlit(const Scene& scene)
{
    CpuRasterizer raster(scene, scene.visibilityRasterSize,
                         scene.visibilityRasterSize,
                         scene.visibilityRasterLayers);
    const size_t sideCount = static_cast<size_t>(scene.facetCount()) * 2U;
    // total：每个 side 在太阳视角下被覆盖的样本总数；visible：其中处于最近层（被照亮）的样本数。
    std::unique_ptr<std::atomic<uint32_t>[]> total(new std::atomic<uint32_t>[sideCount]());
    std::unique_ptr<std::atomic<uint32_t>[]> visible(new std::atomic<uint32_t>[sideCount]());
    const uint32_t layers = raster.layers();
    const auto& fragments = raster.fragments();
    // Stratified sub-pixel jitter, as in FacetrtVulkan::computeSunlitFraction.
    constexpr uint32_t kSunJitter = 4U;
    for (uint32_t jitter = 0; jitter < kSunJitter * kSunJitter; ++jitter) {
        const float jitterX = (static_cast<float>(jitter % kSunJitter) + 0.5f) /
            static_cast<float>(kSunJitter) - 0.5f;
        const float jitterY = (static_cast<float>(jitter / kSunJitter) + 0.5f) /
            static_cast<float>(kSunJitter) - 0.5f;
        if (raster.rasterize(sunDirection(scene), jitterX, jitterY) != 0U) {
            throw std::runtime_error("CPU sunlight A-buffer overflow");
        }
        parallelRanges(raster.pixelCount(), 4096U, [&](size_t begin, size_t end) {
        for (size_t pixel = begin; pixel < end; ++pixel) {
            const uint32_t count = raster.count(pixel);
            if (count == 0U) {
                continue;
            }
            // 该像素所有中心片元都计入 total；只有最近的那个（且为中心块）计入 visible。
            // 周期副本只参与“最近”的遮挡判断，不累加自己的计数。
            const Fragment* nearest = nullptr;
            for (uint32_t layer = 0; layer < count; ++layer) {
                const Fragment& fragment = fragments[pixel * layers + layer];
                if (fragment.central)
                    total[fragment.cameraSide].fetch_add(1U, std::memory_order_relaxed);
                if (!nearest || fragmentBefore(fragment, *nearest)) nearest = &fragment;
            }
            if (nearest && nearest->central)
                visible[nearest->cameraSide].fetch_add(1U, std::memory_order_relaxed);
        }
        });
    }
    // NaN marks a side with no sample; fillUnsampledSunlit estimates it.
    std::vector<float> fraction(sideCount, std::numeric_limits<float>::quiet_NaN());
    for (size_t side = 0; side < sideCount; ++side) {
        const uint32_t sampled = total[side].load();
        if (sampled != 0U) {
            fraction[side] = static_cast<float>(visible[side].load()) / sampled;
        }
    }
    return fraction;
}

// 补全未采样受光比例用的空间哈希：整数网格单元（1 m）的键及其哈希函数。
struct SunCellKey {
    int x, y, z;
    // 三轴格点编号全部相等才视为同一日照邻域。
    bool operator==(const SunCellKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct SunCellKeyHash {
    // 以不同的轴权重混合坐标，供日照缺采样邻域索引使用。
    size_t operator()(const SunCellKey& key) const noexcept {
        return (static_cast<size_t>(key.x) * 73856093U) ^
               (static_cast<size_t>(key.y) * 19349663U) ^
               (static_cast<size_t>(key.z) * 83492791U);
    }
};

// A side that received no sun-raster sample is not known to be shaded.
// Estimate it from sampled sun-facing sides nearby (1 m cells, then the
// 3x3x3 neighbourhood, then the scene mean); sides facing away get 0.
void fillUnsampledSunlit(const Scene& scene, std::vector<float>& sunlit)
{
    const facetvk::Direction direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    constexpr float kCell = 1.0f;
    struct Accumulator { double sum{}; uint32_t count{}; };
    std::unordered_map<SunCellKey, Accumulator, SunCellKeyHash> cells;
    Accumulator global;
    auto centroidCell = [&](uint32_t facet) {
        const auto& a = scene.vertices[facet * 3U].position;
        const auto& b = scene.vertices[facet * 3U + 1U].position;
        const auto& c = scene.vertices[facet * 3U + 2U].position;
        return SunCellKey{
            static_cast<int>(std::floor((a[0] + b[0] + c[0]) / (3.0f * kCell))),
            static_cast<int>(std::floor((a[1] + b[1] + c[1]) / (3.0f * kCell))),
            static_cast<int>(std::floor((a[2] + b[2] + c[2]) / (3.0f * kCell)))};
    };
    auto facesSun = [&](uint32_t side) {
        const facetvk::Vertex& vertex = scene.vertices[(side / 2U) * 3U];
        const float sign = (side & 1U) == 0U ? 1.0f : -1.0f;
        return sign * (vertex.normal[0] * sun[0] + vertex.normal[1] * sun[1] +
                       vertex.normal[2] * sun[2]) > 0.0f;
    };
    // 步骤 1：把已有样本的、朝向太阳的 side 的受光比例累加到所在单元和全局，用于后续估计。
    bool anyMissing = false;
    for (uint32_t side = 0; side < sunlit.size(); ++side) {
        if (std::isnan(sunlit[side])) { anyMissing = true; continue; }
        if (!facesSun(side)) continue;
        Accumulator& cell = cells[centroidCell(side / 2U)];
        cell.sum += sunlit[side];
        ++cell.count;
        global.sum += sunlit[side];
        ++global.count;
    }
    // 步骤 2：对缺样本的 side：背向太阳取 0；否则依次取同单元均值、3×3×3 邻域均值、全局均值，
    //         全局也没有样本时取 1（缺省视为被照亮）。
    if (!anyMissing) return;
    for (uint32_t side = 0; side < sunlit.size(); ++side) {
        if (!std::isnan(sunlit[side])) continue;
        if (!facesSun(side)) { sunlit[side] = 0.0f; continue; }
        const SunCellKey key = centroidCell(side / 2U);
        const auto own = cells.find(key);
        if (own != cells.end() && own->second.count > 0U) {
            sunlit[side] = static_cast<float>(own->second.sum / own->second.count);
            continue;
        }
        Accumulator nearby;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto found = cells.find({key.x + dx, key.y + dy, key.z + dz});
                    if (found == cells.end()) continue;
                    nearby.sum += found->second.sum;
                    nearby.count += found->second.count;
                }
        const Accumulator& source = nearby.count > 0U ? nearby : global;
        sunlit[side] = source.count > 0U
            ? static_cast<float>(source.sum / source.count) : 1.0f;
    }
}

// 模块：CPU 版辐射度（radiosity）迭代求解。
// 作用：在可见性图上解 B = E + ρ·H(同侧) + τ·H(对侧)，其中入射 H = 图上邻居 B 的加权平均
//       + 天空 skyRadiosity·skyCounts/分母 + 等效地面 + 直射辐照 directIrradiance。
// 输入：graph、每侧光学量 optics（emission/reflectance/transmittance/directIrradiance）、
//       skyRadiosity（天空入射）、maximumIterations、relaxation（欠松弛系数）。
// 输出：radiosity（每个 side）、迭代次数、最后一次迭代的最大变化 maxDelta、等效地面辐射度。
// 说明：Jacobi 双缓冲。仅在两轮逐位相同时跳过余下的恒等更新，不使用近似阈值。
facetvk::SolveResult solveCpu(const CpuGraph& graph,
                              const std::vector<facetvk::SurfaceOptics>& optics,
                              const Progress& progress,
                              float skyRadiosity,
                              uint32_t maximumIterations = kIterations,
                              float relaxation = 1.0f)
{
    const uint32_t surfaceCount = graph.diagnostics.surfaceCount;
    std::vector<float> current(surfaceCount, 0.0f);
    std::vector<float> next(surfaceCount, 0.0f);
    float maxDelta = 0.0f;
    maximumIterations = std::max(1U, maximumIterations);
    // relaxation 限制在 [0.01, 1]：1 为纯 Jacobi，小于 1 为欠松弛（B ← B + ω·(新 − 旧)）。
    relaxation = std::clamp(relaxation, 0.01f, 1.0f);

    float groundValue = skyRadiosity;
    // 入射漫射 H(side)：(sky 计数·天空 + ground 计数·等效地面 + Σ 邻边 count·邻居 B) / 分母。
    // 无效侧和没有可用几何样本的退化侧不接收漫射。
    auto incoming = [&](uint32_t side) {
        const uint32_t ground = graph.groundCounts[side];
        if (ground == facetvk::kInactiveSide) return 0.0f;
        const uint32_t denominator = graph.denominators[side];
        if (denominator == 0U) {
            return 0.0f;
        }
        double value = static_cast<double>(graph.skyCounts[side]) *
                       skyRadiosity;
        if (ground != 0U) value += static_cast<double>(ground) * groundValue;
        for (uint32_t edgeIndex = graph.rowOffsets[side];
             edgeIndex < graph.rowOffsets[side + 1U]; ++edgeIndex) {
            const Edge& edge = graph.edges[edgeIndex];
            value += static_cast<double>(edge.count) * current[edge.neighbor];
        }
        return static_cast<float>(value / denominator);
    };

    constexpr size_t kFacetGrain = 2048U;
    const size_t facetCount = surfaceCount / 2U;
    std::vector<float> chunkDelta((facetCount + kFacetGrain - 1U) / kFacetGrain, 0.0f);
    // 迭代主循环：每轮先由当前解更新等效地面，再按面元并行更新两侧（透射项耦合同一面元的两侧）。
    for (uint32_t iteration = 0; iteration < maximumIterations; ++iteration) {
        // Equivalent ground of the current iterate, as ground_mean.comp.
        groundValue = facetvk::groundBoundaryRadiosity(graph.ground, current, skyRadiosity);
        parallelRanges(facetCount, kFacetGrain, [&](size_t begin, size_t end) {
        float delta = 0.0f;
        for (uint32_t facet = static_cast<uint32_t>(begin); facet < end; ++facet) {
            const uint32_t side0 = facet * 2U;
            const uint32_t side1 = side0 + 1U;
            const float h0 = incoming(side0) + optics[side0].directIrradiance;
            const float h1 = incoming(side1) + optics[side1].directIrradiance;
            const float candidate0 = optics[side0].emission +
                optics[side0].reflectance * h0 + optics[side0].transmittance * h1;
            const float candidate1 = optics[side1].emission +
                optics[side1].reflectance * h1 + optics[side1].transmittance * h0;
            next[side0] = current[side0] + relaxation * (candidate0 - current[side0]);
            next[side1] = current[side1] + relaxation * (candidate1 - current[side1]);
            delta = std::max(delta, std::abs(next[side0] - current[side0]));
            delta = std::max(delta, std::abs(next[side1] - current[side1]));
        }
        chunkDelta[begin / kFacetGrain] = delta;
        });
        maxDelta = chunkDelta.empty() ? 0.0f
            : *std::max_element(chunkDelta.begin(), chunkDelta.end());
        current.swap(next);
        // 不能仅凭 maxDelta 判断（NaN、±0）。等效地面由 current 确定，逐位不变后下一轮的输入完全相同。
        if (maxDelta == 0.0f && surfaceCount && std::memcmp(current.data(), next.data(), current.size() * sizeof(float)) == 0) {
            maximumIterations = iteration + 1U;
            break;
        }
        // 每 8 轮报告一次进度（80–100%）。
        if ((iteration & 7U) == 7U) {
            progress(80 + static_cast<int>(20U * (iteration + 1U) / maximumIterations),
                     "CPU radiosity iteration " + std::to_string(iteration + 1U) + "/" +
                         std::to_string(maximumIterations));
        }
    }
    facetvk::SolveResult result{std::move(current), maximumIterations, maxDelta};
    result.groundRadiosity = facetvk::groundBoundaryRadiosity(graph.ground, result.radiosity, skyRadiosity);
    return result;
}

// 作用：由已解出的辐射度计算每个 side 的总入射辐照度（漫射 + 直射），供后续能量平衡使用。
// 输入：可见性图 graph、辐射度解 solution、光学量 optics、天空辐射 skyRadiosity。
// 输出：每个 side 的入射辐照度（≥ 0）。无效 side（地面下表面）只保留直射项；
//       分母为 0 的退化侧没有漫射项。尺寸不一致时抛 invalid_argument。
std::vector<float> incidentIrradianceCpu(
    const CpuGraph& graph,
    const facetvk::SolveResult& solution,
    const std::vector<facetvk::SurfaceOptics>& optics,
    float skyRadiosity)
{
    const uint32_t surfaceCount = graph.diagnostics.surfaceCount;
    if (solution.radiosity.size() != surfaceCount || optics.size() != surfaceCount) {
        throw std::invalid_argument("CPU incident irradiance input size mismatch");
    }
    std::vector<float> irradiance(surfaceCount, 0.0f);
    const double groundValue = facetvk::groundBoundaryRadiosity(graph.ground, solution.radiosity, skyRadiosity);
    parallelRanges(surfaceCount, 4096U, [&](size_t begin, size_t end) {
    for (uint32_t side = static_cast<uint32_t>(begin); side < end; ++side) {
        if (graph.groundCounts[side] == facetvk::kInactiveSide) {
            irradiance[side] = std::max(0.0f, optics[side].directIrradiance);
            continue;
        }
        double diffuse = 0.0;
        const uint32_t denominator = graph.denominators[side];
        if (denominator != 0U) {
            diffuse = static_cast<double>(graph.skyCounts[side]) * skyRadiosity +
                static_cast<double>(graph.groundCounts[side]) * groundValue;
            for (uint32_t edgeIndex = graph.rowOffsets[side];
                 edgeIndex < graph.rowOffsets[side + 1U]; ++edgeIndex) {
                const Edge& edge = graph.edges[edgeIndex];
                diffuse += static_cast<double>(edge.count) *
                           solution.radiosity[edge.neighbor];
            }
            diffuse /= denominator;
        }
        irradiance[side] = std::max(
            0.0f, static_cast<float>(diffuse) + optics[side].directIrradiance);
    }
    });
    return irradiance;
}

// 作用：复制光学量并把直射辐照置 0（仍保留 emission），用于求“仅漫射”基线解。
std::vector<facetvk::SurfaceOptics> withoutDirectLight(
    const std::vector<facetvk::SurfaceOptics>& optics)
{
    std::vector<facetvk::SurfaceOptics> diffuse = optics;
    for (facetvk::SurfaceOptics& surface : diffuse) {
        surface.directIrradiance = 0.0f;
    }
    return diffuse;
}

// Optical spectral optics without the beam: the emission of an optical band
// only carries the Hapke beam-albedo term (makeSpectralOptics), so it goes too.
std::vector<facetvk::SurfaceOptics> withoutOpticalDirectLight(
    const std::vector<facetvk::SurfaceOptics>& optics)
{
    std::vector<facetvk::SurfaceOptics> diffuse = optics;
    for (facetvk::SurfaceOptics& surface : diffuse) {
        surface.directIrradiance = 0.0f;
        surface.emission = 0.0f;
    }
    return diffuse;
}

// 作用：直射增强量 = max(0, 含直射辐射度 − 仅漫射辐射度)，逐 side；两者长度必须一致。
std::vector<float> lightEnhancement(
    const std::vector<float>& illuminated,
    const std::vector<float>& diffuseOnly)
{
    if (illuminated.size() != diffuseOnly.size()) {
        throw std::runtime_error("Radiosity baseline size mismatch");
    }
    std::vector<float> enhancement(illuminated.size());
    for (size_t index = 0; index < illuminated.size(); ++index) {
        enhancement[index] = std::max(0.0f, illuminated[index] - diffuseOnly[index]);
    }
    return enhancement;
}

// 作用：FacetRT 第 band 个波段的光源与输出缩放（runCpu 光谱、runGpuSpectral、runGpu 分支 c 与传感器成像共用）。
// thermal：非光学波段；beam：图像状态里的法向直射（光学为分谱直射，热红外为 2.5–6 um 反射太阳的辐亮度，
// 6 um 以上为 0）；sky：天空项（光学为漫射辐照，热红外为 Planck(天空温度) + 太阳天空份额）；
// scale：光学波段 1/(beam·cosθs + 漫射)（输出表观反射率），热红外或参考辐照过小时为 1。
struct FacetRtBandLight {
    bool thermal{false};
    float beam{0.0f};
    float sky{0.0f};
    float reference{0.0f};  // beam·cosθs + 漫射（光学波段表观反射率的分母）
    float scale{1.0f};
};
// 为指定波段组合直射与天空照明，包括适用的热波段太阳贡献。
FacetRtBandLight facetRtBandLight(const Scene& scene, const FacetRTParameters& parameters, size_t band)
{
    const float wavelength = parameters.wavelengths[band];
    FacetRtBandLight light;
    light.thermal = !isOpticalWavelength(wavelength);
    const std::array<float, 2> thermalSolar = light.thermal
        ? facetRtThermalSolar(scene, wavelength) : std::array<float, 2>{0.0f, 0.0f};
    light.beam = light.thermal ? thermalSolar[0] : bandBeamIrradiance(scene, parameters, band);
    const float cosineSolarZenith = std::max(0.0f, sunDirection(scene).y);
    light.reference = light.beam * cosineSolarZenith + bandSkyIrradiance(scene, parameters, band);
    light.scale = light.thermal || light.reference <= 1e-8f ? 1.0f : 1.0f / light.reference;
    light.sky = light.thermal
        ? planckRadiance(wavelength, parameters.skyTemperature) + thermalSolar[1]
        : bandSkyIrradiance(scene, parameters, band);
    return light;
}

// 模块：CPU 光栅路径的完整求解流程（无 GPU、GPU 失败回退或对照验证）。
// 输入：场景 scene、进度回调、光谱参数（JSON 工程时非空：逐波段求解并给出表面状态）；
// 输出：RunResult（图诊断、sunlit、辐射度解、直射增强、逐波段结果、耗时）。
// 步骤：可见性图 → 受光比例 → 光学量 + 辐射度求解 → 无直射基线求解并取差。
RunResult runCpu(const Scene& scene, const Progress& progress,
                 const FacetRTParameters* spectralParameters = nullptr)
{
    RunResult result;
    result.backend = "CPU raster";
    const auto totalBegin = Clock::now();
    progress(2, "Preparing CPU raster buffers");

    const auto visibilityBegin = Clock::now();
    // 步骤 1：构建可见性图（进度 2–70%）。
    const CpuGraph graph = buildCpuGraph(scene, progress);
    // Developer diagnostic: STREAM_ENGINE_FACET_DUMP_GRAPH=<file> writes the graph (see
    // FacetrtVulkan::dumpGraph for the layout) for offline comparison of visibility backends.
    if (const char* dump = stream_engine::environment("STREAM_ENGINE_FACET_DUMP_GRAPH"); dump && *dump) {
        std::ofstream file(dump, std::ios::binary);
        const uint32_t header[2] = {static_cast<uint32_t>(graph.denominators.size()),
                                    static_cast<uint32_t>(graph.edges.size())};
        file.write(reinterpret_cast<const char*>(header), sizeof(header));
        file.write(reinterpret_cast<const char*>(graph.denominators.data()), graph.denominators.size() * 4U);
        file.write(reinterpret_cast<const char*>(graph.skyCounts.data()), graph.skyCounts.size() * 4U);
        file.write(reinterpret_cast<const char*>(graph.groundCounts.data()), graph.groundCounts.size() * 4U);
        file.write(reinterpret_cast<const char*>(graph.rowOffsets.data()), graph.rowOffsets.size() * 4U);
        file.write(reinterpret_cast<const char*>(graph.edges.data()), graph.edges.size() * sizeof(Edge));
    }
    const auto visibilityEnd = Clock::now();
    result.graph = graph.diagnostics;
    result.visibilityMs = milliseconds(visibilityBegin, visibilityEnd);

    // 步骤 2：太阳方向光栅化得到受光比例，缺样本的 side 用邻近值补全。
    progress(74, "CPU sunlight raster");
    const auto sunlightBegin = Clock::now();
    result.sunlit = computeCpuSunlit(scene);
    fillUnsampledSunlit(scene, result.sunlit);
    const auto sunlightEnd = Clock::now();
    result.sunlightMs = milliseconds(sunlightBegin, sunlightEnd);

    // 步骤 3：由受光比例生成每侧光学量，并求含直射的辐射度解。
    // 2026-12-11：有光谱参数（JSON 工程的传感器波段）时，CPU 也逐波段求解并给出受光/阴影表面状态，
    // 与 GPU 光谱路径（runGpuSpectral、runGpu 分支 c）同一套光学量、光源与缩放；原来 CPU 后端只有宽波段
    // 辐射度，GPU 不可用时每个波段的影像都是同一个宽波段值（W m-2）却标成反射率。
    if (spectralParameters != nullptr && !spectralParameters->wavelengths.empty()) {
        progress(80, "CPU spectral radiosity");
        const auto solveBegin = Clock::now();
        result.wavelengths = spectralParameters->wavelengths;
        const size_t surfaceCount = static_cast<size_t>(scene.facetCount()) * 2U;
        const bool multiBand = spectralParameters->wavelengths.size() > 1U;
        result.lightEnhancement.assign(surfaceCount, 0.0f);
        bool allThermal = true, anyThermal = false;
        physical_flow::forBands(spectralParameters->wavelengths.size(), [&](size_t band) {
            const FacetRtBandLight light = facetRtBandLight(scene, *spectralParameters, band);
            allThermal = allThermal && light.thermal;
            anyThermal = anyThermal || light.thermal;
            progress(80 + static_cast<int>(18U * band / spectralParameters->wavelengths.size()),
                     "CPU spectral solve " + std::to_string(band + 1U) + "/" +
                         std::to_string(spectralParameters->wavelengths.size()));
            std::vector<std::array<float, 2>> stateEmission;
            std::vector<ImageReflection> image;
            const std::vector<facetvk::SurfaceOptics> optics =
                makeSpectralOptics(scene, result.sunlit, *spectralParameters, band, &stateEmission, &image);
            facetvk::SolveResult bandSolution =
                solveCpu(graph, optics, [](int, const std::string&) {}, light.sky, kIterations, 1.0f);
            appendSurfaceStates(scene, optics, stateEmission, bandSolution.radiosity, light.beam, light.scale,
                                !light.thermal, result.bandStates, &image);
            if (!light.thermal && light.reference > 1.0e-8f)
                for (float& value : bandSolution.radiosity) value = std::max(value / light.reference, 0.0f);
            if (multiBand)
                result.bandRadiosity.insert(result.bandRadiosity.end(), bandSolution.radiosity.begin(),
                                            bandSolution.radiosity.end());
            result.spectralIterations.push_back(bandSolution.iterations);
            if (band == 0U) {
                result.solution = bandSolution;
                if (!light.thermal) {
                    facetvk::SolveResult diffuseSolution = solveCpu(graph, withoutOpticalDirectLight(optics),
                        [](int, const std::string&) {}, light.sky, kIterations, 1.0f);
                    if (light.reference > 1.0e-8f)
                        for (float& value : diffuseSolution.radiosity) value = std::max(value / light.reference, 0.0f);
                    result.lightEnhancement = lightEnhancement(bandSolution.radiosity, diffuseSolution.radiosity);
                }
            }
        });
        if (allThermal) { result.quantity = "spectral radiance"; result.units = "W m-2 sr-1 um-1"; }
        else if (!anyThermal) { result.quantity = "reflectance"; result.units = "1"; }
        else { result.quantity = "reflectance and spectral radiance"; result.units = "band-dependent"; }
        const auto solveEnd = Clock::now();
        result.solveMs = milliseconds(solveBegin, solveEnd);
        result.totalMs = milliseconds(totalBegin, solveEnd);
        progress(100, "CPU complete");
        return result;
    }
    const std::vector<facetvk::SurfaceOptics> optics = makeOptics(scene, result.sunlit);
    progress(80, "CPU radiosity solve");
    const auto solveBegin = Clock::now();
    // Same sky as the spectral path (Scene::skyDiffuseIrradiance; the legacy
    // broadband path previously used 100 W m-2 against 50 in the spectral path).
    result.solution = solveCpu(graph, optics, progress, scene.skyDiffuseIrradiance);
    // 步骤 4：去掉直射再解一次作为漫射基线（进度回调置空），两者之差为直射增强。
    progress(98, "CPU diffuse baseline and direct-light enhancement");
    const facetvk::SolveResult diffuseSolution =
        solveCpu(graph, withoutDirectLight(optics),
                 [](int, const std::string&) {}, scene.skyDiffuseIrradiance);
    result.lightEnhancement =
        lightEnhancement(result.solution.radiosity, diffuseSolution.radiosity);
    const auto solveEnd = Clock::now();
    result.solveMs = milliseconds(solveBegin, solveEnd);
    result.totalMs = milliseconds(totalBegin, solveEnd);
    progress(100, "CPU complete");
    return result;
}

// Diagnostic (STREAM_ENGINE_FACET_HAPKE_AUDIT=1, Hapke background only): ground
// energy closure of the optical spectral radiosity solve. On every upward
// background side the solved incident field is split into the beam E and the
// diffuse part H (sky + scene; the soil-facing back side receives nothing).
// The conserving convention reflects base*A(mu0)/A_bh * E + base * H; the
// ground absorbs the rest. Reported per band, area weighted and normalized by
// the band reference irradiance (scene incident = 1 per unit domain area):
// ground incident, the solve's re-emitted flux, the conserving flux, the
// closure residual (solve - conserving) / ground incident and per unit domain
// area, and the residual of the FacetEB energy-balance mixture (one flux-
// weighted albedo for beam and sky, also applied to scene reflections).
void reportHapkeEnergyClosure(const Scene& scene, const FacetRTParameters& parameters,
                              const std::vector<float>& sunlit, const std::vector<float>& output)
{
    const char* flag = stream_engine::environment("STREAM_ENGINE_FACET_HAPKE_AUDIT");
    if (!flag || std::string(flag) != "1" || !(scene.backgroundAngularStrength > 0.0f)) return;
    const facetvk::Direction direction = sunDirection(scene);
    const Vec3 sun{direction.x, direction.y, direction.z};
    const float cosineSolarZenith = std::max(0.0f, sun[1]);
    const size_t n = size_t(scene.facetCount()) * 2U;
    for (size_t band = 0; band < parameters.wavelengths.size(); ++band) {
        if (!isOpticalWavelength(parameters.wavelengths[band])) continue;
        const float beam = bandBeamIrradiance(scene, parameters, band);
        const float sky = bandSkyIrradiance(scene, parameters, band);
        const float reference = beam * cosineSolarZenith + sky;
        if (!(reference > 1.0e-8f) || output.size() < (band + 1U) * n) continue;
        const std::vector<facetvk::SurfaceOptics> optics =
            makeSpectralOptics(scene, sunlit, parameters, band);
        double area = 0.0, incident = 0.0, beamSum = 0.0, solved = 0.0;
        double conserving = 0.0, mixture = 0.0, litArea = 0.0;
        for (uint32_t facet = scene.leafFacetCount; facet < scene.facetCount(); ++facet) {
            const facetvk::Vertex& vertex = scene.vertices[facet * 3U];
            const Vec3 normal{vertex.normal[0], vertex.normal[1], vertex.normal[2]};
            const uint32_t localSide = normal[1] >= 0.0f ? 0U : 1U;
            const uint32_t side = facet * 2U + localSide;
            const Vec3 sideNormal = multiply(normal, localSide == 0U ? 1.0f : -1.0f);
            const facetvk::SurfaceOptics& o = optics[side];
            const float a = facetArea(scene, facet);
            const SurfaceParameters& surface = surfaceForFacet(scene, facet);
            const float lambert = std::clamp(
                bandValue(surface.reflectance, band, 0.20f) * reflectanceTextureFactor(scene, facet),
                0.0f, 1.0f);
            const float base = std::clamp(lambert, 0.0f, 0.999f);
            const double scale = 1.0 / reference;
            const double raw = double(output[band * n + side]) / scale;
            const double e = o.directIrradiance;
            const double h = o.reflectance > 0.0f
                ? (raw - o.reflectance * e - o.emission) / o.reflectance : 0.0;
            const float cosine = std::max(0.0f, dot(normalized(sideNormal), sun));
            const double beamAlbedo = backgroundHapkeEnergyReflectance(
                lambert, cosine, 1.0f, 0.0f, scene.backgroundAngularStrength);
            const double mixAlbedo = backgroundHapkeEnergyReflectance(
                lambert, cosine, float(e), sky, scene.backgroundAngularStrength);
            area += a;
            incident += a * (e + h) * scale;
            beamSum += a * e * scale;
            solved += a * raw * scale;
            conserving += a * (beamAlbedo * e + base * h) * scale;
            mixture += a * mixAlbedo * (e + h) * scale;
            if (sunlit[side] > 0.5f) litArea += a;
        }
        if (!(area > 0.0) || !(incident > 0.0)) continue;
        std::ostringstream line;
        line << std::setprecision(6) << "HAPKE_ENERGY band=" << parameters.wavelengths[band]
             << " groundArea=" << area << " litFraction=" << litArea / area
             << " groundIncident=" << incident / area << " groundBeam=" << beamSum / area
             << " reflectedSolve=" << solved / area << " reflectedConserving=" << conserving / area
             << " closureResidual=" << (solved - conserving) / incident
             << " sceneResidual=" << (solved - conserving) / area
             << " energyBalanceMixtureResidual=" << (mixture - conserving) / incident;
        std::cout << line.str() << std::endl;
    }
}



// 辐射传输模式（FacetRT，无气象）水面 Cox–Munk 用的风速，m s-1；与 water_brdf.glsl 的
// WATER_RT_WIND_SPEED（VoxelRT）同值。能量平衡模式（FacetEB、VoxelEB）用逐节点气象风速。
constexpr float kWaterRtWindSpeed = 2.0f;

// 旧版水面出图旁路文件名（2026-12-11 临时方案，成像迁入引擎后不再写；运行开始时删除残留）。
std::filesystem::path facetWaterOpticsPath(const std::string& resultFile)
{
    std::filesystem::path path(resultFile);
    path.replace_extension(".water.json");
    return path;
}

// ---------------------------------------------------------------------------
// 传感器成像（2026-12-11，从服务端 JS 出图迁入引擎，见 facet_image.h）。

// 作用：成像用的场景数据：几何、每面元水面槽（只看对象面元，地面永远不是水面）、水面材质逐波段 ρ/τ
//   （取法与 makeSpectralOptics / makeStateSpectralOptics 相同：stateModel=false 为 FacetRT，热红外判定
//   λ > 2500 nm；true 为 FacetEB，isOpticalWavelength）、水面面元的反射率纹理因子、工程场景尺寸。
// 作用：面元的微波/主动传感器表面类别（mw3d::SurfaceKind）：地面面元按水体/土壤；物体面元按水体、植被、
//   土壤组分、金属（船体/水线/金属名/组分 4）、木质（组分 2 且非植被）、建筑（组分 3），其余为其他。
//   三维被动/主动微波、激光雷达与毫米波雷达共用同一分类。
histream::mw3d::SurfaceKind facetSurfaceKind(const Scene& scene, uint32_t facet)
{
    const SurfaceParameters& s = surfaceForFacet(scene, facet);
    if (facet >= scene.leafFacetCount)
        return s.water ? histream::mw3d::SurfaceKind::Water : histream::mw3d::SurfaceKind::Soil;
    if (s.water) return histream::mw3d::SurfaceKind::Water;
    if (s.vegetation) return histream::mw3d::SurfaceKind::Vegetation;
    if (s.outputComponent == 1) return histream::mw3d::SurfaceKind::Soil;
    if (s.microwaveMetal || s.waterline || s.outputComponent == 4 || histream::mw3d::looksLikeMetalName(s.meshName))
        return histream::mw3d::SurfaceKind::Metal;
    // outputComponent == 2 且 vegetation == false：由木质标记（*wood*）分离出的树干/枝条面元
    if (s.outputComponent == 2) return histream::mw3d::SurfaceKind::Wood;
    if (s.outputComponent == 3) return histream::mw3d::SurfaceKind::Building;
    return histream::mw3d::SurfaceKind::Other;
}

// 将求解场景的几何、材质和状态整理为传感器成像视图。
facetimage::SceneData facetImageScene(const Scene& scene, const FacetRTParameters& parameters, bool stateModel,
                                      const ProjectJson& project)
{
    facetimage::SceneData data;
    data.vertices = &scene.vertices;
    data.facetCount = scene.facetCount();
    data.sceneWidth = std::max(1e-6f, ProjectJson::number(project.scene(), "x", 1.0f));
    data.sceneDepth = std::max(1e-6f, ProjectJson::number(project.scene(), "y", 1.0f));
    data.textureFactor.assign(data.facetCount, 1.0f);
    std::vector<int32_t> slotOfMaterial(scene.materials.size(), -1);
    for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
        const uint32_t index = facet < scene.materialIndices.size()
            ? scene.materialIndices[facet] : std::numeric_limits<uint32_t>::max();
        if (index >= scene.materials.size() || !scene.materials[index].water) continue;
        if (data.surfaceSlot.empty()) data.surfaceSlot.assign(data.facetCount, -1);
        if (slotOfMaterial[index] < 0) {
            const SurfaceParameters& surface = scene.materials[index];
            facetimage::SurfaceModel water;
            water.kind = 1;
            water.brdfModel = surface.waterBrdfModel;
            water.refractiveIndex = surface.waterRefractiveIndex;
            water.slopeVariance = surface.waterSlopeVariance;
            water.diffuseFraction = surface.waterDiffuseFraction;
            for (size_t band = 0; band < parameters.wavelengths.size(); ++band) {
                const float wavelength = parameters.wavelengths[band];
                const bool thermal = stateModel ? !isOpticalWavelength(wavelength) : wavelength > 2500.0f;
                water.reflectance.push_back(thermal ? surface.tirReflectance : bandValue(surface.reflectance, band, 0.10f));
                water.transmittance.push_back(thermal ? surface.tirTransmittance : bandValue(surface.transmittance, band, 0.05f));
            }
            slotOfMaterial[index] = static_cast<int32_t>(data.surfaces.size());
            data.surfaces.push_back(std::move(water));
        }
        data.surfaceSlot[facet] = slotOfMaterial[index];
        data.textureFactor[facet] = reflectanceTextureFactor(scene, facet);
    }
    // 背景土壤 Hapke（2026-12-11 起影像按真实观测方向）：地面面元（leafFacetCount 之后）一律是背景，
    // ρ/τ 取法同 makeSpectralOptics / makeStateSpectralOptics（地面回退 0.20 / 0）。
    if (scene.backgroundAngularStrength > 0.0f && scene.leafFacetCount < scene.facetCount()) {
        if (data.surfaceSlot.empty()) data.surfaceSlot.assign(data.facetCount, -1);
        std::unordered_map<const SurfaceParameters*, int32_t> slotOfGround;
        for (uint32_t facet = scene.leafFacetCount; facet < scene.facetCount(); ++facet) {
            const SurfaceParameters& surface = surfaceForFacet(scene, facet);
            auto found = slotOfGround.find(&surface);
            if (found == slotOfGround.end()) {
                facetimage::SurfaceModel hapke;
                hapke.kind = 2;
                hapke.strength = scene.backgroundAngularStrength;
                for (size_t band = 0; band < parameters.wavelengths.size(); ++band) {
                    const float wavelength = parameters.wavelengths[band];
                    const bool thermal = stateModel ? !isOpticalWavelength(wavelength) : wavelength > 2500.0f;
                    hapke.reflectance.push_back(thermal ? surface.tirReflectance : bandValue(surface.reflectance, band, 0.20f));
                    hapke.transmittance.push_back(thermal ? surface.tirTransmittance : bandValue(surface.transmittance, band, 0.0f));
                }
                found = slotOfGround.emplace(&surface, static_cast<int32_t>(data.surfaces.size())).first;
                data.surfaces.push_back(std::move(hapke));
            }
            data.surfaceSlot[facet] = found->second;
            data.textureFactor[facet] = reflectanceTextureFactor(scene, facet);
        }
        hapkeAlbedoTable().append(data.hapkeTable);
    }
    // 2026-12-15（全波段优先，配置级三维被动/主动微波，不在界面显式展示）：仅在 microwave.enabled 或 radar.enabled 时填充面元材质表。
    if (project.microwaveConfig().enabled || project.radarConfig().enabled) {
        data.microwaveSlot.assign(data.facetCount, 0);
        std::unordered_map<uint64_t, int32_t> slotMap;
        const auto addMat = [&](histream::mw3d::SurfaceKind kind, float smc) -> int32_t {
            const uint32_t smBits = static_cast<uint32_t>(std::lround(std::clamp(smc, 0.0f, 1.0f) * 10000.0f));
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint8_t>(kind)) << 32U) | smBits;
            auto it = slotMap.find(key);
            if (it != slotMap.end()) return it->second;
            const int32_t slot = static_cast<int32_t>(data.microwaveMaterials.size());
            data.microwaveMaterials.push_back({kind, smc});
            slotMap.emplace(key, slot);
            return slot;
        };
        for (uint32_t facet = 0; facet < scene.facetCount(); ++facet)
            data.microwaveSlot[facet] = addMat(facetSurfaceKind(scene, facet), surfaceForFacet(scene, facet).soilMoisture);
    }
    facetimage::finalizeScene(data);
    return data;
}

// 作用：GPU 渲染回调（facetimage::writeImages 用）。model 为空、设备不支持光线查询或任一调用失败时抛异常，
//   由 writeImages 回退 CPU 并写 warning。CPU 后端运行时传 nullptr（直接走 CPU，不算回退）。
facetimage::GpuRenderer facetImageGpu(facetvk::FacetrtVulkan* model, const facetimage::SceneData& scene)
{
    if (model == nullptr) return {};
    return [model, &scene](const facetimage::RenderInput& input) {
        if (!model->supportsImaging())
            throw std::runtime_error("the GPU lacks hardware ray query or image.comp.spv is missing");
        facetvk::FacetImageGpuInput gpu;
        gpu.width = static_cast<uint32_t>(input.camera.width);
        gpu.height = static_cast<uint32_t>(input.camera.height);
        gpu.bandCount = static_cast<uint32_t>(input.request->bandCount);
        gpu.temperatureOutput = input.temperatureOutput;
        gpu.sunUp = input.sunUp;
        gpu.states = input.request->states;
        const bool special = input.materialStride > 0U && !scene.surfaceSlot.empty();
        gpu.facetSurface = special ? scene.surfaceSlot.data() : nullptr;
        gpu.facetTexture = special ? scene.textureFactor.data() : nullptr;
        gpu.materials = special ? input.materialTable.data() : nullptr;
        gpu.surfaceSlots = special ? static_cast<uint32_t>(scene.surfaces.size()) : 0U;
        gpu.materialStride = input.materialStride;
        gpu.bands = input.bandTable.data();
        // 着色器对方向性表面的热红外波段读每侧温度：没有温度表时不能交 GPU（越界读），抛异常走 CPU。
        if (special && input.request->sideTemperature.size() < size_t(scene.facetCount) * 4U)
            throw std::runtime_error("directional surfaces need per-side temperatures for GPU imaging");
        gpu.sideTemperature = special ? input.request->sideTemperature.data() : nullptr;
        gpu.hapkeTable = special && !scene.hapkeTable.empty() ? scene.hapkeTable.data() : nullptr;
        gpu.hapkeTableCount = special ? static_cast<uint32_t>(scene.hapkeTable.size()) : 0U;
        gpu.params = input.params.data();
        gpu.paramCount = static_cast<uint32_t>(input.params.size());
        return model->renderFacetImage(gpu);
    };
}

// 作用：把成像结果的 warning 与实际后端写进运行索引/结果说明，并打印 FACET_IMAGE 行（服务端据此登记产品）。
void reportFacetImages(const facetimage::Result& images, const char* model)
{
    for (const std::string& file : images.files)
        std::cout << "FACET_IMAGE\t" << file << std::endl;
    if (!images.backend.empty())
        std::cout << model << ": sensor images: " << images.files.size() << " file(s), backend " << images.backend << std::endl;
}

// 模块：GPU 常驻的多波段（光谱）求解。逐波段调用 solveSpectralBand，光学量/状态在 GPU 上生成。
// 输入：已加载几何与可见性图的 model、scene、parameters（波长列表、求解器类型、天空温度等）。
// 输出：写入 result：sunlit、各波段迭代数、solution（取第 0 波段）、bandRadiosity、
//       bandStates、lightEnhancement，以及 quantity/units 说明。
// 约定：光学波段输出为表观反射率（除以 参考辐照 = beam·cosθs + sky）；
//       热红外波段输出为光谱辐亮度 W m-2 sr-1 um-1，scale 取 1。
// 环境变量：STREAM_ENGINE_FACET_VALIDATE_SPECTRAL=1 时对每个波段做 GPU 与 CPU 参考的逐项校验。
void runGpuSpectral(facetvk::FacetrtVulkan& model, const Scene& scene, const FacetRTParameters& parameters,
                    const Progress& progress, RunResult& result)
{
    const auto opticsPrepBegin = Clock::now();
    prepareGpuSpectral(model, scene, result.sunlit, parameters);
    result.opticsPrepMs = milliseconds(opticsPrepBegin, Clock::now());
    result.gpuSpectral = true;
    result.wavelengths = parameters.wavelengths;
    const char* auditFlag = stream_engine::environment("STREAM_ENGINE_FACET_VALIDATE_SPECTRAL");
    const bool auditEnabled = auditFlag && std::string(auditFlag) == "1";
    std::vector<float> previousAuditRaw;
    bool previousThermal = false, allThermal = true, anyThermal = false;
    physical_flow::forBands(parameters.wavelengths.size(), [&](size_t band) {
        // Per-band light from the project settings (configureFacetRTLight);
        // thermal bands below 6 um: the absolute solar beam and sky (radiance).
        // 光学波段 scale = 1/参考辐照（把输出归一为表观反射率）；热红外或参考辐照过小时不缩放（facetRtBandLight）。
        const FacetRtBandLight light = facetRtBandLight(scene, parameters, band);
        const bool thermal = light.thermal;
        // 加速求解器时，上一波段与本波段同为光学/同为热红外则用上一波段的解作初值（热启动）。
        const bool warm = parameters.acceleratedSolver && band > 0 && previousThermal == thermal;
        allThermal = allThermal && thermal; anyThermal = anyThermal || thermal;
        const float beam = light.beam;
        const float scale = light.scale;
        const float sky = light.sky;
        progress(82 + static_cast<int>(15U * band / parameters.wavelengths.size()),
                 "GPU resident spectral solve " + std::to_string(band + 1U) + "/" + std::to_string(parameters.wavelengths.size()));
        const auto bandBegin = Clock::now();
        const auto stats = model.solveSpectralBand(static_cast<uint32_t>(band), thermal, sky, scale,
                                                   parameters.acceleratedSolver, warm, false, beam);
        result.bandTimings.push_back({static_cast<uint32_t>(band), thermal, warm && parameters.acceleratedSolver,
                                      stats.iterations, milliseconds(bandBegin, Clock::now())});
        result.spectralIterations.push_back(stats.iterations);
        if (band == 0) {
            result.solution.iterations = stats.iterations; result.solution.maxDelta = stats.maxDelta;
        }
        // 校验分支（仅 STREAM_ENGINE_FACET_VALIDATE_SPECTRAL=1）：用 CPU 重新生成光学量并用同一图、
        // 同一 sunlit 求参考解，与 GPU 的光学量、原始辐射度、输出和表面状态逐项比较；
        // 超出容差（5e-5 + 5e-6·|cpu|）抛 runtime_error。参考解只用于比较，不写入 GPU 输出。
        if (auditEnabled) {
            const auto audit = model.readSpectralAudit(static_cast<uint32_t>(band));
            std::vector<std::array<float, 2>> emission;
            std::vector<ImageReflection> image;
            const auto optics = makeSpectralOptics(scene, result.sunlit, parameters, band, &emission, &image);
            const auto check = [](float gpu, float cpu, float& maximum) {
                const float error = std::abs(gpu - cpu);
                maximum = std::max(maximum, error);
                if (!std::isfinite(gpu) || error > 5.0e-5f + 5.0e-6f * std::abs(cpu))
                    throw histream::facet::AuditMismatch("FacetRT GPU spectral shadow mismatch");
            };
            for (size_t side = 0; side < optics.size(); ++side) {
                const auto& a = audit.optics[side]; const auto& b = optics[side];
                check(a.reflectance, b.reflectance, result.spectralOpticsError);
                check(a.transmittance, b.transmittance, result.spectralOpticsError);
                check(a.emission, b.emission, result.spectralOpticsError);
                check(a.directIrradiance, b.directIrradiance, result.spectralOpticsError);
                for (size_t state = 0; state < 2; ++state)
                    check(audit.emission[side][state], emission[side][state], result.spectralOpticsError);
            }
            // Same visibility graph, sunlit mask and preceding physical band.
            // Reference results are compared, never substituted into GPU output.
            const auto referenceSolve = parameters.acceleratedSolver
                ? model.solveAccelerated(optics, sky, warm ? &previousAuditRaw : nullptr, kIterations, 8U, 1e-4f, 1.0f)
                : model.solve(optics, sky, kIterations, 1.0f);
            result.spectralIterationError = std::max(result.spectralIterationError,
                stats.iterations > referenceSolve.iterations ? stats.iterations - referenceSolve.iterations
                                                            : referenceSolve.iterations - stats.iterations);
            std::vector<float> states;
            appendSurfaceStates(scene, optics, emission, referenceSolve.radiosity,
                                beam, scale, !thermal, states, &image);
            for (size_t side = 0; side < optics.size(); ++side) {
                check(audit.raw[side], referenceSolve.radiosity[side], result.spectralRawError);
                // A1-4：期望值与 spectral.comp 的 finish() 及 appendSurfaceStates 一致，只截去负值、不设上限
                // （向阳面表观反射率可 >1）。原来 clamp 到 [0,1]，表观反射率 >1 时误报 mismatch 并中止 GPU。
                const float value = thermal ? referenceSolve.radiosity[side]
                    : std::max(0.0f, referenceSolve.radiosity[side] * scale);
                check(audit.output[side], value, result.spectralOutputError);
            }
            for (size_t k = 0; k < states.size(); ++k) check(audit.states[k], states[k], result.spectralStatesError);
            previousAuditRaw = audit.raw;
            // 参考求解会覆盖共用的 m_optics；重新上传审计前读回的光学量，供后续漫射求解使用。
            model.restoreSpectralOptics(audit.optics);
            ++result.spectralBandsChecked;
        }
        // 第 0 波段（光学）额外求一次“仅漫射”基线（solveSpectralBand 的 diffuse = true），
        // 供 readSpectralOutput 末段的 lightEnhancement 使用。
        if (band == 0 && !thermal) {
            const auto diffuseBegin = Clock::now();
            model.solveSpectralBand(0, false, sky, scale, parameters.acceleratedSolver, false, true, beam);
            result.diffuseBaselineMs = milliseconds(diffuseBegin, Clock::now());
        }
        previousThermal = thermal;
    });
    // 读回 GPU 输出，布局（n = 2·facetCount，B = 波段数，bandValues = n·B）：
    // [0, bandValues) 各波段辐射度；[bandValues, 3·bandValues) 各波段表面状态；
    // [3·bandValues, 末尾) 直射增强。第 0 波段的 n 个值同时作为 solution.radiosity。
    const auto readBegin = Clock::now();
    const auto output = model.readSpectralOutput();
    result.outputReadMs = milliseconds(readBegin, Clock::now());
    reportHapkeEnergyClosure(scene, parameters, result.sunlit, output);
    const size_t n = size_t(scene.facetCount()) * 2U, bandValues = n * parameters.wavelengths.size();
    result.solution.radiosity.assign(output.begin(), output.begin() + n);
    if (parameters.wavelengths.size() > 1)
        result.bandRadiosity.assign(output.begin(), output.begin() + bandValues);
    result.bandStates.assign(output.begin() + bandValues, output.begin() + 3U * bandValues);
    result.lightEnhancement.assign(output.begin() + 3U * bandValues, output.end());
    // 按波段构成标注输出物理量与单位。
    if (allThermal) { result.quantity = "spectral radiance"; result.units = "W m-2 sr-1 um-1"; }
    else if (!anyThermal) { result.quantity = "reflectance"; result.units = "1"; }
    else { result.quantity = "reflectance and spectral radiance"; result.units = "band-dependent"; }
}

// 模块：Vulkan GPU 路径的完整流程。spectralParameters 为空时走单波段（宽波段）求解，
//       非空时走光谱求解；返回含耗时、图诊断、sunlit、辐射度与直射增强的 RunResult。
// 步骤：建设备/上传几何 → GPU 构建可见性图 → 受光比例 → 求解（见下方三个分支）。
RunResult runGpu(const Scene& scene,
                 const std::string& shaderDirectory,
                 const Progress& progress,
                 const FacetRTParameters* spectralParameters = nullptr,
                 uint32_t gpuIndex = 0U)
{
    RunResult result;
    result.backend = "Vulkan GPU";
    const auto totalBegin = Clock::now();
    progress(3, "Creating Vulkan device and GPU buffers");
    // 步骤 1：用场景的光栅尺寸、每像素最大片元层数、周期邻块数、周期尺寸与设备序号配置 GPU 模型。
    facetvk::Config config{};
    config.rasterWidth = scene.visibilityRasterSize;
    config.rasterHeight = scene.visibilityRasterSize;
    config.maxFragmentsPerPixel = scene.visibilityRasterLayers;
    config.enableValidation = false;
    config.periodicNeighborCount = scene.periodicNeighborCount;
    config.periodicSizeX = scene.periodicSizeX;
    config.periodicSizeZ = scene.periodicSizeZ;
    config.visibilityBackend = scene.visibilityBackend;
    // A1-3：FacetRT 与 FacetEB 一致，尊重工程 <GPU>（control.gpu）指定的设备序号。
    config.gpuIndex = gpuIndex;

    const auto gpuInitBegin = Clock::now();
    auto model = std::make_shared<facetvk::FacetrtVulkan>();
    model->initialize(config, shaderDirectory);
    model->setGeometry(scene.vertices);
    model->setGroundFacets(scene.leafFacetCount);
    result.gpuInitMs = milliseconds(gpuInitBegin, Clock::now());
    progress(10, "GPU visibility graph: 40 directions at " +
                     std::to_string(scene.visibilityRasterSize) + " x " +
                     std::to_string(scene.visibilityRasterSize));
    const auto visibilityBegin = Clock::now();
    result.graph = model->buildVisibilityGraph(makeHemisphereDirections());
    if (const char* dump = stream_engine::environment("STREAM_ENGINE_FACET_DUMP_GRAPH"); dump && *dump) model->dumpGraph(dump);
    const auto visibilityEnd = Clock::now();
    progress(70, groundEscapeLog(result.graph));
    result.visibilityMs = milliseconds(visibilityBegin, visibilityEnd);

    // 步骤 3：太阳方向的受光比例，缺样本的 side 用邻近值补全（与 CPU 路径相同）。
    progress(72, "GPU sunlight visibility raster");
    const auto sunlightBegin = Clock::now();
    result.sunlit = model->computeSunlitFraction(sunDirection(scene));
    fillUnsampledSunlit(scene, result.sunlit);
    result.graph = model->lastVisibilityGraph();
    const auto sunlightEnd = Clock::now();
    result.sunlightMs = milliseconds(sunlightBegin, sunlightEnd);

    const auto solveBegin = Clock::now();
    // 步骤 4：求解有三个分支：
    //   a) 单波段：GPU Jacobi 求含直射解，再求去直射的漫射基线，两者之差为直射增强；
    //   b) 光谱且未指定 STREAM_ENGINE_FACET_SPECTRAL_BACKEND=cpu：runGpuSpectral（光学量在 GPU 上生成）；
    //   c) 光谱且指定为 cpu：光学量/状态在 CPU 上逐波段生成，仍调用 GPU 的 solve 求辐射度。
    if (spectralParameters == nullptr) {
        progress(82, "GPU Jacobi radiosity: 64 iterations");
        const std::vector<facetvk::SurfaceOptics> optics =
            makeOptics(scene, result.sunlit);
        result.solution =
            model->solve(optics, scene.skyDiffuseIrradiance, kIterations, 1.0f);
        progress(98, "GPU diffuse baseline and direct-light enhancement");
        const facetvk::SolveResult diffuseSolution =
            model->solve(withoutDirectLight(optics), scene.skyDiffuseIrradiance,
                        kIterations, 1.0f);
        result.lightEnhancement =
            lightEnhancement(result.solution.radiosity,
                             diffuseSolution.radiosity);
    } else if (const char* selected = stream_engine::environment("STREAM_ENGINE_FACET_SPECTRAL_BACKEND");
               selected == nullptr || std::string(selected) != "cpu") {
        runGpuSpectral(*model, scene, *spectralParameters, progress, result);
    } else {
        result.wavelengths = spectralParameters->wavelengths;
        const size_t surfaceCount = static_cast<size_t>(scene.facetCount()) * 2U;
        const bool multiBand = spectralParameters->wavelengths.size() > 1U;
        if (multiBand) {
            result.bandRadiosity.reserve(
                surfaceCount * spectralParameters->wavelengths.size());
        }
        result.lightEnhancement.assign(surfaceCount, 0.0f);
        bool allThermal = true;
        bool anyThermal = false;
        bool previousBandWasThermal = false;
        bool hasPreviousBand = false;
        std::vector<float> previousRawRadiosity;
        // 分支 c 的逐波段循环：生成光学量 → 求解（加速求解器可用上一波段解作初值）→
        // 收集表面状态 → 光学波段除以参考辐照转为表观反射率 → 第 0 波段额外求漫射基线。
        physical_flow::forBands(spectralParameters->wavelengths.size(), [&](size_t band) {
            // Per-band light, identical to runGpuSpectral (facetRtBandLight).
            const FacetRtBandLight light = facetRtBandLight(scene, *spectralParameters, band);
            const bool thermal = light.thermal;
            const float bandBeam = light.beam;
            const float opticalReferenceIrradiance = light.reference;
            allThermal = allThermal && thermal;
            anyThermal = anyThermal || thermal;
            progress(82 + static_cast<int>(
                15U * band / spectralParameters->wavelengths.size()),
                std::string(spectralParameters->acceleratedSolver
                    ? "GPU accelerated spectral solve "
                    : "GPU traditional spectral solve ") +
                std::to_string(band + 1U) + "/" +
                std::to_string(spectralParameters->wavelengths.size()));
            std::vector<std::array<float, 2>> stateEmission;
            std::vector<ImageReflection> image;
            const std::vector<facetvk::SurfaceOptics> optics =
                makeSpectralOptics(scene, result.sunlit,
                                   *spectralParameters, band, &stateEmission, &image);
            const float skyRadiance = light.sky;
            const std::vector<float>* initialRadiosity =
                spectralParameters->acceleratedSolver && hasPreviousBand &&
                previousBandWasThermal == thermal
                    ? &previousRawRadiosity : nullptr;
            facetvk::SolveResult bandSolution =
                spectralParameters->acceleratedSolver
                    ? model->solveAccelerated(
                          optics, skyRadiance, initialRadiosity,
                          kIterations, 8U, 1.0e-4f, 1.0f)
                    : model->solve(
                          optics, skyRadiance, kIterations, 1.0f);
            if (spectralParameters->acceleratedSolver) {
                // Preserve physical radiosity as the next-band initial state.
                // Apparent-reflectance conversion below is output-only.
                previousRawRadiosity = bandSolution.radiosity;
                previousBandWasThermal = thermal;
                hasPreviousBand = true;
            }
            appendSurfaceStates(scene, optics, stateEmission, bandSolution.radiosity,
                                bandBeam,
                                thermal || opticalReferenceIrradiance <= 1.0e-8f
                                    ? 1.0f : 1.0f / opticalReferenceIrradiance,
                                !thermal, result.bandStates, &image);
            // The optical solver returns outgoing radiosity.  Image products
            // require dimensionless apparent reflectance, referenced to the
            // same direct and diffuse illumination used by this solve.
            if (!thermal && opticalReferenceIrradiance > 1.0e-8f) {
                for (float& value : bandSolution.radiosity) {
                    value = std::max(
                        value / opticalReferenceIrradiance, 0.0f);
                }
            }
            if (multiBand) {
                result.bandRadiosity.insert(
                    result.bandRadiosity.end(),
                    bandSolution.radiosity.begin(), bandSolution.radiosity.end());
            }
            // 第 0 波段的解作为主解 result.solution；光学波段还用去直射的漫射解来计算直射增强。
            if (band == 0U) {
                result.solution = bandSolution;
                if (!thermal) {
                    facetvk::SolveResult diffuseSolution =
                        spectralParameters->acceleratedSolver
                            ? model->solveAccelerated(
                                  withoutOpticalDirectLight(optics), skyRadiance,
                                  nullptr, kIterations, 8U, 1.0e-4f, 1.0f)
                            : model->solve(
                                  withoutOpticalDirectLight(optics), skyRadiance,
                                  kIterations, 1.0f);
                    if (opticalReferenceIrradiance > 1.0e-8f) {
                        for (float& value : diffuseSolution.radiosity) {
                            value = std::max(
                                value / opticalReferenceIrradiance, 0.0f);
                        }
                    }
                    result.lightEnhancement = lightEnhancement(
                        bandSolution.radiosity, diffuseSolution.radiosity);
                }
            }
        });
        if (allThermal) {
            result.quantity = "spectral radiance";
            result.units = "W m-2 sr-1 um-1";
        } else if (!anyThermal) {
            result.quantity = "reflectance";
            result.units = "1";
        } else {
            result.quantity = "reflectance and spectral radiance";
            result.units = "band-dependent";
        }
    }
    const auto solveEnd = Clock::now();
    result.solveMs = milliseconds(solveBegin, solveEnd);
    result.totalMs = milliseconds(totalBegin, solveEnd);
    result.gpuModel = model;
    progress(100, "Vulkan GPU complete");
    return result;
}

// 二进制旁路文件（control.facetOutputFormat = binary，格式见 docs/facet-binary-output.md）：
// 长度 > 1024 的 float 数组写入与 JSON 同主名的 .bin（小端 float32，每个数组 16 字节对齐），
// JSON 里该字段换成 {"file","offset","length","dtype","shape"} 描述符。
class BinarySidecar {
public:
    static constexpr size_t kMinimumElements = 1024;
    // 启用外置二进制数组时，从 JSON 输出路径派生伴随文件路径。
    BinarySidecar(const std::string& jsonFile, bool enabled) : m_enabled(enabled)
    {
        if (!enabled) return;
        std::filesystem::path path(jsonFile);
        path.replace_extension(".bin");
        m_name = path.filename().generic_string();
        m_file.open(path, std::ios::binary | std::ios::trunc);
        if (!m_file) throw std::runtime_error("Cannot write binary result: " + path.string());
    }
    // 查询本次输出是否允许把数组写入伴随文件。
    bool enabled() const { return m_enabled; }
    // 仅当启用外置且数组长度严格超过阈值时转为二进制。
    bool takes(size_t count) const { return m_enabled && count > kMinimumElements; }
    // 返回写入 JSON 引用的伴随文件名。
    const std::string& name() const { return m_name; }
    // 读取当前二进制写入偏移，单位为字节。
    uint64_t bytes() const { return m_position; }
    // 写入 count 个 float，返回 JSON 描述符文本；shape 乘积与 count 不符时退化为一维。
    std::string write(const float* data, size_t count, std::vector<size_t> shape)
    {
        std::string descriptor = begin(count, std::move(shape));
        append(data, count);
        return descriptor;
    }
    // 分块写入：先 begin（补齐对齐、返回描述符），再多次 append 共 count 个 float。
    std::string begin(size_t count, std::vector<size_t> shape)
    {
        static const char zeros[16] = {};
        const uint64_t pad = (16U - m_position % 16U) % 16U;
        if (pad != 0U) m_file.write(zeros, static_cast<std::streamsize>(pad));
        m_position += pad;
        const uint64_t offset = m_position;
        size_t product = 1;
        for (size_t extent : shape) product *= extent;
        if (shape.empty() || product != count) shape = {count};
        std::ostringstream text;
        text << "{\"file\":\"" << m_name << "\",\"offset\":" << offset << ",\"length\":" << count
             << ",\"dtype\":\"float32\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) text << (i ? "," : "") << shape[i];
        text << "]}";
        return text.str();
    }
    // 顺序写入浮点数组并推进字节偏移。
    void append(const float* data, size_t count)
    {
        m_file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
        m_position += uint64_t(count) * sizeof(float);
    }
    // 完成伴随文件写入并检查关闭时报告的输出错误。
    void close()
    {
        if (!m_enabled) return;
        m_file.close();
        if (!m_file) throw std::runtime_error("Cannot finish binary result " + m_name);
    }
private:
    bool m_enabled{};
    std::string m_name;
    std::ofstream m_file;
    uint64_t m_position{};
};

// 把顶点位置（每顶点 xyz）分块追加到旁路文件（避免复制整个数组）。
void appendVertexPositions(BinarySidecar& sidecar, const Scene& scene)
{
    constexpr size_t kChunkVertices = 1U << 20;
    std::vector<float> chunk;
    chunk.reserve(kChunkVertices * 3U);
    for (size_t index = 0; index < scene.vertices.size(); ++index) {
        const float* p = scene.vertices[index].position;
        chunk.push_back(p[0]);
        chunk.push_back(p[1]);
        chunk.push_back(p[2]);
        if (chunk.size() == kChunkVertices * 3U) {
            sidecar.append(chunk.data(), chunk.size());
            chunk.clear();
        }
    }
    if (!chunk.empty()) sidecar.append(chunk.data(), chunk.size());
}

// 在已打开的流里预留一个固定宽度的数字位置，写完整个文件后回填（用于“写出耗时”和“文件字节数”，
// 它们只有写完才知道）。回填后仍是合法 JSON（数字前有空白）。
struct NumberSlot {
    std::streampos position{};
    static constexpr int kWidth = 18;
};

// 记录文件偏移并为待定数值预留定宽空间。
NumberSlot reserveNumber(std::ofstream& out)
{
    NumberSlot slot{out.tellp()};
    out << std::string(NumberSlot::kWidth, ' ');
    return slot;
}

// 将最终整数或浮点值回填到先前保留的定宽位置。
void patchNumber(std::ofstream& out, const NumberSlot& slot, double value, bool integer = false)
{
    char text[40];
    if (integer) std::snprintf(text, sizeof(text), "%*llu", NumberSlot::kWidth, static_cast<unsigned long long>(value));
    else std::snprintf(text, sizeof(text), "%*.3f", NumberSlot::kWidth, value);
    const std::streampos end = out.tellp();
    out.seekp(slot.position);
    out.write(text, NumberSlot::kWidth);
    out.seekp(end);
}

// 按实际运行路径标记可见性、图构建和辐射求解后端。
ProjectJson::Json facetRadiationStages(bool gpu, const std::string& visibility, const std::string& graphBuild)
{
    return {{"radiation", gpu ? "gpu" : "cpu"}, {"visibility", visibility}, {"graphBuild", graphBuild}};
}

// 结合波段求解与输出方式构造面元运行摘要。
ProjectJson::Json facetRtExecution(const RunResult& result, bool binary)
{
    const bool gpu = result.backend == "Vulkan GPU";
    const char* spectral = result.gpuSpectral ? "gpu" : "cpu";
    auto execution = facetRadiationStages(gpu, gpu ? result.graph.visibilityBackend : "cpu-raster", result.graph.graphBuild);
    execution.update(ProjectJson::Json{
        {"outputFormat", binary ? "binary" : "json"}, {"spectralOptics", spectral}, {"surfaceStates", spectral},
        {"bandNormalization", spectral}, {"spectralStateDeviceResident", result.gpuSpectral}, {"spectralConvergence", spectral},
        {"spectralTables", "cpu once per material and band"}, {"resultWriting", "cpu"}});
    return execution;
}

// 将可见性图诊断整理成质量字段，供检查未覆盖表面和采样情况。
ProjectJson::Json facetVisibilityQuality(const facetvk::GraphDiagnostics& graph)
{
    return {{"visibilityBackend", graph.visibilityBackend}, {"receivingSides", graph.receivingSides},
        {"resampledVisibilitySides", graph.resampledSides},
        {"resampleRaysPerSide", graph.resampleRaysPerSide}, {"resampleSkippedSides", graph.resampleSkippedSides},
        {"zeroVisibilitySampleSides", graph.zeroSampleSides}, {"zeroVisibilitySamples", graph.receivingSides != 0U
            ? static_cast<double>(graph.zeroSampleSides) / graph.receivingSides : 0.0},
        // 2026-12-09：补采样之后仍没有样本的接收侧占比（服务端据此提示）。
        {"unresolvedVisibilitySamples", graph.receivingSides != 0U
            ? static_cast<double>(graph.zeroSampleSides - (std::min)(graph.zeroSampleSides, graph.resampledSides))
                / graph.receivingSides : 0.0}};
}

// 输出带协议版本的阶段执行记录，区分请求后端和实际后端。
void printFacetStages(const char* solver, Backend requested, const ProjectJson::Json& execution,
                      const ProjectJson::Json& visibilityHistory = nullptr)
{
    ProjectJson::Json stages{{"schemaVersion", 1}, {"solver", solver},
        {"requestedBackend", histream::facet::backendName(requested)}, {"stages", execution}};
    if (!visibilityHistory.is_null()) stages["visibilityHistory"] = visibilityHistory;
    std::cout << "FACET_STAGE_BACKENDS\t" << jsonDump(stages) << std::endl;  // A1-1：stages 含 fallback 文字
}

// 作用：把 RunResult 写成 Web 前端读取的 JSON 文件（UTF-8 文本，浮点保留 9 位有效数字）。
// 内容：backend/quantity/units、执行位置（execution）、质量摘要（quality）、光谱校验统计、面元数与顶点位置、
//       图诊断（graph）、分阶段耗时（timing）、迭代数与 maxDelta，以及数组字段
//       wavelengths、sunlit、radiosity、lightEnhancement、bandRadiosity、bandStates。
//       bandRadiosity/bandStates 为空时不写；数组中出现非有限值会抛 runtime_error。
// binary = true：大数组写入旁路 .bin，JSON 只留元数据与描述符（见 BinarySidecar）。
void writeWebResult(const std::string& fileName,
                    const Scene& scene,
                    RunResult& result,
                    bool binary,
                    const ProjectJson::Json& execution)
{
    const auto writeBegin = Clock::now();
    std::ofstream output(fileName, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot write web result: " + fileName);
    }
    BinarySidecar sidecar(fileName, binary);
    NumberSlot binaryBytesSlot{};
    output << std::setprecision(9) << "{\n";
    if (binary) {
        output << "  \"format\": \"binary\",\n  \"formatVersion\": 1,\n  \"binaryFile\": \"" << sidecar.name()
               << "\",\n  \"binaryBytes\": ";
        binaryBytesSlot = reserveNumber(output);
        output << ",\n";
    }
    output << "  \"backend\": \"" << result.backend << "\",\n"
           << "  \"quantity\": \"" << result.quantity << "\",\n"
           << "  \"units\": \"" << result.units << "\",\n"
           << "  \"execution\": " << jsonDump(execution) << ",\n"  // A1-1：execution 含 fallback 文字
           << "  \"quality\": {\"visibilityBackend\":\""
           << (result.backend == "Vulkan GPU" ? result.graph.visibilityBackend : std::string("cpu-raster"))
           << "\",\"receivingSides\":" << result.graph.receivingSides
           << ",\"resampledVisibilitySides\":" << result.graph.resampledSides
           << ",\"resampleRaysPerSide\":" << result.graph.resampleRaysPerSide
           << ",\"resampleSkippedSides\":" << result.graph.resampleSkippedSides
           << ",\"zeroVisibilitySampleSides\":" << result.graph.zeroSampleSides
           << ",\"zeroVisibilitySamples\":"
           << (result.graph.receivingSides != 0U
                   ? static_cast<double>(result.graph.zeroSampleSides) / result.graph.receivingSides : 0.0)
           // 2026-12-09：补采样之后仍没有样本的接收侧占比（服务端据此提示；zeroVisibilitySamples 是补采样前的值）。
           << ",\"unresolvedVisibilitySamples\":"
           << (result.graph.receivingSides != 0U
                   ? static_cast<double>(result.graph.zeroSampleSides
                         - (std::min)(result.graph.zeroSampleSides, result.graph.resampledSides)) / result.graph.receivingSides
                   : 0.0)
           << "},\n"
           << "  \"spectralVerification\": {\"enabled\":" << (result.spectralBandsChecked > 0 ? "true" : "false")
           << ",\"bandsChecked\":" << result.spectralBandsChecked
           << ",\"status\":\"" << (result.spectralBandsChecked > 0 ? "PASS" : "not_run") << "\""
           << ",\"maxAbsOptics\":" << result.spectralOpticsError << ",\"maxAbsRawRadiosity\":" << result.spectralRawError
           << ",\"maxAbsSurfaceStates\":" << result.spectralStatesError << ",\"maxAbsOutput\":" << result.spectralOutputError
           << ",\"maxAbsIterationCountDifference\":" << result.spectralIterationError
           << ",\"sameGraphAndSunlit\":" << (result.spectralBandsChecked > 0 ? "true" : "false") << "},\n"
           << "  \"facetCount\": " << scene.facetCount() << ",\n"
           << "  \"leafFacetCount\": " << scene.leafFacetCount << ",\n"
           << "  \"vertexPositions\": ";
    if (binary) {
        output << sidecar.begin(scene.vertices.size() * 3U, {scene.facetCount(), 3U, 3U});
        appendVertexPositions(sidecar, scene);
    } else {
        output << '[';
        for (size_t index = 0; index < scene.vertices.size(); ++index) {
            if (index != 0U) {
                output << ',';
            }
            const auto& vertex = scene.vertices[index];
            output << vertex.position[0] << ',' << vertex.position[1] << ',' << vertex.position[2];
        }
        output << ']';
    }
    const auto& graphDiagnostics = result.graph;
    output << ",\n"
           << "  \"graph\": {"
           << "\"directedEdges\":" << result.graph.directedEdgeCount << ","
           << "\"closureError\":" << result.graph.maxClosureError << ","
           << "\"fragmentOverflow\":" << result.graph.fragmentOverflow << ","
           << "\"hashOverflow\":" << result.graph.hashOverflow << ","
           << "\"lowerBoundary\":" << groundEscapeJson(result.graph).dump() << "},\n"
           << "  \"timing\": {"
           << "\"totalMs\":" << result.totalMs << ","
           << "\"setupMs\":" << result.setupMs << ","
           << "\"setupStages\":{\"objReadMs\":" << g_setupStages.objReadMs
           << ",\"instanceExpandMs\":" << g_setupStages.expandMs
           << ",\"placements\":" << g_setupStages.placements
           << ",\"groundMs\":" << g_setupStages.groundMs
           << ",\"finalizeMs\":" << g_setupStages.finalizeMs << "},"
           << "\"gpuInitMs\":" << result.gpuInitMs << ","
           << "\"visibilityMs\":" << result.visibilityMs << ","
           << "\"visibilityStages\":{\"backend\":\"" << graphDiagnostics.visibilityBackend
           << "\",\"accelerationBuildMs\":" << graphDiagnostics.accelerationBuildMs
           << ",\"passesMs\":" << graphDiagnostics.visibilityPassesMs
           << ",\"countReadbackMs\":" << graphDiagnostics.countReadbackMs
           << ",\"graphBuild\":\"" << graphDiagnostics.graphBuild
           << "\",\"csrBuildMs\":" << graphDiagnostics.graphBuildMs
           << ",\"finalizeMs\":" << graphDiagnostics.graphFinalizeMs << "},"
           << "\"sunlightMs\":" << result.sunlightMs << ","
           << "\"opticsPrepMs\":" << result.opticsPrepMs << ","
           << "\"solveMs\":" << result.solveMs << ","
           << "\"diffuseBaselineMs\":" << result.diffuseBaselineMs << ","
           << "\"outputReadMs\":" << result.outputReadMs << ","
           << "\"bandSolves\":[";
    for (size_t i = 0; i < result.bandTimings.size(); ++i) {
        const auto& band = result.bandTimings[i];
        output << (i ? "," : "") << "{\"band\":" << band.band << ",\"thermal\":" << (band.thermal ? "true" : "false")
               << ",\"warmStart\":" << (band.warmStart ? "true" : "false") << ",\"iterations\":" << band.iterations
               << ",\"ms\":" << band.ms << "}";
    }
    output << "],\"outputWriteMs\":";
    const NumberSlot writeSlot = reserveNumber(output);
    output << ",\"wallMs\":";
    const NumberSlot wallSlot = reserveNumber(output);
    output << "},\n"
           << "  \"iterations\": " << result.solution.iterations << ",\n"
           << "  \"maxDelta\": " << result.solution.maxDelta << ",\n";

    // 写一个浮点数组字段：用 to_chars 批量序列化到 64 KiB 缓冲再写出（避免逐值的 ostream 开销）；
    // 二进制模式下长数组写旁路文件。
    // A1-8（健壮优先）：与 FacetEB 一致，个别非有限值不再抛异常丢掉整次结果；
    // JSON 模式写 null，二进制模式原样写 float，累计计数并在结束时告警。
    uint64_t nonFiniteCount = 0;
    std::vector<std::string> nonFiniteFields;
    const auto writeArray = [&output, &sidecar, &nonFiniteCount, &nonFiniteFields](
                                const char* name,
                                const std::vector<float>& values,
                                bool trailingComma,
                                std::vector<size_t> shape = {}) {
        uint64_t fieldNonFinite = 0;
        output << "  \"" << name << "\": ";
        if (sidecar.takes(values.size())) {
            for (float value : values)
                if (!std::isfinite(value)) ++fieldNonFinite;
            if (fieldNonFinite > 0) {
                nonFiniteCount += fieldNonFinite;
                nonFiniteFields.push_back(std::string(name) + "(" + std::to_string(fieldNonFinite) + ")");
            }
            output << sidecar.write(values.data(), values.size(), std::move(shape)) << (trailingComma ? "," : "") << '\n';
            return;
        }
        output << '[';
        // Keep nine significant digits, as setprecision(9) did, while avoiding
        // millions of locale-aware ostream conversions for dense spectra.
        std::array<char, 65536> buffer{};
        char* cursor = buffer.data();
        const auto flush = [&]() {
            output.write(buffer.data(), cursor - buffer.data());
            cursor = buffer.data();
        };
        for (size_t i = 0; i < values.size(); ++i) {
            if (buffer.data() + buffer.size() - cursor < 64) flush();
            if (i != 0U) *cursor++ = ',';
            if (!std::isfinite(values[i])) {
                ++fieldNonFinite;
                std::memcpy(cursor, "null", 4);
                cursor += 4;
                continue;
            }
            const auto written = std::to_chars(cursor, buffer.data() + buffer.size(), values[i], std::chars_format::general, 9);
            if (written.ec != std::errc{}) throw std::runtime_error("Cannot serialize FacetRT output field");
            cursor = written.ptr;
        }
        flush();
        if (fieldNonFinite > 0) {
            nonFiniteCount += fieldNonFinite;
            nonFiniteFields.push_back(std::string(name) + "(" + std::to_string(fieldNonFinite) + ")");
        }
        output << ']' << (trailingComma ? "," : "") << '\n';
    };
    const size_t sides = size_t(scene.facetCount()) * 2U;
    const size_t bands = std::max<size_t>(result.wavelengths.size(), 1U);
    writeArray("wavelengths", result.wavelengths, true);
    writeArray("sunlit", result.sunlit, true, {sides});
    writeArray("radiosity", result.solution.radiosity, true, {sides});
    writeArray("lightEnhancement", result.lightEnhancement,
               !result.bandRadiosity.empty() || !result.bandStates.empty(), {sides});
    if (!result.bandRadiosity.empty()) {
        writeArray("bandRadiosity", result.bandRadiosity, !result.bandStates.empty(), {bands, sides});
    }
    if (!result.bandStates.empty()) {
        writeArray("bandStates", result.bandStates, false, {bands, sides, 2U});
    }
    if (nonFiniteCount > 0) {
        std::string fieldSummary;
        for (size_t i = 0; i < nonFiniteFields.size(); ++i) {
            if (i > 0) fieldSummary += ", ";
            fieldSummary += nonFiniteFields[i];
        }
        std::cerr << "facetrt: warning: " << nonFiniteCount
                  << " non-finite output value(s) written as " << (binary ? "NaN/Inf (binary)" : "null")
                  << " in " << fieldSummary << '\n';
    }
    output << "}\n";
    sidecar.close();
    const double writeMs = milliseconds(writeBegin, Clock::now());
    if (binary) patchNumber(output, binaryBytesSlot, static_cast<double>(sidecar.bytes()), true);
    patchNumber(output, writeSlot, writeMs);
    patchNumber(output, wallSlot, result.setupMs + result.totalMs + writeMs);
    output.close();
    if (!output) throw std::runtime_error("Cannot finish web result: " + fileName);
    result.outputWriteMs = writeMs;
}


// ---------------------------------------------------------------------------------------------
// 模块：配置级三维主动传感器（激光雷达 configuration.lidar、毫米波雷达 configuration.mmwave；2026-12-16 接入面元）。
// 与 RayTracing 同一核心（shared/physics/lidar.cpp、mmwave_radar.cpp）；几何为面元世界坐标三角形（地面面元 = 背景），
// 按光学/表面属性把面元分组成若干网格（单位实例）。激光雷达的激光波长光学取材质 400–2400 nm 1 nm 宽谱
// （energyReflectance/energyTransmittance，与成像波段同一 Compo::resolveSpectrals）；毫米波雷达表面类别与微波同一分类
// （facetSurfaceKind），水体温度：FacetRT 取材质受光/阴影温度，FacetEB 取最后一个已完成节点的正面受光/阴影温度。
// 全部节点之后运行一次；未启用时零开销；任何失败只写 warning，不影响面元结果与退出码。
std::array<double, 2> facetLaserOptics(const SurfaceParameters& surface, double wavelengthNm)
{
    const auto& r = surface.energyReflectance;
    const auto& t = surface.energyTransmittance;
    if (!r.empty()) {
        const double position = std::clamp(wavelengthNm - 400.0, 0.0, static_cast<double>(r.size() - 1U));
        const size_t lo = static_cast<size_t>(std::floor(position));
        const size_t hi = std::min(lo + 1U, r.size() - 1U);
        const double f = position - static_cast<double>(lo);
        const auto at = [&](const std::vector<float>& v, double fallback) {
            if (v.size() != r.size()) return fallback;
            return static_cast<double>(v[lo]) * (1.0 - f) + static_cast<double>(v[hi]) * f;
        };
        return {at(r, 0.2), at(t, 0.0)};
    }
    return {surface.reflectance.empty() ? 0.2 : surface.reflectance.front(),
            surface.transmittance.empty() ? 0.0 : surface.transmittance.front()};
}

// 作用：按分组键把面元拆成若干网格（世界坐标三角形、单位实例）；groupOf(facet) 返回组号，-1 = 跳过。
histream::rayscene::Input facetRayScene(const Scene& scene, float sizeNorth, float sizeEast,
                                        const std::vector<int32_t>& groupOf, size_t groups,
                                        const std::vector<char>& groundOfGroup)
{
    histream::rayscene::Input input;
    input.sizeNorth = sizeNorth;
    input.sizeEast = sizeEast;
    input.meshes.resize(groups);
    input.ground = groundOfGroup;
    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
        const int32_t g = groupOf[facet];
        if (g < 0) continue;
        histream::raytracing::Triangle triangle;
        for (size_t k = 0; k < 3U; ++k) {
            const auto& v = scene.vertices[size_t(facet) * 3U + k];
            triangle.vertices[k] = {v.position[0], v.position[1], v.position[2]};
        }
        input.meshes[size_t(g)].push_back(triangle);
    }
    for (size_t g = 0; g < groups; ++g)
        if (!input.meshes[g].empty()) input.instances.push_back({g, {}, {}});
    return input;
}

// 返回实际写成功的产品文件（相对 outputDirectory 的 UTF-8 路径；2026-12-15：供 faceteb_run.json products 登记）。
std::vector<std::string> runFacetActiveSensors(const ProjectJson& project, const Scene& scene,
                           const std::array<std::vector<float>, 2>* stateTemperature,
                           const std::filesystem::path& outputDirectory, const char* tag)
{
    std::vector<std::string> products;
    // 2026-12-15：lidar::Result / mmwave::Result::files 为 UTF-8 绝对路径，换成相对输出目录的产品名。
    const auto addProducts = [&](const std::vector<std::string>& files) {
        for (const auto& file : files) {
            const auto path = std::filesystem::u8path(file);
            auto relative = path.lexically_relative(outputDirectory);
            if (relative.empty() || relative.native().empty() || *relative.begin() == "..") relative = path.filename();
            const auto u8 = relative.generic_u8string();
            products.emplace_back(u8.begin(), u8.end());
        }
    };
    histream::lidar::Config lidar;
    histream::mmwave::Config mmwave;
    try {
        lidar = project.lidarConfig();
        mmwave = project.mmwaveConfig();
    } catch (const std::exception& error) {
        std::cerr << tag << ": warning: LiDAR/mmWave configuration could not be read (" << error.what() << ")\n";
        return products;
    }
    if (!lidar.enabled && !mmwave.enabled) return products;
    const float sizeNorth = std::max(1e-6f, ProjectJson::number(project.scene(), "x", 1.0f));
    const float sizeEast = std::max(1e-6f, ProjectJson::number(project.scene(), "y", 1.0f));
    int threads = 0;
    if (const char* value = stream_engine::environment("STREAM_ENGINE_CPU_THREADS"); value && *value)
        threads = std::max(0, std::atoi(value));
    const uint32_t facets = scene.facetCount();
    const auto quantise = [](double value, double step) { return static_cast<int64_t>(std::llround(value / step)); };

    if (lidar.enabled) try {
        std::cout << "LIDAR\t开始激光雷达点云模拟（面元，平台 " << histream::lidar::platformName(lidar.platform)
                  << "，波长 " << lidar.wavelengthNm << " nm）" << std::endl;
        if (lidar.wavelengthNm > 2400.0)
            lidar.warnings.push_back("面元材质宽谱只到 2400 nm，激光波长处取 2400 nm 的值");
        std::map<std::tuple<int, int, int64_t, int64_t>, int32_t> groupKey;
        std::vector<int32_t> groupOf(facets, -1);
        std::vector<histream::lidar::MeshOptics> optics;
        std::vector<char> ground;
        for (uint32_t facet = 0; facet < facets; ++facet) {
            const bool isGround = facet >= scene.leafFacetCount;
            const int kind = static_cast<int>(facetSurfaceKind(scene, facet));
            auto rt = facetLaserOptics(surfaceForFacet(scene, facet), lidar.wavelengthNm);
            // 只有植被叶片按透射率穿透；其余固体视为不透明（与 RayTracing 激光雷达同一约定）。
            if (kind != static_cast<int>(histream::mw3d::SurfaceKind::Vegetation)) rt[1] = 0.0;
            const auto key = std::make_tuple(kind, isGround ? 1 : 0, quantise(rt[0], 1e-4), quantise(rt[1], 1e-4));
            auto found = groupKey.find(key);
            if (found == groupKey.end()) {
                found = groupKey.emplace(key, static_cast<int32_t>(optics.size())).first;
                histream::lidar::MeshOptics o;
                o.reflectance = rt[0];
                o.transmittance = rt[1];
                o.kind = kind;
                o.ground = isGround;
                optics.push_back(o);
                ground.push_back(isGround ? 1 : 0);
            }
            groupOf[facet] = found->second;
        }
        auto geometry = facetRayScene(scene, sizeNorth, sizeEast, groupOf, optics.size(), ground);
        histream::lidar::SceneInput input;
        input.sizeNorth = geometry.sizeNorth;
        input.sizeEast = geometry.sizeEast;
        input.meshes = std::move(geometry.meshes);
        input.instances = std::move(geometry.instances);
        input.optics = std::move(optics);
        const auto result = histream::lidar::simulate(lidar, std::move(input), outputDirectory.string(), threads);
        std::cout << "LIDAR\t完成：脉冲 " << result.pulses << "，有回波 " << result.pulsesWithReturn << "，点数 " << result.points << std::endl;
        for (const auto& file : result.files) std::cout << "LIDAR\t输出 " << file << std::endl;
        addProducts(result.files);  // 2026-12-15
        for (const auto& warning : result.warnings) std::cerr << tag << ": warning: LiDAR: " << warning << '\n';
    } catch (const std::exception& error) {
        std::cerr << tag << ": warning: LiDAR simulation failed (" << error.what() << "); continuing\n";
    }

    if (mmwave.enabled) try {
        if (mmwave.surface.bands.empty()) throw std::runtime_error("surface band is invalid");
        std::cout << "MMWAVE\t开始毫米波雷达点云模拟（面元，平台 " << histream::mmwave::platformName(mmwave.platform) << "，"
                  << mmwave.frequencyGHz << " GHz）" << std::endl;
        std::map<std::tuple<int, int, int64_t, int64_t>, int32_t> groupKey;
        std::vector<int32_t> groupOf(facets, -1);
        std::vector<histream::mmwave::MeshProps> props;
        std::vector<char> ground;
        for (uint32_t facet = 0; facet < facets; ++facet) {
            const SurfaceParameters& surface = surfaceForFacet(scene, facet);
            const bool isGround = facet >= scene.leafFacetCount;
            const int kind = static_cast<int>(facetSurfaceKind(scene, facet));
            double temperature = 293.15;
            if (kind == static_cast<int>(histream::mw3d::SurfaceKind::Water)) {
                const size_t side = size_t(facet) * 2U;  // 正面
                if (stateTemperature && side < (*stateTemperature)[0].size() && side < (*stateTemperature)[1].size())
                    temperature = histream::mw3d::radarSurfaceTemperatureK((*stateTemperature)[0][side], (*stateTemperature)[1][side]);
                else
                    temperature = histream::mw3d::radarSurfaceTemperatureK(surface.sunlitTemperature, surface.shadedTemperature);
            }
            const auto key = std::make_tuple(kind, isGround ? 1 : 0, quantise(surface.soilMoisture, 1e-4), quantise(temperature, 0.1));
            auto found = groupKey.find(key);
            if (found == groupKey.end()) {
                found = groupKey.emplace(key, static_cast<int32_t>(props.size())).first;
                histream::mmwave::MeshProps p;
                p.kind = kind;
                p.soilMoisture = surface.soilMoisture;
                p.temperatureK = temperature;
                props.push_back(p);
                ground.push_back(isGround ? 1 : 0);
            }
            groupOf[facet] = found->second;
        }
        histream::mmwave::SceneInput input;
        input.geometry = facetRayScene(scene, sizeNorth, sizeEast, groupOf, props.size(), ground);
        input.props = std::move(props);
        const auto result = histream::mmwave::simulate(mmwave, std::move(input), outputDirectory.string(), threads);
        std::cout << "MMWAVE\t完成：" << result.frames << " 帧，每帧射线 " << result.raysPerFrame << "，检测点 " << result.detections << std::endl;
        for (const auto& file : result.files) std::cout << "MMWAVE\t输出 " << file << std::endl;
        addProducts(result.files);  // 2026-12-15
        for (const auto& warning : result.warnings) std::cerr << tag << ": warning: mmWave: " << warning << '\n';
    } catch (const std::exception& error) {
        std::cerr << tag << ": warning: mmWave radar simulation failed (" << error.what() << "); continuing\n";
    }
    return products;
}

} // namespace

namespace {

// XML 文本转义：& < > " ' 依次替换为对应实体（与后面的 decodeXmlText 互逆）。
std::string xmlEscaped(std::string value)
{
    const std::pair<const char*, const char*> entities[] = {
        {"&", "&amp;"}, {"<", "&lt;"}, {">", "&gt;"},
        {"\"", "&quot;"}, {"'", "&apos;"}
    };
    for (const auto& entity : entities) {
        size_t position = 0;
        while ((position = value.find(entity.first, position)) != std::string::npos) {
            value.replace(position, std::strlen(entity.first), entity.second);
            position += std::strlen(entity.second);
        }
    }
    return value;
}

// 把浮点数组用逗号拼接成文本（用于 <controlBand> 等标签）。
std::string joined(const std::vector<float>& values)
{
    std::ostringstream output;
    for (size_t index = 0; index < values.size(); ++index) {
        if (index) output << ',';
        output << values[index];
    }
    return output.str();
}

// 把 object["meshes"] 数组里每个网格的 key 字段（缺省 fallback）用逗号拼接；
// 没有 meshes 或结果为空时返回 fallback。用于一个对象含多个网格时的名称列表。
std::string joinedNames(const ProjectJson::Json& object, const char* key,
                        const std::string& fallback)
{
    std::ostringstream output;
    if (object.contains("meshes") && object["meshes"].is_array()) {
        size_t index = 0;
        for (const auto& mesh : object["meshes"]) {
            if (index++) output << ',';
            output << ProjectJson::string(mesh, key, fallback);
        }
    }
    return output.str().empty() ? fallback : output.str();
}

// 模块：当前模式的工程配置 → 内存中的 XML（HiStreamProject）适配层。
// 作用：把统一的 project.json（control/light/scene/objects/spectra/thermals/materials/
//       canopies/meteorology/sensor）转成 FacetRT 原有的标签式解析器所读的 XML 文本，
//       不落盘；缺省值与旧工程保持一致。
// 输入：project.json 路径；输出：XML 字符串。
// XML 结构：Control → Geometry(Light/Sensor) → Scene(Object) → Attribute(Optical/Thermal/
//       Biochemistry：soilSet、surfaceEnergy、canopyAero、nodeTimeStepsSeconds) → Meteorology。
// 异常：背景地面材料为光伏板、集总热参数非法、timeStepSeconds 不合法等情形抛 runtime_error。
// The facet solver still uses its proven tag-oriented parsing routines. This
// adapter is memory-only.
std::string facetInputView(const ProjectJson& project)
{
    // 步骤 1：读取配置段；背景地面不允许使用光伏材料（光伏板必须是场景对象）。
    const auto& scene = project.scene();
    const auto& light = project.light();
    const auto& sensor = project.sensor();
    const auto& control = project.control();
    const auto& meteo = project.meteorology();
    const auto background = scene.contains("background")
        ? scene["background"] : ProjectJson::Json::object();
    for(const auto& m:project.materials())
        if(ProjectJson::string(m,"energyModel")=="photovoltaic" && ProjectJson::string(m,"name")==ProjectJson::string(background,"materialName"))
            throw std::runtime_error("Photovoltaic panels must be scene objects, not background ground");
    const std::filesystem::path defined = project.runtimeDefinedDirectory();
    std::ostringstream xml;
    // 步骤 2：写 Control 段（后端、GPU 编号、递归深度、周期邻块数、耦合迭代、温度容差与松弛等）。
    // 周期邻块数：先取 periodicTraversalCount；缺省时若 periodicBoundary 为真则取
    // periodicNeighborCount（缺省 8），否则为 0；最后限幅到 [0, 20]。
    // 随后依次写 Light（天顶/方位角、天空温度、直射比例、短波辐照限幅 0–2000 W m-2）、
    // Sensor（波段）、Scene（场景尺寸、背景材料与 Hapke/Lambert 选择）。
    const auto canyon = project.urbanCanyon();
    // 2026-12-09 方法选项（决定 #1–#7、#11、#12、#13；docs/param-audit/method-options-decisions.md）：工程 JSON 的新键
    //   （旧键作别名，共用库 parseOption，见 shared/io/method_options.h）在这里一次解析，XML 只写实际生效的值。
    namespace mo = method_options;
    namespace ueo = stream::unified;
    const auto stabilityOption = mo::stability(control);
    if (stabilityOption == ueo::StabilityCorrection::prescribedL)
        mo::warn("control.stabilityCorrection = \"prescribedL\": FacetEB has no prescribed Obukhov length; neutral (as false)");
    const auto heatRoughnessOption = mo::heatRoughness(control);
    const auto skyAngularOption = mo::controlOption<ueo::SkyAngularModel>(control);
    if (skyAngularOption == ueo::SkyAngularModel::angular)
        mo::warn("control.skyAngularModel = \"angular\" has no effect in FacetEB/FacetRT: the facet image has no sky pixels and "
                 "its reflected sky is the Lambertian radiosity term (hemispheric L-down unchanged)");
    xml << "<HiStreamProject soilMoistureUnit=\"m3/m3\"><Control>";
    // 2026-12-30：urbanAerodynamics.auto：只写标记，高度与街宽由能量平衡段按场景建筑面元推算。
    if (canyon.automatic)
        xml << "<urbanCanyonAuto>1</urbanCanyonAuto>";
    else if (canyon)
        xml << "<urbanBuildingHeight>" << canyon.buildingHeight << "</urbanBuildingHeight>"
            << "<urbanStreetWidth>" << canyon.streetWidth << "</urbanStreetWidth>";
    if (canyon || canyon.automatic)
            // 2026-12-08 公式统一（规范 §1.6）：可选 λp、λf（< 0 未给出）。
        xml << "<urbanPlanAreaIndex>" << canyon.planAreaIndex << "</urbanPlanAreaIndex>"
            << "<urbanFrontalAreaIndex>" << canyon.frontalAreaIndex << "</urbanFrontalAreaIndex>"
            << "<urbanRoughnessMethod>" << ueo::optionName(canyon.roughnessMethod) << "</urbanRoughnessMethod>";
    xml << "<heatRoughnessMethod>" << ueo::optionName(heatRoughnessOption.method) << "</heatRoughnessMethod>"
        << "<longwaveFallback>" << ueo::optionName(mo::longwaveFallback(control)) << "</longwaveFallback>"
        << "<skyAngularModel>" << ueo::optionName(skyAngularOption) << "</skyAngularModel>"
        << "<canopyResistanceNetwork>" << ueo::optionName(mo::controlOption<ueo::CanopyResistanceNetwork>(control))
        << "</canopyResistanceNetwork>"
        << "<soilBottomBoundary>" << ueo::optionName(mo::controlOption<ueo::SoilBottomBoundary>(control))
        << "</soilBottomBoundary>";
    if (const auto maximum = control.find("maxUnconvergedFraction"); maximum != control.end())
        xml << "<maxUnconvergedFraction>" << xmlEscaped(maximum->dump()) << "</maxUnconvergedFraction>";
    xml
        << "<outDir>" << xmlEscaped(project.outputDirectory().string()) << "</outDir>"
        << "<resultFile>" << xmlEscaped(ProjectJson::string(project.root(), "resultFile")) << "</resultFile>"
        << "<facetBackend>" << xmlEscaped(ProjectJson::string(control, "facetBackend", "auto")) << "</facetBackend>"
        << "<facetVisibility>" << xmlEscaped(ProjectJson::string(control, "facetVisibility", "auto")) << "</facetVisibility>"
        << "<facetOutputFormat>" << xmlEscaped(ProjectJson::string(control, "facetOutputFormat", "json")) << "</facetOutputFormat>"
        << "<facetSensitivity>" << xmlEscaped(ProjectJson::string(control, "facetSensitivity", "")) << "</facetSensitivity>"
        << "<facetSensitivityStep>" << ProjectJson::number(control, "facetSensitivityStep", 0.05f) << "</facetSensitivityStep>"
        << "<facetSensitivityIterations>" << ProjectJson::integer(control, "facetSensitivityIterations", 24) << "</facetSensitivityIterations>"
        << "<GPU>" << ProjectJson::integer(control, "gpu", 0) << "</GPU>"
        << "<rayTracingDepth>" << ProjectJson::integer(control, "depth", 4) << "</rayTracingDepth>"
        << "<periodicNeighborCount>"
        << std::clamp(ProjectJson::integer(
               control, "periodicTraversalCount",
               ProjectJson::boolean(control, "periodicBoundary", false)
                   ? ProjectJson::integer(control, "periodicNeighborCount", 8) : 0),
               0, 20)
        << "</periodicNeighborCount>"
        << "<couplingIterations>" << ProjectJson::integer(control, "couplingIterations", 60) << "</couplingIterations>"
        << "<temperatureTolerance>" << ProjectJson::number(control, "temperatureTolerance", 0.05f) << "</temperatureTolerance>"
        << "<stabilityCorrection>" << (stabilityOption == ueo::StabilityCorrection::on ? 1 : 0) << "</stabilityCorrection>"
        // 2026-12-09 方法选项（决定 #2）：实际生效的 kB⁻¹ 覆盖值（formula = 0；constant = 值，缺省 2.302585…，上限 25）。
        << "<heatRoughnessKb>" << std::setprecision(17) << heatRoughnessOption.kb << std::setprecision(6) << "</heatRoughnessKb>"
        << "<temperatureRelaxation>" << ProjectJson::number(control, "temperatureRelaxation", 0.8f) << "</temperatureRelaxation>"
        << "<spectralAccelerationWidth>" << ProjectJson::number(control, "spectralAccelerationWidth", 100.0f) << "</spectralAccelerationWidth>"
        << "<radiationSolver>" << xmlEscaped(ProjectJson::string(control, "radiationSolver", stream::scene_defaults::radiationSolver)) << "</radiationSolver>"
        // 2026-12-09 方法选项（决定 #11）：photosynthesisModel（旧 vegetationTemperatureMethod 0/1 作别名），写编码。
        << "<vegetationTemperatureMethod>" << ueo::optionCode(mo::photosynthesis(control)) << "</vegetationTemperatureMethod>"
        << "<soilInertiaHistory>" << (ProjectJson::string(control, "soilInertiaHistory", stream::scene_defaults::soilInertiaHistory) == "full" ? 1 : 0) << "</soilInertiaHistory>"
        << "<isDEM>" << (ProjectJson::boolean(scene, "terrain", false) ? 1 : 0) << "</isDEM>"
        << "<isProcess>" << (ProjectJson::boolean(sensor, "process", false) ? 1 : 0) << "</isProcess>"
        << "<isRadiationProcess>" << (ProjectJson::boolean(sensor, "radiationProcess", false) ? 1 : 0) << "</isRadiationProcess>"
        << "<isEnergyProcess>" << (ProjectJson::boolean(sensor, "energyProcess", false) ? 1 : 0) << "</isEnergyProcess>"
        << "</Control><Geometry><Light><light name=\"Solar\">"
        << "<lightAngle><viewAngles>" << ProjectJson::number(light, "zenith", 30.0f)
        << ',' << ProjectJson::number(light, "azimuth", 135.0f) << "</viewAngles></lightAngle>"
        << "<skyTemperature>" << ProjectJson::number(light, "skyTemperature", 250.0f) << "</skyTemperature>"
        << "<directScatteringRatio>" << ProjectJson::number(light, "direct", 0.8f) << "</directScatteringRatio>"
        << "<shortwaveIrradiance>" << std::clamp(ProjectJson::number(light, "shortwaveIrradiance", 0.0f), 0.0f, 2000.0f)
        << "</shortwaveIrradiance>"
        // 2026-12-09 方法选项（决定 #12）：light.diffuseSplit（旧 diffuseFractionMode 作别名），缺字段 erbs（原 fixed）。
        << "<diffuseFractionMode>" << ueo::optionName(mo::diffuseSplit(light))
        << "</diffuseFractionMode>"
        << "<esunFileName>" << xmlEscaped((defined / "Esun_.dat").string()) << "</esunFileName>"
        << "<eskyFileName>" << xmlEscaped((defined / "Esky_.dat").string()) << "</eskyFileName>"
        << "</light></Light><Sensor><sensor name=\"MainSensor\">"
        << "<controlBand>" << joined(project.sensorBands()) << "</controlBand>"
        << "</sensor></Sensor></Geometry><Scene>"
        << "<sceneSizeX>" << ProjectJson::number(scene, "x", 60.0f) << "</sceneSizeX>"
        << "<sceneSizeY>" << ProjectJson::number(scene, "y", 60.0f) << "</sceneSizeY>"
        << "<Height>" << ProjectJson::number(scene, "height", 15.0f) << "</Height>"
        << "<voxelSize>" << ProjectJson::number(scene, "voxel", 1.0f) << "</voxelSize>"
        << "<bgSpectral>" << xmlEscaped(ProjectJson::string(background, "spectralName", "soil")) << "</bgSpectral>"
        << "<bgThermal>" << xmlEscaped(ProjectJson::string(background, "thermalName", "soil_temperature")) << "</bgThermal>"
        << "<bgBioName>" << xmlEscaped(ProjectJson::string(background, "materialName", "soilset")) << "</bgBioName>"
        // 2026-12-09 方法选项（决定 #13）：scene.background.soilEmissivityModel（hapke | constant，缺字段 hapke；旧
        // heterogeneityEnabled 作别名），hapke 时强度 angularEffectStrength（隐藏，缺省 0.5），constant 时 0。
        << "<backgroundHeterogeneity>" << ueo::optionName(mo::soilEmissivity(background)) << "</backgroundHeterogeneity>"
        << "<backgroundAngularStrength>" << mo::angularEffectStrength(background) << "</backgroundAngularStrength>";
    if (ProjectJson::boolean(scene, "terrain", false) && !ProjectJson::string(scene, "demFile").empty())
        xml << "<DEM>" << xmlEscaped(project.resolve(ProjectJson::string(scene, "demFile")).string()) << "</DEM>";
    // 步骤 3：对象列表；Fire、Fog 与带 medium 字段的对象不属于面元场景，跳过。
    // dimensions 不足 3 个分量时补 1。
    xml << "<Object>";
    for (const auto& object : project.objects()) {
        const std::string type = ProjectJson::string(object, "type", "Vegetation");
        if (type == "Fire" || type == "Fog" || object.contains("medium")) continue;
        const std::string name = ProjectJson::string(object, "name", "object");
        const std::string spectral = ProjectJson::string(object, "spectralName", "soil");
        const std::string thermal = ProjectJson::string(object, "thermalName", "soil_temperature");
        const std::string canopy = ProjectJson::string(object, "canopyName",
            type == "Vegetation" ? "canopy_default" : "rigid_body");
        const std::string material = ProjectJson::string(object, "materialName",
            type == "Vegetation" ? "leaf_c3" : type == "Water" ? "water_set" : "soilset");
        auto dimensions = ProjectJson::numbers(object.contains("dimensions") ? object["dimensions"] : ProjectJson::Json::array());
        while (dimensions.size() < 3) dimensions.push_back(1.0f);
        xml << "<object objName=\"" << xmlEscaped(name) << "\">"
            << "<componentType>" << xmlEscaped(type) << "</componentType>"
            << "<meshNames>" << xmlEscaped(joinedNames(object, "name", name)) << "</meshNames>"
            << "<spectralNames>" << xmlEscaped(joinedNames(object, "spectralName", spectral)) << "</spectralNames>"
            << "<thermalNames>" << xmlEscaped(joinedNames(object, "thermalName", thermal)) << "</thermalNames>"
            << "<canopyNames>" << xmlEscaped(joinedNames(object, "canopyName", canopy)) << "</canopyNames>"
            << "<bioNames>" << xmlEscaped(joinedNames(object, "materialName", material)) << "</bioNames>"
            << "<propNames>" << xmlEscaped(joinedNames(object, "materialName", material)) << "</propNames>"
            << "<shapes>" << dimensions[0] << ',' << dimensions[1] << ',' << dimensions[2] << "</shapes>";
        const std::string model = ProjectJson::string(object, "fileName");
        const std::string positions = ProjectJson::string(object, "positionFile");
        if (!model.empty()) xml << "<fileName>" << xmlEscaped(project.resolve(model).string()) << "</fileName>";
        if (!positions.empty()) xml << "<objectPosition>" << xmlEscaped(project.resolve(positions).string()) << "</objectPosition>";
        xml << "</object>";
    }
    // 步骤 4：光学（反射率/透射率）材料：写模型类型、反射/透射谱、热红外反射/透射、
    //         PROSPECT/BSM 参数（缺省值与旧工程一致）以及物理纹理参数与外部谱文件。
    xml << "</Object></Scene><Attribute><Optical>";
    for (const auto& item : project.spectra()) {
        const auto params = item.contains("params") ? item["params"] : ProjectJson::Json::object();
        const auto physicalTexture = item.contains("physicalTexture")
            ? item["physicalTexture"] : ProjectJson::Json::object();
        xml << "<spectral name=\"" << xmlEscaped(ProjectJson::string(item, "name", "spectral"))
            << "\" type=\"" << xmlEscaped(ProjectJson::string(item, "model", "custom")) << "\">"
            << "<reflectance>" << xmlEscaped(ProjectJson::string(item, "reflectance", "0.2")) << "</reflectance>"
            << "<transmittance>" << xmlEscaped(ProjectJson::string(item, "transmittance", "0")) << "</transmittance>"
            << "<ref_TIR>" << ProjectJson::number(item, "refTir",
                   ProjectJson::string(item, "model", "custom") == "BSM" ? 0.045f : 0.025f) << "</ref_TIR>"  // 2026-12-08 参数统一：回退 0.05 → 土壤 0.045 / 其余 0.025
            << "<ref_TIR_wet>" << ProjectJson::number(item, "refTirWet", -1.0f) << "</ref_TIR_wet>"
            << "<tau_TIR>" << ProjectJson::number(item, "tauTir", 0.0f) << "</tau_TIR>"
            << "<Cab>" << ProjectJson::number(params, "Cab", 40) << "</Cab><Cw>" << ProjectJson::number(params, "Cw", .01f)
            << "</Cw><Cdm>" << ProjectJson::number(params, "Cdm", .01f) << "</Cdm><Cs>" << ProjectJson::number(params, "Cs", 0)
            << "</Cs><N>" << ProjectJson::number(params, "N", 1.5f) << "</N><SMC>" << ProjectJson::number(params, "SMC", .25f)
            << "</SMC><BSMBrightness>" << ProjectJson::number(params, "BSMBrightness", .25f) << "</BSMBrightness><BSMlat>"  // 2026-12-08 参数统一：回退 0.5 → 0.25
            << ProjectJson::number(params, "BSMlat", 25) << "</BSMlat><BSMlon>" << ProjectJson::number(params, "BSMlon", 45) << "</BSMlon>"
            << "<physicalTextureEnabled>" << (ProjectJson::boolean(physicalTexture, "enabled", false) ? 1 : 0) << "</physicalTextureEnabled>"
            << "<physicalTextureStrength>" << ProjectJson::number(physicalTexture, "strength", 0.2f) << "</physicalTextureStrength>"
            << "<physicalTextureRelativeStd>" << ProjectJson::number(physicalTexture, "relativeStd", 0.0f) << "</physicalTextureRelativeStd>"
            << "<physicalTextureRepeatSize>" << ProjectJson::number(physicalTexture, "repeatSize", 2.0f) << "</physicalTextureRepeatSize>";
        if (ProjectJson::string(item, "model", "custom") == "Liberty") {
            const auto needle = liberty::readParameters([&](const char* name, float fallback) {
                return ProjectJson::number(params, name, fallback);
            });
            for (const auto& field : liberty::fields)
                xml << '<' << field.name << '>' << needle.*field.member << "</" << field.name << '>';
        }
        if (!ProjectJson::string(physicalTexture, "fileName").empty())
            xml << "<physicalTextureFile>" << xmlEscaped(project.resolve(ProjectJson::string(physicalTexture, "fileName")).string()) << "</physicalTextureFile>";
        if (!ProjectJson::string(item, "fileName").empty())
            xml << "<spectral_file>" << xmlEscaped(project.resolve(ProjectJson::string(item, "fileName")).string()) << "</spectral_file>";
        xml << "</spectral>";
    }
    // 步骤 5：热状态：受光/背光面的初始温度（缺省 305 K / 295 K）。
    xml << "</Optical><Thermal>";
    for (const auto& item : project.thermals())
        xml << "<thermal name=\"" << xmlEscaped(ProjectJson::string(item, "name", "temperature")) << "\"><sunlitTemperature>"
            << ProjectJson::number(item, "sunlitTemperature", 305) << "</sunlitTemperature><shadedTemperature>"
            << ProjectJson::number(item, "shadedTemperature", 295) << "</shadedTemperature></thermal>";
    // 步骤 6：Biochemistry 段。先写土壤材料的 soilSet（rss、cs、rhos、lambdas、SMC，
    //         method 优先取 control.soilTemperatureMethod）。
    //         2026-12-08 参数统一：缺字段回退 rss 2000 → 200、cs×rhos 1180×1800 → 1180×1100（=1.298e6）、
    //         lambdas 1.55（classes.json soil.* 值）。
    xml << "</Thermal><Biochemistry>";
    for (const auto& item : project.materials()) {
        if (ProjectJson::string(item, "type", "Soil") != "Soil") continue;
        const auto params = item.contains("params") ? item["params"] : ProjectJson::Json::object();
        // 2026-12-09 方法选项（决定 #10）：<method> = soilHeatMethod 编码（control.soilHeatMethod，旧 control.soilTemperatureMethod
        //   与材质 params.method 作别名，缺省 surface = 1）；（#8、#9）rssMethod / thermalMethod 写 canonical 名
        //   （材质 params.soilResistanceMethod / soilThermalMethod，旧 rssMethod / thermalMethod 作别名）；
        //   （#7）Tsoil（°C）供 soilBottomBoundary = fixedTemperature 的底温。
        xml << "<property><soilSet name=\"" << xmlEscaped(ProjectJson::string(item, "name", "soilset")) << "\">"
            << "<method>" << ueo::optionCode(mo::materialSoilHeat(control, params)) << "</method>"
            << "<rss>" << ProjectJson::number(params, "rss", 200) << "</rss><cs>" << ProjectJson::number(params, "cs", 1180)
            << "</cs><rhos>" << ProjectJson::number(params, "rhos", 1100) << "</rhos><lambdas>"
            << ProjectJson::number(params, "lambdas", 1.55f) << "</lambdas><SMC>" << ProjectJson::number(params, "SMC", .25f)
            // 2026-12-08 公式统一（规范 §1.14、§1.16）：θs 与方法选择（缺省 sellers / johansen；写 constant 用材质常数）。
            << "</SMC><Satwater>" << ProjectJson::number(params, "Satwater", .45f) << "</Satwater><rssMethod>"
            << ueo::optionName(mo::soilResistance(params)) << "</rssMethod><thermalMethod>"
            << ueo::optionName(mo::soilThermal(params)) << "</thermalMethod><Tsoil>"
            << ProjectJson::number(params, "Tsoil", 25) << "</Tsoil></soilSet></property>";
    }
    for (const auto& item : project.materials()) {
        // 步骤 7：逐材料写 surfaceEnergy（FacetEB 的能量平衡参数）。依材料类别分支：
        //         光伏、叶片（光合/气孔参数）、水体、建筑墙体（wallMode = wall）、船体、车辆，
        //         以及可选的集总热（lumpedThermal）参数。字段缺省时多数不写标签，保持旧 XML。
        const auto p=item.contains("params")?item["params"]:ProjectJson::Json::object();
        const bool pv=ProjectJson::string(item,"energyModel")=="photovoltaic";
        const bool leaf=ProjectJson::string(item,"type")=="Vegetation" && ProjectJson::string(item,"energyModel")!="wood";
        const bool water=!pv && ProjectJson::string(item,"type")=="Water";
        const auto materialName = ProjectJson::string(item,"name");
        // 水体缺少有效面热容时用与体元相同的混合层；其余材料沿用各自的面热容约定。
        float heatCapacityPerArea;
        if (water) {
            const auto layer = stream::water_input::mixedLayer(p, materialName);
            heatCapacityPerArea = stream::water_input::positiveCapacity(
                p, "heatCapacityPerArea", layer.heatCapacity * layer.mixingDepth, materialName);
        } else {
            heatCapacityPerArea = ProjectJson::number(p,"heatCapacityPerArea",pv ? 12000.0f : leaf ? 1000.0f : 60000.0f);
        }
        xml << "<surfaceEnergy name=\"" << xmlEscaped(materialName) << "\">"
            << "<photovoltaic>" << (pv?1:0) << "</photovoltaic>"
            << "<vegetation>" << (leaf?1:0) << "</vegetation>"
            << "<eta25>" << ProjectJson::number(p,"eta25",.22f) << "</eta25>"
            << "<gamma>" << ProjectJson::number(p,"gamma",-.0035f) << "</gamma>"
            << "<bifaciality>" << ProjectJson::number(p,"bifaciality",0) << "</bifaciality>"
            << "<heatCapacityPerArea>" << heatCapacityPerArea << "</heatCapacityPerArea>"
            << "<convectiveScale>" << ProjectJson::number(p,"convectiveScale",1) << "</convectiveScale>"
            // 2026-12-08 公式统一（规范 §1.7）：可选 DOE-2 粗糙度系数 R_f（0 = 按材质类别缺省）。
            << "<roughnessMultiplier>" << ProjectJson::number(p,"roughnessMultiplier",0) << "</roughnessMultiplier>";
        if (water)
            xml << "<water>1</water><waterRss>" << std::max(0.0f,ProjectJson::number(p,"rss",0)) << "</waterRss>"
                << "<evaporationCoefficient>" << std::clamp(ProjectJson::number(p,"evaporationCoefficient",1),0.0f,1.0f)
                << "</evaporationCoefficient>"
                // 水面光学（2026-12-11，与 VoxelEB/VoxelRT 的 waterSet 同键同缺省：fileio_json.cpp）：
                // brdfModel 仅 1 有效（缺省 1 = 菲涅耳/Cox–Munk），折射率下限 1、缺省 1.333，
                // slopeVariance 非负（0 = 按风速），diffuseFraction 限幅 [0,1]、缺省 0.02。
                << "<brdfModel>" << (ProjectJson::integer(p,"brdfModel",1) == 1 ? 1 : 0) << "</brdfModel>"
                << "<refractiveIndex>" << std::max(1.0f,ProjectJson::number(p,"refractiveIndex",1.333f)) << "</refractiveIndex>"
                << "<slopeVariance>" << std::max(0.0f,ProjectJson::number(p,"slopeVariance",0.0f)) << "</slopeVariance>"
                << "<diffuseFraction>" << std::clamp(ProjectJson::number(p,"diffuseFraction",0.02f),0.0f,1.0f) << "</diffuseFraction>";
        // Optional water start temperature; absent = first-node air temperature.
        if (water && ProjectJson::string(p,"initialTemperatureMode")=="dailyMeanAir")
            xml << "<waterInitialMode>dailyMeanAir</waterInitialMode>";
        else if (water && ProjectJson::string(p,"initialTemperatureMode")=="fixed")
            xml << "<waterInitialMode>fixed</waterInitialMode><waterInitialTemperature>"
                << ProjectJson::number(p,"initialTemperature",20) << "</waterInitialTemperature>";
        // Building wall/roof slab: only written for wallMode "wall" (shell = old thin facet).
        if (!pv && !leaf && !water && ProjectJson::string(item,"energyModel")!="membrane" &&
            ProjectJson::string(p,"wallMode","shell")=="wall") {
            // 只有建筑供暖使用 WallSlab 的室温缺省；船体和车辆仍按各自舱内边界处理。
            const auto materialType = ProjectJson::string(item, "type");
            const float indoorDefaultC = (materialType == "Building" || materialType == "building")
                ? static_cast<float>(stream::unified::kIndoorTemperature - 273.15) : 24.0f;
            xml << "<wallMode>wall</wallMode><thickness>" << ProjectJson::number(p,"thickness",.5f) << "</thickness>"
                << "<lambdas>" << ProjectJson::number(p,"lambdas",1.5f) << "</lambdas>"
                << "<rhos>" << ProjectJson::number(p,"rhos",1000) << "</rhos><cs>" << ProjectJson::number(p,"cs",1000) << "</cs>"
                << "<indoorTemperature>" << ProjectJson::number(p,"indoorTemperature",indoorDefaultC) << "</indoorTemperature>"
                << "<indoorHeatTransferCoefficient>" << ProjectJson::number(p,"indoorHeatTransferCoefficient",7.69f)  /* 2026-12-08 公式统一（规范 §1.18）：缺省 8 → 7.69 */
                << "</indoorHeatTransferCoefficient>";
            // Layered construction (outer to inner): "t k rho cp;" per layer.
            if (p.contains("layers") && p["layers"].is_array() && !p["layers"].empty()) {
                std::ostringstream layers;
                layers.precision(12);
                for (const auto& layer : p["layers"]) {
                    if (!layer.is_object()) throw std::runtime_error("FacetEB wall layers must be objects");
                    layers << layer.value("thickness", 0.0) << ' ' << layer.value("lambda", 0.0)
                           << ' ' << layer.value("rho", 0.0) << ' ' << layer.value("cp", 0.0) << ';';
                }
                xml << "<wallLayers>" << layers.str() << "</wallLayers>";
            }
            // 分层室内气温（params.indoor.enabled）；不启用时不写任何标签，旧工程不变。
            if (p.contains("indoor") && p["indoor"].is_object() && ProjectJson::boolean(p["indoor"],"enabled",false)) {
                const auto& in = p["indoor"];
                xml << "<ifEnabled>1</ifEnabled>"
                    << "<ifFloorHeight>" << ProjectJson::number(in,"floorHeight",3) << "</ifFloorHeight>"
                    << "<ifWindowRatio>" << ProjectJson::number(in,"windowRatio",.3f) << "</ifWindowRatio>"
                    << "<ifWindowSHGC>" << ProjectJson::number(in,"windowSHGC",.5f) << "</ifWindowSHGC>"
                    << "<ifWindowU>" << ProjectJson::number(in,"windowU",2.8f) << "</ifWindowU>"
                    << "<ifVentilationAch>" << ProjectJson::number(in,"ventilationACH",1) << "</ifVentilationAch>"
                    << "<ifOpenAch>" << ProjectJson::number(in,"openWindowACH",0) << "</ifOpenAch>"
                    << "<ifInternalGain>" << ProjectJson::number(in,"internalGain",4) << "</ifInternalGain>"
                    << "<ifInteriorCapacity>" << ProjectJson::number(in,"interiorCapacity",150000) << "</ifInteriorCapacity>"
                    << "<ifInteriorExchange>" << ProjectJson::number(in,"interiorExchange",15) << "</ifInteriorExchange>"
                    << "<ifSlabU>" << ProjectJson::number(in,"slabU",2.5f) << "</ifSlabU>"
                    << "<ifGroundU>" << ProjectJson::number(in,"groundU",.5f) << "</ifGroundU>";
                if (in.contains("groundTemperature") && in["groundTemperature"].is_number())
                    xml << "<ifGroundTemperature>" << ProjectJson::number(in,"groundTemperature",18) << "</ifGroundTemperature>";
            }
        }
        // Ship hull: relative wind (speed > 0) and waterline contact; absent
        // fields write nothing, so other materials keep the old XML.
        if (!pv && !leaf && !water && ProjectJson::string(item,"type")=="Ship") {
            xml << "<mobileSolid>1</mobileSolid>";
            if (ProjectJson::number(p,"speed",0) > 0)
                xml << "<shipSpeed>" << ProjectJson::number(p,"speed",0) << "</shipSpeed>";
            if (p.contains("waterlineHeight") && p["waterlineHeight"].is_number()) {
                xml << "<waterlineHeight>" << ProjectJson::number(p,"waterlineHeight",0) << "</waterlineHeight>"
                    << "<waterHeatTransferCoefficient>" << ProjectJson::number(p,"waterHeatTransferCoefficient",500)
                    << "</waterHeatTransferCoefficient>";
                if (p.contains("waterTemperature") && p["waterTemperature"].is_number())
                    xml << "<waterTemperature>" << ProjectJson::number(p,"waterTemperature",20) << "</waterTemperature>";
            } else if (ProjectJson::string(p,"waterlineSource") == "water") {
                // Waterline = the scene water surface (+ offset): real draft.
                xml << "<waterlineSource>water</waterlineSource><waterlineOffset>" << ProjectJson::number(p,"waterlineOffset",0)
                    << "</waterlineOffset><waterHeatTransferCoefficient>" << ProjectJson::number(p,"waterHeatTransferCoefficient",500)
                    << "</waterHeatTransferCoefficient>";
                if (p.contains("waterTemperature") && p["waterTemperature"].is_number())
                    xml << "<waterTemperature>" << ProjectJson::number(p,"waterTemperature",20) << "</waterTemperature>";
            }
            if (ProjectJson::number(p,"heading",-1) >= 0 && ProjectJson::number(p,"windDirection",-1) >= 0)
                xml << "<shipHeading>" << ProjectJson::number(p,"heading",0) << "</shipHeading><shipWindDirection>"
                    << ProjectJson::number(p,"windDirection",0) << "</shipWindDirection>";
            if (ProjectJson::boolean(p,"waterShielding",false)) xml << "<waterShielding>1</waterShielding>";
            if (ProjectJson::boolean(p,"waterFeedback",false)) xml << "<waterFeedback>1</waterFeedback>";
            if (ProjectJson::number(p,"internalHeatFlux",0) != 0)
                xml << "<internalHeatFlux>" << ProjectJson::number(p,"internalHeatFlux",0) << "</internalHeatFlux>";
            if (ProjectJson::number(p,"internalHeatPower",0) != 0)
                xml << "<internalHeatPower>" << ProjectJson::number(p,"internalHeatPower",0) << "</internalHeatPower>";
        }
        // Vehicle (material type Vehicle): part role and, on the body material,
        // the cabin / driving parameters (params.cabin). Absent writes nothing.
        if (!pv && !leaf && !water && ProjectJson::string(item,"type")=="Vehicle") {
            xml << "<mobileSolid>1</mobileSolid>";
            const std::string part = ProjectJson::string(p,"vehiclePart","");
            const int partCode = part=="body" ? 1 : part=="glass" ? 2 : part=="underbody" ? 3 : part=="hood" ? 4 : 0;
            if (partCode) xml << "<vehiclePart>" << partCode << "</vehiclePart>";
            if (partCode == 1 && p.contains("cabin") && p["cabin"].is_object()) {
                const auto& c = p["cabin"];
                const auto num = [&](const char* key, float fallback) { return ProjectJson::number(c, key, fallback); };
                // Parts model (all optional): interior nodes and engine/bay nodes as comma lists.
                const auto list = [&](const ProjectJson::Json& o, const char* key, std::initializer_list<const char*> ids, float fallback) {
                    std::string text;
                    for (const char* id : ids) {
                        const float v = o.contains(id) && o[id].is_object() ? ProjectJson::number(o[id], key, fallback) : fallback;
                        text += (text.empty() ? "" : ",") + std::to_string(v);
                    }
                    return text;
                };
                if (c.contains("interior") && c["interior"].is_object() && ProjectJson::boolean(c["interior"],"enabled",false)) {
                    const auto& in = c["interior"];
                    const auto ids = {"dashboard","seat","wheel","lining"};
                    xml << "<vcIntModel>1</vcIntModel>"
                        << "<vcIntShares>" << list(in,"share",ids,0.25f) << "</vcIntShares>"
                        << "<vcIntCapacities>" << list(in,"capacity",ids,10000) << "</vcIntCapacities>"
                        << "<vcIntHcA>" << list(in,"hcA",ids,4) << "</vcIntHcA>"
                        << "<vcIntRadArea>" << list(in,"radArea",ids,1) << "</vcIntRadArea>"
                        << "<vcShellRadFraction>" << ProjectJson::number(in,"shellRadFraction",0.45f) << "</vcShellRadFraction>"
                        << "<vcSeatEffusivity>" << ProjectJson::number(in,"seatEffusivity",300) << "</vcSeatEffusivity>";
                }
                if (c.contains("engine") && c["engine"].is_object() && ProjectJson::boolean(c["engine"],"enabled",false)) {
                    const auto& en = c["engine"];
                    xml << "<vcEngModel>1</vcEngModel>"
                        << "<vcEngWarm>" << (ProjectJson::boolean(en,"warm",false) ? 1 : 0) << "</vcEngWarm>"
                        << "<vcEngWarmTemp>" << ProjectJson::number(en,"warmTemperature",90) << "</vcEngWarmTemp>"
                        << "<vcEngCaps>" << ProjectJson::number(en,"blockCapacity",70000) << "," << ProjectJson::number(en,"bayCapacity",15000) << "</vcEngCaps>"
                        << "<vcEngBlockBay>" << ProjectJson::number(en,"blockToBay",40) << "</vcEngBlockBay>"
                        << "<vcEngBayVent>" << ProjectJson::number(en,"bayVent0",0.04f) << "," << ProjectJson::number(en,"bayVentK",0.004f) << "</vcEngBayVent>"
                        << "<vcEngSplit>" << ProjectJson::number(en,"radiatorShare",0.5f) << "," << ProjectJson::number(en,"blockShare",0.3f) << ","
                        << ProjectJson::number(en,"exhaustShare",0.2f) << "</vcEngSplit>"
                        << "<vcFirewallG>" << ProjectJson::number(en,"firewallG",2) << "</vcFirewallG>";
                }
                xml << "<vcEnabled>" << (ProjectJson::boolean(c,"enabled",false) ? 1 : 0) << "</vcEnabled>"
                    << "<vcSpeed>" << num("speed",0) << "</vcSpeed>"
                    << "<vcOccupants>" << num("occupants",0) << "</vcOccupants>"
                    << "<vcMetabolicW>" << num("metabolicW",100) << "</vcMetabolicW>"
                    << "<vcVolume>" << num("volume",2.8f) << "</vcVolume>"
                    << "<vcInteriorCapacity>" << num("interiorCapacity",80000) << "</vcInteriorCapacity>"
                    << "<vcInteriorArea>" << num("interiorArea",8) << "</vcInteriorArea>"
                    << "<vcInteriorH>" << num("interiorH",8) << "</vcInteriorH>"
                    << "<vcAbsorbedFraction>" << num("absorbedFraction",0.8f) << "</vcAbsorbedFraction>"
                    << "<vcVentilationAch>" << num("ventilationACH",0.5f) << "</vcVentilationAch>"
                    << "<vcCrackedAch>" << num("crackedACH",10) << "</vcCrackedAch>"
                    << "<vcWindowCracked>" << (ProjectJson::boolean(c,"windowCracked",false) ? 1 : 0) << "</vcWindowCracked>"
                    << "<vcAcOn>" << (ProjectJson::boolean(c,"acOn",false) ? 1 : 0) << "</vcAcOn>"
                    << "<vcAcPower>" << num("acPower",3500) << "</vcAcPower>"
                    << "<vcAcSetpoint>" << num("acSetpoint",24) << "</vcAcSetpoint>"
                    << "<vcAcBand>" << num("acBand",2) << "</vcAcBand>"
                    << "<vcEngineOn>" << (ProjectJson::boolean(c,"engineOn",false) ? 1 : 0) << "</vcEngineOn>"
                    << "<vcEnginePower>" << num("enginePower",15000) << "</vcEnginePower>"
                    << "<vcEngineShare>" << num("engineShare",0.3f) << "</vcEngineShare>";
                if (num("heading",-1) >= 0 && num("windDirection",-1) >= 0)
                    xml << "<vcHeading>" << num("heading",0) << "</vcHeading><vcWindDirection>" << num("windDirection",0) << "</vcWindDirection>";
            }
        }
        // 叶片光合与气孔参数（Vcmax、Ball-Berry 的 m 与截距、Type 等），缺省为 C3 叶片典型值；
        // Tparam 依次为低、高温抑制斜率（K⁻¹）、对应的两个中心温度和暗呼吸高温抑制中心温度（K）；输出以空格分隔。
        if (leaf) {
            std::string tparam = p.contains("Tparam") && p["Tparam"].is_string()
                ? p["Tparam"].get<std::string>() : std::string("0.2,0.3,288,313,328");
            std::replace(tparam.begin(), tparam.end(), ',', ' ');
            xml << "<Vcmax>" << ProjectJson::number(p,"Vcmax",60) << "</Vcmax>"
                << "<m>" << ProjectJson::number(p,"m",8) << "</m>"
                << "<BallBerry>" << ProjectJson::number(p,"BallBerry",.01f) << "</BallBerry>"
                << "<Type>" << ProjectJson::number(p,"Type",3) << "</Type>"
                << "<kV>" << ProjectJson::number(p,"kV",.6396f) << "</kV>"
                << "<Rdparam>" << ProjectJson::number(p,"Rdparam",.015f) << "</Rdparam>"
                << "<stressfactor>" << ProjectJson::number(p,"stressfactor",1) << "</stressfactor>"
                << "<Tcor>" << ProjectJson::number(p,"Tcor",1) << "</Tcor>"  // 2026-12-08 参数统一：回退 0 → 1（温度修正开）
                << "<Tyear>" << ProjectJson::number(p,"Tyear",25) << "</Tyear>"
                << "<beta>" << ProjectJson::number(p,"beta",.507f) << "</beta>"
                << "<qLs>" << ProjectJson::number(p,"qLs",1) << "</qLs>"
                << "<kNPQs>" << ProjectJson::number(p,"kNPQs",0) << "</kNPQs>"
                << "<Tparam>" << xmlEscaped(tparam) << "</Tparam>";
        }
        // 集总热（单节点热容）参数：capacityJPerK、conductanceWPerK、stopSeconds、group 为必填；
        // 校验：group 非空、weight ∈ [0,1]、maxSurfaceK ∈ [initialK, 1500]，不满足则抛异常。
        if (p.contains("lumpedThermal")) {
            const auto& h=p.at("lumpedThermal");
            facetphysics::LumpedThermalParameters checked{
                h.at("capacityJPerK").get<double>(),h.at("conductanceWPerK").get<double>(),
                h.value("airConductanceWPerK",0.),h.value("powerW",0.),
                h.value("startSeconds",0.),h.at("stopSeconds").get<double>(),h.value("initialK",298.15)};
            checked.validate();
            const auto group=h.at("group").get<std::string>();
            const double weight=h.value("weight",1.);
            const double maxSurfaceK=h.value("maxSurfaceK",500.);
            if(group.empty() || !std::isfinite(weight) || weight<0 || weight>1)
                throw std::runtime_error("Invalid lumped thermal group/weight");
            if(!std::isfinite(maxSurfaceK) || maxSurfaceK<checked.initialK || maxSurfaceK>1500)
                throw std::runtime_error("Invalid lumped thermal surface-temperature range");
            xml << "<lumpedThermalGroup>" << xmlEscaped(group) << "</lumpedThermalGroup>"
                << "<lumpedCapacity>" << checked.capacityJPerK << "</lumpedCapacity>"
                << "<lumpedConductance>" << checked.conductanceWPerK << "</lumpedConductance>"
                << "<lumpedAirConductance>" << checked.airConductanceWPerK << "</lumpedAirConductance>"
                << "<lumpedPower>" << checked.powerW << "</lumpedPower>"
                << "<lumpedStart>" << checked.startSeconds << "</lumpedStart>"
                << "<lumpedStop>" << checked.stopSeconds << "</lumpedStop>"
                << "<lumpedInitialK>" << checked.initialK << "</lumpedInitialK>"
                << "<lumpedWeight>" << weight << "</lumpedWeight>";
            xml << "<lumpedMaxSurfaceK>" << maxSurfaceK << "</lumpedMaxSurfaceK>";
        }
        xml << "</surfaceEnergy>";
    }
    // 步骤 8：冠层空气动力参数（叶宽 leafwidth，缺省 0.1）。
    for (const auto& item : project.canopies())
        xml << "<canopyAero name=\"" << xmlEscaped(ProjectJson::string(item, "name")) << "\"><leafwidth>"
            << ProjectJson::number(item, "leafwidth", 0.1f) << "</leafwidth></canopyAero>";
    // 步骤 9：可选的逐节点时间步长（秒）：个数必须等于 meteo.end，每个值须为 [1, 86400] 内的有限数。
    if(meteo.contains("timeStepSeconds")) {
        const auto& widths=meteo.at("timeStepSeconds");
        if(!widths.is_array() || widths.size()!=size_t(ProjectJson::integer(meteo,"end",1)))
            throw std::runtime_error("timeStepSeconds must contain every requested node");
        xml << "<nodeTimeStepsSeconds>";
        for(const auto& v:widths) {
            double step=v.get<double>();
            if(!std::isfinite(step) || step<1 || step>86400)
                throw std::runtime_error("Invalid timeStepSeconds value");
            xml << step << ' ';
        }
        xml << "</nodeTimeStepsSeconds>";
    }
    // 步骤 10：Meteorology 段：气象文件、参考高度、起止节点、时间步 dTime、经纬度、年份、时区；
    //          缺省值（dTime 1800、纬度 40、经度 116、年 2019、时区 8）沿用旧工程设置。
    xml << "</Biochemistry></Attribute><Meteorology>"
        << "<filePath>" << xmlEscaped(project.meteorologyPath().string()) << "</filePath>"
        << "<referenceHeight>" << ProjectJson::number(meteo, "z", 15) << "</referenceHeight>";  // 2026-12-08 参数统一：回退 10 → 15 m
    // Initial soil temperature only when the project sets a number. Absent or
    // null Tsold leaves the tag out, and FacetEB starts the ground from the
    // first meteorological air temperature (the documented default).
    if (const float tsold = ProjectJson::number(meteo, "Tsold", -1.0f); tsold > 0.0f)
        xml << "<initialSoilTemperature>" << tsold << "</initialSoilTemperature>";
    // 2026-12-26：可选分层土壤初温 meteo.soilTemperatureProfile = [{depth(m), temperature(K)}]，写成“深度 温度”对。
    // 结构不对时写 invalid，由运行端警告并退回均匀初温（不中止）；未给出时不写标签，结果逐位不变。
    if (const auto points = soil_profile::pointText(meteo); !points.empty())
        xml << "<initialSoilTemperatureProfile>" << points << "</initialSoilTemperatureProfile>";
    xml << "<carbonDioxide>" << ProjectJson::number(meteo, "Ca", 380) << "</carbonDioxide>"
        << "<startTimeNode>" << ProjectJson::integer(meteo, "start", 0) << "</startTimeNode>"
        << "<endTimeNode>" << ProjectJson::integer(meteo, "end", 1) << "</endTimeNode>"
        << "<dTime>" << ProjectJson::number(meteo, "dTime", 1800) << "</dTime>"
        << "<Latitude>" << ProjectJson::number(meteo, "latitude", 40) << "</Latitude>"
        << "<Longitude>" << ProjectJson::number(meteo, "longitude", 116) << "</Longitude>"
        << "<Year>" << ProjectJson::integer(meteo, "year", 2019) << "</Year>"
        << "<TimeZone>" << ProjectJson::number(meteo, "timezone", 8) << "</TimeZone>";
    // 2026-12-08 公式统一（规范 §1.20）：可选工程海拔 meteo.elevation（m，SPA 视差用）；未给出时 SPA 用 0 m。
    if (const auto elevation = meteo.find("elevation"); elevation != meteo.end() && elevation->is_number())
        xml << "<Elevation>" << ProjectJson::number(meteo, "elevation", 0) << "</Elevation>";
    xml << "</Meteorology></HiStreamProject>";
    return xml.str();
}

// JSON 入口已统一含水量单位；原生 XML 在同一导入边界完成校验，仅迁移时重建内存 XML。
std::string readFacetInput(const std::filesystem::path& path, std::string_view mode)
{
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (extension == ".json") return facetInputView(ProjectJson::load(path.string(), mode));
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open stream-engine input: " + path.string());
    }
    std::string xml{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    TiXmlDocument document;
    document.Parse(xml.c_str());
    if (document.Error() || !document.RootElement())
        throw std::runtime_error("Invalid facet XML: " + path.string());
    if (!FileIO::importSoilMoistureXml(*document.RootElement())) return xml;
    TiXmlPrinter printer;
    printer.SetStreamPrinting();
    document.Accept(&printer);
    return printer.CStr();
}

// XML 实体解码（& < > " '），与 xmlEscaped 互逆。
std::string decodeXmlText(std::string value)
{
    const std::pair<const char*, const char*> entities[] = {
        {"&amp;", "&"}, {"&lt;", "<"}, {"&gt;", ">"},
        {"&quot;", "\""}, {"&apos;", "'"}
    };
    for (const auto& entity : entities) {
        size_t position = 0;
        while ((position = value.find(entity.first, position)) != std::string::npos) {
            value.replace(position, std::strlen(entity.first), entity.second);
            position += std::strlen(entity.second);
        }
    }
    return value;
}

// 作用：取 xml 中第一个 <tag ...>内容</tag> 的内容（已解码实体）；找不到返回空串。
// 说明：按前缀 "<tag" 查找，并检查标签名边界（后一个字符必须是 '>'、'/' 或空白），
//       因此 ref_TIR 不会误匹配 <ref_TIR_wet>；仍不处理嵌套同名标签。
std::string firstXmlTag(const std::string& xml, const char* tag)
{
    const std::string open = "<" + std::string(tag);
    const std::string close = "</" + std::string(tag) + ">";
    // 逐个候选位置查找，跳过只是前缀相同的更长标签名（如 <ref_TIR_wet>）。
    size_t begin = xml.find(open);
    while (begin != std::string::npos) {
        const size_t after = begin + open.size();
        if (after >= xml.size()) {
            return {};
        }
        const unsigned char next = static_cast<unsigned char>(xml[after]);
        if (next == '>' || next == '/' || std::isspace(next) != 0) {
            break;
        }
        begin = xml.find(open, begin + 1U);
    }
    if (begin == std::string::npos) {
        return {};
    }
    const size_t contentBegin = xml.find('>', begin + open.size());
    if (contentBegin == std::string::npos) {
        return {};
    }
    const size_t contentEnd = xml.find(close, contentBegin + 1U);
    if (contentEnd == std::string::npos) {
        return {};
    }
    return decodeXmlText(xml.substr(contentBegin + 1U, contentEnd - contentBegin - 1U));
}

// 去掉首尾空白字符（按 std::isspace）。
std::string trim(std::string value)
{
    const auto whitespace = [](unsigned char character) { return std::isspace(character) != 0; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(),
                                            [&](char character) { return !whitespace(character); }));
    value.erase(std::find_if(value.rbegin(), value.rend(),
                             [&](char character) { return !whitespace(character); }).base(),
                value.end());
    return value;
}

// 读取标签内的浮点数；标签缺失、为空、无法解析或非有限值时返回 fallback。
float xmlFloat(const std::string& xml, const char* tag, float fallback)
{
    const std::string value = trim(firstXmlTag(xml, tag));
    if (value.empty()) {
        return fallback;
    }
    try {
        const float parsed = std::stof(value);
        return std::isfinite(parsed) ? parsed : fallback;
    } catch (...) {
        return fallback;
    }
}

std::vector<std::string> xmlObjectBlocks(const std::string& xml);

// 解析数值列表：';' 与 ',' 都当作分隔符，片段内再按空白切分；非有限值丢弃。
std::vector<float> numberList(const std::string& text)
{
    std::vector<float> values;
    std::string normalizedText = text;
    std::replace(normalizedText.begin(), normalizedText.end(), ';', ',');
    std::istringstream input(normalizedText);
    std::string token;
    while (std::getline(input, token, ',')) {
        std::istringstream words(token);
        float value = 0.0f;
        while (words >> value) {
            if (std::isfinite(value)) {
                values.push_back(value);
            }
        }
    }
    return values;
}

// 取 ','/';' 分隔列表的第一个名字（去空白）。
std::string firstListName(const std::string& text)
{
    const size_t separator = text.find_first_of(",;");
    return trim(text.substr(0, separator));
}

// 解析名字列表：';' 与 ',' 分隔，去空白并丢弃空项。
std::vector<std::string> nameList(const std::string& text)
{
    std::vector<std::string> values;
    std::string normalizedText = text;
    std::replace(normalizedText.begin(), normalizedText.end(), ';', ',');
    std::istringstream input(normalizedText);
    std::string value;
    while (std::getline(input, value, ',')) {
        value = trim(value);
        if (!value.empty()) {
            values.push_back(value);
        }
    }
    return values;
}

// ASCII 大小写不敏感的字符串相等比较。
bool equalIgnoringCase(const std::string& left, const std::string& right)
{
    return left.size() == right.size() &&
        std::equal(left.begin(), left.end(), right.begin(),
                   [](unsigned char a, unsigned char b) {
                       return std::tolower(a) == std::tolower(b);
                   });
}

// 从起始标签文本中取属性值（支持单/双引号，属性名前必须是行首或空白），返回已解码的值；
// 找不到返回空串。
std::string xmlAttribute(const std::string& openingTag, const char* attribute)
{
    const std::string prefix = std::string(attribute) + '=';
    size_t position = openingTag.find(prefix);
    while (position != std::string::npos) {
        if (position == 0U ||
            std::isspace(static_cast<unsigned char>(openingTag[position - 1U]))) {
            size_t valueStart = position + prefix.size();
            if (valueStart < openingTag.size() &&
                (openingTag[valueStart] == '"' || openingTag[valueStart] == '\'')) {
                const char quote = openingTag[valueStart++];
                const size_t valueEnd = openingTag.find(quote, valueStart);
                if (valueEnd != std::string::npos) {
                    return decodeXmlText(
                        openingTag.substr(valueStart, valueEnd - valueStart));
                }
            }
        }
        position = openingTag.find(prefix, position + prefix.size());
    }
    return {};
}

// 取第一个 <element ...>...</element> 整块文本，其 name 属性等于 name；name 为空则取第一块。
// 找不到或标签不闭合时返回空串。不支持同名元素嵌套。
std::string namedXmlBlock(const std::string& xml,
                          const char* element,
                          const std::string& name)
{
    const std::string open = "<" + std::string(element);
    const std::string close = "</" + std::string(element) + ">";
    size_t position = 0;
    while ((position = xml.find(open, position)) != std::string::npos) {
        const size_t suffix = position + open.size();
        if (suffix < xml.size() &&
            !(xml[suffix] == '>' ||
              std::isspace(static_cast<unsigned char>(xml[suffix])))) {
            position = suffix;
            continue;
        }
        const size_t openingEnd = xml.find('>', suffix);
        if (openingEnd == std::string::npos) {
            return {};
        }
        const std::string openingTag =
            xml.substr(position, openingEnd - position + 1U);
        const size_t end = xml.find(close, openingEnd + 1U);
        if (end == std::string::npos) {
            return {};
        }
        if (name.empty() || xmlAttribute(openingTag, "name") == name) {
            return xml.substr(position, end + close.size() - position);
        }
        position = end + close.size();
    }
    return {};
}

std::filesystem::path resolveProjectAsset(const std::filesystem::path& inputPath,
                                          const std::string& value);

// 作用：读取叶片/土壤光谱模型（PROSPECT 等）所需的 optipar 系数表。
// 来源：与 esunFileName 同目录的 optipar.txt，每行 18 列浮点数，列顺序见 columns 数组；
//       列数不足的行跳过；没有 esunFileName 或文件打不开时返回空表。
OptCoeff loadOpticalCoefficients(const std::string& xml,
                                 const std::filesystem::path& inputPath)
{
    OptCoeff coefficients;
    const std::string esunFile = trim(firstXmlTag(xml, "esunFileName"));
    if (esunFile.empty()) return coefficients;
    const std::filesystem::path coefficientFile =
        resolveProjectAsset(inputPath, esunFile).parent_path() / "optipar.txt";
    std::ifstream input(coefficientFile);
    if (!input) return coefficients;
    std::array<std::vector<float>*, 18> columns{
        &coefficients.wl_, &coefficients.nr_, &coefficients.kab_,
        &coefficients.kca_, &coefficients.ks_, &coefficients.kw_,
        &coefficients.kdm_, &coefficients.phiI_, &coefficients.phiII_,
        &coefficients.kcaV_, &coefficients.kcaZ_, &coefficients.kcant_,
        &coefficients.kcaV2_, &coefficients.phi_, &coefficients.gsv1_,
        &coefficients.gsv2_, &coefficients.gsv3_, &coefficients.nw_
    };
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream stream(line);
        std::array<float, 18> values{};
        bool valid = true;
        for (float& value : values) valid = valid && static_cast<bool>(stream >> value);
        if (!valid) continue;
        for (std::size_t index = 0; index < columns.size(); ++index)
            columns[index]->push_back(values[index]);
    }
    return coefficients;
}

// 模块：按名字从 XML 读取一类表面的光谱与热状态参数，写入 surface。
// 输入：xml（含 spectral/thermal 块）、spectralName、thermalName、成像波段 wavelengths、
//       光谱模型系数 coefficients、inputPath（用于解析相对路径的外部谱/纹理文件）。
// 输出：surface 的 reflectance/transmittance（成像波段）、energyReflectance/
//       energyTransmittance（400–2400 nm、1 nm 间隔共 N1 = 2001 点，供能量平衡）、
//       热红外反射/透射、物理纹理参数、受光/背光面温度。找不到对应块则保持原值。
void loadSurfaceParameters(const std::string& xml,
                           const std::string& spectralName,
                           const std::string& thermalName,
                           const std::vector<float>& wavelengths,
                           const OptCoeff& coefficients,
                           const std::filesystem::path& inputPath,
                           SurfaceParameters& surface)
{
    // 步骤 1：取名为 spectralName 的光谱材料块，并按 type 判定模型（Prospect/BSM/file/custom）。
    const std::string spectral =
        namedXmlBlock(xml, "spectral", spectralName);
    if (!spectral.empty()) {
        const size_t openingEnd = spectral.find('>');
        const std::string openingTag = openingEnd == std::string::npos
            ? std::string{} : spectral.substr(0, openingEnd + 1U);
        const std::string type = xmlAttribute(openingTag, "type");
        SpectralXml material{};
        material.spectralName = spectralName;
        material.type = equalIgnoringCase(type, "Prospect") ? spectralType::PROSPECT
            : equalIgnoringCase(type, "Liberty") ? spectralType::LIBERTY
            : equalIgnoringCase(type, "BSM") ? spectralType::BSM
            : equalIgnoringCase(type, "file") ? spectralType::OTHER
            : spectralType::CUSTOM;
        material.reflectances = numberList(firstXmlTag(spectral, "reflectance"));
        material.transmittance = numberList(firstXmlTag(spectral, "transmittance"));
        material.refl_tir = xmlFloat(spectral, "ref_TIR", surface.tirReflectance);
        material.tau_tir = xmlFloat(spectral, "tau_TIR", surface.tirTransmittance);
        material.refl_tir_wet = xmlFloat(spectral, "ref_TIR_wet", -1.0f);
        material.fp = {
            xmlFloat(spectral, "Cab", 40.0f), xmlFloat(spectral, "Cw", 0.01f),
            xmlFloat(spectral, "Cdm", 0.01f), xmlFloat(spectral, "Cs", 0.0f),
            xmlFloat(spectral, "N", 1.5f)
        };
        material.bsm = {
            xmlFloat(spectral, "SMC", 0.25f),
            xmlFloat(spectral, "BSMBrightness", 0.25f),  // 2026-12-08 参数统一：回退 0.5 → 0.25
            xmlFloat(spectral, "BSMlat", 25.0f),
            xmlFloat(spectral, "BSMlon", 45.0f)
        };
        if (material.type == spectralType::LIBERTY) {
            material.needle = liberty::readParameters([&](const char* name, float fallback) {
                return xmlFloat(spectral, name, fallback);
            });
        }
        if (material.type == spectralType::OTHER) {
            const std::string fileName = trim(firstXmlTag(spectral, "spectral_file"));
            material.path = resolveProjectAsset(inputPath, fileName).string();
        }
        // 步骤 2：用 Compo::resolveSpectrals 在成像波段上求反射/透射（自定义谱按波长插值，
        //         Prospect/BSM 由模型生成）。
        Compo compo;
        const std::vector<Spectral> resolved = compo.resolveSpectrals(
            material, wavelengths, wavelengths, coefficients);
        surface.reflectance.clear();
        surface.transmittance.clear();
        for (const Spectral& value : resolved) {
            surface.reflectance.push_back(value.reflectance);
            surface.transmittance.push_back(value.transmittance);
        }
        // 步骤 3：同一材料再在 400–2400 nm 的 1 nm 网格上求一次，作为能量平衡用的宽谱反射/透射。
        std::vector<float> energyWavelengths;
        energyWavelengths.reserve(N1);
        for (int index = 0; index < N1; ++index)
            energyWavelengths.push_back(400.0f + static_cast<float>(index));
        const std::vector<Spectral> energyResolved = compo.resolveSpectrals(
            material, energyWavelengths, wavelengths, coefficients);
        surface.energyReflectance.clear();
        surface.energyTransmittance.clear();
        for (const Spectral& value : energyResolved) {
            surface.energyReflectance.push_back(value.reflectance);
            surface.energyTransmittance.push_back(value.transmittance);
        }
        // Soil TIR optics follow the spectral material's water content, the same
        // rule resolveSpectrals applies to the imaging bands, so the energy
        // balance and the sensor band see one emissivity.
        surface.tirReflectance = material.type == spectralType::BSM
            ? soiloptics::tirReflectance(material.refl_tir, material.tau_tir,
                                         material.refl_tir_wet, material.bsm.SMC)
            : xmlFloat(spectral, "ref_TIR", surface.tirReflectance);
        surface.tirTransmittance =
            xmlFloat(spectral, "tau_TIR", surface.tirTransmittance);

        // 步骤 4：物理纹理（反射率方差纹理）：先复位，再按 physicalTextureEnabled 决定是否读取。
        surface.reflectanceTexture.reset();
        surface.reflectanceTextureStrength = 0.0f;
        surface.reflectanceTextureRelativeStd = 0.0f;
        surface.reflectanceTextureRepeatSize = 1.0f;
        const std::string textureEnabled = trim(
            firstXmlTag(spectral, "physicalTextureEnabled"));
        const bool useTexture = textureEnabled == "1" ||
            equalIgnoringCase(textureEnabled, "true") ||
            equalIgnoringCase(textureEnabled, "yes") ||
            equalIgnoringCase(textureEnabled, "on");
        // 启用纹理必须给出文件，否则抛异常；限幅：strength ∈ [0,1]、relativeStd ∈ [0,0.5]、
        // repeatSize ≥ 0.01（纹理重复尺寸）。
        if (useTexture) {
            const std::string textureFile = trim(
                firstXmlTag(spectral, "physicalTextureFile"));
            if (textureFile.empty()) {
                throw std::runtime_error(
                    "Physical texture is enabled but has no file: " + spectralName);
            }
            surface.reflectanceTextureStrength = std::clamp(
                xmlFloat(spectral, "physicalTextureStrength", 0.2f),
                0.0f, 1.0f);
            surface.reflectanceTextureRelativeStd = std::clamp(
                xmlFloat(spectral, "physicalTextureRelativeStd", 0.0f),
                0.0f, 0.5f);
            surface.reflectanceTextureRepeatSize = std::max(
                0.01f, xmlFloat(
                    spectral, "physicalTextureRepeatSize", 2.0f));
            surface.reflectanceTexture = loadReflectanceVarianceTexture(
                resolveProjectAsset(inputPath, textureFile));
        }
    }

    // 步骤 5：热状态块：受光/背光面温度，缺省沿用 surface 当前值。
    const std::string thermal =
        namedXmlBlock(xml, "thermal", thermalName);
    if (!thermal.empty()) {
        surface.sunlitTemperature =
            xmlFloat(thermal, "sunlitTemperature",
                     surface.sunlitTemperature);
        surface.shadedTemperature =
            xmlFloat(thermal, "shadedTemperature",
                     surface.shadedTemperature);
    }
}


// 作用：读取名为 soilName 的 soilSet 块，写入地面的热/水分参数；找不到则不改。
// 限幅：method ∈ {0,1,2}；rss ≥ 0；cs（比热）、rhos（密度）≥ 1；lambdas（导热系数）≥ 0.001；
//       SMC 与 Satwater 均已在工程导入时校验为体积分数。
void loadSoilParameters(const std::string& xml,
                        const std::string& soilName,
                        SurfaceParameters& surface)
{
    const std::string soil = namedXmlBlock(xml, "soilSet", soilName);
    if (soil.empty()) {
        return;
    }
    surface.soilTemperatureMethod = std::clamp(
        static_cast<int>(std::lround(xmlFloat(soil, "method", 1.0f))), 0, 2);
    surface.surfaceResistance = std::max(
        0.0f, xmlFloat(soil, "rss", surface.surfaceResistance));
    surface.specificHeat = std::max(
        1.0f, xmlFloat(soil, "cs", surface.specificHeat));
    surface.density = std::max(
        1.0f, xmlFloat(soil, "rhos", surface.density));
    surface.thermalConductivity = std::max(
        0.001f, xmlFloat(
            soil, "lambdas", surface.thermalConductivity));
    surface.soilMoisture = xmlFloat(soil, "SMC", surface.soilMoisture);
    // 2026-12-08 公式统一（规范 §1.14、§1.16）：缺省 Sellers 土壤表面阻抗与 Johansen 热物性（与 st 相同的共用库函数），
    // 土壤含水量在一次运行内不变，所以在读入时一次算好，后续 rss、λ、c·ρ 的所有使用点（CPU、GPU、方法 1/2）自动一致。
    // rssMethod = constant / thermalMethod = constant 时保留材质常数（可选方法）。θs 取 Satwater（缺省 0.45）。
    const float saturated = xmlFloat(soil, "Satwater", surface.saturatedMoisture);
    // 2026-12-08 参数统一：0.05 是 BSM 短波方法下界；Sellers 分母和 Johansen 孔隙度由各方法保护。
    surface.saturatedMoisture = std::clamp(saturated, 0.0f, 1.0f);
    // 2026-12-09 方法选项（决定 #8、#9）：取值按共用库 parseOption 解析（canonical 名，大小写不同与旧写法同样接受）；
    // 标签缺失 = 推荐值（sellers / johansen），与原规则相同。
    surface.soilResistanceSellers = stream::unified::parseOption<stream::unified::SoilResistanceMethod>(
        trim(firstXmlTag(soil, "rssMethod"))).value == stream::unified::SoilResistanceMethod::sellers;
    surface.soilThermalJohansen = stream::unified::parseOption<stream::unified::SoilThermalMethod>(
        trim(firstXmlTag(soil, "thermalMethod"))).value == stream::unified::SoilThermalMethod::johansen;
    // 决定 #7：Tsoil（°C；> 150 视为 K，与 VoxelEB 同一规则）。
    if (const std::string tsoil = trim(firstXmlTag(soil, "Tsoil")); !tsoil.empty()) {
        const float value = xmlFloat(soil, "Tsoil", 25.0f);
        surface.deepSoilTemperatureK = value > 150.0f ? double(value) : double(value) + 273.15;
    }
    if (surface.soilResistanceSellers)
        surface.surfaceResistance = static_cast<float>(
            stream::unified::sellersSoilResistance(surface.soilMoisture, surface.saturatedMoisture));
    if (surface.soilThermalJohansen) {
        const auto thermal = stream::unified::johansenSoilThermal(surface.saturatedMoisture, surface.soilMoisture);
        surface.thermalConductivity = static_cast<float>(thermal.conductivity);
        // 比热保持材质值，密度换算使 c·ρ = Johansen 体积热容（所有使用点都用乘积 c·ρ）。
        surface.density = static_cast<float>(thermal.volumetricCapacity / std::max(1.0f, surface.specificHeat));
    }
}

// 模块：从输入 XML 组装 FacetRTParameters（波段、天空温度、求解器类型、地物与背景表面参数）。
// 步骤：controlBand → 过滤非正/非有限波长（为空则默认 550 nm）；skyTemperature 限幅
//       100–400 K（缺省 250）；radiationSolver == "accelerated" 选加速求解器；
//       对象表面取第一个对象的首个 spectral/thermal 名；背景取 bgSpectral/bgThermal，
//       再叠加 bgBioName 对应的土壤参数。
FacetRTParameters facetRTParametersFromInput(const std::string& xml,
                                             const std::filesystem::path& inputPath)
{
    FacetRTParameters parameters;
    parameters.wavelengths = numberList(firstXmlTag(xml, "controlBand"));
    parameters.wavelengths.erase(
        std::remove_if(parameters.wavelengths.begin(),
                       parameters.wavelengths.end(),
                       [](float wavelength) {
                           return !std::isfinite(wavelength) ||
                                  wavelength <= 0.0f;
                       }),
        parameters.wavelengths.end());
    if (parameters.wavelengths.empty()) {
        parameters.wavelengths.push_back(550.0f);
    }
    parameters.skyTemperature =
        std::clamp(xmlFloat(xml, "skyTemperature", 250.0f),
                   100.0f, 400.0f);
    parameters.acceleratedSolver =
        trim(firstXmlTag(xml, "radiationSolver")) == "accelerated";
    const OptCoeff coefficients = loadOpticalCoefficients(xml, inputPath);

    const std::vector<std::string> objects = xmlObjectBlocks(xml);
    if (!objects.empty()) {
        loadSurfaceParameters(
            xml,
            firstListName(firstXmlTag(objects.front(), "spectralNames")),
            firstListName(firstXmlTag(objects.front(), "thermalNames")),
            parameters.wavelengths, coefficients, inputPath,
            parameters.object);
    }
    loadSurfaceParameters(
        xml,
        trim(firstXmlTag(xml, "bgSpectral")),
        trim(firstXmlTag(xml, "bgThermal")),
        parameters.wavelengths, coefficients, inputPath,
        parameters.ground);
    loadSoilParameters(
        xml, trim(firstXmlTag(xml, "bgBioName")), parameters.ground);
    return parameters;
}

// 按顺序切出所有 <object ...>...</object> 块；标签名后必须是 '>' 或空白，
// 以免误匹配 <objectPosition> 等标签。缺少结束标签时停止。
std::vector<std::string> xmlObjectBlocks(const std::string& xml)
{
    std::vector<std::string> blocks;
    const std::string open = "<object";
    const std::string close = "</object>";
    size_t position = 0;
    while ((position = xml.find(open, position)) != std::string::npos) {
        const size_t suffix = position + open.size();
        if (suffix >= xml.size() ||
            !(xml[suffix] == '>' || std::isspace(static_cast<unsigned char>(xml[suffix])))) {
            position = suffix;
            continue;
        }
        const size_t end = xml.find(close, suffix);
        if (end == std::string::npos) {
            break;
        }
        blocks.push_back(xml.substr(position, end + close.size() - position));
        position = end + close.size();
    }
    return blocks;
}

// 资源路径解析：绝对路径原样返回，相对路径相对于输入文件所在目录并规范化。
std::filesystem::path resolveProjectAsset(const std::filesystem::path& inputPath,
                                          const std::string& value)
{
    const std::filesystem::path path(trim(value));
    return path.is_absolute() ? path : (inputPath.parent_path() / path).lexically_normal();
}

// 短波光谱形状：direct/diffuse 为 400 nm 起、1 nm 间隔的采样（每微米归一化，见 integrate）。
// sample：波长 ≤ 2.5 视为 µm 并换算成 nm，下标 = round(波长 − 400) 并夹到有效范围；
// integrate：梯形积分后乘 0.001，把 1 nm 间隔换算为 µm。
struct ShortwaveSpectrum {
    std::vector<float> direct;
    std::vector<float> diffuse;

    // 按输入波长查询光谱，空数组返回零。
    float sample(const std::vector<float>& values, float wavelength) const
    {
        if (values.empty()) return 0.0f;
        const float wavelengthNanometers = wavelength <= 2.5f
            ? wavelength * 1000.0f : wavelength;
        const int index = std::clamp(
            static_cast<int>(std::lround(wavelengthNanometers - 400.0f)),
            0, static_cast<int>(values.size()) - 1);
        return values[static_cast<size_t>(index)];
    }

    // 从直射光谱取得指定波长的样本。
    float directAt(float wavelength) const { return sample(direct, wavelength); }
    // 从漫射光谱取得指定波长的样本。
    float diffuseAt(float wavelength) const { return sample(diffuse, wavelength); }

    // 取直射和漫射采样数的较小值，避免读到无配对的数据。
    size_t sampleCount() const
    {
        return std::min(direct.size(), diffuse.size());
    }

    // 在指定采样区间积分短波光谱，样本不足时返回零。
    float integrate(const std::vector<float>& values,
                    size_t firstSample,
                    size_t lastSample) const
    {
        if (values.size() < 2U || firstSample >= values.size() - 1U) {
            return 0.0f;
        }
        lastSample = std::min(lastSample, values.size() - 1U);
        double integral = 0.0;
        for (size_t sample = firstSample; sample < lastSample; ++sample) {
            integral += 0.5 * static_cast<double>(
                values[sample] + values[sample + 1U]);
        }
        // Source spectra use 1 nm samples and are normalized per micrometre.
        return static_cast<float>(integral * 0.001);
    }
};

// Factor converting horizontal direct irradiance to the beam-normal value
// applied by FacetEB, with the broadband beam-normal flux capped at 1400 W m-2.
// The energy solve and the spectral image both use it.
static float directHorizontalToNormal(float totalShortwave, float directSpectrumIntegral,
                                      float cosineSolarZenith)
{
    if (!(cosineSolarZenith > 1.0e-4f) || !(totalShortwave > 0.0f) ||
        !(directSpectrumIntegral > 1.0e-8f)) {
        return 0.0f;
    }
    const float horizontalDirect = totalShortwave * directSpectrumIntegral;
    return std::min(1400.0f, horizontalDirect / cosineSolarZenith) / horizontalDirect;
}

// Part of the horizontal direct irradiance that survives the beam-normal
// conversion above (1 normally; < 1 when the sun is below cos 1e-4 or the
// 1400 W m-2 cap applies). Callers add the remainder to the sky diffuse so
// the horizontal shortwave total stays equal to the forcing (energy and image).
static float directHorizontalKeptFraction(float directNormalFactor,
                                          float cosineSolarZenith)
{
    return std::clamp(directNormalFactor * std::max(cosineSolarZenith, 0.0f), 0.0f, 1.0f);
}

// 读取以空白分隔的标量谱文件；非有限值与负值记为 0，最多保留 N1（2001）个采样点。
std::vector<float> readScalarSpectrum(const std::filesystem::path& path)
{
    std::ifstream input(path);
    std::vector<float> values;
    float value = 0.0f;
    while (input >> value) {
        values.push_back(std::isfinite(value) ? std::max(0.0f, value) : 0.0f);
    }
    if (values.size() > static_cast<size_t>(N1)) values.resize(N1);
    return values;
}

// 作用：读取 Esun（直射）/Esky（漫射）谱形，并按 directFraction 归一化直射/漫射积分。
// 输入：xml 中的 esunFileName/eskyFileName；任一缺失或有效点数 < 2 时退回平谱。
// 输出：direct 积分 = directFraction，diffuse 积分 = 1 − directFraction（积分按 µm 计，见 integrate）。
ShortwaveSpectrum loadShortwaveSpectrum(
    const std::string& xml,
    const std::filesystem::path& inputPath,
    float directFraction)
{
    ShortwaveSpectrum spectrum;
    const std::string directName = trim(firstXmlTag(xml, "esunFileName"));
    const std::string diffuseName = trim(firstXmlTag(xml, "eskyFileName"));
    if (!directName.empty() && !diffuseName.empty()) {
        spectrum.direct = readScalarSpectrum(
            resolveProjectAsset(inputPath, directName));
        spectrum.diffuse = readScalarSpectrum(
            resolveProjectAsset(inputPath, diffuseName));
    }
    const size_t count = std::min(spectrum.direct.size(), spectrum.diffuse.size());
    if (count < 2U) {
        // Flat per-micrometre fallback whose 400-2400 nm integral is one.
        spectrum.direct.assign(N1, 0.5f * directFraction);
        spectrum.diffuse.assign(N1, 0.5f * (1.0f - directFraction));
        return spectrum;
    }
    spectrum.direct.resize(count);
    spectrum.diffuse.resize(count);
    // As VoxelEB (fileio.cpp atomConds): each file only supplies a spectral
    // shape; the configured directScatteringRatio sets the direct/diffuse split.
    // (The shapes were previously normalized jointly, so the split came from
    // the files, about 0.806 for the bundled Esun_/Esky_, and the setting was
    // ignored whenever the files existed.)
    // 把一条谱缩放到指定积分值 fraction；积分非正或非有限时改用满足该积分的平谱。
    const auto normalizeShape = [count](std::vector<float>& values, float fraction) {
        double integral = 0.0;
        for (size_t index = 0; index + 1U < count; ++index)
            integral += 0.5 * (values[index] + values[index + 1U]);
        // Samples are spaced by 1 nm; convert the integral to micrometres.
        integral *= 0.001;
        if (!(integral > 0.0) || !std::isfinite(integral)) {
            // Flat per-micrometre shape with the requested integral.
            values.assign(count, static_cast<float>(fraction / (0.001 * double(count - 1U))));
            return;
        }
        const float scale = static_cast<float>(fraction / integral);
        for (float& value : values) value *= scale;
    };
    const float fraction = std::clamp(directFraction, 0.0f, 1.0f);
    normalizeShape(spectrum.direct, fraction);
    normalizeShape(spectrum.diffuse, 1.0f - fraction);
    return spectrum;
}

// 模块：把光照设置写入 scene 与 parameters（各光学波段的直射法向辐照与天空漫射辐照）。
// 输入：xml（shortwaveIrradiance、directScatteringRatio、Esun/Esky 文件）、scene、parameters。
// 输出：scene.shortwaveIrradiance（0–2000 W m-2，供 2.5–6 um 太阳项）、
//       scene.beamNormalIrradiance / skyDiffuseIrradiance、逐波段 bandBeamNormal/bandSkyDiffuse
//       （W m-2 nm-1；热红外波段保持 0，天空由 skyTemperature 给出）。
// FacetRT illumination. Without light settings (OBJ input, or XML without
// directScatteringRatio/Esun/Esky) the historical 700 W m-2 beam-normal and
// 50 W m-2 sky are kept as the direct/diffuse split. Otherwise the same Esun/Esky shapes and
// directScatteringRatio as FacetEB are used with the Haurwitz clear-sky horizontal
// total for this sun (2026-12-08 参数统一，原 700 cos + 50 W m-2; optical outputs are normalized, so
// only the direct/diffuse split and the spectral shape matter). Direct light
// lost to low sun or the beam cap is returned to the sky diffuse.
void configureFacetRTLight(const std::string& xml, const std::filesystem::path& inputPath,
                           Scene& scene, FacetRTParameters& parameters)
{
    parameters.bandBeamNormal.clear();
    parameters.bandSkyDiffuse.clear();
    // Absolute shortwave for the 2.5-6 um solar term (facetRtThermalSolar);
    // optical outputs are normalized and do not depend on it.
    scene.shortwaveIrradiance = xml.empty() ? 0.0f : std::clamp(
        xmlFloat(xml, "shortwaveIrradiance", 0.0f), 0.0f, 2000.0f);
    if (xml.empty()) return;
    const bool hasRatio = !trim(firstXmlTag(xml, "directScatteringRatio")).empty();
    const bool hasSpectra = !trim(firstXmlTag(xml, "esunFileName")).empty() &&
                            !trim(firstXmlTag(xml, "eskyFileName")).empty();
    if (!hasRatio && !hasSpectra) return;
    const float directFraction = std::clamp(
        xmlFloat(xml, "directScatteringRatio", 0.8f), 0.0f, 1.0f);
    const ShortwaveSpectrum spectrum = loadShortwaveSpectrum(xml, inputPath, directFraction);
    const size_t samples = spectrum.sampleCount();
    if (samples < 2U) return;
    const float cosine = std::max(0.0f, sunDirection(scene).y);
    // 水平面总辐照：2026-12-08 参数统一，改用 Haurwitz 晴空值（原历史取值 kBeamNormalIrradiance·cosθs +
    // 0.5·kSkyDiffuseIrradiance = 700·cos + 50）；光学输出已归一，因此只有直射/漫射比例与谱形有影响。
    // 太阳在地平线或以下时 Haurwitz 为 0：保留 Scene 的宽带缺省照明（与原夜间只有天空漫射的结果相当），不中止。
    const float total = clearSkyGlobalShortwave(cosine);
    if (!(total > 0.0f)) return;
    const float directIntegral = spectrum.integrate(spectrum.direct, 0U, samples - 1U);
    const float diffuseIntegral = spectrum.integrate(spectrum.diffuse, 0U, samples - 1U);
    const float normalFactor = directHorizontalToNormal(total, directIntegral, cosine);
    // lost：因低太阳高度或 1400 W m-2 上限而没有进入直射的那部分，并入天空漫射以保持水平面总量。
    const float lost = 1.0f - directHorizontalKeptFraction(normalFactor, cosine);
    scene.beamNormalIrradiance = total * directIntegral * normalFactor;
    scene.skyDiffuseIrradiance = total * (diffuseIntegral + directIntegral * lost);
    parameters.bandBeamNormal.resize(parameters.wavelengths.size(), 0.0f);
    parameters.bandSkyDiffuse.resize(parameters.wavelengths.size(), 0.0f);
    for (size_t band = 0; band < parameters.wavelengths.size(); ++band) {
        const float wavelength = parameters.wavelengths[band];
        if (!isOpticalWavelength(wavelength)) continue; // thermal: sky from skyTemperature
        // Spectral irradiance per nm, the same units as the FacetEB images.
        const float direct = total * spectrum.directAt(wavelength) * 0.001f;
        parameters.bandBeamNormal[band] = direct * normalFactor;
        parameters.bandSkyDiffuse[band] =
            total * spectrum.diffuseAt(wavelength) * 0.001f + direct * lost;
    }
    std::cout << "facetrt: illumination from light settings, direct fraction "
              << directFraction << ", beam normal " << scene.beamNormalIrradiance
              << " W m-2, sky " << scene.skyDiffuseIrradiance << " W m-2" << std::endl;
}

// 模块：OBJ 几何读取
// ObjGeometry：OBJ 的顶点（OBJ 本地坐标，未经摆放变换）、三角形顶点索引（0 起）以及
// 每个三角形所属的 g/o/usemtl 组名（用于把网格名映射到材质，见 appendGeometry）。
struct ObjGeometry {
    std::vector<Vec3> positions;
    std::vector<std::array<int, 3>> triangles;
    std::vector<std::string> triangleGroups;
};

// 作用：读取场景 OBJ，只解析 g/o/usemtl/v/f 记录；多边形面按扇形拆成三角形。
// 说明：组名取最近的 g/o，若尚无 g/o 则用首个 usemtl 名；无顶点或无面时抛出异常。
ObjGeometry readObjGeometry(const std::filesystem::path& path)
{
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open scene OBJ: " + path.string());
    }
    ObjGeometry geometry;
    std::string activeGroup;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream stream(line);
        std::string record;
        stream >> record;
        if (record == "g" || record == "o") {
            std::string group;
            if (stream >> group) {
                activeGroup = group;
            }
        } else if (record == "usemtl" && activeGroup.empty()) {
            stream >> activeGroup;
        } else if (record == "v") {
            Vec3 position{};
            if (!(stream >> position[0] >> position[1] >> position[2])) {
                throw std::runtime_error("Invalid OBJ vertex in " + path.string());
            }
            geometry.positions.push_back(position);
        } else if (record == "f") {
            std::vector<int> face;
            std::string token;
            while (stream >> token) {
                face.push_back(parsePositionIndex(token, geometry.positions.size()));
            }
            for (size_t index = 1; index + 1 < face.size(); ++index) {
                geometry.triangles.push_back({face[0], face[index], face[index + 1]});
                geometry.triangleGroups.push_back(activeGroup);
            }
        }
    }
    if (geometry.positions.empty() || geometry.triangles.empty()) {
        throw std::runtime_error("Scene OBJ contains no usable geometry: " + path.string());
    }
    // Keep the authored heights (e.g. crowns without trunks float above the
    // ground), as the voxel and ray-tracing modes do.
    return geometry;
}

// Placement：对象的一次摆放（位置文件的一行）。x、y 为场景平面坐标（m；x 对应场景 x 轴/宽度方向，
// y 对应场景 z 轴/深度方向，原点在域角），z 为抬升高度（m），scale 为缩放，rotation 为绕竖直轴转角（度）。
struct Placement {
    float x{};
    float y{};
    float z{};
    float scale{1.0f};
    float rotation{};
};

// 模块：DEM 高程场
// DemHeightField：把 DEM 栅格（行从北向南、列从西向东）保存为 float 数组，
// 并以其中的有效最小值为基准，给出场景坐标处的双线性插值相对高度（m）。
struct DemHeightField {
    int width{};
    int height{};
    float minimum{};
    std::vector<float> values;

    // 检查 DEM 是否至少含 2×2 样本且数据长度与网格一致。
    bool valid() const
    {
        return width >= 2 && height >= 2 &&
               values.size() == static_cast<size_t>(width) * height;
    }

    // 按东向列和南向行采样相对最低点的高程；无有效 DEM 时返回零。
    float heightAboveMinimum(float northX, float eastZ,
                             float sceneWidth, float sceneDepth) const
    {
        if (!valid()) return 0.0f;
        // GeoTIFF columns grow eastward; rows grow southward.
        const float u = std::clamp(eastZ / sceneDepth, 0.0f, 1.0f) * (width - 1);
        const float v = (1.0f - std::clamp(northX / sceneWidth, 0.0f, 1.0f)) * (height - 1);
        const int x0 = static_cast<int>(std::floor(u));
        const int y0 = static_cast<int>(std::floor(v));
        const int x1 = std::min(width - 1, x0 + 1);
        const int y1 = std::min(height - 1, y0 + 1);
        const auto at = [this](int column, int row) {
            return values[static_cast<size_t>(row) * width + column];
        };
        const float dx = u - x0;
        const float dy = v - y0;
        const float top = at(x0, y0) * (1.0f - dx) + at(x1, y0) * dx;
        const float bottom = at(x0, y1) * (1.0f - dx) + at(x1, y1) * dx;
        return std::max(0.0f, top * (1.0f - dy) + bottom * dy - minimum);
    }
};

// 作用：按工程 XML 的 isDEM/DEM 读取 GDAL 栅格第 1 波段为 Float32 高程。
// 说明：未启用（isDEM 非空且不为 1）或未给 DEM 文件时返回无效（空）高程场；
// NoData 与非有限值先不参与求最小值，随后被替换为最小值，使这些格点相对高度为 0。
DemHeightField readDemHeightField(const std::string& xml,
                                  const std::filesystem::path& inputPath)
{
    DemHeightField dem;
    const std::string enabled = trim(firstXmlTag(xml, "isDEM"));
    if (!enabled.empty() && enabled != "1") return dem;
    const std::string fileName = trim(firstXmlTag(xml, "DEM"));
    if (fileName.empty()) return dem;
    const std::filesystem::path path = resolveProjectAsset(inputPath, fileName);
    GDALAllRegister();
    GDALDataset* dataset = static_cast<GDALDataset*>(
        GDALOpen(path.string().c_str(), GA_ReadOnly));
    if (!dataset || dataset->GetRasterCount() < 1) {
        if (dataset) GDALClose(dataset);
        throw std::runtime_error("Cannot open DEM: " + path.string());
    }
    dem.width = dataset->GetRasterXSize();
    dem.height = dataset->GetRasterYSize();
    if (dem.width < 2 || dem.height < 2) {
        GDALClose(dataset);
        throw std::runtime_error("DEM must contain at least 2 x 2 cells: " + path.string());
    }
    dem.values.resize(static_cast<size_t>(dem.width) * dem.height);
    GDALRasterBand* band = dataset->GetRasterBand(1);
    int hasNoData = 0;
    const float noData = static_cast<float>(band->GetNoDataValue(&hasNoData));
    const CPLErr result = band->RasterIO(
        GF_Read, 0, 0, dem.width, dem.height, dem.values.data(),
        dem.width, dem.height, GDT_Float32, 0, 0);
    GDALClose(dataset);
    if (result != CE_None) {
        throw std::runtime_error("Cannot read DEM elevations: " + path.string());
    }
    dem.minimum = std::numeric_limits<float>::infinity();
    for (const float value : dem.values) {
        if (!std::isfinite(value) || (hasNoData && value == noData)) continue;
        dem.minimum = std::min(dem.minimum, value);
    }
    if (!std::isfinite(dem.minimum)) {
        throw std::runtime_error("DEM contains no valid elevations: " + path.string());
    }
    for (float& value : dem.values) {
        if (!std::isfinite(value) || (hasNoData && value == noData)) value = dem.minimum;
    }
    return dem;
}

// 作用：读取 objectPosition 文件，每行 "x y z [scale [rotation]]"，得到摆放列表。
// 说明：无法解析前三个数的行被跳过；缺省 scale=1、rotation=0；含非有限数或 scale<=0 的行丢弃；
// 没有任何有效摆放时退化为在场景中心放一个对象（高度 0、缩放 1、不旋转）。
std::vector<Placement> readPlacements(const std::filesystem::path& inputPath,
                                      const std::string& objectXml,
                                      float sceneWidth,
                                      float sceneDepth)
{
    std::vector<Placement> placements;
    const std::string positionFile = trim(firstXmlTag(objectXml, "objectPosition"));
    if (!positionFile.empty()) {
        const std::filesystem::path path = resolveProjectAsset(inputPath, positionFile);
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error("Cannot open object positions: " + path.string());
        }
        std::string line;
        while (std::getline(input, line)) {
            std::istringstream stream(line);
            Placement placement;
            if (!(stream >> placement.x >> placement.y >> placement.z)) {
                continue;
            }
            if (!(stream >> placement.scale)) {
                placement.scale = 1.0f;
                stream.clear();
            }
            if (!(stream >> placement.rotation)) {
                placement.rotation = 0.0f;
            }
            if (std::isfinite(placement.x) && std::isfinite(placement.y) &&
                std::isfinite(placement.z) && std::isfinite(placement.scale) &&
                std::isfinite(placement.rotation) && placement.scale > 0.0f) {
                placements.push_back(placement);
            }
        }
    }
    if (placements.empty()) {
        placements.push_back({sceneWidth * 0.5f, sceneDepth * 0.5f, 0.0f, 1.0f, 0.0f});
    }
    return placements;
}

// 作用：把 OBJ 本地顶点依次缩放、绕竖直（y）轴旋转并平移到场景坐标，
// 场景域以中心为原点（x、z 范围 ±尺寸/2），y 为高度（m）。
// rotation 按度给出；绕 Y 轴正转 90° 时局部 +X 变为 +Z、+Z 变为 −X，即北转向东。
Vec3 transformPosition(const Vec3& position,
                       const Placement& placement,
                       float sceneWidth,
                       float sceneDepth)
{
    const float radians = -placement.rotation * kPi / 180.0f;
    const float cosine = std::cos(radians);
    const float sine = std::sin(radians);
    const float x = position[0] * placement.scale;
    const float y = position[1] * placement.scale;
    const float z = position[2] * placement.scale;
    return {
        cosine * x + sine * z + placement.x - sceneWidth * 0.5f,
        y + placement.z,
        -sine * x + cosine * z + placement.y - sceneDepth * 0.5f
    };
}

// ObjectMaterialBinding：对象内某个网格（OBJ 组名）到场景材质表索引的绑定。
struct ObjectMaterialBinding {
    std::string meshName;
    uint32_t materialIndex{};
};

// 作用：把一个 OBJ 几何按给定摆放变换后逐三角形加入场景。
// 说明：材质按三角形所属组名与绑定的 meshName 忽略大小写匹配；无匹配时用第一条绑定的材质
// （无绑定则为 0）。超出场景域 [±宽/2, 高, ±深/2] 的部分由 appendTriangleInsideDomain 处理。
// 分层室内（任一绑定材料 indoorFloors）：把相连的墙体三角形识别为一栋楼，按层高切开并登记所属楼层。
void appendGeometry(Scene& scene,
                    const ObjGeometry& geometry,
                    const Placement& placement,
                    float sceneWidth,
                    float sceneDepth,
                    float sceneHeight,
                    const std::vector<ObjectMaterialBinding>& bindings,
                    const std::string& instanceName = {})
{
    const Vec3 domainMinimum{-sceneWidth * 0.5f, 0.0f,
                             -sceneDepth * 0.5f};
    const Vec3 domainMaximum{sceneWidth * 0.5f, sceneHeight,
                             sceneDepth * 0.5f};
    // Geometric growth of the facet arrays (a forest adds ~16 M facets): reserve with slack instead of
    // letting push_back reallocate and copy gigabytes repeatedly.
    {
        const size_t needed = scene.vertices.size() + geometry.triangles.size() * 3U;
        if (scene.vertices.capacity() < needed) scene.vertices.reserve(std::max(needed, scene.vertices.capacity() * 3U / 2U));
        const size_t neededMaterials = scene.materialIndices.size() + geometry.triangles.size();
        if (scene.materialIndices.capacity() < neededMaterials)
            scene.materialIndices.reserve(std::max(neededMaterials, scene.materialIndices.capacity() * 3U / 2U));
    }
    const auto materialOf = [&](size_t triangleIndex) {
        uint32_t materialIndex = bindings.empty() ? 0U : bindings.front().materialIndex;
        static const std::string kNoGroup;
        const std::string& group = triangleIndex < geometry.triangleGroups.size()
            ? geometry.triangleGroups[triangleIndex] : kNoGroup;
        for (const ObjectMaterialBinding& binding : bindings)
            if (!binding.meshName.empty() && equalIgnoringCase(binding.meshName, group)) return binding.materialIndex;
        return materialIndex;
    };
    // 每个三角形所属楼栋的第一个分区编号（0 起，-1 = 不分层）。
    std::vector<int64_t> triangleBuilding;
    int64_t indoorMaterial = -1;
    for (const ObjectMaterialBinding& binding : bindings)
        if (indoorMaterial < 0 && binding.materialIndex < scene.materials.size() &&
            scene.materials[binding.materialIndex].indoorFloors) indoorMaterial = binding.materialIndex;
    if (indoorMaterial >= 0) {
        // 顶点按 1 cm 归并后求连通分量：墙与屋顶在 OBJ 里各有一份顶点，按位置才能连成一栋。
        std::map<std::array<int64_t, 3>, size_t> unique;
        std::vector<size_t> vertexNode(geometry.positions.size());
        for (size_t i = 0; i < geometry.positions.size(); ++i) {
            std::array<int64_t, 3> key{};
            for (size_t axis = 0; axis < 3; ++axis)
                key[axis] = std::llround(double(geometry.positions[i][axis]) * placement.scale * 100.0);
            vertexNode[i] = unique.emplace(key, unique.size()).first->second;
        }
        std::vector<size_t> parent(unique.size());
        for (size_t i = 0; i < parent.size(); ++i) parent[i] = i;
        const auto root = [&](size_t i) {
            while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
            return i;
        };
        const auto isWall = [&](size_t t) {
            const uint32_t m = materialOf(t);
            return m < scene.materials.size() && scene.materials[m].wall;
        };
        for (size_t t = 0; t < geometry.triangles.size(); ++t) {
            if (!isWall(t)) continue;
            const auto& triangle = geometry.triangles[t];
            for (size_t corner = 1; corner < 3; ++corner)
                parent[root(vertexNode[triangle[corner]])] = root(vertexNode[triangle[0]]);
        }
        struct Extent { float low{std::numeric_limits<float>::max()}, high{std::numeric_limits<float>::lowest()}; int64_t first{-1}; };
        std::map<size_t, Extent> buildings;
        for (size_t t = 0; t < geometry.triangles.size(); ++t) {
            if (!isWall(t)) continue;
            Extent& extent = buildings[root(vertexNode[geometry.triangles[t][0]])];
            for (const auto corner : geometry.triangles[t]) {
                const float y = geometry.positions[corner][1] * placement.scale + placement.z;
                extent.low = std::min(extent.low, y);
                extent.high = std::max(extent.high, y);
            }
        }
        triangleBuilding.assign(geometry.triangles.size(), -1);
        size_t buildingIndex = 0;
        for (size_t t = 0; t < geometry.triangles.size(); ++t) {
            if (!isWall(t)) continue;
            Extent& extent = buildings[root(vertexNode[geometry.triangles[t][0]])];
            if (!(extent.high - extent.low > 0.5f)) continue;   // 平板不是一栋楼
            if (extent.first < 0) {
                // 层数取整，层高随之微调，使各层恰好铺满楼高。
                const float total = extent.high - extent.low;
                const int floors = std::clamp(int(std::lround(total / scene.materials[size_t(indoorMaterial)].floorHeight)), 1, 300);
                extent.first = int64_t(scene.indoorZones.size());
                for (int k = 0; k < floors; ++k)
                    scene.indoorZones.push_back({instanceName + "/b" + std::to_string(buildingIndex), k, floors,
                        extent.low + total * k / floors, total / floors, uint32_t(indoorMaterial)});
                ++buildingIndex;
            }
            triangleBuilding[t] = extent.first;
        }
    }
    for (size_t triangleIndex = 0;
         triangleIndex < geometry.triangles.size(); ++triangleIndex) {
        const auto& triangle = geometry.triangles[triangleIndex];
        const uint32_t materialIndex = materialOf(triangleIndex);
        if (!triangleBuilding.empty() && triangleBuilding[triangleIndex] >= 0) {
            const size_t first = size_t(triangleBuilding[triangleIndex]);
            const float base = scene.indoorZones[first].base, height = scene.indoorZones[first].height;
            const int floors = scene.indoorZones[first].floors;
            std::vector<Vec3> source;
            for (size_t corner = 0; corner < 3; ++corner)
                source.push_back(transformPosition(geometry.positions[triangle[corner]], placement, sceneWidth, sceneDepth));
            const float low = (std::min({source[0][1], source[1][1], source[2][1]}) - base) / height;
            const float high = (std::max({source[0][1], source[1][1], source[2][1]}) - base) / height;
            // 水平面（屋顶）归它下面的一层；竖直面按跨越的楼层逐层裁剪。
            const int last = std::clamp(int(std::ceil(high - 1.0e-3f)) - 1, 0, floors - 1);
            const int from = high - low < 2.0e-3f ? last : std::clamp(int(std::floor(low + 1.0e-3f)), 0, last);
            for (int k = from; k <= last; ++k) {
                std::vector<Vec3> polygon = source;
                if (k > from) polygon = clipPolygonToPlane(polygon, 1U, base + height * float(k), true);
                if (k < last && polygon.size() >= 3U)
                    polygon = clipPolygonToPlane(polygon, 1U, base + height * float(k + 1), false);
                scene.facetZone.resize(scene.facetCount(), 0U);
                for (size_t index = 1; index + 1U < polygon.size(); ++index)
                    appendTriangleInsideDomain(scene, polygon[0], polygon[index], polygon[index + 1U],
                                               domainMinimum, domainMaximum, materialIndex);
                scene.facetZone.resize(scene.facetCount(), uint32_t(first + size_t(k) + 1U));
            }
            continue;
        }
        appendTriangleInsideDomain(
            scene,
            transformPosition(geometry.positions[triangle[0]], placement,
                              sceneWidth, sceneDepth),
            transformPosition(geometry.positions[triangle[1]], placement,
                              sceneWidth, sceneDepth),
            transformPosition(geometry.positions[triangle[2]], placement,
                              sceneWidth, sceneDepth),
            domainMinimum, domainMaximum, materialIndex);
    }
}

// 作用：由 shapes 标签（"长,宽,高"）生成底面在 y=0 的长方体（12 个三角形），
// 用于没有 OBJ 文件的简单对象；解析失败或尺寸非正时退化为 1 m 立方体。
ObjGeometry cubeGeometry(const std::string& objectXml)
{
    float length = 1.0f;
    float width = 1.0f;
    float height = 1.0f;
    std::istringstream values(firstXmlTag(objectXml, "shapes"));
    char separator = 0;
    values >> length >> separator >> width >> separator >> height;
    if (!(length > 0.0f) || !(width > 0.0f) || !(height > 0.0f)) {
        length = width = height = 1.0f;
    }
    const float halfX = length * 0.5f;
    const float halfZ = width * 0.5f;
    ObjGeometry geometry;
    geometry.positions = {
        {-halfX, 0.0f, -halfZ}, {halfX, 0.0f, -halfZ},
        {halfX, 0.0f, halfZ}, {-halfX, 0.0f, halfZ},
        {-halfX, height, -halfZ}, {halfX, height, -halfZ},
        {halfX, height, halfZ}, {-halfX, height, halfZ}
    };
    geometry.triangles = {
        {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
        {0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5},
        {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}
    };
    geometry.triangleGroups.assign(geometry.triangles.size(), std::string{});
    return geometry;
}

// 作用：为工程场景生成地面三角网：在整个模拟域 [±宽/2, ±深/2] 上按 voxelSize 划分网格，
// 每格 2 个三角形（法向朝上 +y），顶点高度取 DEM 相对最小值的双线性插值（无 DEM 时为 0）。
// 说明：每边格数上限为 maximumGridResolution；DEM 被重采样到该网格，与 DEM 原始像素数无关。
// 每个角点的高程为 DEM 相对最低点的高度减去 0.01 m；
// 无起伏时地面位于 y = −0.01 m，与 y = 0 的物体底面相隔 1 cm。
void appendProjectGround(Scene& scene,
                         float sceneWidth,
                         float sceneDepth,
                         float voxelSize,
                         uint32_t maximumGridResolution,
                         uint32_t materialIndex,
                         const DemHeightField& dem)
{
    const float x0 = -sceneWidth * 0.5f;
    const float z0 = -sceneDepth * 0.5f;
    const uint32_t requestedColumns = std::max(
        1U, static_cast<uint32_t>(std::ceil(sceneWidth / voxelSize)));
    const uint32_t requestedRows = std::max(
        1U, static_cast<uint32_t>(std::ceil(sceneDepth / voxelSize)));
    // The complete DEM is bilinearly resampled to the scene grid.  Its source
    // pixel dimensions therefore do not constrain the configured scene size.
    const uint32_t columns = std::clamp(
        requestedColumns, 1U, maximumGridResolution);
    const uint32_t rows = std::clamp(
        requestedRows, 1U, maximumGridResolution);
    const float cellWidth = sceneWidth / static_cast<float>(columns);
    const float cellDepth = sceneDepth / static_cast<float>(rows);
    scene.vertices.reserve(
        scene.vertices.size() + static_cast<size_t>(columns) * rows * 6U);
    // 最后一行/列的终点直接取域边界，避免浮点累积误差使地面与域边界之间留缝。
    for (uint32_t row = 0; row < rows; ++row) {
        const float za = z0 + cellDepth * static_cast<float>(row);
        const float zb = row + 1U == rows
            ? z0 + sceneDepth
            : z0 + cellDepth * static_cast<float>(row + 1U);
        for (uint32_t column = 0; column < columns; ++column) {
            const float xa = x0 + cellWidth * static_cast<float>(column);
            const float xb = column + 1U == columns
                ? x0 + sceneWidth
                : x0 + cellWidth * static_cast<float>(column + 1U);
            const float sceneXa = xa + sceneWidth * 0.5f;
            const float sceneXb = xb + sceneWidth * 0.5f;
            const float sceneYa = za + sceneDepth * 0.5f;
            const float sceneYb = zb + sceneDepth * 0.5f;
            const float haa = dem.heightAboveMinimum(sceneXa, sceneYa, sceneWidth, sceneDepth) - 0.01f;
            const float hab = dem.heightAboveMinimum(sceneXa, sceneYb, sceneWidth, sceneDepth) - 0.01f;
            const float hba = dem.heightAboveMinimum(sceneXb, sceneYa, sceneWidth, sceneDepth) - 0.01f;
            const float hbb = dem.heightAboveMinimum(sceneXb, sceneYb, sceneWidth, sceneDepth) - 0.01f;
            appendTriangle(scene, {xa, haa, za}, {xb, hbb, zb},
                           {xb, hba, za}, materialIndex);
            appendTriangle(scene, {xa, haa, za}, {xa, hab, zb},
                           {xb, hbb, zb}, materialIndex);
        }
    }
}

// 作用：读取水体面元的初始温度模式，写入 material.waterInitialMode / waterInitialK。
// 模式：firstAir 或空 = 0（取首个气象节点气温）；dailyMeanAir = 1（首日气温均值）；
// fixed = 2（waterInitialTemperature，单位 °C，转为 K，须在 223–373 K 之间）。
// 实际赋初值在逐步积分入口处按此模式完成。
// Optional water start temperature (waterSet or surfaceEnergy block).
void readWaterInitial(const std::string& block, SurfaceParameters& material)
{
    const std::string mode = trim(firstXmlTag(block, "waterInitialMode"));
    if (mode == "dailyMeanAir") material.waterInitialMode = 1;
    else if (mode == "fixed") {
        material.waterInitialMode = 2;
        material.waterInitialK = xmlFloat(block, "waterInitialTemperature", 20.0f) + 273.15f;
        if (!(material.waterInitialK > 223.0f && material.waterInitialK < 373.0f))
            throw std::runtime_error("Invalid FacetEB water initial temperature");
    } else if (!mode.empty() && mode != "firstAir")
        throw std::runtime_error("waterInitialMode must be firstAir, dailyMeanAir or fixed");
}

// 作用：读取水面光学参数（waterSet 或 surfaceEnergy 块），规则与 VoxelEB 的 XML 读入（fileio.cpp）相同：
// brdfModel 为 CoxMunk / coxMunk / cox-munk / 1 时取 1（菲涅耳/Cox–Munk），缺标签或其他为 0（朗伯，旧 XML 行为）；
// refractiveIndex 下限 1、缺省 1.333；slopeVariance 非负（0 = 按风速）；diffuseFraction 限幅 [0,1]、缺省 0.02。
void readWaterOptics(const std::string& block, SurfaceParameters& material)
{
    const std::string model = trim(firstXmlTag(block, "brdfModel"));
    material.waterBrdfModel = (model == "1" || model == "CoxMunk" || model == "coxMunk" || model == "cox-munk") ? 1 : 0;
    material.waterRefractiveIndex = std::max(1.0f, xmlFloat(block, "refractiveIndex", 1.333f));
    material.waterSlopeVariance = std::max(0.0f, xmlFloat(block, "slopeVariance", 0.0f));
    material.waterDiffuseFraction = std::clamp(xmlFloat(block, "diffuseFraction", 0.02f), 0.0f, 1.0f);
}

// 模块：工程/XML 场景加载（FacetRT 与 FacetEB 共用）
// 输入：工程 XML 文本；输出：Scene（域大小、周期邻域、太阳角、对象与地面三角形、材质表等）。
Scene loadProjectScene(const std::filesystem::path& inputPath, const std::string& xml)
{
    // 步骤 1：读取域尺寸（宽 sceneSizeX、深 sceneSizeY、高 Height，m）与体元尺寸 voxelSize，
    // 均限幅到不小于 0.01 m；读取 DEM（如有）。
    const float sceneWidth = std::max(0.01f, xmlFloat(xml, "sceneSizeX", 8.0f));
    const float sceneDepth = std::max(0.01f, xmlFloat(xml, "sceneSizeY", 8.0f));
    const float sceneHeight = std::max(0.01f, xmlFloat(xml, "Height", 4.0f));
    const float voxelSize = std::max(0.01f, xmlFloat(xml, "voxelSize", 1.0f));
    const DemHeightField dem = readDemHeightField(xml, inputPath);
    Scene scene;
    // 步骤 2：周期邻域（在水平方向加入若干圈邻接副本参与遮挡），个数上限 20，并向上取整到完整环。
    const int requestedNeighbors = std::clamp(static_cast<int>(std::lround(
        xmlFloat(xml, "periodicNeighborCount", 0.0f))), 0, 20);
    // Tile offsets come in symmetric rings (4 edge, 4 corner, 4 second-edge,
    // 8 knight); a partial ring would shadow the scene from one side only.
    scene.periodicNeighborCount = requestedNeighbors == 0 ? 0U
        : requestedNeighbors <= 4 ? 4U
        : requestedNeighbors <= 8 ? 8U
        : requestedNeighbors <= 12 ? 12U : 20U;
    scene.periodicSizeX = sceneWidth;
    scene.periodicSizeZ = sceneDepth;
    if (std::max(sceneWidth, sceneDepth) >= kLargeSceneExtent) {
        scene.visibilityRasterSize = kLargeSceneRasterSize;
        // Preserve the existing A-buffer memory footprint when the raster
        // doubles in each dimension. Large scenes gain four times the spatial
        // sampling without requiring a multi-gigabyte fragment buffer.
        scene.visibilityRasterLayers = kLargeSceneRasterLayers;
    }
    // Developer/validation override of the visibility raster (e.g. a 4096
    // reference run to measure sampling bias): 512..8192, power of two.
    if (const char* requestedRaster = stream_engine::environment("STREAM_ENGINE_FACET_RASTER_SIZE")) {
        const int size = std::atoi(requestedRaster);
        if (size >= 512 && size <= 8192 && (size & (size - 1)) == 0)
            scene.visibilityRasterSize = static_cast<uint32_t>(size);
    }
    // 步骤 3：读取辐射参数（波段、对象/地面等缺省光学参数）与光学系数库；背景各向异性强度限幅 0–1，
    // 仅 Hapke 模型保留，其他背景模型置 0。
    const FacetRTParameters radiativeParameters =
        facetRTParametersFromInput(xml, inputPath);
    scene.backgroundAngularStrength = std::clamp(
        xmlFloat(xml, "backgroundAngularStrength", 0.0f), 0.0f, 1.0f);
    const std::string backgroundModel = trim(
        firstXmlTag(xml, "backgroundHeterogeneity"));
    // 2026-12-09 方法选项（决定 #13）：取值按共用库 soilEmissivityModel 解析（hapke；constant / 旧 None、Lambert）。
    if (!backgroundModel.empty() &&
        stream::unified::parseOption<stream::unified::SoilEmissivityModel>(backgroundModel).value !=
            stream::unified::SoilEmissivityModel::hapke) {
        scene.backgroundAngularStrength = 0.0f;
    }
    const OptCoeff opticalCoefficients = loadOpticalCoefficients(xml, inputPath);

    // 步骤 4：读取太阳角 lightAngle = "天顶角,方位角"（度）；解析失败时缺省 30°、135°。
    std::string lightAngles = firstXmlTag(xml, "lightAngle");
    const size_t nestedTagEnd = lightAngles.find('>');
    if (nestedTagEnd != std::string::npos) {
        lightAngles = lightAngles.substr(nestedTagEnd + 1U);
    }
    std::istringstream angleValues(lightAngles);
    char separator = 0;
    if (!(angleValues >> scene.sunZenith >> separator >> scene.sunAzimuth)) {
        scene.sunZenith = 30.0f;
        scene.sunAzimuth = 135.0f;
    }

    // 步骤 5：逐个对象块，建立“网格名 → 材质”绑定（光学名、热学名、生理名按索引一一对应，
    // 名字数量不足时沿用最后一个），再读取该对象的几何与摆放。
    for (const std::string& objectXml : xmlObjectBlocks(xml)) {
        const std::vector<std::string> meshNames =
            nameList(firstXmlTag(objectXml, "meshNames"));
        const std::vector<std::string> spectralNames =
            nameList(firstXmlTag(objectXml, "spectralNames"));
        const std::vector<std::string> thermalNames =
            nameList(firstXmlTag(objectXml, "thermalNames"));
        const auto physicalNames=nameList(firstXmlTag(objectXml,"bioNames"));
        const auto canopyNames=nameList(firstXmlTag(objectXml,"canopyNames"));
        const size_t bindingCount = std::max<size_t>(
            1U, std::max(meshNames.size(),
                         std::max(spectralNames.size(), thermalNames.size())));
        std::vector<ObjectMaterialBinding> bindings;
        bindings.reserve(bindingCount);
        for (size_t index = 0; index < bindingCount; ++index) {
            // 对每个绑定：以对象缺省光学参数为底，按 componentType 标记输出分量
            // （Soil=1、Vegetation=2、Building=3、Water=5，其余 0），再叠加光谱/热学/生理参数。
            SurfaceParameters material = radiativeParameters.object;
            const std::string componentType = trim(firstXmlTag(objectXml, "componentType"));
            material.outputComponent = componentType == "Soil" ? 1 : componentType == "Vegetation" ? 2
                : componentType == "Building" ? 3 : componentType == "Water" ? 5 : 0;
            const std::string spectralName = spectralNames.empty()
                ? std::string{}
                : spectralNames[std::min(index, spectralNames.size() - 1U)];
            const std::string thermalName = thermalNames.empty()
                ? std::string{}
                : thermalNames[std::min(index, thermalNames.size() - 1U)];
            loadSurfaceParameters(xml, spectralName, thermalName,
                                  radiativeParameters.wavelengths,
                                  opticalCoefficients, inputPath, material);
            const auto physicalName=physicalNames.empty()?std::string{}:physicalNames[std::min(index,physicalNames.size()-1U)];
            material.microwaveMetal = (componentType == "Ship" || componentType == "Vehicle" ||
                                       histream::mw3d::looksLikeMetalName(physicalName) ||
                                       histream::mw3d::looksLikeMetalName(spectralName));
            // An empty name would match the first surfaceEnergy block of any material.
            const auto physical=physicalName.empty()?std::string{}:namedXmlBlock(xml,"surfaceEnergy",physicalName);
            // 无 surfaceEnergy 块时的兼容分支：按对象类型推断植被/水体（直接 XML 输入或对象材质缺失）。
            if(physical.empty()) {
                // No explicit surface-energy block (direct XML input, or an object
                // whose material is missing from the project): classify by the
                // object type instead of assuming leaves. Rule, in order:
                //  1. componentType Vegetation -> leaf, unless the material name
                //     marks woody parts (*wood*, e.g. tree_trunk_wood);
                //  2. any other non-empty componentType (Building, Water, Soil, ...)
                //     -> solid surface, no stomata/photosynthesis;
                //  3. no componentType (legacy XML): leafBio block -> leaf,
                //     soilSet/waterSet block -> solid, otherwise leaf (legacy default).
                std::string lowered = physicalName;
                std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                const bool woody = lowered.find("wood") != std::string::npos;
                if (componentType == "Vegetation") material.vegetation = !woody;
                else if (!componentType.empty()) material.vegetation = false;
                else if (!physicalName.empty() && !namedXmlBlock(xml, "leafBio", physicalName).empty())
                    material.vegetation = true;
                else if (!physicalName.empty() &&
                         (!namedXmlBlock(xml, "soilSet", physicalName).empty() ||
                          !namedXmlBlock(xml, "waterSet", physicalName).empty()))
                    material.vegetation = false;
                else material.vegetation = !woody;
                // Direct XML: a Water object reads its mixed layer from waterSet.
                const auto waterBlock = physicalName.empty() ? std::string{} : namedXmlBlock(xml, "waterSet", physicalName);
                if (!material.vegetation && (componentType == "Water" || (componentType.empty() && !waterBlock.empty()))) {
                    material.water = true;
                    material.heatCapacityPerArea = xmlFloat(waterBlock, "heatCapacity", 4186000.0f) *
                        std::max(0.01f, xmlFloat(waterBlock, "mixingDepth", 2.0f));  // 2026-12-08 参数统一：回退 0.5 → 2 m
                    material.surfaceResistance = std::max(0.0f, xmlFloat(waterBlock, "rss", 0.0f));
                    material.evaporationCoefficient = std::clamp(xmlFloat(waterBlock, "evaporationCoefficient", 1.0f), 0.0f, 1.0f);
                    readWaterInitial(waterBlock, material);
                    readWaterOptics(waterBlock, material);
                }
            }
            // 有 surfaceEnergy 块时：读取光伏、植被、水体、集总热质量及叶片生化参数。
            // 植被与光伏互斥，水体要求非植被非光伏；缺省值保持与旧工程一致。
            if(!physical.empty()) {
                material.photovoltaic=xmlFloat(physical,"photovoltaic",0)>0.5f;
                material.vegetation=xmlFloat(physical,"vegetation",1)>0.5f && !material.photovoltaic;
                material.pvEta25=xmlFloat(physical,"eta25",.22f);
                material.pvGamma=xmlFloat(physical,"gamma",-.0035f);
                material.pvBifaciality=xmlFloat(physical,"bifaciality",0);
                material.heatCapacityPerArea=xmlFloat(physical,"heatCapacityPerArea",60000);
                material.convectiveScale=xmlFloat(physical,"convectiveScale",1);
                material.roughnessMultiplier=std::max(0.0f,xmlFloat(physical,"roughnessMultiplier",0));
                material.water=xmlFloat(physical,"water",0)>0.5f && !material.vegetation && !material.photovoltaic;
                if(material.water) {
                    material.surfaceResistance=std::max(0.0f,xmlFloat(physical,"waterRss",0));
                    material.evaporationCoefficient=std::clamp(xmlFloat(physical,"evaporationCoefficient",1),0.0f,1.0f);
                    readWaterInitial(physical, material);
                    readWaterOptics(physical, material);
                }
                material.lumpedGroup=trim(firstXmlTag(physical,"lumpedThermalGroup"));
                if(!material.lumpedGroup.empty()) {
                    material.lumped={xmlFloat(physical,"lumpedCapacity",0),xmlFloat(physical,"lumpedConductance",0),
                        xmlFloat(physical,"lumpedAirConductance",0),xmlFloat(physical,"lumpedPower",0),
                        xmlFloat(physical,"lumpedStart",0),xmlFloat(physical,"lumpedStop",0),xmlFloat(physical,"lumpedInitialK",298.15f)};
                    material.lumped.validate();
                    material.lumpedWeight=xmlFloat(physical,"lumpedWeight",1);
                    material.lumpedMaxSurfaceK=xmlFloat(physical,"lumpedMaxSurfaceK",500);
                    if(material.vegetation || material.photovoltaic || !std::isfinite(material.lumpedWeight) ||
                       material.lumpedWeight<0 || material.lumpedWeight>1 || !std::isfinite(material.lumpedMaxSurfaceK) ||
                       material.lumpedMaxSurfaceK<material.lumped.initialK || material.lumpedMaxSurfaceK>1500)
                        throw std::runtime_error("Lumped thermal group requires finite solid-material weights");
                }
                if(material.vegetation) {
                    LeafBiochemistry& leaf=material.leaf;
                    leaf.vcmax25=std::max(0.0f,xmlFloat(physical,"Vcmax",leaf.vcmax25));
                    leaf.ballBerrySlope=std::max(0.0f,xmlFloat(physical,"m",leaf.ballBerrySlope));
                    leaf.ballBerry0=std::max(0.0f,xmlFloat(physical,"BallBerry",leaf.ballBerry0));
                    leaf.type=xmlFloat(physical,"Type",3)>3.5f?4:3;
                    leaf.kV=std::max(0.0f,xmlFloat(physical,"kV",leaf.kV));
                    leaf.rdParam=std::max(0.0f,xmlFloat(physical,"Rdparam",leaf.rdParam));
                    leaf.stressFactor=std::clamp(xmlFloat(physical,"stressfactor",1),0.0f,1.0f);
                    leaf.temperatureCorrection=xmlFloat(physical,"Tcor",1)>0.5f?1:0;  // 2026-12-08 参数统一：缺标签回退 0 → 1
                    leaf.annualTemperature=xmlFloat(physical,"Tyear",leaf.annualTemperature);
                    leaf.beta=xmlFloat(physical,"beta",leaf.beta);
                    leaf.qLs=xmlFloat(physical,"qLs",leaf.qLs);
                    leaf.sustainedNPQ=xmlFloat(physical,"kNPQs",leaf.sustainedNPQ);
                    std::istringstream tparam(trim(firstXmlTag(physical,"Tparam")));
                    std::array<float,5> values{};
                    if(tparam>>values[0]>>values[1]>>values[2]>>values[3]>>values[4]) leaf.tparam=values;
                }
                if(material.photovoltaic && (!(material.pvEta25>=0 && material.pvEta25<=.5f) ||
                    !(material.pvGamma>=-.02f && material.pvGamma<=0) || !(material.pvBifaciality>=0 && material.pvBifaciality<=1) ||
                    !(material.heatCapacityPerArea>=0) || !(material.convectiveScale>0)))
                    throw std::runtime_error("Invalid photovoltaic material parameters: "+physicalName);
                if(material.photovoltaic && (material.tirTransmittance>1e-6f ||
                    std::any_of(material.energyTransmittance.begin(),material.energyTransmittance.end(),[](float t){return t>1e-6f;})))
                    throw std::runtime_error("Photovoltaic surface must be opaque: "+physicalName);
            }
            {
                // 以下三段共用同一参数块 wallBlock：墙/屋顶多层板、船体吃水线与内热源、车辆舱体参数。
                // Wall/roof slab: surfaceEnergy (project JSON) or soilSet (direct XML).
                const std::string wallBlock = !physical.empty() ? physical
                    : physicalName.empty() ? std::string{} : namedXmlBlock(xml, "soilSet", physicalName);
                material.mobileSolid = xmlFloat(wallBlock, "mobileSolid", 0) > 0 ||
                    !firstXmlTag(wallBlock, "shipSpeed").empty() ||
                    !firstXmlTag(wallBlock, "vehiclePart").empty() ||
                    !firstXmlTag(wallBlock, "waterlineHeight").empty();
                const std::string wallMode = trim(firstXmlTag(wallBlock, "wallMode"));
                if ((wallMode == "wall" || wallMode == "1") && !material.vegetation && !material.photovoltaic && !material.water) {
                    if (!material.lumpedGroup.empty())
                        throw std::runtime_error("wallMode wall cannot be combined with lumpedThermal: " + physicalName);
                    auto& slab = material.wallSlab;
                    // Layered construction "t k rho c; ..." (outer to inner);
                    // absent = one homogeneous layer from thickness/lambdas/rhos/cs.
                    const std::string layerText = trim(firstXmlTag(wallBlock, "wallLayers"));
                    if (!layerText.empty()) {
                        std::istringstream rows(layerText);
                        std::string row;
                        slab.layerCount = 0;
                        while (std::getline(rows, row, ';')) {
                            if (trim(row).empty()) continue;
                            if (slab.layerCount == facetphysics::maxWallLayers)
                                throw std::runtime_error("FacetEB wall has more than 6 layers: " + physicalName);
                            std::istringstream values(row);
                            double thickness = 0, conductivity = 0, density = 0, specificHeat = 0;
                            if (!(values >> thickness >> conductivity >> density >> specificHeat))
                                throw std::runtime_error("Invalid FacetEB wall layer (thickness lambda rho cp): " + physicalName);
                            slab.layers[slab.layerCount++] = {thickness, conductivity, density * specificHeat};
                        }
                    } else {
                        // 2026-12-08 参数统一：单层墙缺字段回退 0.5 m / 1.5 / 1000×1000=1.0e6（原 0.2 m / 1.4 / 2300×880）。
                        slab.layers[0].thickness = xmlFloat(wallBlock, "thickness", .5f);
                        slab.layers[0].conductivity = xmlFloat(wallBlock, "lambdas", 1.5f);
                        slab.layers[0].volumetricCapacity = double(xmlFloat(wallBlock, "rhos", 1000)) * xmlFloat(wallBlock, "cs", 1000);
                    }
                    // 室内温度回退 22 → 24 ℃（= 297.15 K，城市 T5 缺省）；室内换热系数 8 不变（城市侧无此参数）。
                    slab.indoorK = double(xmlFloat(wallBlock, "indoorTemperature", 24)) + 273.15;
                    // 2026-12-08 公式统一（规范 §1.18）：缺省 h_in 8 → 7.69 W m-2 K-1（ISO 6946）。
                    slab.indoorCoefficient = xmlFloat(wallBlock, "indoorHeatTransferCoefficient", 7.69f);
                    slab.validate();
                    material.wall = true;
                    // 分层室内参数：越界或非数值时改用缺省并告警，不中止运行。
                    if (xmlFloat(wallBlock, "ifEnabled", 0) > 0.5f) {
                        material.indoorFloors = true;
                        const auto bounded = [&](const char* tag, double& value, double low, double high) {
                            const double given = xmlFloat(wallBlock, tag, float(value));
                            if (std::isfinite(given) && given >= low && given <= high) value = given;
                            else std::cerr << "Warning: building indoor parameter " << tag << " out of range [" << low << ", "
                                           << high << "], default " << value << " is used: " << physicalName << std::endl;
                        };
                        bounded("ifFloorHeight", material.floorHeight, 1.5, 50);
                        bounded("ifWindowRatio", material.windowRatio, 0, 0.95);
                        bounded("ifWindowSHGC", material.windowSHGC, 0, 1);
                        bounded("ifWindowU", material.windowU, 0, 10);
                        bounded("ifVentilationAch", material.indoorAch, 0, 100);
                        bounded("ifOpenAch", material.indoorOpenAch, 0, 100);
                        bounded("ifInternalGain", material.indoorGain, 0, 1000);
                        bounded("ifInteriorCapacity", material.indoorCapacity, 1000, 1.0e7);
                        bounded("ifInteriorExchange", material.indoorExchange, 0.1, 200);
                        bounded("ifSlabU", material.floorSlabU, 0, 20);
                        bounded("ifGroundU", material.groundFloorU, 0, 20);
                        if (!trim(firstXmlTag(wallBlock, "ifGroundTemperature")).empty()) {
                            material.indoorGroundC = 18.0;   // 越界时的回退值
                            bounded("ifGroundTemperature", material.indoorGroundC, -40, 50);
                        }
                    }
                }
                // 船体选项：航速（0–100 m/s）、吃水线（固定高度或取场景水体）、水侧换热、航向与风向夹角、
                // 内热源（flux W m-2 / power W）。吃水线以下面元的处理在后续时间步积分中完成。
                // Ship hull options (same block as the wall tags).
                if (!material.vegetation && !material.photovoltaic && !material.water) {
                    material.shipSpeed = xmlFloat(wallBlock, "shipSpeed", 0);
                    if (!std::isfinite(material.shipSpeed) || material.shipSpeed < 0 || material.shipSpeed > 100)
                        throw std::runtime_error("Ship speed must be 0-100 m/s: " + physicalName);
                    const bool fixedWaterline = !trim(firstXmlTag(wallBlock, "waterlineHeight")).empty();
                    material.waterlineFromWater = !fixedWaterline && trim(firstXmlTag(wallBlock, "waterlineSource")) == "water";
                    if (fixedWaterline || material.waterlineFromWater) {
                        material.waterline = true;
                        material.waterlineHeight = fixedWaterline ? xmlFloat(wallBlock, "waterlineHeight", 0) : 0.0f;
                        material.waterlineOffset = material.waterlineFromWater ? xmlFloat(wallBlock, "waterlineOffset", 0) : 0.0f;
                        material.waterCoefficient = xmlFloat(wallBlock, "waterHeatTransferCoefficient", 500);
                        if (!trim(firstXmlTag(wallBlock, "waterTemperature")).empty())
                            material.waterK = xmlFloat(wallBlock, "waterTemperature", 20) + 273.15f;
                        if (!std::isfinite(material.waterlineHeight) || !std::isfinite(material.waterlineOffset) ||
                            !(material.waterCoefficient > 0) ||
                            !std::isfinite(material.waterCoefficient) ||
                            (material.waterK >= 0 && !(material.waterK > 250 && material.waterK < 340)))
                            throw std::runtime_error("Invalid ship waterline parameters: " + physicalName);
                        material.waterShield = trim(firstXmlTag(wallBlock, "waterShielding")) == "1";
                        material.waterFeedback = trim(firstXmlTag(wallBlock, "waterFeedback")) == "1";
                        if (material.waterFeedback && material.waterK >= 0)
                            throw std::runtime_error("waterFeedback needs the scene water temperature (no waterTemperature): " + physicalName);
                    }
                    if (!trim(firstXmlTag(wallBlock, "shipHeading")).empty() && !trim(firstXmlTag(wallBlock, "shipWindDirection")).empty()) {
                        const float heading = xmlFloat(wallBlock, "shipHeading", 0), windFrom = xmlFloat(wallBlock, "shipWindDirection", 0);
                        if (!std::isfinite(heading) || !std::isfinite(windFrom) || heading < 0 || heading > 360 || windFrom < 0 || windFrom > 360)
                            throw std::runtime_error("Ship heading and wind direction must be 0-360 degrees: " + physicalName);
                        material.shipWindCosine = static_cast<float>(std::cos((double(heading) - double(windFrom)) * kPi / 180.0));
                    }
                    material.internalFlux = xmlFloat(wallBlock, "internalHeatFlux", 0);
                    material.internalPower = xmlFloat(wallBlock, "internalHeatPower", 0);
                    if (!std::isfinite(material.internalFlux) || !std::isfinite(material.internalPower) ||
                        std::abs(material.internalFlux) > 1.0e5f || std::abs(material.internalPower) > 1.0e9f)
                        throw std::runtime_error("Invalid internal heat source (|flux| <= 1e5 W/m2, |power| <= 1e9 W): " + physicalName);
                    // 车辆热模型参数：vehiclePart（0–4，部件类别）；出现 vcSpeed 或 vcEnabled 标签才启用
                    // 座舱参数（乘员、空调、发动机、通风等），均带范围检查，超界即抛异常。
                    // 参数含义详见 docs/vehicle-thermal.md。
                    // Vehicle parts and cabin parameters (absent = old behaviour).
                    material.vehiclePart = static_cast<int>(xmlFloat(wallBlock, "vehiclePart", 0));
                    if (material.vehiclePart < 0 || material.vehiclePart > 4)
                        throw std::runtime_error("vehiclePart must be 0-4: " + physicalName);
                    material.meshName = meshNames.empty() ? std::string{} : meshNames[std::min(index, meshNames.size() - 1U)];
                    if (!trim(firstXmlTag(wallBlock, "vcSpeed")).empty() || !trim(firstXmlTag(wallBlock, "vcEnabled")).empty()) {
                        material.vehicleHasParams = true;
                        material.cabinEnabled = xmlFloat(wallBlock, "vcEnabled", 0) > 0.5f;
                        material.occupants = static_cast<int>(xmlFloat(wallBlock, "vcOccupants", 0));
                        material.metabolicW = xmlFloat(wallBlock, "vcMetabolicW", 100);
                        material.cabinVolume = xmlFloat(wallBlock, "vcVolume", 2.8f);
                        material.interiorCapacity = xmlFloat(wallBlock, "vcInteriorCapacity", 80000);
                        material.interiorArea = xmlFloat(wallBlock, "vcInteriorArea", 8);
                        material.interiorH = xmlFloat(wallBlock, "vcInteriorH", 8);
                        material.absorbedFraction = xmlFloat(wallBlock, "vcAbsorbedFraction", 0.8f);
                        material.ventilationAch = xmlFloat(wallBlock, "vcVentilationAch", 0.5f);
                        material.crackedAch = xmlFloat(wallBlock, "vcCrackedAch", 10);
                        material.windowCracked = xmlFloat(wallBlock, "vcWindowCracked", 0) > 0.5f;
                        material.acOn = xmlFloat(wallBlock, "vcAcOn", 0) > 0.5f;
                        material.acPower = xmlFloat(wallBlock, "vcAcPower", 3500);
                        material.acSetpointC = xmlFloat(wallBlock, "vcAcSetpoint", 24);
                        material.acBandK = xmlFloat(wallBlock, "vcAcBand", 2);
                        material.engineOn = xmlFloat(wallBlock, "vcEngineOn", 0) > 0.5f;
                        material.enginePowerW = xmlFloat(wallBlock, "vcEnginePower", 15000);
                        material.engineShare = xmlFloat(wallBlock, "vcEngineShare", 0.3f);
                        material.vehicleSpeed = xmlFloat(wallBlock, "vcSpeed", 0);
                        if (!trim(firstXmlTag(wallBlock, "vcHeading")).empty() && !trim(firstXmlTag(wallBlock, "vcWindDirection")).empty())
                            material.vehicleWindCosine = static_cast<float>(std::cos((double(xmlFloat(wallBlock, "vcHeading", 0)) -
                                double(xmlFloat(wallBlock, "vcWindDirection", 0))) * kPi / 180.0));
                        if (!(material.vehicleSpeed >= 0 && material.vehicleSpeed <= 100) || material.occupants < 0 || material.occupants > 8 ||
                            !(material.metabolicW >= 0 && material.metabolicW <= 1000) || !(material.cabinVolume > 0.2 && material.cabinVolume < 100) ||
                            !(material.interiorCapacity > 100) || !(material.interiorArea > 0) || !(material.interiorH > 0) ||
                            !(material.absorbedFraction >= 0 && material.absorbedFraction <= 1) ||
                            !(material.ventilationAch >= 0 && material.ventilationAch <= 100) || !(material.crackedAch >= 0 && material.crackedAch <= 200) ||
                            !(material.acPower >= 0 && material.acPower <= 2.0e5) || !(material.acBandK > 0.01) ||
                            !(material.acSetpointC > -20 && material.acSetpointC < 50) ||
                            !(material.enginePowerW >= 0 && material.enginePowerW <= 1.0e6) || !(material.engineShare >= 0 && material.engineShare <= 1))
                            throw std::runtime_error("Invalid vehicle cabin parameters: " + physicalName);
                        // Interior nodes and engine / bay nodes (absent = lumped interior, engine heat on the underbody).
                        const auto csv = [&](const char* tag, size_t count, std::vector<double>& out) {
                            const std::string text = trim(firstXmlTag(wallBlock, tag));
                            if (text.empty()) return false;
                            std::string spaced = text;
                            std::replace(spaced.begin(), spaced.end(), ',', ' ');
                            std::istringstream stream(spaced);
                            out.clear();
                            double value = 0;
                            while (stream >> value) out.push_back(value);
                            if (out.size() != count) throw std::runtime_error(std::string("Vehicle ") + tag + " needs " + std::to_string(count) + " values: " + physicalName);
                            for (double v : out) if (!std::isfinite(v)) throw std::runtime_error(std::string("Invalid vehicle ") + tag + ": " + physicalName);
                            return true;
                        };
                        if (xmlFloat(wallBlock, "vcIntModel", 0) > 0.5f) {
                            std::vector<double> v;
                            material.interiorMulti = true;
                            if (csv("vcIntShares", 4, v)) std::copy(v.begin(), v.end(), material.intShare.begin());
                            if (csv("vcIntCapacities", 4, v)) std::copy(v.begin(), v.end(), material.intCapacity.begin());
                            if (csv("vcIntHcA", 4, v)) std::copy(v.begin(), v.end(), material.intHcA.begin());
                            if (csv("vcIntRadArea", 4, v)) std::copy(v.begin(), v.end(), material.intRadArea.begin());
                            material.shellRadFraction = xmlFloat(wallBlock, "vcShellRadFraction", 0.45f);
                            material.seatEffusivity = xmlFloat(wallBlock, "vcSeatEffusivity", 300);
                            double shareSum = 0;
                            bool valid = material.shellRadFraction >= 0 && material.shellRadFraction <= 0.95 && material.seatEffusivity > 0;
                            for (size_t k = 0; k < 4; ++k) {
                                shareSum += material.intShare[k];
                                valid = valid && material.intShare[k] >= 0 && material.intCapacity[k] > 10 && material.intHcA[k] > 0 && material.intRadArea[k] >= 0;
                            }
                            if (!valid || !(shareSum > 0.999 && shareSum < 1.001))
                                throw std::runtime_error("Invalid vehicle interior nodes (shares sum to 1, capacity > 10 J/K, hcA > 0): " + physicalName);
                        }
                        if (xmlFloat(wallBlock, "vcEngModel", 0) > 0.5f) {
                            std::vector<double> v;
                            material.engineMulti = true;
                            material.engineWarm = xmlFloat(wallBlock, "vcEngWarm", 0) > 0.5f;
                            material.engineWarmC = xmlFloat(wallBlock, "vcEngWarmTemp", 90);
                            if (csv("vcEngCaps", 2, v)) { material.engineBlockCapacity = v[0]; material.engineBayCapacity = v[1]; }
                            material.engineBlockBay = xmlFloat(wallBlock, "vcEngBlockBay", 40);
                            if (csv("vcEngBayVent", 2, v)) { material.bayVent0 = v[0]; material.bayVentK = v[1]; }
                            if (csv("vcEngSplit", 3, v)) std::copy(v.begin(), v.end(), material.engineSplit.begin());
                            material.firewallG = xmlFloat(wallBlock, "vcFirewallG", 2);
                            const double splitSum = material.engineSplit[0] + material.engineSplit[1] + material.engineSplit[2];
                            if (!(material.engineWarmC > -20 && material.engineWarmC < 200) || !(material.engineBlockCapacity > 100) ||
                                !(material.engineBayCapacity > 10) || !(material.engineBlockBay > 0) || !(material.bayVent0 >= 0 && material.bayVentK >= 0) ||
                                !(material.bayVent0 + material.bayVentK > 0) || !(material.firewallG >= 0 && material.firewallG <= 1000) ||
                                std::any_of(material.engineSplit.begin(), material.engineSplit.end(), [](double s) { return !(s >= 0); }) ||
                                !(splitSum > 0.999 && splitSum < 1.001))
                                throw std::runtime_error("Invalid vehicle engine model (shares sum to 1, capacities and conductances positive): " + physicalName);
                        }
                    }
                }
            }
            const uint32_t materialIndex =
                static_cast<uint32_t>(scene.materials.size());
            // 2026-12-08 参数统一：土壤网格也按自身绑定读 SMC、Satwater 及热湿方法，不沿用首个对象的缺省值。
            if ((componentType == "Soil" || componentType == "soil") && !physicalName.empty() && !material.photovoltaic)
                loadSoilParameters(xml, physicalName, material);
            if (material.photovoltaic) material.outputComponent = 4;
            const auto canopyName=canopyNames.empty()?std::string{}:canopyNames[std::min(index,canopyNames.size()-1U)];
            const auto canopyBlock=namedXmlBlock(xml,"canopyAero",canopyName);
            if(!canopyBlock.empty()) material.leafWidth=std::max(0.001f,xmlFloat(canopyBlock,"leafwidth",material.leafWidth));
            scene.materials.push_back(std::move(material));
            bindings.push_back({
                meshNames.empty()
                    ? std::string{}
                    : meshNames[std::min(index, meshNames.size() - 1U)],
                materialIndex
            });
        }
        // 几何来源：优先 fileName，其次 objectfile；两者都为空时按 shapes 生成长方体。
        std::string modelFile = trim(firstXmlTag(objectXml, "fileName"));
        if (modelFile.empty()) {
            modelFile = trim(firstXmlTag(objectXml, "objectfile"));
        }
        const auto objReadBegin = Clock::now();
        const ObjGeometry geometry = modelFile.empty()
            ? cubeGeometry(objectXml)
            : readObjGeometry(resolveProjectAsset(inputPath, modelFile));
        g_setupStages.objReadMs += milliseconds(objReadBegin, Clock::now());
        // 若该对象有任一材质 vehiclePart > 0，则视为车辆对象：每个摆放实例登记名字（objName#序号），
        // 并在 facetInstance 中记录面元所属实例编号（0 = 非车辆面元，实例编号从 1 起）。
        bool vehicleObject = false;
        for (const auto& binding : bindings)
            if (binding.materialIndex < scene.materials.size() && scene.materials[binding.materialIndex].vehiclePart > 0)
                vehicleObject = true;
        size_t placementIndex = 0;
        const auto expandBegin = Clock::now();
        for (Placement placement :
             readPlacements(inputPath, objectXml, sceneWidth, sceneDepth)) {
            // 对象随地形抬升：摆放高度加上 DEM 在摆放点（场景坐标，未减域中心）处相对最低点的高度。
            placement.z += dem.heightAboveMinimum(
                placement.x, placement.y, sceneWidth, sceneDepth);
            const uint32_t facetsBefore = scene.facetCount();
            appendGeometry(scene, geometry, placement, sceneWidth, sceneDepth,
                           sceneHeight, bindings,
                           xmlAttribute(objectXml.substr(0, objectXml.find('>') + 1), "objName") + "#" + std::to_string(placementIndex));
            if (vehicleObject) {
                scene.facetInstance.resize(facetsBefore, 0U);
                scene.vehicleNames.push_back(xmlAttribute(objectXml.substr(0, objectXml.find('>') + 1), "objName") + "#" + std::to_string(placementIndex));
                scene.facetInstance.resize(scene.facetCount(), static_cast<uint32_t>(scene.vehicleNames.size()));
            }
            ++placementIndex;
        }
        g_setupStages.expandMs += milliseconds(expandBegin, Clock::now());
        g_setupStages.placements += placementIndex;
    }

    // 步骤 6：对象三角形全部加入后，其数目记为 leafFacetCount（对象面元数，地面在其后追加），
    // 再追加地面材质与地面三角网。
    const auto groundBegin = Clock::now();
    scene.leafFacetCount = scene.facetCount();
    const uint32_t groundMaterialIndex =
        static_cast<uint32_t>(scene.materials.size());
    scene.materials.push_back(radiativeParameters.ground);
    appendProjectGround(scene, sceneWidth, sceneDepth, voxelSize,
                        scene.visibilityRasterSize / 4U,
                        groundMaterialIndex, dem);
    g_setupStages.groundMs = milliseconds(groundBegin, Clock::now());
    const auto finalizeBegin = Clock::now();
    // 步骤 7：确定可见性栅格（A-buffer）层数：先按场景自适应，再允许环境变量
    // STREAM_ENGINE_FACET_RASTER_LAYERS 显式加深（仅 64/128/256，只升不降）。
    const uint32_t initialRasterLayers = scene.visibilityRasterLayers;
    // DEFERRED[中] 内存: 大场景先把层数降到 16 以控制 2048x2048 A-buffer 内存，但这里自适应又可把层数升回 64：CPU 端 Fragment(12B) 需 2048²×64×12≈3.2 GB，GPU 端 2 GB 片元缓冲；且估计基于全场平均深度，局部密集冠层仍可能溢出，溢出时 CPU/GPU 都直接抛错而无自动扩层重试；建议：按可用显存/内存给出层数上限，并在溢出时自动翻倍层数重建（类似边哈希表的重试）。
    scene.visibilityRasterLayers = adaptiveVisibilityRasterLayers(scene);
    // Dense vegetation can exceed the default per-pixel depth. Explicitly
    // reserve more storage without changing geometry or radiation parameters.
    if (const char* requested = stream_engine::environment("STREAM_ENGINE_FACET_RASTER_LAYERS")) {
        uint32_t layers = 0;
        const char* end = requested + std::strlen(requested);
        const auto parsed = std::from_chars(requested, end, layers);
        if (parsed.ec != std::errc{} || parsed.ptr != end ||
            (layers != 64U && layers != 128U && layers != 256U)) {
            throw std::invalid_argument("STREAM_ENGINE_FACET_RASTER_LAYERS must be 64, 128 or 256");
        }
        scene.visibilityRasterLayers = std::max(scene.visibilityRasterLayers, layers);
    }
    if (scene.visibilityRasterLayers != initialRasterLayers) {
        std::cout << "facetrt: automatically increased A-buffer layers from "
                  << initialRasterLayers << " to "
                  << scene.visibilityRasterLayers << " for "
                  << scene.facetCount() << " facets" << std::endl;
    }
    // 步骤 8：统计全部顶点的包围盒，并完成反射率贴图因子的归一化。
    scene.minimum = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                     std::numeric_limits<float>::max()};
    scene.maximum = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                     std::numeric_limits<float>::lowest()};
    for (const facetvk::Vertex& vertex : scene.vertices) {
        for (size_t axis = 0; axis < 3; ++axis) {
            scene.minimum[axis] = std::min(scene.minimum[axis], vertex.position[axis]);
            scene.maximum[axis] = std::max(scene.maximum[axis], vertex.position[axis]);
        }
    }
    finalizeReflectanceTextureFactors(scene);
    g_setupStages.finalizeMs = milliseconds(finalizeBegin, Clock::now());
    return scene;
}

// 作用：显式路径优先，否则取工程输出目录和设定的结果文件名。
std::string outputFileFromInput(const std::filesystem::path& inputPath,
                                const std::string& xml,
                                const std::string& requestedOutput,
                                const char* defaultName)
{
    if (!requestedOutput.empty()) {
        return requestedOutput;
    }
    std::string output = firstXmlTag(xml, "outDir");
    if (output.empty()) {
        output = inputPath.parent_path().string();
    }
    std::filesystem::path filename(defaultName);
    if (stream_engine::isSeProject(inputPath)) {
        const auto configured = std::filesystem::u8path(firstXmlTag(xml, "resultFile"));
        if (!configured.empty()) {
            if (configured != configured.filename() || configured.extension() != ".json")
                throw std::invalid_argument("Facet resultFile must be a .json filename within outputDir");
            filename = configured;
        }
    }
    return (std::filesystem::path(output) / filename).lexically_normal().string();
}

// 作用：选择 FacetRT 后端：环境变量 STREAM_ENGINE_FACET_BACKEND 优先，其次 facetBackend 标签；
// 未指定时 auto；auto 和 gpu 都优先 GPU，失败时标注并转 CPU。
// 故障注入只在 GPU 调用边界触发。序号从 1 开始，按实际运行的时次计数。
void checkFacetGpuFault(const char* stage, int ordinal = 1)
{
    const char* requested = stream_engine::environment("STREAM_ENGINE_FACET_GPU_FAIL");
    if (requested && *requested && std::string(stage) + ":" + std::to_string(ordinal) == requested)
        throw std::runtime_error(std::string("injected GPU failure: ") + requested);
}

// 优先读取后端环境变量，再解析工程中的面元计算后端。
Backend facetBackendFromInput(const std::string& xml)
{
    const char* environment = stream_engine::environment("STREAM_ENGINE_FACET_BACKEND");
    std::string backend = environment && *environment
        ? trim(environment) : trim(firstXmlTag(xml, "facetBackend"));
    std::transform(backend.begin(), backend.end(), backend.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return histream::facet::requestedBackend(backend);
}

// 作用：可见性后端：control.facetVisibility（auto | raster | rayquery，缺省 auto）；
// 环境变量 STREAM_ENGINE_FACET_VISIBILITY 在 FacetrtVulkan::initialize 中覆盖它。非法值报错。
facetvk::VisibilityBackend visibilityBackendFromInput(const std::string& xml)
{
    std::string value = trim(firstXmlTag(xml, "facetVisibility"));
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value.empty() || value == "auto") return facetvk::VisibilityBackend::Auto;
    if (value == "raster") return facetvk::VisibilityBackend::Raster;
    if (value == "rayquery" || value == "ray-query") return facetvk::VisibilityBackend::RayQuery;
    throw std::invalid_argument("control.facetVisibility must be auto, raster or rayquery");
}

// 作用：结果输出格式：control.facetOutputFormat（json | binary，缺省 json）；环境变量
// STREAM_ENGINE_FACET_OUTPUT_FORMAT 覆盖。返回是否二进制。非法值报错。格式见 docs/facet-binary-output.md。
bool binaryOutputFromInput(const std::string& xml)
{
    const char* environment = stream_engine::environment("STREAM_ENGINE_FACET_OUTPUT_FORMAT");
    std::string value = environment && *environment ? trim(environment) : trim(firstXmlTag(xml, "facetOutputFormat"));
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value.empty() || value == "json") return false;
    if (value == "binary") return true;
    throw std::invalid_argument("control.facetOutputFormat must be json or binary");
}

void observeFacetRT(const std::filesystem::path& input, const std::string& resultFile,
                    const Scene& scene, const FacetRTParameters& parameters, const RunResult& result);

} // namespace

// 模块：FacetRT（面元辐射）入口
// 输入：project.json（或单个 .obj）、着色器目录、输出文件（可为空）；输出：facetrt.json，
// 并向 stdout 输出 PROGRESS / RESULT 行供上层解析；返回 0 成功，1 失败（错误写 stderr）。
// 流程：载入场景 → 读取辐射参数与光照 → 按后端运行（GPU / CPU / auto 回退）→ 写出结果。
int runFacetRTCore(const std::string& inputPath,
               const std::string& shaderDirectory,
               const std::string& outputFile)
try {
    if (inputPath.empty()) {
        throw std::invalid_argument("FacetRT requires a project or OBJ path");
    }
    const auto setupBegin = Clock::now();
    const auto input = std::filesystem::absolute(inputPath);
    const bool standaloneObj = input.extension() == ".obj" || input.extension() == ".OBJ";
    const std::string xml = standaloneObj ? std::string{} : readFacetInput(input, "facetrt");
    const std::string resultFile = outputFileFromInput(input, xml, outputFile, "facetrt.json");
    Scene scene = standaloneObj ? loadTreeWithSoil(inputPath) : loadProjectScene(input, xml);
    scene.visibilityBackend = visibilityBackendFromInput(xml);
    const bool binaryOutput = binaryOutputFromInput(xml);
    FacetRTParameters parameters{};
    double setupMs{};
    const auto prepare = [&] {
        if (!xml.empty()) parameters = facetRTParametersFromInput(xml, input);
        // Same light source as FacetEB (Esun/Esky shapes, directScatteringRatio).
        configureFacetRTLight(xml, input, scene, parameters);
        setupMs = milliseconds(setupBegin, Clock::now());
    };
    const Progress progress = [](int value, const std::string& stage) {
        std::cout << "PROGRESS\t" << value << '\t' << stage << std::endl;
    };
    // 步骤：选择后端并运行；CPU 端遇到片元链表溢出时加深栅格层数并整体重跑。
    const Backend requestedBackend = facetBackendFromInput(xml);
    // The retained CPU rasterizer cannot resume after a full fragment list, so
    // repeat the whole run with a deeper A-buffer instead of failing.
    const auto runCpuWithLayerRetry = [&]() {
        for (;;) {
            try {
                return runCpu(scene, progress, xml.empty() ? nullptr : &parameters);
            } catch (const std::exception& error) {
                if (!isCpuRasterOverflow(error) || !growCpuRasterLayers(scene)) throw;
            }
        }
    };
    RunResult result;
    std::string backendFallback;
    const auto transport = [&] {
        if (requestedBackend == Backend::Cpu)
            std::cout << "facetrt: using retained CPU raster backend, " << cpuThreadCount() << " threads" << std::endl;
        // A1-3：从工程配置读取 GPU 设备序号（与 FacetEB 6753 行一致）。
        const uint32_t gpuIndex = xml.empty() ? 0U : static_cast<uint32_t>(std::max(
            0, static_cast<int>(std::lround(xmlFloat(xml, "GPU", 0.0f)))));
        result = histream::facet::runBackend(requestedBackend, runCpuWithLayerRetry, [&]() {
            checkFacetGpuFault("rt");
            return runGpu(scene, shaderDirectory, progress, xml.empty() ? nullptr : &parameters, gpuIndex);
        }, [&](const std::exception& gpuError) {
            std::cerr << "facetrt: warning: GPU backend unavailable (" << gpuError.what()
                      << "); falling back to retained CPU raster backend\n";
            // A1-1：异常文字可能含本地代码页路径，进 JSON 前转 UTF-8。
            backendFallback = "GPU backend unavailable (" + jsonUtf8(gpuError.what()) + "); using the CPU raster backend";
        });
        result.setupMs = setupMs;
        // 机器可读的实际后端：服务端写进运行清单，回退时提示用户。
        std::cout << "STREAM_ENGINE_BACKEND\t" << jsonDump(ProjectJson::Json{
            {"requested", histream::facet::backendName(requestedBackend)},
            {"kind", requestedBackend == Backend::Cpu || !backendFallback.empty() ? "cpu" : "gpu"},
            {"fallback", backendFallback}}) << std::endl;
    };
    const auto observe = [&] {
        std::filesystem::create_directories(std::filesystem::path(resultFile).parent_path());
        auto execution = facetRtExecution(result, binaryOutput);
        if (!backendFallback.empty()) execution["fallback"] = backendFallback;
        const bool spectral = !result.wavelengths.empty();
        execution["radiationProduct"] = spectral ? "spectral" : "broadband";
        if (!spectral) {
            for (const char* field : {"spectralOptics", "surfaceStates", "bandNormalization", "spectralConvergence", "spectralTables"})
                execution[field] = "not-run";
        }
        writeWebResult(resultFile, scene, result, binaryOutput, execution);
        observeFacetRT(input, resultFile, scene, parameters, result);
        result.gpuModel.reset();
        printFacetStages("facetrt", requestedBackend, execution);
        std::cout << "RESULT\t" << resultFile << std::endl;
    };
    return physical_flow::runTransfer(prepare, transport, observe) ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << "facetrt: " << error.what() << '\n';
    return 1;
}

namespace {
void observeFacetRT(const std::filesystem::path& input, const std::string& resultFile,
                    const Scene& scene, const FacetRTParameters& parameters, const RunResult& result)
{
    // 传感器成像（2026-12-11，从服务端 JS 迁入引擎）：逐视角渲染 GPU → 失败回退 CPU，写 GeoTIFF 与
    // result_statistics_facetrt.csv 到结果目录。需要逐波段表面状态（光谱结果）与 JSON 工程（成像配置）。
    // 成像失败只写 warning，不影响已写出的面元结果（健壮优先）。
    {
        std::error_code staleWater;
        std::filesystem::remove(facetWaterOpticsPath(resultFile), staleWater);  // 旧版出图旁路，已不再使用
    }
    std::string inputExtension = input.extension().string();
    std::transform(inputExtension.begin(), inputExtension.end(), inputExtension.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    if (inputExtension == ".json" && !parameters.wavelengths.empty()) {
        try {
            const ProjectJson project = ProjectJson::load(input.string(), "facetrt");
            const facetimage::Settings settings = facetimage::readSettings(project, false, parameters.wavelengths);
            if (settings.enabled) {
                facetimage::SceneData imageScene = facetImageScene(scene, parameters, false, project);
                const size_t bandCount = parameters.wavelengths.size();
                const size_t sides = size_t(scene.facetCount()) * 2U;
                // 表面状态：光谱结果直接用逐波段受光/阴影状态；原生 CPU 后端（runCpu）只有宽波段辐射度，
                // 与原 JS 出图相同，每个波段取 bandRadiosity 对应切片（没有时取宽波段辐射度），受光与阴影同值。
                std::vector<float> staticStates;
                const float* states = result.bandStates.data();
                if (result.bandStates.size() < sides * 2U * bandCount) {
                    const bool perBand = result.bandRadiosity.size() == sides * bandCount;
                    const std::vector<float>& values = perBand ? result.bandRadiosity : result.solution.radiosity;
                    if (values.size() < sides) throw std::runtime_error("no surface values to image");
                    staticStates.resize(sides * 2U * bandCount);
                    for (size_t band = 0; band < bandCount; ++band)
                        for (size_t side = 0; side < sides; ++side) {
                            const float value = values[(perBand ? band * sides : 0U) + side];
                            staticStates[band * sides * 2U + side * 2U] = value;
                            staticStates[band * sides * 2U + side * 2U + 1U] = value;
                        }
                    states = staticStates.data();
                    // 宽波段值不是朗伯分谱状态，不做方向换算（水面、Hapke 背景）。
                    imageScene.surfaces.clear();
                    imageScene.surfaceSlot.clear();
                    imageScene.hapkeTable.clear();
                }
                facetimage::Request request;
                request.states = states;
                request.bandCount = bandCount;
                for (size_t band = 0; band < parameters.wavelengths.size(); ++band) {
                    const FacetRtBandLight light = facetRtBandLight(scene, parameters, band);
                    request.bandThermal.push_back(light.thermal ? 1U : 0U);
                    request.beam.push_back(light.beam * light.scale);
                }
                if (!imageScene.surfaces.empty() || !imageScene.microwaveMaterials.empty()) {
                    // FacetRT 的图像状态用材质的受光/阴影温度（makeSpectralOptics）。
                    request.sideTemperature.resize(size_t(scene.facetCount()) * 4U);
                    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
                        const SurfaceParameters& surface = surfaceForFacet(scene, facet);
                        for (uint32_t side = 0; side < 2U; ++side) {
                            request.sideTemperature[size_t(facet) * 4U + side * 2U] = surface.sunlitTemperature;
                            request.sideTemperature[size_t(facet) * 4U + side * 2U + 1U] = surface.shadedTemperature;
                        }
                    }
                }
                request.windSpeed = kWaterRtWindSpeed;
                request.sunZenith = scene.sunZenith;
                request.sunAzimuth = scene.sunAzimuth;
                request.time = -1.0f;
                request.skyTemperature = parameters.skyTemperature;
                FileIO io;
                facetimage::State state;
                const facetimage::Result images = facetimage::writeImages(
                    settings, imageScene, request, std::filesystem::path(resultFile).parent_path().string(), io,
                    facetImageGpu(result.gpuModel.get(), imageScene), state);
                reportFacetImages(images, "facetrt");
            }
        } catch (const std::exception& error) {
            std::cerr << "facetrt: warning: sensor images were not written (" << error.what() << ")\n";
        }
    }
    // 配置级激光雷达 / 毫米波雷达（与 sensor.image 无关；未启用时直接返回）。
    if (inputExtension == ".json") {
        try {
            const ProjectJson project = ProjectJson::load(input.string(), "facetrt");
            // FacetRT 没有 run index（products 清单），产品文件仅在标准输出逐个报告；返回值不登记。
            (void)runFacetActiveSensors(project, scene, nullptr, std::filesystem::path(resultFile).parent_path(), "facetrt");
        } catch (const std::exception& error) {
            std::cerr << "facetrt: warning: LiDAR/mmWave were not simulated (" << error.what() << ")\n";
        }
    }
}
} // namespace


// 模块：FacetEB（面元能量平衡）入口
// 输入：project.json（或单个 .obj）、着色器目录、输出文件；输出：faceteb.json 与过程文件，
// faceteb_run.json 记录运行状态、收敛判据与已完成产物。返回 0 成功，1 失败。
// 主要步骤：
//   1. 载入场景并读取时间节点、迭代与收敛控制参数
//   2. 读取辐射参数、短波光谱与气象驱动文件
//   其后的可见性图、耦合迭代与结果输出各步骤见函数内部注释。
int runFacetEBCore(const std::string& inputPath,
                   const std::string& shaderDirectory,
                   const std::string& outputFile)
try {
    if (inputPath.empty()) {
        throw std::invalid_argument("FacetEB requires a project or OBJ path");
    }
    // Stage timing for faceteb_run.json "timing" (ms): setup (project/OBJ/meteo read, instance
    // expansion), gpuInit (device + geometry upload), visibility (graph), sunlit (all nodes),
    // radiation (all radiation solves/incident evaluations), per-node phases, output write, total.
    const auto ebProcessBegin = Clock::now();
    double ebSetupMs = 0.0, ebGpuInitMs = 0.0, ebVisibilityMs = 0.0, ebSunlitMs = 0.0, ebRadiationMs = 0.0;
    uint32_t ebSunlitCalls = 0, ebRadiationCalls = 0;
    struct EbNodeTiming { int node; double shortwaveMs, couplingMs, outputMs; };
    std::vector<EbNodeTiming> ebNodeTimings;
    struct StageTimer {
        double& target;
        Clock::time_point begin{Clock::now()};
        // 绑定阶段耗时累加器，起始时刻由成员初始化器记录。
        explicit StageTimer(double& t) : target(t) {}
        // 离开作用域时按毫秒累加，覆盖提前返回和异常退出。
        ~StageTimer() { target += milliseconds(begin, Clock::now()); }
    };

    // MeteoStep：一行气象驱动。单位：气温 °C、水汽压和气压 hPa（计算空气密度和运动黏度时气压乘 100 转为 Pa）、
    // 风速 m s-1、短波/长波 W m-2；缺省值为文件缺列时的占位。
    struct MeteoStep {
        int node{};
        float julianTime{};
        float airTemperature{25.0f};
        float vaporPressure{15.0f};
        bool vaporPressureMissing{};
        float pressure{839.0f};
        float windSpeed{1.0f};
        float shortwave{};
        float longwave{320.0f};
        // Optional columns 8-9: horizontal direct/diffuse W m-2 (NaN = absent).
        float measuredDirect{std::numeric_limits<float>::quiet_NaN()};
        float measuredDiffuse{std::numeric_limits<float>::quiet_NaN()};
    };

    const auto input = std::filesystem::absolute(inputPath);
    const bool standaloneObj = input.extension() == ".obj" || input.extension() == ".OBJ";
    const std::string xml = standaloneObj ? std::string{} : readFacetInput(input, "faceteb");
    double maxUnconvergedFraction = stream_engine::kDefaultMaxUnconvergedFraction;
    const std::string maximum = trim(firstXmlTag(xml, "maxUnconvergedFraction"));
    if (!maximum.empty()) {
        const auto [end, error] = std::from_chars(maximum.data(), maximum.data() + maximum.size(), maxUnconvergedFraction);
        if (error != std::errc{} || end != maximum.data() + maximum.size() ||
            !stream_engine::validMaxUnconvergedFraction(maxUnconvergedFraction))
            throw std::invalid_argument("control.maxUnconvergedFraction must be a number in [0.01, 1]");
    }
    Scene scene = standaloneObj ? loadTreeWithSoil(inputPath) : loadProjectScene(input, xml);
    scene.visibilityBackend = visibilityBackendFromInput(xml);
    const std::string resultFile =
        outputFileFromInput(input, xml, outputFile, "faceteb.json");
    const std::filesystem::path outputDirectory =
        std::filesystem::path(resultFile).parent_path();
    std::filesystem::create_directories(outputDirectory);

    // 步骤 1：时间节点控制。节点区间 [startTimeNode, endTimeNode)，至少含 1 个节点；
    // dTime 为节点步长（s，至少 1，缺省 1800）；nodeTimeStepsSeconds 给出变步长时，个数须等于 endNode。
    const int startNode = std::max(0, static_cast<int>(
        std::lround(xmlFloat(xml, "startTimeNode", 0.0f))));
    // 非 const：气象行数少于请求的节点范围时下面会截短到可用行数（2026-12-05）。
    int endNode = std::max(startNode + 1, static_cast<int>(
        std::lround(xmlFloat(xml, "endTimeNode", static_cast<float>(startNode + 1)))));
    // 名称带 nominal：节点循环内另有逐节点的 dTime（可能取变步长），这里仅是工程给定的名义步长，
    // 只用于未提供气象文件时合成时间轴，避免与循环内的同名变量互相遮蔽。
    const float nominalDTime = std::max(1.0f, xmlFloat(xml, "dTime", 1800.0f));
    std::vector<float> nodeTimeSteps;
    const auto variableSteps=firstXmlTag(xml,"nodeTimeStepsSeconds");
    if(!variableSteps.empty()) {
        std::istringstream values(variableSteps);double step;
        while(values>>step) {
            if(!std::isfinite(step) || step<1 || step>86400)throw std::runtime_error("Invalid native node time step");
            nodeTimeSteps.push_back(float(step));
        }
        if(!values.eof() || nodeTimeSteps.size()!=size_t(endNode))throw std::runtime_error("Native node time-step count mismatch");
    }
    // 过程输出开关：isRadiationProcess / isEnergyProcess；仅给旧开关 isProcess 时按能量过程处理（兼容旧工程）。
    bool saveRadiationProcess = trim(firstXmlTag(xml, "isRadiationProcess")) == "1";
    bool saveEnergyProcess = trim(firstXmlTag(xml, "isEnergyProcess")) == "1";
    if (!saveRadiationProcess && !saveEnergyProcess &&
        trim(firstXmlTag(xml, "isProcess")) == "1") {
        saveEnergyProcess = true;
    }
    const bool saveProcess = saveRadiationProcess || saveEnergyProcess;
    // 耦合迭代控制：stabilityCorrection（稳定度修正开关）、couplingIterations（1–100，缺省 60）、
    // temperatureTolerance（K，缺省 0.05）、temperatureRelaxation（松弛系数 0.05–1，缺省 0.8）。
    // 2026-12-08 公式统一（规范 §1.23）：MOST 稳定度修正缺省开（原缺省 0 = 中性）；显式 0 关闭。
    const bool stabilityCorrection = xmlFloat(xml, "stabilityCorrection", 1.0f) > 0.5f;
    // 2026-12-09 方法选项（决定 #3、#4、#6、#7）：取值是 facetInputView 写出的 canonical 名（共用库 parseOption 解析；
    // 标签缺失 = 推荐值）。
    namespace ueo = stream::unified;
    const auto longwaveFallbackOption = ueo::parseOption<ueo::LongwaveFallback>(trim(firstXmlTag(xml, "longwaveFallback"))).value;
    const auto canopyNetworkOption = ueo::parseOption<ueo::CanopyResistanceNetwork>(
        trim(firstXmlTag(xml, "canopyResistanceNetwork"))).value;
    const bool soilBottomFixed = ueo::parseOption<ueo::SoilBottomBoundary>(trim(firstXmlTag(xml, "soilBottomBoundary"))).value ==
        ueo::SoilBottomBoundary::fixedTemperature;
    // automatic 时高度、街宽先为 0，在下面城市面元分类后推算；没有建筑时保持未启用（统一风）。
    auto urbanCanyon = [&]() {
        const bool given = !firstXmlTag(xml, "urbanBuildingHeight").empty() || !firstXmlTag(xml, "urbanStreetWidth").empty();
        urban::Canyon canyon = !given
            ? (xmlFloat(xml, "urbanCanyonAuto", 0.0f) > 0.5f
                ? urban::automaticCanyonRequest(xmlFloat(xml, "urbanPlanAreaIndex", -1), xmlFloat(xml, "urbanFrontalAreaIndex", -1))
                : urban::Canyon{})
            : urban::canyonGeometry(
                xmlFloat(xml, "urbanBuildingHeight", 0), xmlFloat(xml, "urbanStreetWidth", 0),
                xmlFloat(xml, "urbanPlanAreaIndex", -1), xmlFloat(xml, "urbanFrontalAreaIndex", -1));
        canyon.roughnessMethod = ueo::parseOption<ueo::UrbanRoughnessMethod>(trim(firstXmlTag(xml, "urbanRoughnessMethod"))).value;
        return canyon;
    }();
    const uint32_t maximumCouplingIterations = static_cast<uint32_t>(std::clamp(
        static_cast<int>(std::lround(xmlFloat(xml, "couplingIterations", 60.0f))),
        1, 100));
    // 2026-12-08 收敛控制（不改物理公式）：开 MOST 时，couplingIterations 轮内没有闭合的节点再迭代至多同样轮数，
    // 这一阶段冻结各柱 1/L（w* 照常更新），只闭合温度——与 STREAM 括号法回退“先在冻结的 1/L 下闭合温度”同一做法
    // （FacetEB 每柱一个 1/L，不再逐柱二分）。预算内闭合的节点与关 MOST 的节点不受影响。
    const uint32_t couplingLimit = maximumCouplingIterations * (stabilityCorrection ? 2U : 1U);
    const float temperatureTolerance = std::clamp(
        xmlFloat(xml, "temperatureTolerance", 0.05f), 0.001f, 10.0f);
    const float temperatureRelaxation = std::clamp(
        xmlFloat(xml, "temperatureRelaxation", 0.8f), 0.05f, 1.0f);
    const auto convergenceMetadata = [&](uint32_t failed, stream_engine::EnergyConvergence status) {
        const double fraction = stream_engine::unconvergedFraction(failed, scene.facetCount());
        return ProjectJson::Json{{"failedUnits", failed}, {"totalUnits", scene.facetCount()},
            {"unconvergedFraction", fraction},
            {"convergenceStatus", stream_engine::energyConvergenceStatus(status)},
            {"maxUnconvergedFraction", maxUnconvergedFraction},
            // 超过阈值只标注“结果可疑”，不中止（健壮优先）；与 convergenceStatus=warning 同时出现。
            {"exceedsMaxUnconvergedFraction", fraction > maxUnconvergedFraction}};
    };
    FacetRunIndex runIndex{outputDirectory / "faceteb_run.json", {
        {"kind", "faceteb-run"}, {"schemaVersion", 1}, {"status", "running"},
        {"startedAt", utcTimestamp()}, {"input", jsonUtf8(inputPath)},  // A1-1：inputPath 是本地代码页
        {"maxUnconvergedFraction", maxUnconvergedFraction},
        {"requested", {{"startNode", startNode}, {"endNodeExclusive", endNode}}},
        {"convergence", {{"temperatureTolerance_K", temperatureTolerance},
            // The setting is kept for compatibility; convergence is decided by
            // the energy-residual criterion below only.
            {"temperatureToleranceRole", "recorded only; not part of the convergence criterion"},
            {"iterationBudget", maximumCouplingIterations},
            {"stomatalSearchMaxIterations", facetphysics::leafStomatalMaxIterations},
            {"stomatalInnerLogTolerance", facetphysics::leafStomatalLogTolerance},
            {"thermalSolveMaxIterations", 32},
            {"thermalInnerTolerance_K", facetphysics::leafThermalToleranceK},
            {"stomatalMismatchDiagnosticOnly", true},
            {"energyResidualThreshold_W_m2", facetphysics::facetEnergyResidualThreshold},
            {"maximumFailingFacetFractionExclusive", 0.001},
            {"maximumTemperatureEquivalentResidual_K", facetphysics::facetEnergyMaxEquivalentK},
             {"normalUnconvergedFractionExclusive", stream_engine::kNormalUnconvergedFraction},
             {"maxUnconvergedFraction", maxUnconvergedFraction},
            {"facetCounting", "one facet; maximum absolute residual over both solved states and independent sides"},
             {"criterion", "classify each node by the fraction of facets with abs(energy residual) >= 2 W/m2 in the final state"},
             {"iterationCriterion", "failing facet fraction < 0.001 and fraction of facets with temperature-equivalent residual > 0.5 K < 0.001 (99.9 % quantile; the maximum is a diagnostic), with coupled lumped and urban checks"}}},
        {"completed", ProjectJson::Json::array()}, {"products", ProjectJson::Json::array()}
    }};
    runIndex.write();
    // 叶片求根未收敛诊断计数：本次运行开始时清零，结束时写入日志与 faceteb_run.json（只统计，不影响结果）。
    facetphysics::solverDiagnostics().reset();
    // 步骤 2：读取模型选项与地理/天空参数：光谱加速宽度（1–1000，缺省 100）、植被温度方法（0/1）、
    // 土壤惯性历史、经纬度（°）、年份、时区（h）、天空温度（K，150–350，缺省 250）。
    const size_t spectralAccelerationWidth = static_cast<size_t>(std::clamp(
        static_cast<int>(std::lround(
            xmlFloat(xml, "spectralAccelerationWidth", 100.0f))),
        1, 1000));
    const int vegetationTemperatureMethod = std::clamp(
        static_cast<int>(std::lround(xmlFloat(
            xml, "vegetationTemperatureMethod", 0.0f))), 0, 1);
    // Soil method 1: 1 adds the history older than the 8 stored nodes as
    // exponential modes (control.soilInertiaHistory = "full"); 0 legacy.
    const bool soilFullHistory = xmlFloat(xml, "soilInertiaHistory", 0.0f) > 0.5f;
    const float latitude = std::clamp(xmlFloat(xml, "Latitude", 40.0f), -90.0f, 90.0f);
    const float longitude = std::clamp(xmlFloat(xml, "Longitude", 116.0f), -180.0f, 180.0f);
    const int calendarYear = std::clamp(static_cast<int>(std::lround(xmlFloat(xml, "Year", 2019.0f))), -2000, 6000);
    const double timeZoneHours = std::clamp(xmlFloat(xml, "TimeZone", 8.0f), -18.0f, 18.0f);
    // 2026-12-08 参数统一：天空等效温度有效范围 150–350 → 100–400 K（与 FacetRT 路径一致），缺省 250 K。
    const float skyTemperature = std::clamp(
        xmlFloat(xml, "skyTemperature", 250.0f), 100.0f, 400.0f);
    const float directShortwaveFraction = std::clamp(
        xmlFloat(xml, "directScatteringRatio", 0.8f), 0.0f, 1.0f);
    // 读取辐射参数与短波光谱；光谱直射/散射比例由 directScatteringRatio 给定（缺省 0.8）。
    const FacetRTParameters radiativeParameters =
        facetRTParametersFromInput(xml, input);
    const ShortwaveSpectrum configuredShortwaveSpectrum = loadShortwaveSpectrum(
        xml, input, directShortwaveFraction);
    // A2-1：与 VoxelEB（fileio.cpp:1335-1347）统一：先查新标签 diffuseSplit，再查旧标签
    // diffuseFractionMode；都没有时默认 erbs，未知取值写 warning 并回退 erbs。
    int diffuseFractionMode = stream::unified::optionCode(stream::unified::DiffuseSplit::erbs);
    for (const char* tag : {"diffuseSplit", "diffuseFractionMode"}) {
        const std::string raw = trim(firstXmlTag(xml, tag));
        if (raw.empty()) continue;
        const auto parsed = stream::unified::parseOption<stream::unified::DiffuseSplit>(raw);
        if (parsed.fellBack) {
            std::cerr << "faceteb: warning: <" << tag << "> = \"" << raw
                      << "\" is not erbs or fixed; using erbs\n";
        }
        diffuseFractionMode = stream::unified::optionCode(parsed.value);
        break;
    }
    ShortwaveSpectrum unitDirectSpectrum, unitDiffuseSpectrum;
    if (diffuseFractionMode == shortwave_split::kModeErbs) {
        unitDirectSpectrum = loadShortwaveSpectrum(xml, input, 1.0f);
        unitDiffuseSpectrum = loadShortwaveSpectrum(xml, input, 0.0f);
    }

    // 气象驱动：文件 filePath 首行为表头，之后每行 "儒略时 气温 水汽压 气压 风速 短波 长波 [直射 散射]"；
    // 可选的第 8、9 列为水平面实测直射/散射（W m-2）。
    // 2026-12-05 健壮优先：坏行与可疑数值“修补并告警”，不再中止整次运行（规则与 VoxelEB 的 FileIO::readMeteo 相同）：
    //   坏行（列不足、非数值、非有限）→ 沿用上一有效行（时间按名义步长推进）；气温像开尔文（150–350）→ 换算为 °C；
    //   气温超出 [-90, 70] °C、气压 <= 0 → 沿用上一有效值；水汽压/风速/短波/长波为负 → 置 0。
    std::vector<MeteoStep> meteorology;
    // 2026-12-09 方法选项（决定 #4、#7）：晴空长波回退的节点数、固定底温缺 Tsoil 回退的地面侧数（运行结束时警告）。
    std::uint64_t longwaveFilledNodes = 0, longwaveSwinbankNodes = 0, soilBottomFallbackSides = 0;
    const std::string meteoName = trim(firstXmlTag(xml, "filePath"));
    if (!meteoName.empty()) {
        std::ifstream meteo(resolveProjectAsset(input, meteoName));
        if (!meteo) {
            throw std::runtime_error("FacetEB cannot open meteorology: " + meteoName);
        }
        std::string line;
        if (!std::getline(meteo, line)) {
            throw std::runtime_error("FacetEB meteorology has no header or data: " + meteoName);
        }
        int row = 0;
        int badRows = 0, kelvinRows = 0, airRepaired = 0, pressureRepaired = 0, negativeClamped = 0;
        while (std::getline(meteo, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            std::istringstream values(line);
            MeteoStep step;
            const bool parsed = static_cast<bool>(values >> step.julianTime >> step.airTemperature >>
                  step.vaporPressure >> step.pressure >> step.windSpeed >>
                  step.shortwave >> step.longwave) && std::isfinite(step.julianTime);
            if (!parsed) {
                ++badRows;
                if (meteorology.empty()) { ++row; continue; }
                step = meteorology.back();
                step.julianTime = meteorology.back().julianTime + nominalDTime / 86400.0f;
                step.node = row++;
                meteorology.push_back(step);
                continue;
            }
            step.node = row++;
            if (step.airTemperature > 150.0f && step.airTemperature <= 350.0f) { step.airTemperature -= 273.15f; ++kelvinRows; }
            if (!std::isfinite(step.airTemperature) || step.airTemperature < -90.0f || step.airTemperature > 70.0f) {
                step.airTemperature = meteorology.empty() ? 20.0f : meteorology.back().airTemperature;
                ++airRepaired;
            }
            if (!std::isfinite(step.pressure) || step.pressure <= 0.0f) {
                step.pressure = meteorology.empty() ? 1013.25f : meteorology.back().pressure;
                ++pressureRepaired;
            }
            step.vaporPressureMissing = !std::isfinite(step.vaporPressure) || step.vaporPressure < 0.0f;
            for (float* value : {&step.vaporPressure, &step.windSpeed, &step.shortwave, &step.longwave}) {
                if (!std::isfinite(*value) || *value < 0.0f) { *value = 0.0f; ++negativeClamped; }
            }
            float measuredDirect = 0.0f, measuredDiffuse = 0.0f;
            if (values >> measuredDirect >> measuredDiffuse &&
                std::isfinite(measuredDirect) && std::isfinite(measuredDiffuse) &&
                measuredDirect >= 0.0f && measuredDiffuse >= 0.0f) {
                step.measuredDirect = measuredDirect;
                step.measuredDiffuse = measuredDiffuse;
            }
            meteorology.push_back(step);
        }
        if (meteo.bad()) {
            throw std::runtime_error("FacetEB cannot read meteorology: " + meteoName);
        }
        if (meteorology.empty()) {
            throw std::runtime_error("FacetEB meteorology has no data rows: " + meteoName);
        }
        if (badRows || kelvinRows || airRepaired || pressureRepaired || negativeClamped) {
            std::cerr << "faceteb: warning: meteorology repaired (" << meteoName << "): "
                      << badRows << " unreadable row(s) carried forward, "
                      << kelvinRows << " air temperature(s) in K converted to C, "
                      << airRepaired << " implausible air temperature(s) and " << pressureRepaired
                      << " non-positive pressure(s) replaced by the previous value, "
                      << negativeClamped << " negative or non-finite humidity/wind/radiation value(s) set to 0\n";
            std::cout << "METEO_REPAIRED\t{\"badRows\":" << badRows << ",\"kelvinAirTemperature\":" << kelvinRows
                      << ",\"airTemperatureReplaced\":" << airRepaired << ",\"pressureReplaced\":" << pressureRepaired
                      << ",\"negativeClamped\":" << negativeClamped << "}" << std::endl;
        }
    }
    // 未提供气象文件时：按 dTime 合成时间轴（儒略日从 1 起，每节点 dTime 秒），
    // 其余气象量取 MeteoStep 的缺省值；随后检查时间范围不超过气象行数。
    if (meteoName.empty()) {
        meteorology.resize(static_cast<size_t>(endNode));
        for (int node = 0; node < endNode; ++node) {
            meteorology[static_cast<size_t>(node)].node = node;
            meteorology[static_cast<size_t>(node)].julianTime =
                1.0f + static_cast<float>(node) * nominalDTime / 86400.0f;
        }
    }
    if (endNode > static_cast<int>(meteorology.size())) {
        if (startNode >= static_cast<int>(meteorology.size()))
            throw std::runtime_error("FacetEB start node " + std::to_string(startNode) + " is beyond the "
                + std::to_string(meteorology.size()) + " meteorology rows");
        std::cerr << "faceteb: warning: requested nodes up to " << endNode << " but the meteorology has "
                  << meteorology.size() << " rows; computing nodes " << startNode << "-" << meteorology.size() - 1 << '\n';
        endNode = static_cast<int>(meteorology.size());
    }

    // 作用：把儒略日（日序 + 日内小数）转为输出文件名用的时间标签 DOY<日序>_<时>-<分>，
    // 按分钟四舍五入并处理进位到下一日。
    const auto timeToken = [](float julianTime) {
        int day = static_cast<int>(std::floor(julianTime));
        int minutes = static_cast<int>(std::lround(
            (static_cast<double>(julianTime) - day) * 1440.0));
        if (minutes >= 1440) {
            day += minutes / 1440;
            minutes %= 1440;
        }
        std::ostringstream token;
        token << "DOY" << day << '_' << std::setw(2) << std::setfill('0')
              << minutes / 60 << '-' << std::setw(2) << std::setfill('0')
              << minutes % 60;
        return token.str();
    };

    // 作用：用 NREL SPA 算法按该节点时刻、经纬度、时区、气压和气温计算太阳天顶角/方位角（度），
    // 写入 scene.sunZenith / scene.sunAzimuth。
    // 说明：秒数取最近整秒并封顶 86399，与 VoxelEB 一致，避免日期进位；海拔取工程海拔，未给出时 0 m；气压下限 100。
    const double siteElevation = [&]() {
        const float value = xmlFloat(xml, "Elevation", std::numeric_limits<float>::quiet_NaN());
        return std::isfinite(value) && value > -500.0f && value < 9000.0f ? double(value)
                                                                          : std::numeric_limits<double>::quiet_NaN();
    }();
    const auto updateSolarPosition = [&](const MeteoStep& step) {
        int month = 1;
        int day = 1;
        const int dayOfYear = static_cast<int>(std::floor(step.julianTime));
        Utils::calculateMonthAndDay(calendarYear, dayOfYear, &month, &day);
        // Same rounding as VoxelEB (geometry.cpp): nearest second, capped
        // at the last second of the day so the date never rolls over.
        const long long secondOfDay = std::clamp(
            std::llround((static_cast<double>(step.julianTime) - dayOfYear) * 86400.0),
            0LL, 86399LL);
        spa_data data{};
        data.year = calendarYear;
        data.month = month;
        data.day = day;
        data.hour = static_cast<int>(secondOfDay / 3600);
        data.minute = static_cast<int>((secondOfDay % 3600) / 60);
        data.second = static_cast<int>(secondOfDay % 60);
        data.timezone = timeZoneHours;
        data.delta_t = Utils::calculateDeltaT(data.year, data.month);
        data.longitude = longitude;
        data.latitude = latitude;
        // 2026-12-08 公式统一（规范 §1.20）：海拔原固定 100 m；改为工程海拔（<Elevation>，来自 meteo.elevation）
        // 有效时用它，否则 0 m（与 VoxelEB geometry.cpp 相同；SPA 中海拔只进视差，影响 < 1e-5°）。
        data.elevation = std::isfinite(siteElevation) ? siteElevation : 0.0;
        // SPA 只用气压/气温做折射修正：夹到其有效范围，单位问题不再让节点失败（2026-12-05）。
        data.pressure = std::clamp(std::isfinite(step.pressure) ? step.pressure : 1013.25f, 100.0f, 5000.0f);
        data.temperature = std::clamp(std::isfinite(step.airTemperature) ? step.airTemperature : 15.0f, -90.0f, 70.0f);
        data.slope = 0.0;
        data.azm_rotation = 0.0;
        data.atmos_refract = 0.5667;
        data.function = SPA_ZA;
        SPACalc calculator;
        const int error = calculator.spa_calculate(&data);
        if (error != 0) {
            throw std::runtime_error("FacetEB solar-position calculation failed");
        }
        scene.sunZenith = static_cast<float>(data.zenith);
        scene.sunAzimuth = static_cast<float>(data.azimuth);
    };

    // 步骤 3：配置 Vulkan 可见性模型（栅格尺寸、每像素片元层数、周期邻域、GPU 序号 GPU）。
    facetvk::Config config{};
    config.rasterWidth = scene.visibilityRasterSize;
    config.rasterHeight = scene.visibilityRasterSize;
    config.maxFragmentsPerPixel = scene.visibilityRasterLayers;
    config.periodicNeighborCount = scene.periodicNeighborCount;
    config.periodicSizeX = scene.periodicSizeX;
    config.periodicSizeZ = scene.periodicSizeZ;
    config.visibilityBackend = scene.visibilityBackend;
    config.gpuIndex = static_cast<uint32_t>(std::max(
        0, static_cast<int>(std::lround(xmlFloat(xml, "GPU", 0.0f)))));

    std::cout << "PROGRESS\t3\t加载面元场景与气象驱动" << std::endl;
    std::cout << "PROGRESS\t5\t温度方法：土壤按材质 0/1/2，植被="
              << (vegetationTemperatureMethod == 0
                      ? "Ball-Berry 经验法" : "Farquhar 机制法")
              << std::endl;
    const Backend requestedBackend = facetBackendFromInput(xml);
    // 步骤 4：构建面元之间的可见性图（半球方向离散）：后端为 cpu 直接用 CPU 光栅；
    // 否则先用 GPU，失败时回退到 CPU。可见性图在所有时间节点间共用（几何不变）。
    facetvk::FacetrtVulkan model;
    CpuGraph cpuGraph;
    bool useCpuBackend = false;
    facetvk::GraphDiagnostics graph;
    const auto buildCpuBackend = [&]() {
        for (;;) {
            try {
                std::cout << "PROGRESS\t5\t构建 CPU 面元可见性图（" << cpuThreadCount() << " 线程）" << std::endl;
                cpuGraph = buildCpuGraph(scene, [](int value, const std::string& stage) {
                    std::cout << "PROGRESS\t" << value << '\t' << stage << std::endl;
                });
                graph = cpuGraph.diagnostics;
                useCpuBackend = true;
                return;
            } catch (const std::exception& error) {
                if (!isCpuRasterOverflow(error) || !growCpuRasterLayers(scene)) throw;
            }
        }
    };
    ebSetupMs = milliseconds(ebProcessBegin, Clock::now());
    std::string backendFallback;
    histream::facet::runBackend(requestedBackend, [&] {
        const StageTimer visibilityTimer(ebVisibilityMs);
        buildCpuBackend();
    }, [&] {
        checkFacetGpuFault("eb-init");
        const auto gpuInitBegin = Clock::now();
        model.initialize(config, shaderDirectory);
        model.setGeometry(scene.vertices);
        model.setGroundFacets(scene.leafFacetCount);
        ebGpuInitMs = milliseconds(gpuInitBegin, Clock::now());
        std::cout << "PROGRESS\t10\t构建共享面元可见性图" << std::endl;
        const StageTimer visibilityTimer(ebVisibilityMs);
        graph = model.buildVisibilityGraph(makeHemisphereDirections());
    }, [&](const std::exception& gpuError) {
        std::cerr << "faceteb: warning: GPU backend unavailable (" << gpuError.what()
                  << "); falling back to retained CPU raster backend\n";
        // A1-1：异常文字可能含本地代码页路径，进 JSON 前转 UTF-8。
        backendFallback = "GPU backend unavailable (" + jsonUtf8(gpuError.what()) + "); using the CPU raster backend";
    });
    std::cout << "PROGRESS\t10\t" << groundEscapeLog(graph) << std::endl;
    // 步骤 5：选择能量平衡后端。STREAM_ENGINE_FACET_ENERGY_BACKEND=cpu、含集总热质量，或设备
    // 不支持 GPU 能量内核时走 CPU 能量平衡（辐射仍可用 GPU）；否则用 GPU 能量内核。
    // STREAM_ENGINE_FACET_VALIDATE_ENERGY=1/2 在 GPU 能量下并行跑 CPU 影子计算做逐项对比（审计/普查）。
    const char* energyBackend = stream_engine::environment("STREAM_ENGINE_FACET_ENERGY_BACKEND");
    const bool hasLumpedThermal=std::any_of(scene.materials.begin(),scene.materials.end(),
        [](const SurfaceParameters& s){return !s.lumpedGroup.empty();});
    if(hasLumpedThermal && startNode!=0)throw std::runtime_error("Lumped thermal runs must restore history from node zero");
    const bool cpuEnergyRequested = (energyBackend && std::string(energyBackend) == "cpu") || hasLumpedThermal;
    // 只有能量核不可用时保留 GPU 辐射；集总热质量需要跨面元的体温求解。
    const bool missingEnergy = !useCpuBackend && !cpuEnergyRequested && !model.supportsGpuEnergy();
    if (missingEnergy || (!useCpuBackend && hasLumpedThermal)) {
        backendFallback = std::string(missingEnergy ? "GPU energy kernel unavailable (requires shaderFloat64 and energy.comp.spv)"
                                                    : "Lumped thermal requires CPU energy") +
                          "; GPU radiation with the CPU energy balance";
        std::cerr << "faceteb: warning: " << backendFallback << '\n';
    }
    bool gpuEnergy = !useCpuBackend && !cpuEnergyRequested && !missingEnergy;
    const char* verifyEnergy = stream_engine::environment("STREAM_ENGINE_FACET_VALIDATE_ENERGY");
    // "1": strict audit, stops at the first CPU/GPU mismatch; "2": survey, runs to the
    // end and reports every mismatching (surface class, field) pair in the run index.
    const std::string verifyMode = verifyEnergy ? std::string(verifyEnergy) : std::string();
    const bool auditRequested = gpuEnergy && (verifyMode == "1" || verifyMode == "2");
    const bool shadowSurvey = auditRequested && verifyMode == "2";
    // 收敛点切线敏感度（2026-11-27）：control.facetSensitivity（逗号分隔的参数名，环境变量
    // STREAM_ENGINE_FACET_SENSITIVITY 优先）。每个节点收敛后，从收敛态热启动，把参数乘以 (1 ± h) 各做
    // facetSensitivityIterations 次耦合迭代（两侧次数相同，基态残余漂移在中心差分中一阶抵消），
    // 得到逐面侧 dY/d ln θ。CPU 和 GPU 使用相同的扰动和输出布局；不重建可见性图、不重算短波；节点间热历史冻结
    // （上一节点状态取未扰动值）；稳定度修正开启时 1/L 冻结。参数槽见 energy.comp 的 P[]。
    // 参数槽见 energy.comp 的 P[]；ground.thermalConductivity 不在 P[] 里，而是按 λ(1 ± h) 重算地面侧的土壤
    // 柱响应，替换输入槽 I[7]、I[8]（方法 2：soilResponse 的斜率与截距；方法 1：储热系数 ∝ √λ）。
    struct SensitivityParameter { std::string name; uint32_t slot; bool leaf; bool soilConductivity = false; };
    std::vector<SensitivityParameter> sensitivityParameters;
    {
        const char* environment = stream_engine::environment("STREAM_ENGINE_FACET_SENSITIVITY");
        const std::string list = environment && *environment ? std::string(environment)
                                                             : trim(firstXmlTag(xml, "facetSensitivity"));
        std::stringstream stream(list);
        std::string item;
        while (std::getline(stream, item, ',')) {
            item = trim(item);
            if (item.empty()) continue;
            if (item == "leaf.vcmax") sensitivityParameters.push_back({item, 10U, true});
            else if (item == "leaf.ballBerrySlope") sensitivityParameters.push_back({item, 11U, true});
            else if (item == "ground.surfaceResistance") sensitivityParameters.push_back({item, 7U, false});
            else if (item == "ground.thermalConductivity") sensitivityParameters.push_back({item, 0U, false, true});
            else throw std::invalid_argument("control.facetSensitivity: unsupported parameter '" + item +
                "' (supported: leaf.vcmax, leaf.ballBerrySlope, ground.surfaceResistance, ground.thermalConductivity)");
        }
    }
    const float sensitivityStep = std::clamp(xmlFloat(xml, "facetSensitivityStep", 0.05f), 1.0e-4f, 0.5f);
    const uint32_t sensitivityIterations = static_cast<uint32_t>(std::clamp(
        static_cast<int>(std::lround(xmlFloat(xml, "facetSensitivityIterations", 24.0f))), 1, 200));
    float shadowFluxMaximum = 0.0f, shadowIncidentMaximum = 0.0f, shadowUpdateMaximum = 0.0f, shadowResistanceMaximum = 0.0f;
    uint64_t shadowEvaluations = 0, shadowUpdates = 0;
    struct ShadowMismatch {
        uint64_t count{0};
        float maxDifference{0.0f}, cpu{0.0f}, gpu{0.0f};
        uint32_t facet{0}, node{0};
        int state{0};
    };
    std::map<std::string, ShadowMismatch> shadowMismatches;
    std::map<std::string, uint64_t> shadowClassFacets; // facets audited per surface class
    if (!sensitivityParameters.empty()) {
        ProjectJson::Json names = ProjectJson::Json::array();
        for (const auto& parameter : sensitivityParameters) names.push_back(parameter.name);
        runIndex.value["sensitivity"] = {
            {"parameters", names}, {"relativeStep", sensitivityStep}, {"iterations", sensitivityIterations},
            {"derivative", "central difference d/d(ln theta): theta*(1+h) and theta*(1-h), (Y+ - Y-)/(2h)"},
            {"method", "warm start from the converged node state, same number of coupling iterations on both sides"},
            {"frozen", ProjectJson::Json::array({"previous-node state (soil and surface temperature history)",
                                                 "visibility graph and shortwave", "stability (1/L) when enabled"})},
            {"fields", ProjectJson::Json::array({"latentHeat", "sensibleHeat", "surfaceHeatFlux", "temperature",
                                                 "netRadiation", "sunlitTemperature", "shadedTemperature"})},
            {"layout", "[parameter][surface side][field], float32 little endian"}};
    }
    // 记录每次切换；服务端的后端跟踪器取最后一条，历史保留在运行索引。
    const auto reportBackend = [&] {
        auto& execution = runIndex.value["execution"];
        execution.update(facetRadiationStages(!useCpuBackend, graph.visibilityBackend, graph.graphBuild));
        execution.update(ProjectJson::Json{
            {"incidentIrradiance", !useCpuBackend && model.supportsGpuIncident() ? "gpu" : "cpu"},
            {"leafPhysiology", gpuEnergy ? "gpu" : "cpu"}, {"energyBalance", gpuEnergy ? "gpu" : "cpu"},
            {"temperatureUpdate", gpuEnergy ? "gpu" : "cpu"}, {"iterativeStateDeviceResident", gpuEnergy},
            {"soilColumnPreparation", "cpu once per node"}, {"stabilityAggregation", "cpu when enabled"}});
        if (hasLumpedThermal)
            execution["lumpedThermal"] = useCpuBackend
                ? "CPU implicit internal nodes + surface EB; CPU coupled radiation"
                : "CPU implicit internal nodes + surface EB; GPU coupled radiation";
        if (!backendFallback.empty()) execution["fallback"] = backendFallback;
        std::cout << "STREAM_ENGINE_BACKEND\t" << jsonDump(ProjectJson::Json{
            {"requested", histream::facet::backendName(requestedBackend)}, {"kind", useCpuBackend ? "cpu" : "gpu"},
            {"radiation", useCpuBackend ? "cpu" : "gpu"}, {"energy", gpuEnergy ? "gpu" : "cpu"},
            {"fallback", backendFallback}}) << std::endl;  // A1-1：编码兜底
    };
    reportBackend();
    int activeNode = -1;
    const auto switchToCpu = [&](const char* stage, const std::exception& failure) {
        const auto previous = runIndex.value["execution"];
        // A1-1：异常文字可能含本地代码页路径，进 JSON（backendFallback / backendHistory）前转 UTF-8。
        const std::string failureText = jsonUtf8(failure.what());
        const std::string reason = std::string(stage) + " GPU failure at node " + std::to_string(activeNode) +
                                   " (" + failureText + "); using CPU for this and subsequent stages";
        std::cerr << "faceteb: warning: " << reason << '\n';
        const StageTimer timer(ebVisibilityMs);
        buildCpuBackend();
        gpuEnergy = false;
        if (!backendFallback.empty()) backendFallback += "; ";
        backendFallback += reason;
        runIndex.value["backendHistory"].push_back({{"node", activeNode}, {"stage", stage}, {"reason", failureText}, {"before", previous}});
        runIndex.value["quality"] = facetVisibilityQuality(graph);
        reportBackend();
        runIndex.writeOrWarn();
    };
    // 以下几个 lambda 统一封装 CPU / GPU 两种后端：solveRadiation 迭代求解面元间多次散射
    // （返回各面元两侧的辐射量），incidentRadiation 由解求入射辐照，computeSunlit 求受晒面积比例
    // （CPU 栅格溢出时加深层数重试）。
    const auto solveRadiation = [&](const std::vector<facetvk::SurfaceOptics>& optics,
                                    float skyRadiosity,
                                    uint32_t iterations,
                                    float relaxation) {
        const StageTimer timer(ebRadiationMs); ++ebRadiationCalls;
        if (!useCpuBackend) try {
            return model.solve(optics, skyRadiosity, iterations, relaxation);
        } catch (const std::exception& error) { switchToCpu("radiation", error); }
        return solveCpu(cpuGraph, optics, [](int, const std::string&) {}, skyRadiosity, iterations, relaxation);
    };
    // Shortwave energy windows: visible windows (r+t ~ 0.1-0.2) converge in a
    // handful of Jacobi sweeps, NIR windows need many more. On the GPU stop
    // once the last sweep changes no side by more than 1e-5 of the window
    // irradiance (error <= delta * w / (1 - w), i.e. <= 1e-4 relative for
    // w = 0.9), checked every 8 sweeps, instead of always running 64.
    const auto solveShortwaveWindow = [&](const std::vector<facetvk::SurfaceOptics>& optics,
                                          float skyRadiosity,
                                          float referenceIrradiance) {
        if (useCpuBackend)
            return solveRadiation(optics, skyRadiosity, kIterations, 1.0f);
        const StageTimer timer(ebRadiationMs); ++ebRadiationCalls;
        const float tolerance = std::max(1.0e-6f, 1.0e-5f * referenceIrradiance);
        try {
            checkFacetGpuFault("eb-shortwave", activeNode - startNode + 1);
            return model.solveAccelerated(optics, skyRadiosity, nullptr, kIterations, 8U, tolerance, 1.0f);
        } catch (const std::exception& error) { switchToCpu("shortwave", error); }
        return solveCpu(cpuGraph, optics, [](int, const std::string&) {}, skyRadiosity, kIterations, 1.0f);
    };
    const auto incidentRadiation = [&](const facetvk::SolveResult& solution,
                                       const std::vector<facetvk::SurfaceOptics>& optics,
                                       float skyRadiosity) {
        const StageTimer timer(ebRadiationMs);
        if (!useCpuBackend) try {
            return model.incidentIrradiance(solution, optics, skyRadiosity);
        } catch (const std::exception& error) { switchToCpu("incident", error); }
        return incidentIrradianceCpu(cpuGraph, solution, optics, skyRadiosity);
    };
    const auto computeSunlit = [&]() {
        const StageTimer timer(ebSunlitMs); ++ebSunlitCalls;
        for (;;) {
            try {
                if (!useCpuBackend) checkFacetGpuFault("eb-sunlit", activeNode - startNode + 1);
                std::vector<float> sunlit = useCpuBackend
                    ? computeCpuSunlit(scene)
                    : model.computeSunlitFraction(sunDirection(scene));
                fillUnsampledSunlit(scene, sunlit);
                return sunlit;
            } catch (const std::exception& error) {
                if (!useCpuBackend) switchToCpu("sunlit", error);
                else if (!isCpuRasterOverflow(error) || !growCpuRasterLayers(scene)) throw;
            }
        }
    };

    // Small quality summary for the server warning: receiving sides without a visibility sample are
    // treated as open sky (sub-pixel facets).
    runIndex.value["quality"] = facetVisibilityQuality(graph);
    runIndex.write();
    std::cout << "PROGRESS\t10\t" << (gpuEnergy ? "GPU 能量平衡/叶片生理，迭代状态驻留显存" : "CPU 能量平衡对照路径") << std::endl;

    // 步骤 6：状态数组初始化。每个面元有两侧（正反面），共 facetCount×2 个表面；
    // 温度初值为 NaN，表示尚未初始化（首节点由气温或配置的土壤温度给定）。
    const size_t surfaceCount = static_cast<size_t>(scene.facetCount()) * 2U;
    std::vector<float> temperature(
        surfaceCount, std::numeric_limits<float>::quiet_NaN());
    // As in FacetRT, the sunlit (0) and shaded (1) parts of every side have
    // their own temperature; `temperature` is their area-weighted mean.
    std::array<std::vector<float>, 2> stateTemperature{temperature, temperature};

    // Ground columns carry the local canopy structure (leaf area, canopy top,
    // leaf width) that sets the leaf and under-canopy soil resistances.
    struct CanopyColumn {
        double leafArea{}, leafWidthArea{};
        float top{-std::numeric_limits<float>::infinity()};
        float ground{std::numeric_limits<float>::infinity()};
        float lai{}, height{}, leafWidth{0.1f};
    };
    // 参考高度 referenceHeight（m，下限 0.5，缺省 15）与大气 CO2 浓度 carbonDioxide（限幅 100–2000，缺省 380，
    // 单位 ppm）；initialSoilTemperature 仅在 175–380 K 内才采用，否则取首个气象气温。
    // 2026-12-08 参数统一：参考高度回退 10 → 15 m；Tsold 有效范围 150–400 → 175–380 K（与 VoxelEB、牛顿限幅一致）。
    const float referenceHeight = std::max(0.5f, xmlFloat(xml, "referenceHeight", 15.0f));
    const float carbonDioxide = std::clamp(xmlFloat(xml, "carbonDioxide", 380.0f), 100.0f, 2000.0f);
    // Configured initial soil temperature Tsold [K]; ground surfaces start there.
    const float configuredSoilTemperature = xmlFloat(xml, "initialSoilTemperature", -1.0f);
    const bool hasInitialSoilTemperature =
        configuredSoilTemperature >= kSurfaceTemperatureMin && configuredSoilTemperature <= kSurfaceTemperatureMax;
    runIndex.value["initialSoilTemperature"] = hasInitialSoilTemperature
        ? ProjectJson::Json{{"source", "configured"}, {"value_K", configuredSoilTemperature}}
        : ProjectJson::Json{{"source", "first meteorological air temperature"}};
    // 2026-12-26：分层土壤初温，只用于土壤方法 2 的首节点剖面（地表初温仍按上面的规则）。
    // 深度须 ≥ 0 且递增、温度 175–380 K；按层中心线性插值，超出给定深度取端点值。无效时警告并用均匀初温。
    std::optional<facetphysics::SoilProfile> initialSoilProfile;
    if (const std::string text = trim(firstXmlTag(xml, "initialSoilTemperatureProfile")); !text.empty()) {
        if (const auto profile = soil_profile::parse(text)) {
            initialSoilProfile = profile->layersK;
            runIndex.value["initialSoilTemperature"]["profile"] = {{"source", "configured"},
                {"depths_m", profile->depthsM}, {"values_K", profile->valuesK}, {"layers_K", profile->layersK}};
        } else {
            runIndex.value["initialSoilTemperature"]["profile"] = {{"source", "invalid; uniform initial temperature used"}};
            std::cerr << "stream-engine: warning: meteo.soilTemperatureProfile is invalid (increasing depths >= 0 m, "
                         "temperatures 175-380 K); the soil column starts from the uniform initial temperature\n";
        }
    }
    const float columnExtentX = std::max(1.0e-3f, scene.maximum[0] - scene.minimum[0]);
    const float columnExtentZ = std::max(1.0e-3f, scene.maximum[2] - scene.minimum[2]);
    const float columnSize = std::clamp(
        std::max(columnExtentX, columnExtentZ) / 256.0f, 1.0f, std::max(columnExtentX, columnExtentZ));
    // 冠层柱网格：柱边长 = 场景最大水平尺寸/256，不小于 1 m、不大于该尺寸，故每边最多约 256 柱。
    const int columnsX = std::max(1, static_cast<int>(std::ceil(columnExtentX / columnSize)));
    const int columnsZ = std::max(1, static_cast<int>(std::ceil(columnExtentZ / columnSize)));
    std::vector<CanopyColumn> columns(static_cast<size_t>(columnsX) * columnsZ);
    std::vector<uint32_t> facetColumn(scene.facetCount());
    std::vector<float> facetHeight(scene.facetCount());
    // 步骤 7：把每个面元按质心归入水平冠层柱，累积各柱的叶面积、叶宽加权面积、冠层顶和地面高度。
    // 叶面元 = 对象面元中的植被且非光伏；地面面元（编号 ≥ leafFacetCount）用于取柱内最低地面高度。
    const auto isLeafFacet = [&](uint32_t facet) {
        const SurfaceParameters& surface = surfaceForFacet(scene, facet);
        return facet < scene.leafFacetCount && surface.vegetation && !surface.photovoltaic;
    };
    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
        Vec3 centroid{};
        float top = -std::numeric_limits<float>::infinity();
        for (uint32_t corner = 0; corner < 3U; ++corner) {
            const auto& position = scene.vertices[facet * 3U + corner].position;
            for (int axis = 0; axis < 3; ++axis) centroid[axis] += position[axis] / 3.0f;
            top = std::max(top, position[1]);
        }
        const int cx = std::clamp(static_cast<int>((centroid[0] - scene.minimum[0]) / columnSize), 0, columnsX - 1);
        const int cz = std::clamp(static_cast<int>((centroid[2] - scene.minimum[2]) / columnSize), 0, columnsZ - 1);
        const uint32_t index = static_cast<uint32_t>(cz * columnsX + cx);
        facetColumn[facet] = index;
        facetHeight[facet] = centroid[1];
        CanopyColumn& column = columns[index];
        if (isLeafFacet(facet)) {
            const double area = facetArea(scene, facet);
            column.leafArea += area;
            column.leafWidthArea += area * surfaceForFacet(scene, facet).leafWidth;
            column.top = std::max(column.top, top);
        } else if (facet >= scene.leafFacetCount) {
            column.ground = std::min(column.ground, centroid[1]);
        }
    }
    // 由累积量得到每柱 LAI（叶面积/柱底面积）、冠层高度（顶 - 地面）与面积加权叶宽；
    // 没有地面面元的柱以场景最低点作地面。
    for (CanopyColumn& column : columns) {
        if (!std::isfinite(column.ground)) column.ground = scene.minimum[1];
        if (column.leafArea <= 0.0) continue;
        column.lai = static_cast<float>(column.leafArea / (columnSize * columnSize));
        column.height = std::max(0.0f, column.top - column.ground);
        column.leafWidth = static_cast<float>(column.leafWidthArea / column.leafArea);
    }
    std::vector<CanopyAerodynamics> columnAerodynamics(columns.size());
    std::vector<double> columnInverseL(columns.size(), 0.0);
    // 2026-12-08 公式统一（规范 §1.3、§1.4）：柱平均显热（Yang 2008 kB⁻¹ 的 T* 用，与 1/L 同一来源）与场景 Deardorff w*
    // （场景平均显热，上一轮迭代值，0.5 欠松弛；跨节点保留，与 1/L 相同）。
    std::vector<double> columnSensible(columns.size(), 0.0);
    double sceneConvectiveVelocity = 0.0;
    // 2026-12-08 参数统一：裸地与街谷路面共用已解析的 kB⁻¹ 覆盖；0 分别走 Yang 与 Kanda。
    const double heatRoughnessKbOverride = std::max(0.0f, xmlFloat(xml, "heatRoughnessKb", 0.0f));
    std::vector<double> facetAreas(scene.facetCount());
    for (uint32_t f = 0; f < scene.facetCount(); ++f) facetAreas[f] = facetArea(scene, f);
    // 集总热质量体：同一 lumpedGroup 的所有面元共享一个内部节点温度（单一容量与导热系数），
    // weightedArea 为按 lumpedWeight 加权的面积，用于把总导热 W K-1 分摊到各面元。
    // 同组各面元参数必须完全一致，否则抛异常；集总面元必须是显式固体对象实例，不能是地面。
    struct LumpedBody {
        std::string id;facetphysics::LumpedThermalParameters p;
        double weightedArea{},temperatureK{};facetphysics::LumpedThermalStep step;
    };
    std::vector<LumpedBody> lumpedBodies;
    std::unordered_map<std::string,size_t> lumpedIds;
    std::vector<int> lumpedFacet(scene.facetCount(),-1);
    std::vector<double> lumpedConductanceDensity(scene.facetCount(),0);
    for(uint32_t f=0;f<scene.facetCount();++f) {
        const auto& s=surfaceForFacet(scene,f);
        if(s.lumpedGroup.empty())continue;
        if(f>=scene.leafFacetCount)throw std::runtime_error("Lumped thermal surface must be an explicit solid instance");
        auto found=lumpedIds.find(s.lumpedGroup);
        if(found==lumpedIds.end()) {
            found=lumpedIds.emplace(s.lumpedGroup,lumpedBodies.size()).first;
            lumpedBodies.push_back({s.lumpedGroup,s.lumped,0,s.lumped.initialK,{}});
        }
        const size_t index=found->second;auto& body=lumpedBodies[index];
        const auto& a=body.p;const auto& b=s.lumped;
        if(a.capacityJPerK!=b.capacityJPerK || a.conductanceWPerK!=b.conductanceWPerK ||
           a.airConductanceWPerK!=b.airConductanceWPerK || a.powerW!=b.powerW ||
           a.startSeconds!=b.startSeconds || a.stopSeconds!=b.stopSeconds || a.initialK!=b.initialK)
            throw std::runtime_error("Inconsistent parameters in lumped group: "+body.id);
        lumpedFacet[f]=int(index);body.weightedArea+=facetAreas[f]*s.lumpedWeight;
    }
    runIndex.value["lumpedThermalBodies"]=ProjectJson::Json::array();
    for(const auto& b:lumpedBodies) {
        if(!(b.weightedArea>0))throw std::runtime_error("Lumped group has no conductive area: "+b.id);
        runIndex.value["lumpedThermalBodies"].push_back({{"id",b.id},{"capacity_J_K",b.p.capacityJPerK},
            {"conductance_W_K",b.p.conductanceWPerK},{"weightedArea_m2",b.weightedArea}});
    }
    for(uint32_t f=0;f<scene.facetCount();++f)if(lumpedFacet[f]>=0) {
        const auto& b=lumpedBodies[size_t(lumpedFacet[f])];
        lumpedConductanceDensity[f]=b.p.conductanceWPerK*surfaceForFacet(scene,f).lumpedWeight/b.weightedArea;
    }
    // Sunlit/shaded thermal history across nodes. "remap" (default) moves the
    // area whose state changed together with its stored heat; "legacy" keeps
    // each state's own history (the old behaviour, heat not conserved when the
    // sunlit part changes); "mixed" collapses both states to one area-weighted
    // history at every node (diagnostic reference, loses the sunlit/shaded
    // contrast of the stored heat).
    const char* thermalHistoryEnvironment = stream_engine::environment("STREAM_ENGINE_THERMAL_HISTORY");
    const std::string thermalHistoryMode = thermalHistoryEnvironment && *thermalHistoryEnvironment
        ? std::string(thermalHistoryEnvironment) : std::string("remap");
    if (thermalHistoryMode != "remap" && thermalHistoryMode != "legacy" && thermalHistoryMode != "mixed")
        throw std::runtime_error("STREAM_ENGINE_THERMAL_HISTORY must be remap, legacy or mixed");
    runIndex.value["thermalHistory"] = thermalHistoryMode;
    // Building wall/roof slabs (material wallMode "wall"). The indoor side of a
    // facet is the one that sees no sky: per-side sky view factors from one
    // black-scene solve (sky radiosity 1, every side black and non-emitting),
    // independent of the OBJ winding. A side with view >= kIndoorSkyView is
    // outdoors; a facet whose both sides see the sky (open structure) keeps the
    // thin shell. Ties (both enclosed) take the geometric-normal side as outer.
    constexpr float kIndoorSkyView = 0.02f;
    std::vector<int32_t> wallIndex(scene.leafFacetCount, -1);
    std::vector<uint32_t> wallFacets;
    std::vector<uint8_t> wallOuter;
    std::vector<float> wallOuterView;   // 室外侧天空视因子（≈0 = 埋在别的建筑里，不算外墙）
    {
        bool anyWall = false;
        for (uint32_t f = 0; f < scene.leafFacetCount && !anyWall; ++f) anyWall = surfaceForFacet(scene, f).wall;
        if (anyWall) {
            const std::vector<facetvk::SurfaceOptics> black(surfaceCount);
            const auto skyView = incidentRadiation(solveRadiation(black, 1.0f, 1U, 1.0f), black, 1.0f);
            uint32_t shellFallback = 0;
            float maximumIndoorView = 0.0f;
            double wallArea = 0;
            for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
                if (!surfaceForFacet(scene, f).wall) continue;
                const float front = skyView[size_t(f) * 2U], back = skyView[size_t(f) * 2U + 1U];
                if (std::min(front, back) >= kIndoorSkyView) { ++shellFallback; continue; }
                wallIndex[f] = static_cast<int32_t>(wallFacets.size());
                wallFacets.push_back(f);
                wallOuter.push_back(back > front ? 1U : 0U);
                wallOuterView.push_back(std::max(front, back));
                maximumIndoorView = std::max(maximumIndoorView, std::min(front, back));
                wallArea += facetAreas[f];
            }
            runIndex.value["buildingWalls"] = {{"facets", wallFacets.size()}, {"area_m2", wallArea},
                {"shellFallbackFacets", shellFallback}, {"indoorSkyViewThreshold", kIndoorSkyView},
                {"maximumIndoorSideSkyView", maximumIndoorView}, {"layers", facetphysics::wallCellsPerLayer}};
        }
    }
    // Ship hulls: facets whose centre lies below the material waterline exchange
    // heat with the water instead of the air on their outer face (wall slab) or
    // on one of their two faces (thin shell); no latent heat either way.
    std::vector<uint8_t> submergedFacet;
    // Wetted fraction of a ship-hull facet (1 for a fixed waterline facet below it).
    std::vector<float> wetFraction;
    bool anyShipSpeed = false, anyWaterFeedback = false, anyFromWater = false;
    // Real draft: the scene water surface is the area-weighted mean height of the
    // water facets; hull facets below it (exact triangle part) are wetted.
    double waterSurfaceHeight = 0, sceneWaterArea = 0;
    {
        double heightSum = 0;
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
            const auto& s = surfaceForFacet(scene, f);
            if (!s.water || s.vegetation) continue;
            heightSum += facetAreas[f] * facetHeight[f];
            sceneWaterArea += facetAreas[f];
        }
        if (sceneWaterArea > 0) waterSurfaceHeight = heightSum / sceneWaterArea;
    }
    {
        // 船体浸没判定：对每个带吃水线（waterline）的面元求湿润比例 wet。
        //   - waterlineSource=water：水位 = 场景水面平均高度 + waterlineOffset，按三角形三个顶点高度
        //     排序后求位于水位以下的面积占比（分段二次式，精确）；
        //   - 固定 waterlineHeight：面元质心低于吃水线则 wet=1，否则 0。
        // wet>0 的面元记入 submergedFacet / wetFraction，并统计浸没面积与湿润面积供运行索引记录。
        uint32_t submergedCount = 0;
        double submergedArea = 0, wettedArea = 0;
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
            const auto& s = surfaceForFacet(scene, f);
            anyShipSpeed = anyShipSpeed || s.shipSpeed > 0;
            anyWaterFeedback = anyWaterFeedback || s.waterFeedback;
            anyFromWater = anyFromWater || s.waterlineFromWater;
            if (!s.waterline) continue;
            float wet = 0.0f;
            if (s.waterlineFromWater) {
                if (!(sceneWaterArea > 0))
                    throw std::runtime_error("Ship waterlineSource water needs a water surface in the scene");
                const float level = static_cast<float>(waterSurfaceHeight) + s.waterlineOffset;
                std::array<float, 3> h{};
                for (uint32_t corner = 0; corner < 3U; ++corner) h[corner] = scene.vertices[f * 3U + corner].position[1];
                std::sort(h.begin(), h.end());
                if (level <= h[0]) wet = 0.0f;
                else if (level >= h[2]) wet = 1.0f;
                else if (level < h[1]) wet = (level - h[0]) * (level - h[0]) / ((h[1] - h[0]) * (h[2] - h[0]));
                else wet = 1.0f - (h[2] - level) * (h[2] - level) / ((h[2] - h[0]) * (h[2] - h[1]));
            } else if (facetHeight[f] < s.waterlineHeight) {
                wet = 1.0f;
            }
            if (!(wet > 0.0f)) continue;
            if (submergedFacet.empty()) {
                submergedFacet.assign(scene.leafFacetCount, 0);
                wetFraction.assign(scene.leafFacetCount, 0.0f);
            }
            submergedFacet[f] = 1;
            wetFraction[f] = wet;
            ++submergedCount;
            submergedArea += facetAreas[f];
            wettedArea += facetAreas[f] * wet;
        }
        if (anyWaterFeedback && !(sceneWaterArea > 0))
            throw std::runtime_error("Ship waterFeedback needs a water surface in the scene");
        if (submergedCount) runIndex.value["shipWaterline"] = {{"facets", submergedCount}, {"area_m2", submergedArea}};
        if (submergedCount && anyFromWater) {
            runIndex.value["shipWaterline"]["wettedArea_m2"] = wettedArea;
            runIndex.value["shipWaterline"]["waterSurfaceHeight_m"] = waterSurfaceHeight;
        }
    }
    // Internal heat sources (Ship material internalHeatFlux W m-2 plus
    // internalHeatPower W spread over the area of the facets of the same scene
    // material), W m-2 of facet area. A wall slab receives it in its innermost
    // cell (wallResponse), a thin shell as a source term of the facet balance.
    std::vector<float> internalHeat;
    {
        std::vector<double> materialArea(scene.materials.size(), 0.0);
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f)
            if (f < scene.materialIndices.size() && scene.materialIndices[f] < materialArea.size())
                materialArea[scene.materialIndices[f]] += facetAreas[f];
        double power = 0, area = 0;
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
            const auto& s = surfaceForFacet(scene, f);
            if (s.internalFlux == 0.0f && s.internalPower == 0.0f) continue;
            if (internalHeat.empty()) internalHeat.assign(scene.leafFacetCount, 0.0f);
            const double perArea = double(s.internalFlux) +
                (s.internalPower != 0.0f ? double(s.internalPower) / materialArea[scene.materialIndices[f]] : 0.0);
            internalHeat[f] = static_cast<float>(perArea);
            power += perArea * facetAreas[f];
            area += facetAreas[f];
        }
        if (!internalHeat.empty()) runIndex.value["internalHeat"] = {{"area_m2", area}, {"power_W", power}};
    }
    // Vehicles (material type Vehicle): one lumped cabin per object instance.
    // Body and glass are wall slabs whose indoor temperature is the cabin air
    // temperature of the instance; the cabin equation is solved on the host
    // after each node (see the node loop), so CPU and GPU energy paths share it.
    struct VehicleRuntime {
        std::string name;
        const SurfaceParameters* body{nullptr}; // body material (cabin parameters)
        std::vector<uint32_t> bodyFacets, glassFacets, underFacets;
        std::vector<size_t> walls;              // wall indices of body + glass facets
        double bodyArea{0}, glassArea{0}, underArea{0};
        double airK{0}, interiorK{0};
        double maxAirK{-1}, maxAirTime{0}, maxInteriorK{-1};
        int maxAirNode{-1};
        double maxClosure{0};
        // Parts model (interior nodes / engine and bay): bonnet facets and node temperatures.
        std::vector<uint32_t> hoodFacets;
        std::vector<size_t> hoodWalls;          // wall indices of the bonnet (indoor side = bay air)
        double hoodArea{0};
        std::array<double, 4> intK{}, maxIntK{-1, -1, -1, -1};
        double boundaryK{0}, blockK{0}, bayK{0}, maxBlockK{-1}, maxBayK{-1}, maxEngineClosure{0};
        bool parts{false};                      // interior nodes and/or engine model of the body material
        std::map<std::string, double> maxWindowW; // peak transmitted power per window group (W)
    };
    // 按场景中登记的车辆实例（facetInstance，从 1 起编号）建立运行时状态，
    // 并在下面按 vehiclePart 归类面元：1 = 车身，2 = 车窗玻璃，3 = 底盘，4 = 发动机盖。
    std::vector<VehicleRuntime> vehicles(scene.vehicleNames.size());
    const auto vehicleOf = [&](uint32_t facet) -> uint32_t {
        return facet < scene.facetInstance.size() ? scene.facetInstance[facet] : 0U;
    };
    std::vector<int32_t> wallVehicle(wallFacets.size(), -1);
    for (size_t i = 0; i < vehicles.size(); ++i) vehicles[i].name = scene.vehicleNames[i];
    // 归类各实例的面元与面积，建立墙板索引到车辆的映射 wallVehicle，
    // 并把发动机热量按所选模型折算为底盘面元的附加内热源 internalHeat（W m-2）。
    if (!vehicles.empty()) {
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
            const uint32_t instance = vehicleOf(f);
            if (!instance) continue;
            auto& v = vehicles[instance - 1U];
            const auto& s = surfaceForFacet(scene, f);
            if (s.vehiclePart == 1) {
                v.bodyFacets.push_back(f);
                v.bodyArea += facetAreas[f];
                if (!v.body && s.vehicleHasParams) v.body = &s;
            } else if (s.vehiclePart == 2) {
                v.glassFacets.push_back(f);
                v.glassArea += facetAreas[f];
            } else if (s.vehiclePart == 3) {
                v.underFacets.push_back(f);
                v.underArea += facetAreas[f];
            } else if (s.vehiclePart == 4) {
                v.hoodFacets.push_back(f);
                v.hoodArea += facetAreas[f];
            }
            if ((s.vehiclePart == 1 || s.vehiclePart == 2) && wallIndex[f] >= 0) wallVehicle[size_t(wallIndex[f])] = int32_t(instance - 1U);
        }
        ProjectJson::Json list = ProjectJson::Json::array();
        for (auto& v : vehicles) {
            v.parts = v.body && v.body->cabinEnabled && (v.body->interiorMulti || v.body->engineMulti);
            if (v.body && v.body->cabinEnabled)
                for (size_t w = 0; w < wallVehicle.size(); ++w)
                    if (wallVehicle[w] == int32_t(&v - vehicles.data())) v.walls.push_back(w);
            // Bonnet slabs: indoor side = engine-bay air with the engine model, else they behave like the body.
            for (uint32_t f : v.hoodFacets) {
                if (wallIndex[f] < 0 || !v.body || !v.body->cabinEnabled) continue;
                if (!v.body->engineMulti) wallVehicle[size_t(wallIndex[f])] = int32_t(&v - vehicles.data());
                (v.body->engineMulti ? v.hoodWalls : v.walls).push_back(size_t(wallIndex[f]));
            }
            // Engine heat: legacy = spread over the underbody shell; engine model = exhaust share only.
            if (v.body && v.body->engineOn && v.underArea > 0) {
                if (internalHeat.empty()) internalHeat.assign(scene.leafFacetCount, 0.0f);
                const double perArea = v.body->enginePowerW * v.body->engineShare * (v.body->engineMulti ? v.body->engineSplit[2] : 1.0) / v.underArea;
                for (uint32_t f : v.underFacets) internalHeat[f] += static_cast<float>(perArea);
            }
            list.push_back({{"name", v.name}, {"cabin", v.body && v.body->cabinEnabled}, {"speed_m_s", v.body ? v.body->vehicleSpeed : 0.0f},
                {"bodyArea_m2", v.bodyArea}, {"glassArea_m2", v.glassArea}, {"underbodyArea_m2", v.underArea},
                {"wallFacets", v.walls.size()}});
            if (v.parts) {
                list.back()["hoodArea_m2"] = v.hoodArea;
                list.back()["interiorModel"] = v.body->interiorMulti ? "nodes" : "lumped";
                list.back()["engineModel"] = v.body->engineMulti;
            }
        }
        runIndex.value["vehicles"] = list;
    }
    // 作用：若面元属于车速 > 0 的车辆实例，返回该车车身材质（供对流换热按行驶风修正），否则返回空。
    const auto facetConvectiveScaleVehicle = [&](uint32_t facet) -> const SurfaceParameters* {
        const uint32_t instance = vehicleOf(facet);
        return instance && vehicles[instance - 1U].body && vehicles[instance - 1U].body->vehicleSpeed > 0.0f
            ? vehicles[instance - 1U].body : nullptr;
    };
    // Indoor temperature of vehicle wall slabs (K), NaN = the material value.
    std::vector<double> wallIndoor(wallFacets.size(), std::numeric_limits<double>::quiet_NaN());
    const auto slabOf = [&](size_t w) {
        facetphysics::WallSlab slab = surfaceForFacet(scene, wallFacets[w]).wallSlab;
        if (std::isfinite(wallIndoor[w])) slab.indoorK = wallIndoor[w];
        return slab;
    };
    // 建筑分层室内（docs/building-indoor.md）：每层一个空气节点与一个蓄热节点，主机侧每节点求解一次。
    struct IndoorRuntime {
        const SurfaceParameters* p{nullptr};
        std::vector<size_t> walls;             // 本层外墙与屋顶的墙板索引
        double floorArea{0}, wallArea{0}, roofArea{0}, volume{0};
        double airK{0}, massK{0}, groundK{0};
        double maxAirK{-1}, minAirK{1.0e9}, sumAirK{0}, maxTime{0}, maxClosure{0};
        int samples{0};
        bool active{false};
        // 本节点的系数与分项（W 或 W K-1）。
        double airOld{0}, massOld{0}, airCap{0}, massCap{0}, exchange{0}, gWindow{0}, gVent{0}, qSolar{0}, qGain{0},
            qWall0{0}, kWall{0}, slabQ{0}, groundQ{0};
    };
    std::vector<IndoorRuntime> indoor(scene.indoorZones.size());
    // 竖直外墙只有 1 − 窗墙比 的面积按墙体向室内传热；屋顶全部计入。
    const auto facetTilt = [&](uint32_t facet) { return std::abs(scene.vertices[size_t(facet) * 3U].normal[1]); };
    const auto opaqueShare = [&](const IndoorRuntime& zone, uint32_t facet) {
        return facetTilt(facet) < 0.5f ? 1.0 - zone.p->windowRatio : 1.0;
    };
    if (!indoor.empty()) {
        for (size_t z = 0; z < indoor.size(); ++z) indoor[z].p = &scene.materials[scene.indoorZones[z].material];
        uint32_t buried = 0;
        for (size_t w = 0; w < wallFacets.size(); ++w) {
            const uint32_t f = wallFacets[w];
            const uint32_t zoneId = f < scene.facetZone.size() ? scene.facetZone[f] : 0U;
            if (!zoneId) continue;
            if (wallOuterView[w] < 0.002f) { ++buried; continue; }
            const size_t z = zoneId - 1U;
            indoor[z].walls.push_back(w);
            if (facetTilt(f) < 0.5f) { indoor[z].wallArea += facetAreas[f]; continue; }
            const float outwardY = scene.vertices[size_t(f) * 3U].normal[1] * (wallOuter[w] ? -1.0f : 1.0f);
            if (outwardY <= 0) continue;
            indoor[z].roofArea += facetAreas[f];
            // 楼层面积 = 本层及以上所有屋顶的水平投影面积（裙房以上的塔楼面积自然变小）。
            for (int k = 0; k <= scene.indoorZones[z].floor; ++k)
                indoor[z - size_t(k)].floorArea += double(facetAreas[f]) * outwardY;
        }
        ProjectJson::Json list = ProjectJson::Json::array();
        uint32_t inactive = 0;
        for (size_t z = 0; z < indoor.size(); ++z) {
            auto& zone = indoor[z];
            const auto& info = scene.indoorZones[z];
            zone.volume = zone.floorArea * info.height;
            zone.active = zone.floorArea > 1.0 && zone.wallArea > 0;
            if (!zone.active) ++inactive;
            list.push_back({{"building", info.building}, {"floor", info.floor + 1}, {"floors", info.floors},
                {"active", zone.active}, {"base_m", info.base}, {"height_m", info.height}, {"floorArea_m2", zone.floorArea},
                {"wallArea_m2", zone.wallArea}, {"roofArea_m2", zone.roofArea}});
        }
        if (inactive) std::cerr << "Warning: " << inactive << " building floors have no roof above or no exposed wall; "
                                   "they keep the constant indoor temperature" << std::endl;
        runIndex.value["buildingIndoor"] = {{"zones", list}, {"inactiveZones", inactive}, {"buriedWallFacets", buried}};
    }
    runIndex.write();
    // 地面表面（侧）的起始序号：对象面元占前 leafFacetCount×2 个表面，其后为地面；
    // 土壤剖面、土壤历史等数组按 side - firstGroundSide 紧凑存储，各设受晒(0)与阴影(1)两套状态。
    const size_t firstGroundSide = static_cast<size_t>(scene.leafFacetCount) * 2U;
    const size_t groundSides = surfaceCount - firstGroundSide;
    // The soil-facing side of a ground facet (normal pointing down, as in
    // facetvk::applyGroundBoundary) is not an energy-balance surface: it has
    // no fluxes and carries the temperature of the upper side.
    const auto groundDownSide = [&](uint32_t facet) -> uint32_t {
        return scene.vertices[size_t(facet) * 3U].normal[1] >= 0.0f ? 1U : 0U;
    };
    enum class UrbanSurface : uint8_t { Other, Road, Wall, Roof, Canopy };
    std::vector<UrbanSurface> urbanSurfaces;
    std::vector<std::pair<size_t, double>> canyonFaces;
    double canyonRoadArea = 0, canyonSurfaceArea = 0;
    urban::AreaIndices urbanIndices;
    if (urbanCanyon || urbanCanyon.automatic) {
        urbanSurfaces.resize(scene.facetCount());
        std::vector<bool> roofAbove(columns.size());
        // 各柱屋顶离地高度（柱中心处最高的屋顶面），只用于自动推算平均建筑高度。
        std::vector<double> roofHeight(columns.size(), 0.0);
        const auto cell = [&](float v, int axis) {
            return std::clamp(int((v - scene.minimum[axis]) / columnSize), 0,
                              (axis == 0 ? columnsX : columnsZ) - 1);
        };
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
            const auto& material = surfaceForFacet(scene, f);
            // Street trees: the leaves exchange sensible heat with the canyon air.
            if (material.vegetation && !material.photovoltaic) {
                urbanSurfaces[f] = UrbanSurface::Canopy;
                continue;
            }
            if (material.outputComponent != 3 || material.mobileSolid || material.vegetation ||
                material.water || material.photovoltaic) continue;
            const auto* triangle = &scene.vertices[size_t(f) * 3U];
            if (std::abs(triangle[0].normal[1]) < 0.7071f) {
                urbanSurfaces[f] = UrbanSurface::Wall;
                continue;
            }
            urbanSurfaces[f] = UrbanSurface::Roof;
            const auto& a = triangle[0].position;
            const auto& b = triangle[1].position;
            const auto& c = triangle[2].position;
            const auto edge = [](const auto& p, const auto& q, double x, double z) {
                return (double(q[0]) - p[0]) * (z - p[2]) - (double(q[2]) - p[2]) * (x - p[0]);
            };
            for (int row = cell(std::min({a[2], b[2], c[2]}), 2);
                 row <= cell(std::max({a[2], b[2], c[2]}), 2); ++row) {
                for (int col = cell(std::min({a[0], b[0], c[0]}), 0);
                     col <= cell(std::max({a[0], b[0], c[0]}), 0); ++col) {
                    const double x = scene.minimum[0] + (col + 0.5) * columnSize;
                    const double z = scene.minimum[2] + (row + 0.5) * columnSize;
                    const double ab = edge(a, b, x, z), bc = edge(b, c, x, z), ca = edge(c, a, x, z);
                    if ((ab >= 0 && bc >= 0 && ca >= 0) || (ab <= 0 && bc <= 0 && ca <= 0)) {
                        const size_t index = size_t(row) * columnsX + col;
                        roofAbove[index] = true;
                        if (const double sum = ab + bc + ca; sum != 0.0)
                            roofHeight[index] = std::max(roofHeight[index],
                                (bc * a[1] + ca * b[1] + ab * c[1]) / sum - columns[index].ground);
                    }
                }
            }
        }
        for (uint32_t f = 0; f < scene.facetCount(); ++f) {
            const bool ground = f >= scene.leafFacetCount;
            if (ground && !surfaceForFacet(scene, f).water && !roofAbove[facetColumn[f]]) {
                // Open ground is a road; ground sheltered by street trees keeps its soil exchange
                // but takes the canyon air as the sensible-heat reference.
                urbanSurfaces[f] = columns[facetColumn[f]].lai <= 0.01f ? UrbanSurface::Road : UrbanSurface::Canopy;
            }
            const auto role = urbanSurfaces[f];
            if (role == UrbanSurface::Road || role == UrbanSurface::Wall) {
                const double area = facetArea(scene, f);
                canyonFaces.emplace_back(size_t(f) * 2U + (ground ? groundDownSide(f) ^ 1U : 0U), area);
                canyonSurfaceArea += area;
                if (ground) canyonRoadArea += area;
            }
        }
        // 2026-12-08 公式统一（规范 §1.6）：Macdonald 的 λp、λf 由场景几何推出（工程显式给出时用工程值）：
        // λp = 有屋顶覆盖的柱数 / 总柱数；λf = Σ 墙面积·½(|n_x| + |n_z|)·½ / 场景平面积
        // （风向未知取 x、z 两立面平均；每栋建筑迎风、背风两面各计一次，故再乘 ½）。无屋顶时 λp 回退 0.3。
        const double roofColumns = static_cast<double>(std::count(roofAbove.begin(), roofAbove.end(), true));
        double frontal = 0.0;
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
            if (urbanSurfaces[f] != UrbanSurface::Wall) continue;
            const auto& normal = scene.vertices[size_t(f) * 3U].normal;
            frontal += urban::frontalProjection(facetArea(scene, f), normal[0], normal[2]);
        }
        const double planArea = double(columnExtentX) * double(columnExtentZ);
        if (urbanCanyon.automatic) {
            const double meanHeight = roofColumns > 0.0
                ? std::accumulate(roofHeight.begin(), roofHeight.end(), 0.0) / roofColumns : 0.0;
            const char* reason = nullptr;
            urbanCanyon = urban::automaticCanyon(urbanCanyon, meanHeight, roofColumns / double(columns.size()),
                (canyonSurfaceArea - canyonRoadArea) / planArea, referenceHeight, reason);
            if (reason) {
                std::cout << "URBAN_CANYON\tauto\tuniform wind\treason=" << reason << std::endl;
                urbanSurfaces.clear();
                canyonFaces.clear();
                canyonRoadArea = canyonSurfaceArea = 0.0;
            } else {
                std::cout << "URBAN_CANYON\tauto\tbuildingHeight=" << urbanCanyon.buildingHeight
                          << "\tstreetWidth=" << urbanCanyon.streetWidth << std::endl;
            }
        }
        urbanIndices = urban::resolveAreaIndices(urbanCanyon, roofColumns, double(columns.size()), frontal, planArea);
    }
    const auto urbanSurface = [&](uint32_t f) {
        return urbanCanyon ? urbanSurfaces[f] : UrbanSurface::Other;
    };
    std::array<std::vector<facetphysics::SoilProfile>, 2> soilProfiles{
        std::vector<facetphysics::SoilProfile>(groundSides), std::vector<facetphysics::SoilProfile>(groundSides)};
    std::vector<double> soilBottomTemperature(groundSides);
    // Sunlit/shaded slab profiles of the wall facets (index wallIndex[facet]).
    std::array<std::vector<facetphysics::WallProfile>, 2> wallProfiles{
        std::vector<facetphysics::WallProfile>(wallFacets.size()), std::vector<facetphysics::WallProfile>(wallFacets.size())};
    std::vector<double> previousWallHeat(wallFacets.size(), 0.0);

    // Surface temperatures of the preceding nodes, newest first, for the
    // thermal-inertia soil heat flux (SCOPE/VoxelEB soil method 1).
    constexpr size_t kSoilHistory = 8U;
    std::array<std::vector<float>, 2> soilHistory{
        std::vector<float>(surfaceCount * kSoilHistory, 0.0f),
        std::vector<float>(surfaceCount * kSoilHistory, 0.0f)};
    // Older history as soilMemoryModes (ground sides only, both states; zero
    // for the uniform start history). Allocated only for soilInertiaHistory=full.
    bool soilMemoryUsed = false;
    if (soilFullHistory)
        for (uint32_t facet = scene.leafFacetCount; facet < scene.facetCount() && !soilMemoryUsed; ++facet)
            soilMemoryUsed = surfaceForFacet(scene, facet).soilTemperatureMethod == 1;
    std::array<std::vector<double>, 2> soilMemory;
    if (soilMemoryUsed)
        for (auto& memory : soilMemory) memory.assign(groundSides * kSoilMemoryModes, 0.0);
    if (soilMemoryUsed) runIndex.value["soilInertiaHistory"] = "full";
    const auto soilMemoryChange = [&](int state, size_t side, const SoilMemoryModes& modes) {
        if (!soilMemoryUsed || side < firstGroundSide) return 0.0;
        const double* memory = soilMemory[size_t(state)].data() + (side - firstGroundSide) * kSoilMemoryModes;
        double change = 0.0;
        for (size_t j = 0; j < kSoilMemoryModes; ++j) change += modes.weight[j] * memory[j];
        return change;
    };
    // Sunlit part of every side at the preceding node (the area weights of the
    // stored states) and the stored heat of each object facet / method-2 soil
    // side at the end of that node, for the conservation diagnostics.
    std::vector<float> previousSunlitPart;
    std::vector<double> previousObjectHeat(scene.leafFacetCount, 0.0);
    std::vector<double> previousSoilHeat(groundSides, 0.0);
    const auto soilColumnHeat = [&](const SurfaceParameters& soil, const facetphysics::SoilProfile& profile) {
        double heat = 0;
        for (size_t layer = 0; layer < facetphysics::soilLayers; ++layer)
            heat += soil.specificHeat * soil.density *
                (facetphysics::soilEdges[layer + 1] - facetphysics::soilEdges[layer]) * profile[layer];
        return heat;
    };

    // Keep the last committed node available for the final result after a threshold stop.
    RunResult latest;
    latest.backend = useCpuBackend
        ? "CPU raster Facet RT-EB coupled"
        : "Vulkan GPU Facet RT-EB coupled";
    latest.graph = graph;
    std::vector<float> latestTemperature;
    std::array<std::vector<float>, 2> latestStateTemperature;
    std::vector<float> latestNetRadiation;
    std::vector<float> latestSensibleHeat;
    std::vector<float> latestLatentHeat;
    std::vector<float> latestPhotovoltaicPower;
    std::vector<float> latestStorageHeat;
    uint32_t latestCouplingIterations = 0;
    float latestTemperatureDelta = 0.0f;
    float latestEnergyResidual = 0.0f;
    float latestEnergyResidualEquivalent = 0.0f;
    auto runConvergence = stream_engine::EnergyConvergence::Passed;
    uint32_t worstFailingFacets = 0;
    int worstConvergenceNode = startNode;
    int latestNode = startNode - 1;
    std::string latestTime;

    // 逐节点二进制中间结果目录 .facet_steps（与几何和节点记录同序）；
    // 先写 components.bin：每个面元一字节的输出分量编号（地面固定为 1，对象面元取材质 outputComponent）。
    const std::filesystem::path stepDirectory = outputDirectory / ".facet_steps";
    std::filesystem::create_directories(stepDirectory);
    // 传感器成像（2026-12-11，从服务端 JS 迁入引擎）：每个节点在引擎内逐视角渲染（GPU → 失败回退 CPU）并写
    // T=<时间>_VZA=…_f.tif 与 result_statistics_faceteb.csv。配置只读一次；GPU 一旦失败，后续节点都用 CPU。
    // 成像失败只写 warning，节点结果照常提交（健壮优先）。
    {
        std::error_code staleWater;
        std::filesystem::remove(facetWaterOpticsPath(resultFile), staleWater);  // 旧版出图旁路，已不再使用
    }
    std::unique_ptr<facetimage::Settings> imageSettings;
    std::unique_ptr<facetimage::SceneData> imageScene;
    facetimage::State imageState;
    FileIO imageIo;
    std::vector<std::string> imageWarnings;
    std::string imageBackends;
    size_t imageFiles = 0;
    bool imagesDisabled = false;  // 工程 sensor.image = false：不出图，也不需要给服务端留节点文件
    try {
        std::string inputExtension = input.extension().string();
        std::transform(inputExtension.begin(), inputExtension.end(), inputExtension.begin(),
                       [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
        if (inputExtension == ".json") {
            const ProjectJson project = ProjectJson::load(input.string(), "faceteb");
            auto settings = std::make_unique<facetimage::Settings>(
                facetimage::readSettings(project, true, radiativeParameters.wavelengths));
            imagesDisabled = !settings->enabled;
            if (settings->enabled) {
                imageScene = std::make_unique<facetimage::SceneData>(
                    facetImageScene(scene, radiativeParameters, true, project));
                imageSettings = std::move(settings);
            }
        }
    } catch (const std::exception& error) {
        imageWarnings.push_back("sensor images are disabled: " + jsonUtf8(error.what()));  // A1-1：转 UTF-8 后进 JSON
        std::cerr << "faceteb: warning: " << imageWarnings.back() << '\n';
    }
    // Shared classification, in exactly the same order as geometry and node records.
    {
        std::ofstream components(stepDirectory / "components.bin", std::ios::binary | std::ios::trunc);
        for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
            const uint8_t component = facet >= scene.leafFacetCount ? 1 : surfaceForFacet(scene, facet).outputComponent;
            components.write(reinterpret_cast<const char*>(&component), sizeof(component));
        }
        components.close();
        if (!components) throw std::runtime_error("FacetEB cannot write component identities");
    }
    if (saveProcess) {
        std::filesystem::create_directories(outputDirectory / "process");
    }

    // 光伏汇总 CSV：逐节点记录光伏面元的面积、温度、入射/吸收/发电功率等，并累计发电量（kWh）。
    std::ofstream pvSummary(outputDirectory/"photovoltaic_summary.csv");
    pvSummary << "node,time,area_m2,temperature_C,incident_W,absorbed_W,electric_W,net_longwave_W,sensible_W,storage_W,max_residual_W_m2,energy_kWh\n";
    double pvEnergyKwh=0;
    runIndex.value["products"].push_back("photovoltaic_summary.csv");
    runIndex.value["products"].push_back(".facet_steps/components.bin");
    const char* stepSyncEnvironment = stream_engine::environment("STREAM_ENGINE_FACET_STEP_SYNC");
    const bool synchronizeStepOutput = stepSyncEnvironment &&
        std::string(stepSyncEnvironment) == "1";
    if (synchronizeStepOutput) {
        // Geometry is shared by all nodes and is available before the first
        // image/process preview. The final summary replaces this file later.
        std::ofstream geometry(resultFile, std::ios::binary | std::ios::trunc);
        geometry << std::setprecision(9)
                 << "{\n  \"backend\": \"" << latest.backend << "\",\n"
                 << "  \"componentFile\": \".facet_steps/components.bin\",\n"
                 << "  \"facetCount\": " << scene.facetCount() << ",\n"
                 << "  \"leafFacetCount\": " << scene.leafFacetCount << ",\n"
                 << "  \"vertexPositions\": [";
        for (size_t index = 0; index < scene.vertices.size(); ++index) {
            if (index) geometry << ',';
            const auto& vertex = scene.vertices[index];
            geometry << vertex.position[0] << ',' << vertex.position[1]
                     << ',' << vertex.position[2];
        }
        geometry << "],\n  \"wavelengths\": [";
        // Actual engine band list and per-side node-record width
        // (energy_T=*.bin: 11 scalars + lit/shaded per band).
        for (size_t band = 0; band < radiativeParameters.wavelengths.size(); ++band) {
            if (band) geometry << ',';
            geometry << radiativeParameters.wavelengths[band];
        }
        geometry << "],\n  \"stepRecordFloats\": "
                 << (11U + 2U * radiativeParameters.wavelengths.size()) << "\n}\n";
        geometry.close();
        if (!geometry) throw std::runtime_error("FacetEB cannot write shared geometry");
    }
    // Ship waterline contact: the water temperature is the area-mean temperature
    // of the scene water facets at the start of each node; a material
    // waterTemperature overrides it; without scene water the first-node air.
    const auto sceneWaterTemperature = [&]() {
        double sum = 0, area = 0;
        for (uint32_t f = 0; f < scene.leafFacetCount; ++f) {
            const auto& s = surfaceForFacet(scene, f);
            if (!s.water || s.vegetation) continue;
            sum += facetAreas[f] * temperature[size_t(f) * 2U];
            area += facetAreas[f];
        }
        return area > 0 ? static_cast<float>(sum / area) : -1.0f;
    };
    const float shipFirstAirK = meteorology.empty() ? 293.15f
        : std::clamp(meteorology[size_t(startNode)].airTemperature + 273.15f, 220.0f, 340.0f);
    const auto shipWaterK = [&](const SurfaceParameters& s, float sceneWaterK) {
        return s.waterK >= 0 ? s.waterK : sceneWaterK >= 0 ? sceneWaterK : shipFirstAirK;
    };
    // Submerged facets with waterShielding receive no sun or sky radiation on
    // their wetted part: the net radiation is scaled by 1 - wetted fraction.
    const auto shieldFraction = [&](uint32_t facet) {
        if (wetFraction.empty() || facet >= scene.leafFacetCount || !surfaceForFacet(scene, facet).waterShield) return 1.0f;
        return 1.0f - wetFraction[facet];
    };
    // Hull-to-water heat of the preceding node (W m-2 of scene water area) that
    // warms the water facets of the next node (Ship waterFeedback).
    float waterFeedbackSource = 0.0f;
    // 步骤 8：逐时间节点主循环 [startNode, endNode)。每个节点先更新太阳位置并计算受晒比例，
    // 首节点初始化各表面温度，再处理受晒/阴影状态间的热历史转移等（其后部分见下）。
    // 节点步长 dTime 优先取 nodeTimeStepsSeconds 的变步长；集总热质量累计经过的秒数。
    const auto totalBegin = Clock::now();
    double lumpedElapsedSeconds=0;
    // 节点级隔离（2026-12-05）：某个节点出错（或服务端回复 FACET_ERROR / 关闭握手）时不再整轮直接退出，
    // 而是记下原因、停止后续节点，并照常用最后一个已提交节点（latest*）写出汇总结果与运行索引，退出码 1。
    // 没有任何已提交节点时仍按原样失败。可选的敏感度产品失败只记在 sensitivityFailures 里。
    std::string nodeLoopError;
    int failedNode = -1;
    ProjectJson::Json sensitivityFailures = ProjectJson::Json::array();
    // A1-5（2026-12-14）：已用过的时间标签。timeToken 只精确到分钟，子分钟步长或气象时间重复时
    // energy_T=<token>.bin 等节点产品会互相覆盖；重复时追加 "_n<节点号>"（首次出现的格式不变）。
    std::unordered_set<std::string> usedTimeTokens;
    // A2-3（2026-12-14）：CPU 能量平衡中叶片叶温/气孔求根抛异常的次数（面元×状态×求值，原子累加，
    // 并行区内捕获）与本节点出过错的叶片面元标记（每个面元只由处理它的那个工作线程写，无竞争）。
    std::atomic<std::uint64_t> leafSolveFailures{0};
    std::uint64_t leafSolveFailuresReported = 0;   // 已在前面节点汇总过的次数
    std::uint64_t leafSolveFailedFacetTotal = 0;   // 各节点失败面元数之和（运行摘要）
    std::vector<std::uint8_t> leafSolveFailedFacet(scene.facetCount(), std::uint8_t{0});
    const auto runNode = [&](int node) {
        activeNode = node;
        const auto nodeBegin = Clock::now();
        auto shortwaveDone = nodeBegin;
        auto couplingDone = nodeBegin;
        const float dTime=nodeTimeSteps.empty()?std::max(1.0f,xmlFloat(xml,"dTime",1800.0f)):nodeTimeSteps[size_t(node)];
        const double lumpedPreviousSeconds=lumpedElapsedSeconds;
        lumpedElapsedSeconds+=dTime;
        std::vector<double> previousLumpedK;
        for(const auto& b:lumpedBodies)previousLumpedK.push_back(b.temperatureK);
        const MeteoStep& meteo = meteorology[static_cast<size_t>(node)];
        updateSolarPosition(meteo);
        std::string token = timeToken(meteo.julianTime);
        // A1-5：标签与前面节点重复（子分钟步长或气象时间重复）时追加节点号，避免节点产品互相覆盖、products 重名。
        if (!usedTimeTokens.insert(token).second) {
            const std::string repeated = token;
            token += "_n" + std::to_string(node);
            usedTimeTokens.insert(token);
            std::cerr << "faceteb: warning: node " << node << " time label " << repeated
                      << " repeats an earlier node (sub-minute step or repeated meteorology time); its products use "
                      << token << '\n';
        }
        {
        // All per-node output/solver scratch arrays die before image export.
        std::vector<float> sunlit = computeSunlit();
        if (!useCpuBackend) {
            const auto& activeGraph = model.lastVisibilityGraph();
            if (graph.visibilityBackend != activeGraph.visibilityBackend || graph.graphBuild != activeGraph.graphBuild) {
                auto& history = runIndex.value["visibilityHistory"];
                if (history.is_null())
                    history = ProjectJson::Json::array({{{"node", nullptr}, {"visibility", graph.visibilityBackend}, {"graphBuild", graph.graphBuild}}});
                history.push_back({{"node", node}, {"visibility", activeGraph.visibilityBackend}, {"graphBuild", activeGraph.graphBuild}});
                runIndex.value["execution"]["visibility"] = activeGraph.visibilityBackend;
                runIndex.value["execution"]["graphBuild"] = activeGraph.graphBuild;
            }
            graph = activeGraph;
            runIndex.value["quality"] = facetVisibilityQuality(graph);
            // 受光计算可能因光栅溢出而重建可见性图；其附带的能量资源不一定能再次分配。
            if (gpuEnergy && !model.supportsGpuEnergy()) {
                gpuEnergy = false;
                backendFallback = "GPU energy unavailable after visibility rebuild at node " + std::to_string(node) +
                                  "; keeping GPU radiation with CPU energy";
                std::cerr << "faceteb: warning: " << backendFallback << '\n';
                runIndex.value["backendHistory"].push_back({{"node", node}, {"stage", "visibility"},
                    {"reason", backendFallback}, {"before", runIndex.value["execution"]}});
                reportBackend();
                runIndex.writeOrWarn();
            }
        }

        if (node == startNode) {
            // FacetEB temperatures are solved states.  XML thermal-material
            // temperatures are inputs only for the RT modes, so use the
            // current air temperature solely as the EB solver's neutral seed.
            const float initialTemperature = std::clamp(
                meteo.airTemperature + 273.15f, 220.0f, 340.0f);
            std::fill(
                temperature.begin(), temperature.end(), initialTemperature);
            if (hasInitialSoilTemperature) {
                std::fill(temperature.begin() + static_cast<size_t>(scene.leafFacetCount) * 2U,
                          temperature.end(), configuredSoilTemperature);
            }
            // Water bodies with an explicit start temperature (material
            // initialTemperatureMode): the mean air temperature of the first
            // 24 h from the start node, or a fixed value.
            double dailyAirSum = 0;
            int dailyAirNodes = 0;
            for (size_t n = static_cast<size_t>(startNode); n < meteorology.size() &&
                 meteorology[n].julianTime < meteorology[static_cast<size_t>(startNode)].julianTime + 1.0f - 1e-4f; ++n) {
                dailyAirSum += meteorology[n].airTemperature;
                ++dailyAirNodes;
            }
            const float dailyMeanAirK = std::clamp(static_cast<float>(dailyAirSum / std::max(1, dailyAirNodes)) + 273.15f, 220.0f, 340.0f);
            for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
                const auto& surface = surfaceForFacet(scene, facet);
                if (!surface.water || surface.waterInitialMode == 0) continue;
                const float start = surface.waterInitialMode == 1 ? dailyMeanAirK : surface.waterInitialK;
                temperature[size_t(facet) * 2U] = temperature[size_t(facet) * 2U + 1U] = start;
            }
            // Submerged hull facets start at the water temperature.
            if (!submergedFacet.empty()) {
                const float startWaterK = sceneWaterTemperature();
                for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet)
                    if (submergedFacet[facet]) {
                        const float waterK = shipWaterK(surfaceForFacet(scene, facet), startWaterK);
                        const float wet = wetFraction[facet];
                        const float start = wet >= 1.0f ? waterK
                            : wet * waterK + (1.0f - wet) * temperature[size_t(facet) * 2U];
                        temperature[size_t(facet) * 2U] = temperature[size_t(facet) * 2U + 1U] = start;
                    }
            }
            stateTemperature = {temperature, temperature};
        }
        const float nodeWaterK = submergedFacet.empty() ? -1.0f : sceneWaterTemperature();
        // Illuminated part of each side. A thin object facet has one sunlit
        // part shared by both faces (sunlit when either face is), as in FacetRT.
        std::vector<float> sunlitPart(surfaceCount);
        for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
            const size_t side0 = static_cast<size_t>(facet) * 2U;
            if (facet < scene.leafFacetCount) {
                const float part = std::clamp(sunlit[side0] + sunlit[side0 + 1U], 0.0f, 1.0f);
                sunlitPart[side0] = sunlitPart[side0 + 1U] = part;
            } else {
                sunlitPart[side0] = std::clamp(sunlit[side0], 0.0f, 1.0f);
                sunlitPart[side0 + 1U] = std::clamp(sunlit[side0 + 1U], 0.0f, 1.0f);
                // The soil-facing side mirrors the upper side's states, so it
                // also takes its sunlit part (same mean temperature on output).
                const size_t down = side0 + groundDownSide(facet);
                sunlitPart[down] = sunlitPart[down ^ 1U];
            }
        }
        // Conservative sunlit/shaded transfer before the stored states become
        // this node's previous states. Every stored quantity of a side (skin
        // temperature, method-1 surface history, method-2 profile) moves with
        // the same area weights, so sum(p*C*T) is that of the preceding node.
        // A side whose sunlit part is unchanged is not touched (bitwise).
        size_t historyChangedSides = 0;
        double legacyObjectJump = 0, legacyObjectJumpAbs = 0, legacySoilJump = 0, legacySoilJumpAbs = 0;
        double historyMaximumGap = 0;
        if (node != startNode && previousSunlitPart.size() == surfaceCount) {
            const bool legacy = thermalHistoryMode == "legacy";
            const bool mixed = thermalHistoryMode == "mixed";
            for (size_t side = 0; side < surfaceCount; ++side) {
                const double pOld = std::clamp(static_cast<double>(previousSunlitPart[side]), 0.0, 1.0);
                const double pNew = std::clamp(static_cast<double>(sunlitPart[side]), 0.0, 1.0);
                const facetphysics::SunlitStateTransfer transfer =
                    facetphysics::sunlitStateTransfer(previousSunlitPart[side], sunlitPart[side]);
                if (transfer.target < 0 && !mixed) continue;
                const uint32_t facet = static_cast<uint32_t>(side / 2U);
                const bool groundSide = side >= firstGroundSide;
                if (groundSide && side % 2U == groundDownSide(facet)) continue;
                const auto& surface = surfaceForFacet(scene, facet);
                const bool profileSide = groundSide && surface.soilTemperatureMethod == 2;
                // A wall facet stores its slab profile once (side 0).
                const int32_t wallSide = !groundSide && side % 2U == 0U ? wallIndex[facet] : -1;
                if (transfer.target >= 0) {
                    ++historyChangedSides;
                    historyMaximumGap = std::max(historyMaximumGap,
                        std::abs(static_cast<double>(stateTemperature[0][side]) - stateTemperature[1][side]));
                    // Object facets store one heat content per facet (side 0).
                    double gap = 0, area = facetAreas[facet];
                    if (wallSide >= 0)
                        gap = surface.wallSlab.heat(wallProfiles[0][size_t(wallSide)]) -
                            surface.wallSlab.heat(wallProfiles[1][size_t(wallSide)]);
                    else if (!groundSide && side % 2U == 0U)
                        gap = std::max(0.0f, surface.heatCapacityPerArea) *
                            (static_cast<double>(stateTemperature[0][side]) - stateTemperature[1][side]);
                    else if (profileSide)
                        gap = soilColumnHeat(surface, soilProfiles[0][side - firstGroundSide]) -
                            soilColumnHeat(surface, soilProfiles[1][side - firstGroundSide]);
                    const double jump = (pNew - pOld) * gap * area;
                    (groundSide ? legacySoilJump : legacyObjectJump) += jump;
                    (groundSide ? legacySoilJumpAbs : legacyObjectJumpAbs) += std::abs(jump);
                }
                if (legacy) continue;
                const auto move = [&](auto& sunlitValue, auto& shadedValue) {
                    if (mixed) {
                        using V = std::decay_t<decltype(sunlitValue)>;
                        const V mean = static_cast<V>(pOld * static_cast<double>(sunlitValue) +
                            (1.0 - pOld) * static_cast<double>(shadedValue));
                        sunlitValue = shadedValue = mean;
                    } else {
                        facetphysics::applySunlitStateTransfer(transfer, sunlitValue, shadedValue);
                    }
                };
                move(stateTemperature[0][side], stateTemperature[1][side]);
                float* sunlitHistory = soilHistory[0].data() + side * kSoilHistory;
                float* shadedHistory = soilHistory[1].data() + side * kSoilHistory;
                for (size_t k = 0; k < kSoilHistory; ++k) move(sunlitHistory[k], shadedHistory[k]);
                if (soilMemoryUsed && groundSide) {
                    double* sunlitMemory = soilMemory[0].data() + (side - firstGroundSide) * kSoilMemoryModes;
                    double* shadedMemory = soilMemory[1].data() + (side - firstGroundSide) * kSoilMemoryModes;
                    for (size_t j = 0; j < kSoilMemoryModes; ++j) move(sunlitMemory[j], shadedMemory[j]);
                }
                if (profileSide) {
                    const size_t g = side - firstGroundSide;
                    for (size_t layer = 0; layer < facetphysics::soilLayers; ++layer)
                        move(soilProfiles[0][g][layer], soilProfiles[1][g][layer]);
                }
                if (wallSide >= 0)
                    for (size_t cell = 0; cell < surface.wallSlab.cells(); ++cell)
                        move(wallProfiles[0][size_t(wallSide)][cell], wallProfiles[1][size_t(wallSide)][cell]);
            }
        }
        // 步骤 9：保存转移后的上一节点状态温度，并滚动土壤表面温度历史 soilHistory（最新在前，
        // 共 kSoilHistory = 8 个节点）：首节点用初始温度填满；之后整体后移一位并写入最新值。
        // 土壤惯性历史为 full 时，被挤出显式求和的最老增量（history[6] - history[7]）进入指数模态 memory，
        // 每节点按 decay 衰减。
        const std::array<std::vector<float>, 2> previousStateTemperature = stateTemperature;
        const SoilMemoryModes soilModes = soilMemoryModes(dTime, kSoilHistory);
        for (int state = 0; state < 2; ++state) {
            for (size_t side = 0; side < surfaceCount; ++side) {
                float* history = soilHistory[state].data() + side * kSoilHistory;
                if (node == startNode) {
                    std::fill(history, history + kSoilHistory, previousStateTemperature[state][side]);
                } else {
                    // The change between the two oldest stored nodes leaves the
                    // explicit sum and enters the exponential modes.
                    if (soilMemoryUsed && side >= firstGroundSide) {
                        double* memory = soilMemory[size_t(state)].data() + (side - firstGroundSide) * kSoilMemoryModes;
                        const double leaving = static_cast<double>(history[kSoilHistory - 2U]) - history[kSoilHistory - 1U];
                        for (size_t j = 0; j < kSoilMemoryModes; ++j)
                            memory[j] = soilModes.decay[j] * memory[j] + leaving;
                    }
                    std::copy_backward(history, history + kSoilHistory - 1U, history + kSoilHistory);
                    history[0] = previousStateTemperature[state][side];
                }
            }
        }

        // 步骤 10：土壤方法 2（多层剖面）：首节点用上一状态表面温度均匀初始化剖面与底边界温度；
        // 每节点按剖面、底边界温度、热导率、体积热容（比热×密度）和 dTime 求各状态的土壤响应 soilResponse，
        // 供后面的表面能量平衡使用。
        using SoilResponses = std::array<std::vector<facetphysics::SoilResponse>, 2>;
        SoilResponses soilResponses{
            std::vector<facetphysics::SoilResponse>(groundSides), std::vector<facetphysics::SoilResponse>(groundSides)};
        for (size_t g = 0; g < groundSides; ++g) {
            const size_t side = firstGroundSide + g;
            const auto& soil = surfaceForFacet(scene, static_cast<uint32_t>(side / 2));
            if (soil.soilTemperatureMethod != 2) continue;
            if (node == startNode) {
                soilBottomTemperature[g] = previousStateTemperature[0][side];
                // 2026-12-09 方法选项（决定 #7）：fixedTemperature 时底温 = 材质 soilSet Tsoil（K，175–380 K 有效），
                // 否则（缺失/非法）回退起始地表状态温度（c9dd762 原 Dirichlet 底温）并在运行结束时警告。
                if (soilBottomFixed) {
                    if (soil.deepSoilTemperatureK >= facetphysics::surfaceTemperatureMinK &&
                        soil.deepSoilTemperatureK <= facetphysics::surfaceTemperatureMaxK)
                        soilBottomTemperature[g] = soil.deepSoilTemperatureK;
                    else
                        ++soilBottomFallbackSides;
                }
            }
            for (int state = 0; state < 2; ++state) {
                if (node == startNode) {
                    if (initialSoilProfile) soilProfiles[state][g] = *initialSoilProfile;
                    else soilProfiles[state][g].fill(previousStateTemperature[state][side]);
                }
                soilResponses[state][g] = facetphysics::soilResponse(soilProfiles[state][g], soilBottomTemperature[g],
                    soil.thermalConductivity, soil.specificHeat * soil.density, dTime, soilBottomFixed);
            }
        }
        // 车辆实例的舱内温度初始化（先于下面的墙板响应）：首节点把舱内空气与内饰温度设为室外气温
        // （220–340 K 限幅）；有部件模型时各内部节点与机舱同取气温，engineWarm 时发动机块起始为
        // engineWarmC（°C 转 K），机舱空气取气温与块温之间 30% 处。
        // 各墙板的室内侧温度 wallIndoor 取舱内空气（或部件模型的边界温度），机罩墙板取机舱空气温度。
        // 下面一段注释对应其后的墙板响应循环。
        // Wall slabs: start from steady conduction between the seed surface
        // temperature and the indoor air; eliminate the interior once per node.
        for (auto& v : vehicles) {
            if (v.walls.empty()) continue;
            if (node == startNode) {
                v.airK = v.interiorK = std::clamp(meteo.airTemperature + 273.15f, 220.0f, 340.0f);
                if (v.parts) {
                    // Interiors start at the outdoor air; a warm engine (engineWarm) starts hot with a bay between.
                    const auto& b = *v.body;
                    v.intK.fill(v.airK);
                    v.boundaryK = v.airK;
                    v.blockK = v.bayK = v.airK;
                    if (b.engineMulti && b.engineWarm) {
                        v.blockK = std::max(v.airK, b.engineWarmC + 273.15);
                        v.bayK = v.airK + 0.3 * (v.blockK - v.airK);
                    }
                }
            }
            for (size_t w : v.walls) wallIndoor[w] = v.parts ? v.boundaryK : v.airK;
            for (size_t w : v.hoodWalls) wallIndoor[w] = v.bayK;
        }
        // 分层室内初值：空气、蓄热体与地下温度取起始 24 h 的平均气温。
        if (!indoor.empty() && node == startNode) {
            double sum = 0;
            int count = 0;
            for (size_t n = static_cast<size_t>(startNode); n < meteorology.size() &&
                 meteorology[n].julianTime < meteorology[static_cast<size_t>(startNode)].julianTime + 1.0f - 1e-4f; ++n) {
                sum += meteorology[n].airTemperature;
                ++count;
            }
            const double start = std::clamp((count ? sum / count : double(meteo.airTemperature)) + 273.15, 220.0, 340.0);
            for (auto& zone : indoor) {
                zone.airK = zone.massK = zone.groundK = start;
                if (std::isfinite(zone.p->indoorGroundC)) zone.groundK = zone.p->indoorGroundC + 273.15;
                if (zone.active) for (size_t w : zone.walls) wallIndoor[w] = start;
            }
        }
        // 对每个墙/屋顶面元及受晒、阴影两个状态求墙板响应 wallResponse（含内热源 internalHeat）；
        // 首节点先以种子表面温度对应的稳态剖面初始化，并记录初始储热 previousWallHeat。
        std::array<std::vector<facetphysics::WallResponse>, 2> wallResponses{
            std::vector<facetphysics::WallResponse>(wallFacets.size()), std::vector<facetphysics::WallResponse>(wallFacets.size())};
        for (size_t w = 0; w < wallFacets.size(); ++w) {
            const auto slab = slabOf(w);
            const size_t side0 = size_t(wallFacets[w]) * 2U;
            for (int state = 0; state < 2; ++state) {
                if (node == startNode) {
                    wallProfiles[state][w] = slab.steadyProfile(previousStateTemperature[state][side0]);
                    if (state == 0) previousWallHeat[w] = slab.heat(wallProfiles[0][w]);
                }
                wallResponses[state][w] = facetphysics::wallResponse(wallProfiles[state][w], slab, dTime,
                    internalHeat.empty() ? 0.0 : double(internalHeat[wallFacets[w]]));
            }
        }

        // 步骤 11：本节点短波输入。totalShortwave 为水平面入射总短波（W m-2，负值截为 0）；
        // shortwave_split 按 diffuseFractionMode（fixed / erbs）及可选实测直射/散射，
        // 给出直射比例 directFraction（erbs 模式还给出晴空指数 kt）。
        const float totalShortwave = std::max(0.0f, meteo.shortwave);
        const float cosineSolarZenith =
            std::max(0.0f, sunDirection(scene).y);
        // Direct/diffuse split of this node's Rin (light.diffuseFractionMode).
        const shortwave_split::Split shortwaveSplit = shortwave_split::split(
            diffuseFractionMode, directShortwaveFraction, meteo.shortwave,
            static_cast<float>(std::acos(std::clamp(sunDirection(scene).y, -1.0f, 1.0f)) * 180.0 / kPi),
            static_cast<int>(std::floor(meteo.julianTime)), meteo.measuredDirect, meteo.measuredDiffuse);
        // erbs 模式：用直射比例为 1 / 0 的两条单位谱形状，按本节点直射比例重新缩放；
        // fixed 模式直接使用配置好的光谱。随后在 stdout 输出一行 SHORTWAVE_SPLIT 记录本节点划分结果。
        ShortwaveSpectrum nodeShortwaveSpectrum;
        if (diffuseFractionMode == shortwave_split::kModeErbs) {
            nodeShortwaveSpectrum.direct = unitDirectSpectrum.direct;
            nodeShortwaveSpectrum.diffuse = unitDiffuseSpectrum.diffuse;
            for (float& value : nodeShortwaveSpectrum.direct) value *= shortwaveSplit.directFraction;
            for (float& value : nodeShortwaveSpectrum.diffuse) value *= 1.0f - shortwaveSplit.directFraction;
        }
        const ShortwaveSpectrum& shortwaveSpectrum =
            diffuseFractionMode == shortwave_split::kModeErbs ? nodeShortwaveSpectrum
                                                              : configuredShortwaveSpectrum;
        std::cout << "SHORTWAVE_SPLIT\tnode=" << node
                  << "\tmode=" << (diffuseFractionMode == shortwave_split::kModeErbs ? "erbs" : "fixed")
                  << "\tsource=" << shortwaveSplit.source
                  << "\trin=" << meteo.shortwave
                  << "\tkt=" << shortwaveSplit.clearnessIndex
                  << "\tdirectFraction=" << shortwaveSplit.directFraction << std::endl;
        // 以下为本节点的短波累加器（均按面元“侧”索引，surfaceCount = 2 × 面元数）。
        // absorbed*：吸收的短波（W m-2，宽波段累加）；incident*：入射；*Direct：其中的直射分量；
        // *Par*：400–700 nm 光合有效辐射的光子通量（umol m-2 s-1）；transmitted：透过车窗的短波。
        std::vector<float> absorbedShortwave(surfaceCount, 0.0f);
        // Direct-beam parts of the side-mean fluxes; a sunlit point receives
        // them divided by the side's sunlit part, a shaded point none.
        std::vector<float> absorbedDirect(surfaceCount, 0.0f);
        std::vector<float> incidentDirect(surfaceCount, 0.0f);
        std::vector<float> absorbedParDirect(surfaceCount, 0.0f);
        std::vector<float> incidentShortwave(surfaceCount,0), photovoltaicPower(surfaceCount,0), photovoltaicSlope(surfaceCount,0);
        // Shortwave transmitted through the vehicle glass (W m-2 per side).
        std::vector<float> transmittedShortwave(vehicles.empty() ? 0U : surfaceCount, 0.0f);
        facetvk::SolveResult shortwaveSolution;
        shortwaveSolution.radiosity.assign(surfaceCount, 0.0f);
        facetvk::SolveResult diffuseSolution;
        diffuseSolution.radiosity.assign(surfaceCount, 0.0f);

        // 步骤 A：分窗口短波求解。把 1 nm 光谱样本按 spectralAccelerationWidth 分成若干窗口，
        // 每个窗口用窗口平均光学量求一次辐射度，再把各窗口的吸收/入射累加成宽波段结果。
        // 窗口总能量守恒：总短波 = 直射（折算为法向）+ 漫射，被丢弃的水平直射并入漫射。
        // FacetEB uses the same shortwave acceleration definition as VoxelEB:
        // integrate direct and diffuse irradiance inside each configured
        // wavelength window, solve once with the window-centre optics, then
        // accumulate all windows into the broadband absorbed shortwave flux.
        const size_t shortwaveSampleCount = shortwaveSpectrum.sampleCount();
        const float directSpectrumIntegral = shortwaveSampleCount >= 2U
            ? shortwaveSpectrum.integrate(
                shortwaveSpectrum.direct, 0U, shortwaveSampleCount - 1U)
            : 0.0f;
        const float directNormalFactor = directHorizontalToNormal(
            totalShortwave, directSpectrumIntegral, cosineSolarZenith);
        // Horizontal direct dropped by the conversion (sun below cos 1e-4 or
        // the beam cap) is added to the sky diffuse: total shortwave is conserved.
        const float lostDirectFraction = 1.0f -
            directHorizontalKeptFraction(directNormalFactor, cosineSolarZenith);
        std::vector<float> absorbedParPhotons(surfaceCount, 0.0f);
        std::vector<float> incidentParPhotons(surfaceCount, 0.0f);
        const auto solveNodeShortwave = [&] {
            if (!(totalShortwave > 0.0f && shortwaveSampleCount >= 2U)) return;
            // Samples are 1 nm from 400 nm; index 300 (700 nm) closes the PAR range.
            constexpr size_t parLastSample = 300U;
            std::vector<float> spectralWeight(shortwaveSampleCount);
            std::vector<float> wavelengthNm(shortwaveSampleCount);
            for (size_t sample = 0; sample < shortwaveSampleCount; ++sample) {
                spectralWeight[sample] = shortwaveSpectrum.direct[sample] +
                    shortwaveSpectrum.diffuse[sample];
                wavelengthNm[sample] = 400.0f + static_cast<float>(sample);
            }
            for (size_t firstSample = 0U, lastSample = 0U;
                 firstSample + 1U < shortwaveSampleCount;
                 firstSample = lastSample) {
                lastSample = std::min(
                    firstSample + spectralAccelerationWidth,
                    shortwaveSampleCount - 1U);
                // 窗口在 700 nm（parLastSample）处截断，保证每个窗口要么完全在 PAR 内、要么完全在外。
                if (firstSample < parLastSample) lastSample = std::min(lastSample, parLastSample);
                const bool parWindow = lastSample <= parLastSample;
                const float directFraction = shortwaveSpectrum.integrate(
                    shortwaveSpectrum.direct, firstSample, lastSample);
                const float diffuseFraction = shortwaveSpectrum.integrate(
                    shortwaveSpectrum.diffuse, firstSample, lastSample);
                // 该窗口光谱权重几乎为 0（例如光谱表末端），跳过以省去一次无意义的求解。
                if (directFraction + diffuseFraction <= 1.0e-10f) {
                    continue;
                }
                // 窗口的法向直射与水平漫射辐照（W m-2）：直射按光谱份额分配并换算到垂直光线的平面；
                // 漫射 = 天空散射份额 + 换算时丢弃的直射份额，使窗口总量与 Rin 一致。
                const float windowDirectNormal =
                    totalShortwave * directFraction * directNormalFactor;
                const float windowDiffuse =
                    totalShortwave * (diffuseFraction + directFraction * lostDirectFraction);
                const std::vector<facetvk::SurfaceOptics> windowOptics =
                    makeEnergyShortwaveOptics(
                        scene, sunlit, windowDirectNormal, windowDiffuse, firstSample,
                        lastSample, spectralWeight);
                // Photon conversion at the irradiance-weighted window wavelength.
                const float windowWavelength = windowBandValue(
                    wavelengthNm, firstSample, lastSample, spectralWeight,
                    400.0f + static_cast<float>(firstSample + lastSample) / 2.0f);
                // 求解本窗口含直射的辐射度，再换算为各侧入射辐照度 windowIncident（W m-2）。
                const facetvk::SolveResult windowSolution = solveShortwaveWindow(
                    windowOptics, windowDiffuse, windowDirectNormal + windowDiffuse);
                const std::vector<float> windowIncident =
                    incidentRadiation(
                        windowSolution, windowOptics, windowDiffuse);
                // The direct-free solve only feeds lightEnhancement, which is
                // reported for the final node; skip it on every other node.
                facetvk::SolveResult windowDiffuseSolution;
                if (node == endNode - 1) {
                    windowDiffuseSolution = solveShortwaveWindow(
                        withoutDirectLight(windowOptics), windowDiffuse,
                        windowDirectNormal + windowDiffuse);
                } else {
                    windowDiffuseSolution.radiosity.assign(surfaceCount, 0.0f);
                }
                for (size_t side = 0; side < surfaceCount; ++side) {
                    // 逐侧累加：吸收率 = 1 - ρ - τ（限幅 [0,1]），吸收 = 吸收率 × 入射；直射分量单独累计，
                    // 供后续对“受光点”按受光比例放大；PAR 窗口再把 W m-2 换算为光子通量。
                    const float absorptance = std::clamp(
                        1.0f - windowOptics[side].reflectance -
                            windowOptics[side].transmittance,
                        0.0f, 1.0f);
                    incidentShortwave[side] += windowIncident[side];
                    if (!transmittedShortwave.empty())
                        transmittedShortwave[side] += windowOptics[side].transmittance * windowIncident[side];
                    absorbedShortwave[side] +=
                        absorptance * windowIncident[side];
                    const float windowDirect = windowOptics[side].directIrradiance;
                    incidentDirect[side] += windowDirect;
                    absorbedDirect[side] += absorptance * windowDirect;
                    if (parWindow) {
                        // W m-2 * wavelength_nm / (N_A h c) -> umol photons m-2 s-1
                        incidentParPhotons[side] += windowIncident[side] *
                            windowWavelength / kPhotonDivisor;
                        absorbedParPhotons[side] += absorptance * windowIncident[side] *
                            windowWavelength / kPhotonDivisor;
                        absorbedParDirect[side] += absorptance * windowDirect *
                            windowWavelength / kPhotonDivisor;
                    }
                    shortwaveSolution.radiosity[side] +=
                        windowSolution.radiosity[side];
                    diffuseSolution.radiosity[side] +=
                        windowDiffuseSolution.radiosity[side];
                }
                shortwaveSolution.iterations = std::max(
                    shortwaveSolution.iterations,
                    windowSolution.iterations);
                shortwaveSolution.maxDelta = std::max(
                    shortwaveSolution.maxDelta,
                    windowSolution.maxDelta);
                diffuseSolution.iterations = std::max(
                    diffuseSolution.iterations,
                    windowDiffuseSolution.iterations);
                diffuseSolution.maxDelta = std::max(
                    diffuseSolution.maxDelta,
                    windowDiffuseSolution.maxDelta);
            }
        };

        // 步骤 B：节点气象量。气温限幅在 [220, 340] K；气压（hPa）下限 100；空气密度用湿空气（虚温）
        // ρ = p(1 − 0.378 e/p)/(287.05·T)。
        // 2026-12-08 公式统一（规范 §1.11）：长波下行缺测（<=0）时不再用固定 250 K 天空温度（σ·250⁴ ≈ 221 W m-2），
        // 改为晴空回退：有水汽压时 Prata 1996，否则 Swinbank（共用库 clearSkyLongwave）。工程的 skyTemperature
        // 只用于无气象的 FacetRT 模式（L↓ = σT_sky⁴）。
        // 2026-12-08 公式统一（规范 §1.7）：删除物体经验换热系数 5.8 + 4.1√U，改为 DOE-2（见 objectExchange）。
        namespace ue = stream::unified;
        (void)skyTemperature;
        const float airTemperature =
            std::clamp(meteo.airTemperature + 273.15f, 220.0f, 340.0f);
        // 2026-12-09 方法选项（决定 #4）：回退式按 control.longwaveFallback（prata | brutsaert | swinbank；none 读取时已换成
        // prata 并警告）；无湿度时退到 Swinbank 并警告。
        const auto filledLongwave = ue::clearSkyLongwave(longwaveFallbackOption,
            meteo.vaporPressureMissing ? -1.0f : meteo.vaporPressure, airTemperature);
        const float skyLongwave = meteo.longwave > 0.0f
            ? meteo.longwave
            : static_cast<float>(filledLongwave.value);
        const float airPressure = std::max(100.0f, meteo.pressure);
        // 2026-11-28 stream-engine / STREAM 统一：湿空气密度 ρ = p(1 − 0.378 e/p)/(R_d T)（虚温形式，
        // 与 STREAM energy.cpp airDensity、VoxelEB global.glsl RHOA 相同；原为干空气 p/(R_d T)）。
        const float airDensity = airPressure * 100.0f *
            (1.0f - 0.378f * std::max(0.0f, meteo.vaporPressure) / airPressure) /
            (static_cast<float>(physconst::kDryAirGasConstant) * airTemperature);
        const double rhoCpAir = double(airDensity) * physconst::kAirHeatCapacity;
        // 空气运动黏度 ν(T, p)（kB⁻¹、Charnock 用；p 换成 Pa）。
        const double airViscosity = ue::airKinematicViscosity(double(airTemperature), double(airPressure) * 100.0);
        // 2026-12-08 公式统一（规范 §1.3）：所有组分的参考风为 Deardorff 有效风速 U_eff = hypot(max(U, 0.05), w*)，
        // w* 由场景平均显热给出（sceneConvectiveVelocity，耦合迭代中更新）。
        const auto effectiveWind = [&]() {
            return ue::effectiveWind(double(meteo.windSpeed), sceneConvectiveVelocity);
        };
        // 2026-12-08 公式统一（规范 §1.6、§1.7）：城市街谷改为 Macdonald d/z0 + Masson U_can；墙/屋面 DOE-2，路面对数律 + Kanda。
        urban::Exchange urbanExchange{};
        const auto updateUrbanExchange = [&]() {
            if (urbanCanyon)
                urbanExchange = urban::macdonaldExchange(urbanCanyon, urbanIndices,
                    referenceHeight, effectiveWind(), rhoCpAir, 0.0, airViscosity, heatRoughnessKbOverride);
        };
        float canyonAir = airTemperature;
        // Road exchange coefficient rho cp / ra_road (log law + Kanda, U_can); refreshed with w* every coupling iteration.
        double canyonSurfaceH{};
        double canyonConvectiveVelocity = 0.0;
        // Change of the canyon air temperature (in units of 0.02 K) in the last update: a node is not converged
        // while this exceeds 1.
        double urbanCanyonChange = 0.0;
        // 步骤 C：物体面元的对流换热（规范 §1.7 DOE-2；§1.19 水面对数律 + Charnock）。逐面元预先求不随表面温度
        // 变化的量：面心高度的局地风 V（参考风 U_eff 按所在柱的 d、z0 与 1/L 的对数廓线换到面心离地高度；
        // 船体/车辆为相对风 |u − v|；城市墙为 U_can、屋面为屋顶风）、换热面的倾角余弦 cosΣ、面数（墙板/水面 1，
        // 薄壳 2）、粗糙度系数 R_f；水面直接给出导热 ρcp/ra_water。城市水平屋面朝上侧按迎风，其余取迎/背风平均。
        // 这些量也是 GPU 的输入 I[4]（V 或水面导热）、I[5]（cosΣ）、P[10]（R_f）。
        std::vector<float> objectWind, objectCosine, objectWaterConductance;
        const auto roughnessOf = [&](const SurfaceParameters& s) {
            if (s.roughnessMultiplier > 0.0f) return double(s.roughnessMultiplier);
            if (s.photovoltaic || s.vehiclePart == 2) return ue::kRoughnessVerySmooth;     // 玻璃
            if (s.vehiclePart != 0 || s.shipSpeed > 0.0f || s.waterline) return ue::kRoughnessSmooth;  // 金属
            return ue::kRoughnessMediumRough;                                               // 混凝土/砖/一般物体
        };
        const auto relativeWind = [&](uint32_t facet, const SurfaceParameters& s, double v) {
            const SurfaceParameters* body = facetConvectiveScaleVehicle(facet);
            const double speed = body ? body->vehicleSpeed : s.shipSpeed;
            const double cosine = body ? body->vehicleWindCosine : s.shipWindCosine;
            if (!(speed > 0.0)) return v;
            return std::sqrt(std::max(0.0, v * v + speed * speed + 2.0 * v * speed * cosine));
        };
        // 作用：由当前柱气动参数与 w*、1/L 更新逐面元的 V、cosΣ 与水面导热（节点开始与每次稳定度/w* 更新后调用）。
        const auto updateObjectExchange = [&]() {
            const double windRef = effectiveWind();
            for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
                const auto& s = surfaceForFacet(scene, facet);
                if (s.vegetation) continue;
                const auto& a = columnAerodynamics[facetColumn[facet]];
                const double invL = columnInverseL[facetColumn[facet]];
                const double above = double(facetHeight[facet]) - columns[facetColumn[facet]].ground;
                double v = ue::windAtHeight(windRef, a.effectiveHeight, above - a.displacement, a.roughness, invL);
                const auto role = urbanSurface(facet);
                if (role == UrbanSurface::Wall) v = urbanExchange.canyonWind;
                else if (role == UrbanSurface::Roof) v = urbanExchange.roofWind;
                objectWind[facet] = static_cast<float>(std::max(ue::kMinWind, relativeWind(facet, s, v)));
                const float ny = scene.vertices[size_t(facet) * 3U].normal[1];
                const int32_t wall = wallIndex[facet];
                objectCosine[facet] = s.water ? std::abs(ny) : wall >= 0 ? (wallOuter[size_t(wall)] == 0 ? ny : -ny) : ny;
                if (s.water) {
                    // 水面（规范 §1.19）：z0m 用 Charnock，z0h 用 Brutsaert 光滑面 kB⁻¹，ra = bulkResistance（对数律含 ψ）。
                    const double zMinusD = std::max(double(referenceHeight), 2.0);
                    const auto rough = ue::charnockSolve(windRef, zMinusD, invL, airViscosity);
                    const double kb = ue::kbBrutsaertSmooth(rough.z0m, rough.ustar, airViscosity);
                    objectWaterConductance[facet] = static_cast<float>(
                        rhoCpAir / ue::bulkResistance(zMinusD, rough.z0m, kb, windRef, invL));
                }
            }
        };
        // 作用：非叶物体面元的显热导热与斜率（W m-2 K-1；规范 §1.7 DOE-2，含 TARP 自然对流 h_n(ΔT, cosΣ)）。
        // deltaT = T − 参考气温；薄壳两面求和。convectiveScale 为材质的附加乘数（缺省 1）。
        const auto objectExchange = [&](uint32_t facet, const SurfaceParameters& s, double deltaT) {
            const int faces = (s.water || wallIndex[facet] >= 0) ? 1 : 2;
            auto ex = facetphysics::doe2Exchange(deltaT, objectCosine[facet], objectWind[facet], roughnessOf(s), faces,
                                                 ue::kExposureAverage, urbanSurface(facet) == UrbanSurface::Roof);
            ex.coefficient *= s.convectiveScale;
            ex.slope *= s.convectiveScale;
            return ex;
        };
        // 浸没面元的空气侧导热（与水侧混合，节点开始时按强迫项 ΔT = 0 的 DOE-2 值冻结，CPU/GPU 共用）。
        std::vector<float> contactAirConductance;
        // Submerged hull facet (energy.comp P[30], P[31]): total sensible
        // conductance and its reference temperature; {0, air} = air exchange.
        // A wall slab's outer face touches the water; a thin shell has one face
        // on the water and the other in the air. A partly wetted facet (draft
        // from the water surface) mixes the water and air conductances by the
        // wetted fraction; a fully wetted one keeps the original expressions.
        const auto waterContact = [&](uint32_t facet, const SurfaceParameters& s) -> std::array<float, 2> {
            if (submergedFacet.empty() || facet >= scene.leafFacetCount || !submergedFacet[facet])
                return {0.0f, airTemperature};
            const float waterK = shipWaterK(s, nodeWaterK);
            const float wet = wetFraction[facet];
            const float air = contactAirConductance[facet];
            if (wallIndex[facet] >= 0) {
                if (wet >= 1.0f) return {s.waterCoefficient, waterK};
                const float water = wet * s.waterCoefficient, dry = (1.0f - wet) * air, total = water + dry;
                return {total, (water * waterK + dry * airTemperature) / total};
            }
            if (wet >= 1.0f) {
                const float total = s.waterCoefficient + air;
                return {total, (s.waterCoefficient * waterK + air * airTemperature) / total};
            }
            const float water = wet * s.waterCoefficient, dry = (2.0f - wet) * air, total = water + dry;
            return {total, (water * waterK + dry * airTemperature) / total};
        };
        // 作用：按冠层柱（高度、LAI、叶宽、当前 1/L、柱平均显热）求每柱的空气动力学参数（叶片阻抗、土壤阻抗等）。
        const auto updateColumnAerodynamics = [&](size_t index) {
            columnAerodynamics[index] = aerodynamics(
                referenceHeight, effectiveWind(), columns[index].height,
                columns[index].lai, columns[index].leafWidth, columnInverseL[index],
                facetphysics::BareSoilExchange{columnSensible[index], airDensity, airViscosity, heatRoughnessKbOverride},
                canopyNetworkOption);  // 2026-12-09 方法选项（决定 #6）
        };
        const auto prepareExchange = [&] {
            updateUrbanExchange();
            canyonSurfaceH = urbanExchange.road;
            objectWind.assign(scene.leafFacetCount, float(ue::kMinWind));
            objectCosine.resize(scene.leafFacetCount);
            objectWaterConductance.resize(scene.leafFacetCount);
            contactAirConductance.resize(scene.leafFacetCount);
            for (size_t index = 0; index < columns.size(); ++index) updateColumnAerodynamics(index);
            updateObjectExchange();
            for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
                const auto& s = surfaceForFacet(scene, facet);
                if (s.vegetation || submergedFacet.empty() || !submergedFacet[facet]) continue;
                contactAirConductance[facet] = static_cast<float>(
                    s.convectiveScale * facetphysics::doe2Exchange(0.0, objectCosine[facet], objectWind[facet], roughnessOf(s), 1).coefficient);
            }
        };
        // 步骤 D：能量平衡的通量容器与收敛量。每个面元侧都有两个状态：state 0 = 受光点，
        // state 1 = 阴影点；最终输出通量按 sunlitPart 在两态间加权混合。
        // Side fluxes for output: area-weighted sunlit/shaded combinations.
        std::vector<float> netRadiation, sensibleHeat, latentHeat, storageHeat;
        uint32_t couplingIterations = 0;
        float maximumTemperatureDelta = 0.0f;
        float maximumEnergyResidual = 0.0f;
        float maximumEnergyResidualEquivalent = 0.0f;

        // 模块：单个状态（受光/阴影）下逐面侧的通量（W m-2）及其对温度的斜率（W m-2 K-1）。
        // net 净辐射；sensible/latent/storage 显热/潜热/储热；photovoltaic 光伏取走的电功率；
        // internal 集总体内部热传导；source 热源（船舶内热等）；*Slope 为各项对表面温度的导数；
        // temperatureStep 叶片联立求解给出的温度更新量（K）；stomatalMismatch 气孔阻抗自洽失配；
        // leafResistance 叶片气孔阻抗（s m-1）。
        struct StateFluxes {
            std::vector<float> net, sensible, sensibleSlope, latent, latentSlope,
                storage, storageSlope, photovoltaic, photovoltaicSlope, temperatureStep, stomatalMismatch,internal,internalSlope,source,
                leafResistance;

            float residual(size_t side, bool object) const {
                return streamBudgetResidual(net[side], sensible[side], latent[side], storage[side],
                    internal[side] + source[side], object ? photovoltaic[side] : 0.0f);
            }
        };
        const auto makeStateFluxes = [&]() {
            const std::vector<float> zero(surfaceCount, 0.0f);
            return StateFluxes{zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero,zero,zero,zero,zero};
        };
        // CPU/GPU audit only: stomatal resistance imposed on the CPU leaf solve
        // (index state * surfaceCount + side; <= 0 solves it freely).
        const std::vector<float>* auditLeafResistance = nullptr;
        std::array<StateFluxes, 2> stateFlux;
        const auto prepareEnergyFluxes = [&] {
            for (auto& flux : stateFlux) flux = makeStateFluxes();
            // Heat source of the facet balance (W m-2 facet area; energy.comp F[11]):
            // ship internal heat of a thin shell and, on the scene water facets, the
            // hull heat of the preceding node (waterFeedback). Wall slabs take their
            // internal heat in the slab (wallResponse) instead.
            if (internalHeat.empty() && waterFeedbackSource == 0.0f) return;
            for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
                if (wallIndex[facet] >= 0) continue;
                const auto& surface = surfaceForFacet(scene, facet);
                float source = internalHeat.empty() ? 0.0f : internalHeat[facet];
                if (waterFeedbackSource != 0.0f && surface.water && !surface.vegetation) source += waterFeedbackSource;
                for (int state = 0; state < 2; ++state)
                    stateFlux[state].source[size_t(facet) * 2U] = stateFlux[state].source[size_t(facet) * 2U + 1U] = source;
            }
        };
        // 收敛诊断量：稳定度（1/L）最大变化、气孔阻抗自洽最大失配、叶片能量残差最大值、
        // 能量残差超限的面元数、集总体表面最大残差。
        float maximumStabilityChange = 0.0f;
        float maximumStomatalMismatch = 0.0f, maximumLeafEnergyResidual = 0.0f;
        uint32_t failingEnergyFacets = 0;
        uint32_t equivalentFailingFacets = 0;   // 等效温度残差 > 0.5 K 的面元数（分位数判据，2026-12-05）
        // GPU path only: host recount of failingEnergyFacets from the downloaded fluxes and the
        // absolute difference to the GPU reduction (both 0 on the CPU path).
        struct { uint32_t host = 0, difference = 0; } failingCountCheck;
        ProjectJson::Json nodeSensitivity;   // control.facetSensitivity 的本节点记录（无请求时为 null）
        double lumpedSurfaceResidual=0;
        // 能量平衡收敛判据：超限面元数与“等效温度残差 > 0.5 K 的面元数”都少于 0.1 %（分位数判据，
        // 2026-12-05；原先要求全场最大等效残差 ≤ 0.5 K，最大值现在只进诊断），
        // 还要求最大等效残差有限、集总面最大绝对残差 < 2 W m⁻²，且 urbanCanyonChange ≤ 1.0。
        const auto energyConverged = [&]() {
            return facetphysics::facetEnergyConvergedQuantile(
                       failingEnergyFacets, equivalentFailingFacets, scene.facetCount()) &&
                std::isfinite(maximumEnergyResidualEquivalent) &&
                lumpedSurfaceResidual<2 && urbanCanyonChange <= 1.0;
        };
        const auto nodeConvergence = [&]() {
            // 健壮优先：超过 maxUnconvergedFraction 的节点降为 Warning（结果可疑，已标注），不再中止整次运行。
            return stream_engine::classifyEnergyConvergenceRobust(failingEnergyFacets, scene.facetCount(), maxUnconvergedFraction).status;
        };
        // The maximum over states/sides prevents cancellation and double counting.
        // Faces whose emission enters the facet balance, x4 sigma T^3 each: both
        // faces of a thin object facet, the outdoor face of a wall slab.
        const auto radiatingFaces = [&](uint32_t facet) {
            return facet < scene.leafFacetCount ? (wallIndex[facet] >= 0 ? 4.0f : 8.0f) : 4.0f;
        };
        // 作用：统计能量残差超限（facetEnergyViolation）的面元数。残差 = 净辐射 + 内部传热 + 热源
        // - 显热 - 潜热 - 储热 - 光伏（仅物体面元）；物体面元只检查第一侧，地面面元检查两侧。
        const auto countFailingEnergyFacets = [&]() {
            uint32_t count = 0;
            for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
                const bool object = facet < scene.leafFacetCount;
                bool failing = false;
                for (int state = 0; state < 2; ++state) {
                    const auto& flux = stateFlux[state];
                    const size_t first = size_t(facet) * 2U;
                    for (size_t side = first; side < first + (object ? 1U : 2U); ++side) {
                        const float residual = flux.residual(side, object);
                        failing = failing || facetphysics::facetEnergyViolation(residual);
                    }
                }
                count += failing ? 1U : 0U;
            }
            return count;
        };
        // A sunlit point receives the side's direct-beam flux divided by the
        // side's sunlit part; a shaded point receives only the diffuse part.
        const auto stateValue = [&](const std::vector<float>& total,
                                    const std::vector<float>& direct,
                                    int state, size_t side) {
            const float diffuse = total[side] - direct[side];
            if (state != 0) return diffuse;
            return sunlitPart[side] > 1.0e-6f
                ? diffuse + direct[side] / sunlitPart[side] : diffuse;
        };
        // 作用：由受光/阴影两态温度按受光比例 sunlitPart 加权，得到每侧平均温度 temperature。
        const auto updateMeanTemperature = [&]() {
            for (size_t side = 0; side < surfaceCount; ++side) {
                temperature[side] = sunlitPart[side] * stateTemperature[0][side] +
                    (1.0f - sunlitPart[side]) * stateTemperature[1][side];
            }
        };
        // 街谷更新（每次耦合迭代）。2026-12-08 公式统一（规范 §1.6、§1.7、§1.3）：
        //   路面系数 = ρcp/ra_road（对数律 + Kanda，风为 U_can，随 w* 更新）；墙面系数 = 各墙面元当前温度下的 DOE-2 h；
        //   街谷气温由 Σ A_i g_i (T_i − T_can) = A_road·outlet·(T_can − T_a) 闭合（g_i 为各面自己的系数）。
        //   原 Rowley 11.8 + 4.2√(U_can² + (u* + w*)²) 与 Masson 街谷局地 w* 删除（w* 统一为场景 Deardorff w*，已并入 U_eff）。
        const auto updateUrbanAir = [&]() {
            canyonSurfaceH = urbanExchange.road;
            double conductanceArea = 0, conductanceAreaTemperature = 0;
            for (const auto& [side, area] : canyonFaces) {
                const double mean = sunlitPart[side] * double(stateTemperature[0][side]) +
                    (1.0 - sunlitPart[side]) * double(stateTemperature[1][side]);
                const uint32_t facet = static_cast<uint32_t>(side / 2U);
                const double g = facet >= scene.leafFacetCount ? canyonSurfaceH
                    : objectExchange(facet, surfaceForFacet(scene, facet), mean - canyonAir).coefficient;
                conductanceArea += area * g;
                conductanceAreaTemperature += area * g * mean;
            }
            const float previousAir = canyonAir;
            canyonAir = static_cast<float>(urban::canyonAirTemperature(urbanExchange.outlet,
                airTemperature, canyonRoadArea, conductanceArea, conductanceAreaTemperature));
            canyonConvectiveVelocity = sceneConvectiveVelocity;
            urbanCanyonChange = std::abs(double(canyonAir) - previousAir) / 0.02;
        };
        // 作用：给定两态温度 stateTemperature、长波光学量与长波入射，计算所有面侧的净辐射、
        // 显热、潜热、储热、光伏发电及其对温度的斜率，写入两态通量。
        // 输入：longwaveOptics（每侧 ρ/τ）、longwaveIncident（每侧入射长波，W m-2）。
        // 步骤：1 集总体温度 → 2 每侧辐射净通量 → 3 并行逐面元通量（物体/地面两类）。
        struct Perturbation {
            float vcmax = 1, ballBerry = 1, resistance = 1, thermal = 1;
        };
        const auto evaluateFluxState =
            [&](const std::vector<facetvk::SurfaceOptics>& longwaveOptics,
                const std::vector<float>& longwaveIncident, const decltype(stateTemperature)& temperatures,
                decltype(stateFlux)& fluxes, decltype(lumpedBodies)& bodies, const SoilResponses& responses,
                const Perturbation* change) {
                // 步骤 1：集总体（lumpedBodies，如车辆舱体/船体热容）：用其面元的面积×权重加权表面温度，
                // 解集总体核心温度（solveLumpedCore），其结果在步骤 3 以内部传热项耦合回面元。
                if(!bodies.empty()) {
                    std::vector<double> weighted(bodies.size(),0);
                    for(uint32_t f=0;f<scene.facetCount();++f)if(lumpedFacet[f]>=0) {
                        const size_t side=size_t(f)*2;const double sun=sunlitPart[side];
                        const double skin=sun*temperatures[0][side]+(1-sun)*temperatures[1][side];
                        weighted[size_t(lumpedFacet[f])]+=facetAreas[f]*surfaceForFacet(scene,f).lumpedWeight*skin;
                    }
                    for(size_t i=0;i<bodies.size();++i) {
                        auto& b=bodies[i];
                        b.step=facetphysics::solveLumpedCore(b.p,previousLumpedK[i],weighted[i]/b.weightedArea,
                            airTemperature,dTime,lumpedPreviousSeconds);
                        b.temperatureK=b.step.temperatureK;
                    }
                }
                // 步骤 2（逐状态）：每侧辐射净通量 = 吸收短波 + ε·入射长波 - ε·σT⁴，其中 ε = 1-ρ-τ，
                // T 限幅在 [1, 1000] K；受光态的直射短波按受光比例放大（见 stateValue）。
                std::vector<float> radiativeNet(surfaceCount);
                for (int state = 0; state < 2; ++state) {
                    const std::vector<float>& T = temperatures[state];
                    const std::vector<float>& previousT = previousStateTemperature[state];
                    StateFluxes& flux = fluxes[state];
                    parallelRanges(surfaceCount, 4096U, [&](size_t begin, size_t end) {
                    for (size_t side = begin; side < end; ++side) {
                        const float emissivity = std::clamp(
                            1.0f - longwaveOptics[side].reflectance -
                            longwaveOptics[side].transmittance,
                            0.0f, 1.0f);
                        radiativeNet[side] =
                            stateValue(absorbedShortwave, absorbedDirect, state, side) +
                            emissivity * longwaveIncident[side] -
                            emissivity * kStefanBoltzmann *
                                std::pow(std::clamp(T[side], 1.0f, 1000.0f), 4.0f);
                    }
                    });
                    // 步骤 3：并行逐面元（grain 64）计算各项通量；每个面元只写自己的两个侧，无数据竞争。
                    // Each facet writes only its own two sides of `flux`.
                    parallelRanges(scene.facetCount(), 64U, [&](size_t begin, size_t end) {
                    for (uint32_t facet = static_cast<uint32_t>(begin);
                         facet < end; ++facet) {
                        const size_t side0 =
                            static_cast<size_t>(facet) * 2U;
                        const SurfaceParameters& surface =
                            surfaceForFacet(scene, facet);
                        if (facet < scene.leafFacetCount) {
                            // 分支 1：物体面元（叶片、薄壳、水面、墙体、光伏、船体等）。整片面元共用一组通量，
                            // 最后对其两侧写入相同的值；净辐射取两侧之和（墙体只取室外侧）并乘遮蔽系数 shieldFraction。
                            // Wall slab: only the outdoor face is in the outdoor energy
                            // balance; the indoor face conducts through the slab to the room.
                            const int32_t wall = wallIndex[facet];
                            const float facetNetRadiation = shieldFraction(facet) * (wall >= 0
                                ? radiativeNet[side0 + wallOuter[size_t(wall)]]
                                : radiativeNet[side0] +
                                radiativeNet[side0 + 1U]);
                            // Leaves exchange whole-leaf fluxes through the SCOPE canopy
                            // resistance of their ground column; other objects keep the
                            // two-face forced-convection coefficient.
                            const bool leafExchange = surface.vegetation;
                            // A water surface exchanges heat and vapour through its upper
                            // face only; its lower face lies on the water body.
                            const bool waterSurface = surface.water && !leafExchange;
                            const CanopyAerodynamics& aerodynamics =
                                columnAerodynamics[facetColumn[facet]];
                            const std::array<float, 2> contact = leafExchange
                                ? std::array<float, 2>{0.0f, airTemperature} : waterContact(facet, surface);
                            // 显热导热（W m-2 K-1）：叶片 = ρ·cp·scale / 叶片阻抗；浸没面元用 waterContact 的总导热；
                            // 其余 = 空气动力导热 × 对流缩放 × 换热面数（水面/墙体 1 个面，薄壳 2 个面）。
                            // 显热 = 导热 × (T - 参考温度)，参考温度为气温或浸没时的水温。
                            const auto urbanRole = urbanSurface(facet);
                            // Sensible-heat reference: the canyon air for city walls and for street-tree leaves,
                            // otherwise the (reference-height or water) temperature of `contact`.
                            const float sensibleReference =
                                urbanRole == UrbanSurface::Wall || urbanRole == UrbanSurface::Canopy ? canyonAir : contact[1];
                            // 2026-12-08 公式统一（规范 §1.7、§1.19）：叶片 ρcp·scale/叶阻抗（不变）；浸没面元用 waterContact 的总导热；
                            // 水面 = scale·ρcp/ra_water（对数律 + Charnock）；其余物体（墙、屋面、薄壳、船体、车辆，含城市墙/屋面）
                            // 用 DOE-2 h(ΔT, cosΣ, V, R_f)·scale，斜率含 h_n 随 ΔT 的变化。原为 (5.8 + 4.1√U)·scale·面数、城市墙 Rowley、屋面 Masson。
                            facetphysics::ConvectionExchange facetExchange{0.0, 0.0};
                            if (leafExchange) {
                                facetExchange.coefficient = facetExchange.slope =
                                    airDensity * kAirCp * surface.convectiveScale / aerodynamics.leafResistance;
                            } else if (contact[0] > 0.0f) {
                                facetExchange.coefficient = facetExchange.slope = contact[0];
                            } else if (waterSurface) {
                                facetExchange.coefficient = facetExchange.slope =
                                    surface.convectiveScale * objectWaterConductance[facet];
                            } else {
                                facetExchange = objectExchange(facet, surface, double(T[side0]) - sensibleReference);
                            }
                            const float facetSensibleConductance = static_cast<float>(facetExchange.coefficient);
                            const float facetSensibleSlope = static_cast<float>(facetExchange.slope);
                            const float facetSensibleHeat = facetSensibleConductance *
                                (T[side0] - sensibleReference);
                            const CanopyColumn& column = columns[facetColumn[facet]];
                            // 叶片在冠层柱内的相对深度 = -(柱顶 - 面元高度)/柱高：冠顶为 0，向下为负；
                            // 供光合参数随深度衰减（vcmax25 等）。
                            const float relativeDepth = column.height > 0.0f
                                ? -(column.top - facetHeight[facet]) / column.height : 0.0f;
                            // 本状态下该面元两侧吸收的 PAR 光子通量之和（umol m-2 s-1），作为叶片光合输入。
                            const float statePar = std::max(0.0f,
                                stateValue(absorbedParPhotons, absorbedParDirect, state, side0) +
                                stateValue(absorbedParPhotons, absorbedParDirect, state, side0 + 1U));
                            // Wall: conduction into the slab, linear in the surface
                            // temperature about the preceding state (energy.comp: I[7], I[8]).
                            const float facetStorageSlope = wall >= 0
                                ? static_cast<float>(wallResponses[state][size_t(wall)].fluxSlope())
                                : std::max(0.0f, surface.heatCapacityPerArea) /
                                dTime;
                            const float facetStorageHeat = wall >= 0
                                ? facetStorageSlope * (T[side0] - previousT[side0]) +
                                    static_cast<float>(wallResponses[state][size_t(wall)].flux(previousT[side0]))
                                : facetStorageSlope *
                                (T[side0] - previousT[side0]);
                            // 光伏发电：有效入射 = 正面入射 + 双面系数 × 背面入射；效率 η = η25·(1 + γ·(T - 298.15))；
                            // 发电功率限幅在 [0, 吸收的短波]，不超过可用能量；斜率 dP/dT = η25·γ·有效入射，
                            // 仅在功率未触及限幅时非零。非光伏面元功率为 0。
                            const float effectiveIncident =
                                stateValue(incidentShortwave, incidentDirect, state, side0) +
                                surface.pvBifaciality *
                                    stateValue(incidentShortwave, incidentDirect, state, side0 + 1U);
                            const float eta=surface.pvEta25*(1.0f+surface.pvGamma*(T[side0]-298.15f));
                            const float available =
                                stateValue(absorbedShortwave, absorbedDirect, state, side0) +
                                stateValue(absorbedShortwave, absorbedDirect, state, side0 + 1U);
                            const float rawPower=eta*effectiveIncident;
                            const float pvPower=surface.photovoltaic?std::clamp(rawPower,0.0f,std::max(0.0f, available)):0.0f;
                            const float pvSlope=surface.photovoltaic && rawPower>0 && rawPower<available ?
                                surface.pvEta25*surface.pvGamma*effectiveIncident:0.0f;
                            float facetLatentHeat = 0, facetLatentHeatSlope = 0;
                            if (waterSurface) {
                                // Open-water evaporation (VoxelEB water): saturated vapour at the
                                // mixed-layer temperature, aerodynamic resistance of the upper
                                // face rho cp / h, surface resistance rss, times the coefficient.
                                const float waterResistance = airDensity * kAirCp /
                                    std::max(1.0e-6f, facetSensibleConductance);
                                facetLatentHeat = surface.evaporationCoefficient * latentHeatFlux(T[side0], airDensity,
                                    airPressure, meteo.vaporPressure, waterResistance, surface.surfaceResistance);
                                facetLatentHeatSlope = surface.evaporationCoefficient * latentHeatFluxDerivative(T[side0],
                                    airDensity, airPressure, meteo.vaporPressure, waterResistance, surface.surfaceResistance);
                            }
                            // 叶片：温度与气孔阻抗联立求解。thermal(rs) 在给定气孔阻抗下用牛顿法求能量平衡的叶温根；
                            // physiology(T, rs) 在给定叶温下求气孔阻抗（Collatz 或 Farquhar，由 vegetationTemperatureMethod
                            // 选择）；coupledLeaf 迭代二者至自洽。
                            if (leafExchange) {
                                const double emissivitySum = std::clamp(1.0f - longwaveOptics[side0].reflectance - longwaveOptics[side0].transmittance, 0.0f, 1.0f) +
                                    std::clamp(1.0f - longwaveOptics[side0 + 1].reflectance - longwaveOptics[side0 + 1].transmittance, 0.0f, 1.0f);
                                const auto latent = [&](double t, double resistance) {
                                    return latentHeatFlux(static_cast<float>(t), airDensity, airPressure,
                                        meteo.vaporPressure, aerodynamics.leafResistance, static_cast<float>(resistance));
                                };
                                // 2026-12-08 公式统一（规范 §1.13）：叶面湿度与叶面 CO2 在 Ball–Berry 求解内部自洽（共用库
                                // ballBerrySolve，gb = 叶片整条交换阻抗的倒数），目标阻抗只依赖叶温；外层 ln r_s 二分与叶温根不变。
                                auto leaf = surface.leaf;
                                if (change) {
                                    leaf.vcmax25 *= change->vcmax;
                                    leaf.ballBerrySlope *= change->ballBerry;
                                }
                                const auto physiology = [&](double t, double /*resistance*/) {
                                    const float saturation = saturationVaporPressure(static_cast<float>(t));
                                    return vegetationTemperatureMethod == 0
                                        ? leafStomatalResistance(leaf, static_cast<float>(t), statePar,
                                            meteo.vaporPressure, saturation, airPressure, relativeDepth, carbonDioxide, airDensity,
                                            aerodynamics.leafResistance)
                                        : facetbio::farquhar(leaf, t, statePar, std::max(0.0f, meteo.vaporPressure), saturation,
                                            airPressure, relativeDepth, carbonDioxide, airDensity, aerodynamics.leafResistance).resistance;
                                };
                                const auto thermal = [&](double resistance) {
                                    return facetphysics::temperatureRoot(T[side0], [&](double trial) {
                                        const double raw = surface.pvEta25 * (1 + surface.pvGamma * (trial - 298.15)) * effectiveIncident;
                                        const double power = surface.photovoltaic ? std::clamp(raw, 0.0, static_cast<double>(std::max(0.0f, available))) : 0;
                                        const double powerSlope = surface.photovoltaic && raw > 0 && raw < available ?
                                            surface.pvEta25 * surface.pvGamma * effectiveIncident : 0;
                                        const double residual = streamBudgetResidual(
                                            facetNetRadiation - emissivitySum * kStefanBoltzmann * (std::pow(trial, 4) - std::pow(T[side0], 4)),
                                            facetSensibleConductance * (trial - sensibleReference), double(latent(trial, resistance)),
                                            facetStorageSlope * (trial - previousT[side0]), 0.0, power);
                                        const double response = 4 * emissivitySum * kStefanBoltzmann * std::pow(trial, 3) +
                                            facetSensibleConductance + facetStorageSlope + powerSlope +
                                            latentHeatFluxDerivative(static_cast<float>(trial), airDensity, airPressure, meteo.vaporPressure,
                                                aerodynamics.leafResistance, static_cast<float>(resistance));
                                        return std::array<double, 2>{residual, response};
                                    });
                                };
                                // CPU/GPU 审计时可强加气孔阻抗（只解叶温）；正常情况联立求解 (T, rs)。
                                const float imposedResistance = auditLeafResistance
                                    ? (*auditLeafResistance)[size_t(state) * surfaceCount + side0] : 0.0f;
                                // A2-3（2026-12-14）：叶温/气孔求根（temperatureRoot、coupledLeaf、stomatalRoot、farquhar）
                                // 遇非有限值会抛异常；原来异常穿出并行区让整次运行中止。现在在本面元处捕获（必须在并行
                                // 区内捕获）并降级：气孔阻抗取上一轮迭代本面元的值（无有效值则闭气孔 625000 s m-1，即
                                // coupledLeaf 的上界；审计强加阻抗时取强加值），叶温保持当前值（温度步长 0），潜热按该阻抗
                                // 在当前叶温下计算。失败次数原子计数、标记面元，节点末汇总 warning 并记入运行索引。
                                // 求根成功的面元走与原来完全相同的表达式，结果逐位不变。
                                bool leafSolved = true;
                                facetphysics::LeafState coupled{double(T[side0]), 625000.0};
                                try {
                                    coupled = imposedResistance > 0.0f
                                        ? facetphysics::LeafState{thermal(imposedResistance), double(imposedResistance)}
                                        : facetphysics::coupledLeaf(thermal, physiology);
                                } catch (const std::exception&) {
                                    leafSolved = false;
                                    const float previousResistance = flux.leafResistance[side0];
                                    coupled.temperature = double(T[side0]);
                                    coupled.resistance = imposedResistance > 0.0f ? double(imposedResistance)
                                        : previousResistance >= 1.0f && previousResistance <= 625000.0f ? double(previousResistance)
                                        : 625000.0;
                                }
                                flux.leafResistance[side0] = static_cast<float>(coupled.resistance);
                                // All unknowns are re-solved at every outer radiation step. Relax
                                // temperature towards the joint root, never freeze the physiology.
                                flux.temperatureStep[side0] = temperatureRelaxation * static_cast<float>(
                                    std::clamp(coupled.temperature - T[side0], -5.0, 5.0));
                                facetLatentHeat = latent(T[side0], coupled.resistance);
                                facetLatentHeatSlope = latentHeatFluxDerivative(T[side0], airDensity, airPressure,
                                    meteo.vaporPressure, aerodynamics.leafResistance, static_cast<float>(coupled.resistance));
                                if (!leafSolved && !(std::isfinite(facetLatentHeat) && std::isfinite(facetLatentHeatSlope))) {
                                    facetLatentHeat = 0.0f;       // A2-3：降级时潜热也非有限（输入本身坏了）则不计潜热
                                    facetLatentHeatSlope = 0.0f;
                                }
                                // 失配只是诊断量（stomatalMismatchDiagnosticOnly）：生理模型在此再抛异常时记 0 并按失败计数。
                                try {
                                    flux.stomatalMismatch[side0] = static_cast<float>(std::abs(std::log(
                                        coupled.resistance / physiology(T[side0], coupled.resistance))));
                                } catch (const std::exception&) {
                                    leafSolved = false;
                                    flux.stomatalMismatch[side0] = 0.0f;
                                }
                                if (!leafSolved) {
                                    leafSolveFailures.fetch_add(1, std::memory_order_relaxed);
                                    leafSolveFailedFacet[facet] = std::uint8_t{1};  // 本面元只由当前线程处理，无数据竞争
                                }
                            }
                            // 把本面元的通量写入两侧（两侧相同）；有集总体时叠加内部传热 G·(T_body - T) 与斜率 G。
                            for (uint32_t localSide = 0;
                                 localSide < 2U; ++localSide) {
                                const size_t side = side0 + localSide;
                                flux.photovoltaic[side] = pvPower;
                                flux.photovoltaicSlope[side] = pvSlope;
                                flux.net[side] = facetNetRadiation;
                                flux.sensible[side] = facetSensibleHeat;
                                flux.sensibleSlope[side] = facetSensibleSlope;
                                flux.latent[side] = facetLatentHeat;
                                flux.latentSlope[side] = facetLatentHeatSlope;
                                flux.storage[side] = facetStorageHeat;
                                flux.storageSlope[side] = facetStorageSlope;
                                if(lumpedFacet[facet]>=0) {
                                    const auto& b=bodies[size_t(lumpedFacet[facet])];
                                    flux.internal[side]=float(lumpedConductanceDensity[facet]*(b.temperatureK-T[side]));
                                    flux.internalSlope[side]=float(lumpedConductanceDensity[facet]);
                                }
                            }
                        } else {
                            // 分支 2：地面面元。逐侧计算，朝下（接触土壤）的一侧通量全部置 0；
                            // 朝上一侧：显热、潜热用冠层/裸地阻抗（共用库整体阻抗与阻抗网络），
                            // 储热按 soilTemperatureMethod：0 = 0.35×净辐射的经验取值；1 = 半无限导热 + 表面温度历史；
                            // 其余 = 多层土壤热响应 soilResponses。
                            // 2026-12-08 公式统一：删除 (LAI+1) 放大（§1.10）、Kondo–Ishida 自由对流（§1.3，改 U_eff）与
                            // 含水率 < 0.03 时 LE = 0 的截断（§1.14，Sellers rss 自然给出大阻抗）；凝露时绕过 rss（§1.15）。
                            const float columnResistance =
                                columnAerodynamics[facetColumn[facet]].soilResistance;
                            for (uint32_t localSide = 0;
                                 localSide < 2U; ++localSide) {
                                const size_t side = side0 + localSide;
                                if (localSide == groundDownSide(facet)) {
                                    for (auto field : {&StateFluxes::net, &StateFluxes::sensible,
                                                       &StateFluxes::sensibleSlope, &StateFluxes::latent,
                                                       &StateFluxes::latentSlope, &StateFluxes::storage,
                                                       &StateFluxes::storageSlope})
                                        (flux.*field)[side] = 0.0f;
                                    continue;
                                }
                                // City road: coefficient canyonSurfaceH (rho cp / ra_road, log law + Kanda) to the canyon air,
                                // with the aerodynamic resistance rho cp / coefficient for sensible and latent heat alike.
                                // Ground under street trees: the canyon air is the sensible-heat reference.
                                const auto groundRole = urbanSurface(facet);
                                const bool road = groundRole == UrbanSurface::Road;
                                const float groundReference =
                                    road || groundRole == UrbanSurface::Canopy ? canyonAir : airTemperature;
                                const float groundResistance = road
                                    ? static_cast<float>(airDensity * kAirCp / canyonSurfaceH) : columnResistance;
                                const float groundConductance = airDensity * kAirCp / groundResistance;
                                flux.net[side] = radiativeNet[side];
                                flux.sensible[side] = groundConductance * (T[side] - groundReference);
                                flux.sensibleSlope[side] = groundConductance;
                                const float resistance = change ? surface.surfaceResistance * change->resistance : surface.surfaceResistance;
                                flux.latent[side] =
                                    latentHeatFlux(
                                        T[side], airDensity,
                                        airPressure, meteo.vaporPressure,
                                        groundResistance,
                                         resistance);
                                flux.latentSlope[side] =
                                    latentHeatFluxDerivative(
                                        T[side], airDensity,
                                        airPressure, meteo.vaporPressure,
                                        groundResistance,
                                         resistance);
                                if (surface.soilTemperatureMethod == 0) {
                                    flux.storageSlope[side] = 0.0f;
                                    flux.storage[side] = 0.35f * radiativeNet[side];
                                } else if (surface.soilTemperatureMethod == 1) {
                                    // Semi-infinite conduction driven by the full surface
                                    // temperature history: G = 2*Gamma/sqrt(pi*dt) *
                                    // sum_k dT_k*(sqrt(k+1)-sqrt(k)), newest change first.
                                    // Sunlit and shaded soil keep separate histories (SCOPE).
                                    const float* history = soilHistory[state].data() + side * kSoilHistory;
                                    flux.storageSlope[side] = soilStorageCoefficient(surface, dTime);
                                    if (change) flux.storageSlope[side] *= std::sqrt(change->thermal);
                                    double weightedChange = T[side] - history[0];
                                    for (size_t step = 1; step < kSoilHistory; ++step) {
                                        weightedChange += (history[step - 1] - history[step]) *
                                            (std::sqrt(static_cast<double>(step + 1)) -
                                             std::sqrt(static_cast<double>(step)));
                                    }
                                    if (soilMemoryUsed) weightedChange += soilMemoryChange(state, side, soilModes);
                                    flux.storage[side] = flux.storageSlope[side] *
                                        static_cast<float>(weightedChange);
                                } else {
                                    const auto& soil = responses[state][side - firstGroundSide];
                                    flux.storageSlope[side] = static_cast<float>(soil.fluxSlope());
                                    flux.storage[side] = static_cast<float>(soil.flux(T[side]));
                                }
                            }
                        }
                    }
                    });
                }
            };
        const auto evaluateEnergyFluxes = [&](const auto& optics, const auto& incident) {
            evaluateFluxState(optics, incident, stateTemperature, stateFlux, lumpedBodies, soilResponses, nullptr);
        };
        // 仅提交终评的两态通量；耦合和影子审计直接读取 stateFlux。
        const auto commitEnergyFluxes = [&] {
            netRadiation.resize(surfaceCount);
            sensibleHeat.resize(surfaceCount);
            latentHeat.resize(surfaceCount);
            storageHeat.resize(surfaceCount);
            parallelRanges(surfaceCount, 4096U, [&](size_t begin, size_t end) {
                for (size_t side = begin; side < end; ++side) {
                    const float sunlitWeight = sunlitPart[side];
                    const auto mix = [&](std::vector<float> StateFluxes::*field) {
                        return sunlitWeight * (stateFlux[0].*field)[side] +
                            (1.0f - sunlitWeight) * (stateFlux[1].*field)[side];
                    };
                    netRadiation[side] = mix(&StateFluxes::net);
                    sensibleHeat[side] = mix(&StateFluxes::sensible);
                    latentHeat[side] = mix(&StateFluxes::latent);
                    storageHeat[side] = mix(&StateFluxes::storage);
                    photovoltaicPower[side] = mix(&StateFluxes::photovoltaic);
                    photovoltaicSlope[side] = mix(&StateFluxes::photovoltaicSlope);
                }
            });
        };

        // 2026-12-08 公式统一（规范 §1.1、§1.3、§1.4）：每次耦合迭代由各柱平均显热更新 Yang kB⁻¹ 的 H、场景平均显热的
        // Deardorff w*（不论是否开 MOST，0.5 欠松弛）与（开 MOST 时）各柱 1/L，然后重算柱气动参数与物体面元的 V。
        // maximumStabilityChange（诊断量）取各柱 |Δζ| 与 |Δw*|（m s-1）中的较大者。
        // 2026-12-08 收敛控制（不改物理公式，与 STREAM pixeleb/energy.cpp、VoxelEB command.cpp 同一思路）：各柱 1/L 的
        // 目标 −κgH/(ρcpTa u*³) 由柱显热 H 给出，H 只能精确到 ΔH = 1 W m-2；弱风 / H ≈ 0 的柱（阴影地面、街道树）u* 很小，
        // 0.1 W m-2 的显热变化就让目标 ζ 在 −5 与 +1 之间跳，原来每轮按 0.5 无条件松弛，这些柱的 1/L（以及叶片 / 地面阻抗）
        // 每轮都变，叶片和地面残差永远闭合不了（urban_block 开 MOST：每节点 3–9 % 面元未闭合）。现在：
        //   - 收敛（不再移动该柱 1/L）：原 ζ 判据 |Δζ| ≤ 0.02 + 0.02|ζ|，或显热空间 |H + ρcpTa u*³(1/L)/(κg)| ≤ ΔH 且 1/L 与 H
        //     不矛盾（H·(1/L) ≤ ΔH/4 的噪声，或近中性 |ζ| ≤ 0.1）；
        //   - 未收敛：自适应欠松弛（误差变号时系数减半、下限 0.02，同号 ×1.1、上限 0.5），与 STREAM 相同。
        // 关 MOST 时 1/L 恒为 0，这些都不起作用，结果逐位不变。
        constexpr double kColumnSensibleTolerance = 1.0;
        std::vector<double> columnStabilityRelax(columns.size(), 0.5), columnStabilityError(columns.size(), 0.0);
        bool stabilityFrozen = false;   // 超出 couplingIterations 后的冻结 1/L 阶段（见 couplingLimit）
        uint32_t stabilityUnconvergedColumns = 0;   // 诊断：最近一次更新时 1/L 未满足上述判据的柱数
        const auto updateStability = [&](bool advance = true) {
            if (advance) stabilityUnconvergedColumns = 0;
            maximumStabilityChange = 0.0f;
            std::vector<double> heat(columns.size(), 0.0);
            double sceneHeat = 0.0;
            for (uint32_t f = 0; f < scene.facetCount(); ++f) {
                const size_t side = 2U * static_cast<size_t>(f) +
                    (f >= scene.leafFacetCount && scene.vertices[f * 3U].normal[1] < 0.0f ? 1U : 0U);
                const double mixed = sunlitPart[side] * stateFlux[0].sensible[side] +
                    (1 - sunlitPart[side]) * stateFlux[1].sensible[side];
                heat[facetColumn[f]] += facetAreas[f] * mixed;
                sceneHeat += facetAreas[f] * mixed;
            }
            const double columnArea = double(columnSize) * double(columnSize);
            const double sceneMean = sceneHeat / std::max(1.0e-6, columnArea * double(columns.size()));
            const double wstarTarget = ue::convectiveVelocity(sceneMean, double(airDensity), double(airTemperature));
            maximumStabilityChange = static_cast<float>(std::abs(wstarTarget - sceneConvectiveVelocity));
            for (size_t i = 0; i < columns.size(); ++i) {
                const double desired = stabilityCorrection ? facetphysics::inverseObukhov(heat[i] / columnArea,
                    airDensity, airTemperature, columnAerodynamics[i]) : 0.0;
                maximumStabilityChange = std::max(maximumStabilityChange,
                    static_cast<float>(std::abs(desired - columnInverseL[i]) * columnAerodynamics[i].effectiveHeight));
                if (advance) {
                    columnSensible[i] = heat[i] / columnArea;
                    if (stabilityCorrection) {
                        const auto& a = columnAerodynamics[i];
                        const double inverseL = columnInverseL[i];
                        const double zeta = desired * a.effectiveHeight;
                        const double u = std::max(a.frictionVelocity, ue::kUstarMin);
                        const double mismatch = std::abs(columnSensible[i] + double(airDensity) * ue::kCpAir *
                            double(airTemperature) * u * u * u * inverseL / (ue::kKarman * ue::kGravity));
                        const bool signConsistent = (inverseL >= 0.0 ? columnSensible[i] : -columnSensible[i]) <=
                            0.25 * kColumnSensibleTolerance || std::abs(inverseL * a.effectiveHeight) <= 0.1;
                        const bool converged =
                            std::abs(desired - inverseL) * a.effectiveHeight <= 0.02 + 0.02 * std::abs(zeta) ||
                            (signConsistent && mismatch <= kColumnSensibleTolerance);
                        if (!converged) ++stabilityUnconvergedColumns;
                        if (!converged && !stabilityFrozen) {
                            const double error = desired - inverseL;
                            double& relax = columnStabilityRelax[i];
                            relax = columnStabilityError[i] * error < 0.0 ? std::max(0.02, 0.5 * relax) : std::min(0.5, 1.1 * relax);
                            columnStabilityError[i] = error;
                            columnInverseL[i] += relax * error;
                        }
                    }
                }
            }
            if (advance) {
                sceneConvectiveVelocity += .5 * (wstarTarget - sceneConvectiveVelocity);
                for (size_t i = 0; i < columns.size(); ++i) updateColumnAerodynamics(i);
                updateUrbanExchange();
                updateObjectExchange();
            }
        };
        // Maxima and temperature-equivalent residuals are diagnostics only.
        const auto measureEnergyResidual = [&](const std::vector<facetvk::SurfaceOptics>& optics) {
            maximumEnergyResidual = 0.0f;
            lumpedSurfaceResidual=0;
            maximumEnergyResidualEquivalent = 0.0f;
            maximumStomatalMismatch = maximumLeafEnergyResidual = 0.0f;
            equivalentFailingFacets = 0;
            // 每个面元（两个状态、两侧合计）只计一次，与 GPU 的 stats[7] 口径相同。
            std::vector<uint8_t> equivalentFlag(scene.facetCount(), 0);
            for (int state = 0; state < 2; ++state) {
                const StateFluxes& flux = stateFlux[state];
                const std::vector<float>& T = stateTemperature[state];
                for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
                    const bool object = facet < scene.leafFacetCount;
                    const size_t first = static_cast<size_t>(facet) * 2U;
                    for (size_t side = first; side < first + (object ? 1U : 2U); ++side) {
                        const float emissivity = std::clamp(1.0f - optics[side].reflectance - optics[side].transmittance, 0.0f, 1.0f);
                        const float residual = flux.residual(side, object);
                        if (object && surfaceForFacet(scene, facet).vegetation) {
                            maximumStomatalMismatch = std::max(maximumStomatalMismatch, flux.stomatalMismatch[side]);
                            maximumLeafEnergyResidual = std::max(maximumLeafEnergyResidual, std::abs(residual));
                        }
                        const float response = facetphysics::facetRadiativeResponse(radiatingFaces(facet), emissivity, T[side]) +
                            flux.sensibleSlope[side] +
                            flux.latentSlope[side] + flux.storageSlope[side] + flux.internalSlope[side] + (object ? flux.photovoltaicSlope[side] : 0.0f);
                        if (!std::isfinite(residual) || !std::isfinite(response)) throw std::runtime_error("FacetEB energy residual is not finite");
                        maximumEnergyResidual = std::max(maximumEnergyResidual, std::abs(residual));
                        if(lumpedFacet[facet]>=0)lumpedSurfaceResidual=std::max(lumpedSurfaceResidual,double(std::abs(residual)));
                        maximumEnergyResidualEquivalent = std::max(maximumEnergyResidualEquivalent, std::abs(residual) / std::max(1.0f, response));
                        if (std::abs(residual) / std::max(1.0f, response) > static_cast<float>(facetphysics::facetEnergyMaxEquivalentK))
                            equivalentFlag[facet] = 1;
                    }
                }
            }
            for (const uint8_t flag : equivalentFlag) equivalentFailingFacets += flag;
            failingEnergyFacets = countFailingEnergyFacets();
        };

        const auto advanceTemperature = [&](decltype(stateTemperature)& temperatures, const decltype(stateFlux)& fluxes,
                                            const std::vector<facetvk::SurfaceOptics>& longwaveOptics) {
            const float stepRelaxation = temperatureRelaxation;

            float deltaMax = 0.0f;
            for (int state = 0; state < 2; ++state)
            {
                std::vector<float> &T = temperatures[state];
                const StateFluxes &flux = fluxes[state];
                for (uint32_t facet = 0; facet < scene.facetCount(); ++facet)
                {
                    const size_t side0 = static_cast<size_t>(facet) * 2U;
                    const bool object = facet < scene.leafFacetCount;
                    for (size_t side = side0; side < side0 + (object ? 1U : 2U); ++side)
                    {
                        const float emissivity =
                            std::clamp(1.0f - longwaveOptics[side].reflectance - longwaveOptics[side].transmittance,
                                       0.0f, 1.0f);
                        const float residual = flux.residual(side, object);
                        const float derivative =
                            facetphysics::facetRadiativeResponse(radiatingFaces(facet), emissivity, T[side]) +
                            flux.sensibleSlope[side] + flux.latentSlope[side] + flux.storageSlope[side] + flux.internalSlope[side] +
                            (object ? flux.photovoltaicSlope[side] : 0.0f);
                        // 阻尼牛顿更新：ΔT = 残差 / max(1, 斜率)，单步限幅 ±5 K；候选温度限幅在 [175 K, 上限]，
                        // 上限默认 380 K（2026-11-28 前为 [220, 360] K），集总体表面用其 lumpedMaxSurfaceK。叶片直接采用联立求解的 temperatureStep，
                        // 其余按 temperatureRelaxation 松弛。物体面元两侧同温；地面朝下一侧复制朝上一侧。
                        const float maximumSurfaceK=lumpedFacet[facet]>=0
                            ? float(surfaceForFacet(scene,facet).lumpedMaxSurfaceK) : kSurfaceTemperatureMax;
                        const float candidate =
                            std::clamp(T[side] + std::clamp(residual / std::max(1.0f, derivative), -5.0f, 5.0f),
                                       kSurfaceTemperatureMin, maximumSurfaceK);
                        const float updated = T[side] + (object && surfaceForFacet(scene, facet).vegetation
                                                             ? flux.temperatureStep[side]
                                                             : stepRelaxation * (candidate - T[side]));
                        deltaMax = std::max(deltaMax, std::abs(updated - T[side]));
                        T[side] = updated;
                        if (object)
                            T[side0 + 1U] = updated;
                    }
                    if (!object) {
                        const size_t down = side0 + groundDownSide(facet);
                        T[down] = T[down ^ 1U];
                    }
                }
            }
            return deltaMax;
        };
        const auto matchesSensitivity = [&](const SensitivityParameter& parameter, uint32_t facet) {
            if (parameter.leaf) return facet < scene.leafFacetCount && surfaceForFacet(scene, facet).vegetation;
            if (facet < scene.leafFacetCount) return false;
            const int method = surfaceForFacet(scene, facet).soilTemperatureMethod;
            return !parameter.soilConductivity || method == 1 || method == 2;
        };
        const auto perturbedSoil = [&](int state, size_t g, const SurfaceParameters& soil, float factor) {
            return facetphysics::soilResponse(soilProfiles[state][g], soilBottomTemperature[g], soil.thermalConductivity * factor,
                                              soil.specificHeat * soil.density, dTime, soilBottomFixed);
        };
        // 两条路径共享差分、面积加权、产品格式及故障隔离。每次正负扰动从同一收敛态开始。
        const auto writeSensitivity = [&](const char* backend, auto&& evaluate) {
            if (sensitivityParameters.empty() || nodeConvergence() == stream_engine::EnergyConvergence::Aborted) return;
            try {
                const auto sensitivityStart = Clock::now();
                const size_t records = sensitivityParameters.size() * surfaceCount * 7U;
                std::vector<float> derivative(records, 0.0f);
                // 与过程文件 faceteb_T=*.bin 同一记录：潜热、显热、表面热通量、温度、净辐射、受光/阴影部分温度。
                const auto record = [&](const facetvk::EnergySnapshot& state, size_t side, float* out) {
                    const float w = sunlitPart[side];
                    const size_t sunlitIndex = side * 12U, shadedIndex = (surfaceCount + side) * 12U;
                    const auto mix = [&](size_t field) {
                        return w * state.fluxes[sunlitIndex + field] + (1.0f - w) * state.fluxes[shadedIndex + field];
                    };
                    const float t0 = state.temperatures[side], t1 = state.temperatures[surfaceCount + side];
                    out[0] = mix(3); out[1] = mix(1); out[2] = mix(5);
                    out[3] = w * t0 + (1.0f - w) * t1; out[4] = mix(0); out[5] = t0; out[6] = t1;
                };
                ProjectJson::Json perParameter = ProjectJson::Json::array();
                for (size_t p = 0; p < sensitivityParameters.size(); ++p) {
                    const auto& parameter = sensitivityParameters[p];
                    std::array<facetvk::EnergySnapshot, 2> solved;
                    uint32_t touched = 0;
                    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet)
                        if (matchesSensitivity(parameter, facet)) ++touched;
                    float lastStep = 0.0f;
                    for (int k = 0; k < 2; ++k) {
                        const float factor = k == 0 ? 1.0f + sensitivityStep : 1.0f - sensitivityStep;
                        solved[k] = evaluate(parameter, factor, lastStep);
                    }
                    float plus[7], minus[7];
                    double leafArea = 0, groundArea = 0;
                    std::array<double, 7> leafMean{}, groundMean{};
                    for (size_t side = 0; side < surfaceCount; ++side) {
                        record(solved[0], side, plus);
                        record(solved[1], side, minus);
                        float* out = derivative.data() + (p * surfaceCount + side) * 7U;
                        for (int field = 0; field < 7; ++field)
                            out[field] = (plus[field] - minus[field]) / (2.0f * sensitivityStep);
                        if (side % 2U != 0U) continue;   // 类别均值取几何法向侧（与过程文件读取约定一致）
                        const uint32_t facet = static_cast<uint32_t>(side / 2U);
                        const double area = facetAreas[facet];
                        auto& mean = facet < scene.leafFacetCount ? leafMean : groundMean;
                        (facet < scene.leafFacetCount ? leafArea : groundArea) += area;
                        for (int field = 0; field < 7; ++field) mean[field] += area * out[field];
                    }
                    const std::array<const char*, 7> fieldNames{"latentHeat", "sensibleHeat", "surfaceHeatFlux",
                        "temperature", "netRadiation", "sunlitTemperature", "shadedTemperature"};
                    ProjectJson::Json leafJson, groundJson;
                    for (int field = 0; field < 7; ++field) {
                        if (leafArea > 0) leafJson[fieldNames[field]] = leafMean[field] / leafArea;
                        if (groundArea > 0) groundJson[fieldNames[field]] = groundMean[field] / groundArea;
                    }
                    perParameter.push_back({{"parameter", parameter.name}, {"perturbedFacets", touched},
                        {"lastTemperatureStep_K", lastStep}, {"objectMean", leafJson}, {"groundMean", groundJson}});
                }
                const std::string stem = "facetsens_T=" + token;
                const std::filesystem::path directory = outputDirectory / "process";
                std::filesystem::create_directories(directory);
                std::ofstream sensitivityBinary(directory / (stem + ".bin"), std::ios::binary | std::ios::trunc);
                if (!sensitivityBinary) throw std::runtime_error("FacetEB cannot create sensitivity file " + stem);
                sensitivityBinary.write(reinterpret_cast<const char*>(derivative.data()),
                                        std::streamsize(derivative.size() * sizeof(float)));
                sensitivityBinary.close();
                if (!sensitivityBinary) throw std::runtime_error("FacetEB cannot finish sensitivity file " + stem);
                runIndex.value["products"].push_back("process/" + stem + ".bin");
                nodeSensitivity = {{"backend", backend}, {"file", "process/" + stem + ".bin"}, {"parameters", perParameter},
                    {"units", "per unit relative change of the parameter (d/d ln theta)"},
                    {"classMeans", "area-weighted over the geometric-normal side; objects = facets below leafFacetCount"},
                    {"wallSeconds", std::chrono::duration<double>(Clock::now() - sensitivityStart).count()}};
            } catch (const std::exception& error) {
                nodeSensitivity = nullptr;
                sensitivityFailures.push_back({{"node", node}, {"error", jsonUtf8(error.what())}});  // A1-1
                std::cerr << "faceteb: warning: node " << node << " sensitivity skipped (" << error.what()
                          << "); the node's other products are kept\n";
            }
        };
        std::vector<facetvk::SurfaceOptics> finalLongwaveOptics;
        facetvk::SolveResult finalLongwaveSolution;
        std::vector<float> finalLongwaveIncident;
        // 仅包装设备操作：输入错误、影子审计不一致和写出失败不应伪装成 GPU 故障。
        struct EnergyDeviceError : std::runtime_error { using std::runtime_error::runtime_error; };
        const auto energyCall = [](auto&& operation) {
            try { return operation(); }
            catch (const std::invalid_argument&) { throw; }
            catch (const std::exception& error) { throw EnergyDeviceError(error.what()); }
        };
        const auto solveGpuEnergy = [&] {
            const bool shadowEnergy = auditRequested;
            // 逐面元参数和时次强迫只上传一次；迭代中仅交换显热、交换系数和街谷需要的温度。
            // 2026-12-08 公式统一（规范 §1.7、§1.19）：I[4]、I[5] 的含义按面元类别：叶片/地面为柱的叶片/土壤阻抗；
            // 非叶物体 I[4] = 面心局地风 V（水面为 ρcp/ra_water），I[5] = 换热面倾角余弦 cosΣ（DOE-2 用）。
            const auto fillExchangeInputs = [&](float* data, size_t side) {
                const auto facet = static_cast<uint32_t>(side / 2U);
                const auto& aero = columnAerodynamics[facetColumn[facet]];
                const auto& mat = surfaceForFacet(scene, facet);
                if (facet < scene.leafFacetCount && !mat.vegetation) {
                    data[0] = mat.water ? objectWaterConductance[facet] : objectWind[facet];
                    data[1] = objectCosine[facet];
                } else {
                    data[0] = aero.leafResistance;
                    data[1] = aero.soilResistance;
                }
            };
            std::vector<float> gpuParameters(size_t(scene.facetCount()) * 32U, 0.0f);
            std::vector<float> gpuInputs(surfaceCount * 2U * 12U, 0.0f);
            std::vector<float> gpuTemperatures;
            gpuTemperatures.reserve(surfaceCount * 2U);
            for (const auto &values : stateTemperature)
                gpuTemperatures.insert(gpuTemperatures.end(), values.begin(), values.end());
            const auto initialOptics = makeEnergyLongwaveOptics(scene, stateTemperature, sunlitPart);
            for (uint32_t facet = 0; facet < scene.facetCount(); ++facet)
            {
                const auto &mat = surfaceForFacet(scene, facet);
                float *data = gpuParameters.data() + size_t(facet) * 32U;
                data[0] = mat.vegetation ? 1.0f : 0.0f;
                data[1] = mat.photovoltaic ? 1.0f : 0.0f;
                data[2] = mat.heatCapacityPerArea;
                // 2026-12-08 公式统一（规范 §1.7）：P[3] 只是材质对流乘数（船/车的相对风已并入 I[4] 的 V）。
                data[3] = mat.convectiveScale;
                data[4] = mat.pvEta25;
                data[5] = mat.pvGamma;
                data[6] = mat.pvBifaciality;
                data[7] = mat.surfaceResistance;
                data[8] = 0.0f;  // 2026-12-08 公式统一（规范 §1.14）：删除 θ < 0.03 时 LE = 0 的干土截断（槽位保留为 0）
                data[9] = float(mat.soilTemperatureMethod);
                const auto &leaf = mat.leaf;
                // Retain the CPU model's input-domain checks before dispatch.
                // Checking once per material avoids repeated validation per leaf.
                if (vegetationTemperatureMethod == 1 && mat.vegetation && !mat.photovoltaic &&
                    (facet == 0 || scene.materialIndices[facet] != scene.materialIndices[facet - 1]))
                    (void)facetbio::farquhar(leaf, airTemperature, 0.0, 0.5 * saturationVaporPressure(airTemperature),
                        saturationVaporPressure(airTemperature), airPressure, 0.0, carbonDioxide, airDensity, 100.0);
                data[10] = leaf.vcmax25;
                data[11] = leaf.ballBerrySlope;
                data[12] = leaf.ballBerry0;
                data[13] = leaf.rdParam;
                data[14] = leaf.kV;
                data[15] = leaf.stressFactor;
                data[16] = float(leaf.type);
                data[17] = float(leaf.temperatureCorrection);
                std::copy(leaf.tparam.begin(), leaf.tparam.end(), data + 18);
                data[23] = leaf.annualTemperature;
                data[24] = leaf.beta;
                data[25] = leaf.qLs;
                data[26] = leaf.sustainedNPQ;
                // energy.comp: 1 + local index of the soil-facing ground side.
                data[27] = facet >= scene.leafFacetCount ? 1.0f + float(groundDownSide(facet)) : 0.0f;
                // energy.comp P[28]: 0 thin shell, 1 water mixed layer (one exchanging
                // face, open-water LE; P[29] evaporation coefficient), 2 wall slab
                // (outdoor face only; P[29] its local side, conduction from I[7], I[8]).
                // Ground facets: P[28] = 1 neutral / 2 MOST（2026-12-08 起自由对流已删除，只作诊断标记）.
                const bool waterFacet = facet < scene.leafFacetCount && mat.water && !mat.vegetation;
                const bool wallFacet = facet < scene.leafFacetCount && wallIndex[facet] >= 0;
                data[28] = facet >= scene.leafFacetCount ? (stabilityCorrection ? 2.0f : 1.0f)
                    : wallFacet ? 2.0f : waterFacet ? 1.0f : 0.0f;
                data[29] = wallFacet ? float(wallOuter[size_t(wallIndex[facet])])
                    : waterFacet ? mat.evaporationCoefficient : 0.0f;
                // P[30] > 0: submerged ship-hull facet, total sensible conductance
                // P[30] towards the reference temperature P[31].
                if (!mat.vegetation) {
                    const auto contact = waterContact(facet, mat);
                    if (contact[0] > 0.0f) { data[30] = contact[0]; data[31] = contact[1]; }
                }
                const auto urbanRole = urbanSurface(facet);
                if (urbanRole == UrbanSurface::Road) {
                    data[29] = 1.0f;   // exchange coefficient and reference are the pc.canyon* values
                } else if (urbanRole == UrbanSurface::Wall) {
                    data[30] = -1.0f;
                    data[31] = 1.0f;
                } else if (urbanRole == UrbanSurface::Roof) {
                    data[30] = -1.0f;   // 2026-12-08：屋面改 DOE-2（V = 屋顶风，I[4]），只保留“城市固体、参考气温”的标记
                    data[31] = 0.0f;
                } else if (urbanRole == UrbanSurface::Canopy) {
                    data[31] = -1.0f;  // sensible-heat reference is the canyon air
                }
                // Non-leaf objects (their leaf-only slots 23, 24 are free):
                // P[23] heat source of the facet balance (W m-2), P[24] factor of the
                // net radiation (1 - wetted fraction of a shielded hull, else 1).
                if (facet < scene.leafFacetCount && !mat.vegetation) {
                    data[23] = 0.0f;
                    if (!wallFacet) {
                        data[23] = internalHeat.empty() ? 0.0f : internalHeat[facet];
                        if (waterFeedbackSource != 0.0f && mat.water) data[23] += waterFeedbackSource;
                    }
                    data[24] = shieldFraction(facet);
                    // 2026-12-08 公式统一（规范 §1.7）：非叶物体的叶片生化槽 P[10] 改放 DOE-2 粗糙度系数 R_f。
                    data[10] = static_cast<float>(roughnessOf(mat));
                }
            }
            for (int state = 0; state < 2; ++state)
                for (size_t side = 0; side < surfaceCount; ++side)
                {
                    const auto facet = static_cast<uint32_t>(side / 2U);
                    const auto &mat = surfaceForFacet(scene, facet);
                    const auto &column = columns[facetColumn[facet]];
                    float *data = gpuInputs.data() + (size_t(state) * surfaceCount + side) * 12U;
                    data[0] = previousStateTemperature[state][side];
                    data[1] = stateValue(absorbedShortwave, absorbedDirect, state, side);
                    data[2] = stateValue(absorbedParPhotons, absorbedParDirect, state, side);
                    data[3] = stateValue(incidentShortwave, incidentDirect, state, side);
                    fillExchangeInputs(data + 4, side);
                    data[6] = column.height > 0.0f ? -(column.top - facetHeight[facet]) / column.height : 0.0f;
                    if (facet >= scene.leafFacetCount && mat.soilTemperatureMethod == 1)
                    {
                        data[7] = soilStorageCoefficient(mat, dTime);
                        const float *history = soilHistory[state].data() + side * kSoilHistory;
                        double offset = -history[0];
                        for (size_t k = 1; k < kSoilHistory; ++k)
                            offset += (history[k - 1] - history[k]) * (std::sqrt(double(k + 1)) - std::sqrt(double(k)));
                        if (soilMemoryUsed) offset += soilMemoryChange(state, side, soilModes);
                        data[8] = data[7] * static_cast<float>(offset);
                    }
                    else if (facet >= scene.leafFacetCount && mat.soilTemperatureMethod == 2)
                    {
                        const auto &soil = soilResponses[state][side - firstGroundSide];
                        data[7] = static_cast<float>(soil.fluxSlope());
                        data[8] = static_cast<float>(soil.flux(0));
                    }
                    else if (facet < scene.leafFacetCount && wallIndex[facet] >= 0)
                    {
                        const auto &wall = wallResponses[state][size_t(wallIndex[facet])];
                        const size_t side0 = size_t(facet) * 2U;
                        data[7] = static_cast<float>(wall.fluxSlope());
                        data[8] = static_cast<float>(wall.flux(previousStateTemperature[state][side0]));
                    }
                    data[9] = initialOptics[side].reflectance;
                    data[10] = initialOptics[side].transmittance;
                    data[11] = sunlitPart[side];
                }
            // EnergyPush 前四项为面元数、物体面元数、植被温度方法、阶段号 phase（初始为 0，录制命令时更新）。
            // 后续依次为气温、空气密度、气压、水汽压、时间步、CO₂、温度松弛系数、风速、街谷气温和道路换热系数。
            // 之后 beginEnergyNode 把参数 / 输入 / 初始温度一次性上传到 GPU 能量求解器。
            const facetvk::EnergyPush push{scene.facetCount(),
                                           scene.leafFacetCount,
                                           static_cast<uint32_t>(vegetationTemperatureMethod),
                                           0,
                                           airTemperature,
                                           airDensity,
                                           airPressure,
                                           meteo.vaporPressure,
                                           dTime,
                                           carbonDioxide,
                                           temperatureRelaxation,
                                           meteo.windSpeed,
                                           canyonAir,
                                           static_cast<float>(canyonSurfaceH)};
            energyCall([&] { model.beginEnergyNode(push, gpuParameters, gpuInputs, gpuTemperatures); });
            std::vector<float> exchange(surfaceCount);
            // 作用：把 GPU 读回的快照导入主机：每态每侧的温度和 12 个通量槽（槽 0–10 依次为 fields
            // 的各项，槽 11 为叶片气孔阻抗 r_s，仅供审计），再更新平均温度。两态输出由 commitEnergyFluxes 混合。
            const auto importGpuState = [&](const facetvk::EnergySnapshot &snapshot) {
                const std::array<std::vector<float> StateFluxes::*, 11> fields{&StateFluxes::net,
                                                                               &StateFluxes::sensible,
                                                                               &StateFluxes::sensibleSlope,
                                                                               &StateFluxes::latent,
                                                                               &StateFluxes::latentSlope,
                                                                               &StateFluxes::storage,
                                                                               &StateFluxes::storageSlope,
                                                                               &StateFluxes::photovoltaic,
                                                                               &StateFluxes::photovoltaicSlope,
                                                                               &StateFluxes::temperatureStep,
                                                                               &StateFluxes::stomatalMismatch};
                for (int state = 0; state < 2; ++state)
                    for (size_t side = 0; side < surfaceCount; ++side)
                    {
                        const auto index = size_t(state) * surfaceCount + side;
                        stateTemperature[state][side] = snapshot.temperatures[index];
                        for (size_t field = 0; field < fields.size(); ++field)
                            (stateFlux[state].*fields[field])[side] = snapshot.fluxes[index * 12U + field];
                    }
                updateMeanTemperature();
            };
            // 作用：导入 GPU 端归约出的统计量：最大能量残差、温度等效残差、气孔失配、叶片残差，
            // 以及残差超限的面元数。
            const auto importGpuStatistics = [&](const facetvk::EnergyStatistics &statistics) {
                maximumEnergyResidual = statistics.maxima[0];
                maximumEnergyResidualEquivalent = statistics.maxima[1];
                maximumStomatalMismatch = statistics.maxima[2];
                maximumLeafEnergyResidual = statistics.maxima[3];
                failingEnergyFacets = statistics.failingFacets;
                equivalentFailingFacets = statistics.equivalentFailingFacets;
            };
            // 以下为可选的 CPU/GPU “影子”审计（shadowEnergy）：每次 GPU 评估后，用 CPU 实现复算入射、
            // 通量与温度更新并和 GPU 结果比较；严格模式遇到首个不一致即抛异常，调查模式（shadowSurvey）只
            // 按“类别/字段”计数。仅用于验证，不改变计算结果（导入的始终是 GPU 状态）。
            std::vector<float> shadowNextTemperature;
            // Surface class of a facet, for the mismatch report.
            const auto shadowClass = [&](uint32_t facet) -> std::string {
                if (facet >= scene.leafFacetCount) return stabilityCorrection ? "ground(MOST)" : "ground";
                const auto& surface = surfaceForFacet(scene, facet);
                if (surface.vegetation) return surface.photovoltaic ? "leaf-pv" : "leaf";
                if (wallIndex[facet] >= 0) return "wall";
                if (surface.water) return "water";
                if (gpuParameters[size_t(facet) * 32U + 30U] > 0.0f) return "submerged-hull";
                return "solid-shell";
            };
            // Strict mode (1) throws at the first mismatch, survey mode (2) counts them.
            const auto shadowMismatch = [&](uint32_t facet, int state, const std::string& field,
                                            float difference, float cpuValue, float gpuValue) {
                const std::string label = shadowClass(facet) + "/" + field;
                auto& entry = shadowMismatches[label];
                if (entry.count++ == 0 || difference > entry.maxDifference || !std::isfinite(difference)) {
                    entry.facet = facet; entry.state = state; entry.node = static_cast<uint32_t>(node);
                    entry.cpu = cpuValue; entry.gpu = gpuValue;
                }
                if (std::isfinite(difference)) entry.maxDifference = std::max(entry.maxDifference, difference);
                if (!shadowSurvey)
                    throw std::runtime_error("CPU/GPU energy shadow mismatch (" + label + ") at node " + std::to_string(node) +
                        ", facet " + std::to_string(facet) + ", state " + std::to_string(state) +
                        ", difference " + std::to_string(difference) +
                        ", CPU " + std::to_string(cpuValue) + ", GPU " + std::to_string(gpuValue));
            };
            const std::array<const char*, 9> shadowFieldNames{"net", "sensible", "sensibleSlope", "latent",
                "latentSlope", "storage", "storageSlope", "photovoltaic", "photovoltaicSlope"};
            // 作用：执行一次影子审计。步骤：1 比较长波入射辐照（容差 1e-4 W m-2）；
            // 2 CPU 自由求解叶片并只松散比较气孔阻抗；3 强加 GPU 的气孔阻抗后严格比较各项通量；
            // 4 用 CPU 通量预测下一步温度（供 evaluate 后与 GPU 的温度更新比较）。
            // Optional audit: compare both implementations inside one run so
            // stochastic coplanar raster ties cannot change their forcing.
            const auto verifyGpuEvaluation = [&]() {
                if (!shadowEnergy) return;
                const auto audit = energyCall([&] { return model.readEnergyState(true); });
                importGpuState(audit);
                auto cpuRadiation = audit.radiation;
                cpuRadiation.incident.clear();
                const auto cpuIncident = energyCall([&] { return model.incidentIrradiance(cpuRadiation, audit.optics, skyLongwave); });
                for (size_t side = 0; side < surfaceCount; ++side) {
                    const float difference = std::abs(cpuIncident[side] - audit.radiation.incident[side]);
                    shadowIncidentMaximum = std::max(shadowIncidentMaximum, difference);
                    if (!(difference <= 0.0001f))
                        shadowMismatch(static_cast<uint32_t>(side / 2U), 0, "incident", difference,
                            cpuIncident[side], audit.radiation.incident[side]);
                }
                // The coupled leaf solve (stomatal bisection with a log tolerance, each
                // trial solving the leaf temperature) stops at the first trial inside
                // the tolerance. Any rounding difference between the CPU float and the
                // GPU double physiology can move that exit by one bisection step, so
                // the two resistances may differ by about the tolerance (ln units) and
                // leaf latent heat by a corresponding fraction. Therefore: (1) solve the
                // CPU freely and compare only the resistance, loosely (0.1 in ln, a sanity
                // bound: the exit band is the tolerance divided by the slope of
                // ln(rs) - ln(target), which is small where humidity feedback is strong,
                // so the difference can exceed twice the tolerance); (2) impose the GPU resistance
                // on the CPU leaf and compare every flux and the
                // stomatal mismatch tightly, which tests the formulas, not the exit step.
                evaluateEnergyFluxes(audit.optics, cpuIncident);
                std::vector<float> imposedResistance(2U * surfaceCount, 0.0f);
                for (int state = 0; state < 2; ++state)
                    for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
                        if (!surfaceForFacet(scene, facet).vegetation) continue;
                        const size_t side = size_t(facet) * 2U, index = size_t(state) * surfaceCount + side;
                        // energy.comp reports the leaf r_s in slot 11 (a leaf has no heat source).
                        // Recovering it from the latent heat would be ill-conditioned near
                        // saturation, where the vapour deficit is a difference of two nearly
                        // equal float values.
                        const double resistance = audit.fluxes[index * 12U + 11U];
                        if (!(resistance >= 1.0 && resistance <= 625000.0)) continue;
                        imposedResistance[index] = static_cast<float>(resistance);
                        const float freeResistance = stateFlux[state].leafResistance[side];
                        const float difference = static_cast<float>(std::abs(std::log(freeResistance / resistance)));
                        shadowResistanceMaximum = std::max(shadowResistanceMaximum, difference);
                        if (!(difference <= 0.1f))
                            shadowMismatch(facet, state, "stomatalResistance(ln)", difference,
                                freeResistance, static_cast<float>(resistance));
                    }
                auditLeafResistance = &imposedResistance;
                evaluateEnergyFluxes(audit.optics, cpuIncident);
                auditLeafResistance = nullptr;
                shadowNextTemperature = audit.temperatures;
                const std::array<std::vector<float> StateFluxes::*, 9> fields{
                    &StateFluxes::net, &StateFluxes::sensible, &StateFluxes::sensibleSlope,
                    &StateFluxes::latent, &StateFluxes::latentSlope, &StateFluxes::storage,
                    &StateFluxes::storageSlope, &StateFluxes::photovoltaic, &StateFluxes::photovoltaicSlope};
                for (int state = 0; state < 2; ++state)
                    for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
                        const bool object = facet < scene.leafFacetCount;
                        const auto& surface = surfaceForFacet(scene, facet);
                        const auto& flux = stateFlux[state];
                        const size_t first = size_t(facet) * 2;
                        for (size_t side = first; side < first + (object ? 1U : 2U); ++side) {
                            const size_t index = size_t(state) * surfaceCount + side;
                            for (size_t field = 0; field < fields.size(); ++field) {
                                const float difference = std::abs((flux.*fields[field])[side] - audit.fluxes[index * 12 + field]);
                                if (!std::isfinite(difference) || difference > 0.01f)
                                    shadowMismatch(facet, state, shadowFieldNames[field], difference,
                                        (flux.*fields[field])[side], audit.fluxes[index * 12 + field]);
                                if (field == 0 || field == 1 || field == 3 || field == 5 || field == 7)
                                    shadowFluxMaximum = std::max(shadowFluxMaximum, difference);
                            }
                            if (object && surface.vegetation && imposedResistance[index] > 0.0f) {
                                const float difference = std::abs(flux.stomatalMismatch[side] - audit.fluxes[index * 12 + 10]);
                                if (!std::isfinite(difference) || difference > 0.0005f)
                                    shadowMismatch(facet, state, "stomatalMismatch(ln)", difference,
                                        flux.stomatalMismatch[side], audit.fluxes[index * 12 + 10]);
                            }
                            const float t = stateTemperature[state][side];
                            const float e = std::clamp(1.0f - audit.optics[side].reflectance - audit.optics[side].transmittance, 0.0f, 1.0f);
                            const float residual = flux.residual(side, object);
                            const float response = facetphysics::facetRadiativeResponse(radiatingFaces(facet), e, t) +
                                flux.sensibleSlope[side] + flux.latentSlope[side] + flux.storageSlope[side] + flux.internalSlope[side] + (object ? flux.photovoltaicSlope[side] : 0.0f);
                            const float candidate = std::clamp(t + std::clamp(residual / std::max(1.0f, response), -5.0f, 5.0f), kSurfaceTemperatureMin, kSurfaceTemperatureMax);
                            shadowNextTemperature[index] = t + (object && surface.vegetation ? flux.temperatureStep[side] : temperatureRelaxation * (candidate - t));
                            if (object) shadowNextTemperature[index + 1] = shadowNextTemperature[index];
                        }
                        if (!object) {
                            const size_t down = size_t(state) * surfaceCount + first + groundDownSide(facet);
                            shadowNextTemperature[down] = shadowNextTemperature[down ^ 1U];
                        }
                    }
                shadowClassFacets.clear();
                for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) ++shadowClassFacets[shadowClass(facet)];
                ++shadowEvaluations;
                importGpuState(audit); // Auditing never substitutes CPU states.
            };
            // 步骤 E（GPU 路径）：能量-辐射耦合迭代，最多 maximumCouplingIterations 轮。每轮：
            // GPU 评估能量（含长波辐射度）→ 导入统计 → 可选审计 → 稳定度修正时检查稳定度变化 →
            // 收敛则退出 → GPU 更新温度 → 稳定度修正时更新 1/L 并把新的叶片/土壤阻抗回传 GPU（I[4]、I[5]）。
            // 收敛判据只需归约量与街谷温差，完整状态留给审计和最终输出。2026-12-08：开 MOST 时上限为 couplingLimit，超出 maximumCouplingIterations
            // 的轮次冻结各柱 1/L。
            const auto evaluateGpu = [&] {
                importGpuStatistics(energyCall([&] { return model.evaluateEnergy(skyLongwave); }));
                verifyGpuEvaluation();
            };
            physical_flow::couple(static_cast<int>(couplingLimit), [&](uint32_t coupling) {
                stabilityFrozen = coupling >= maximumCouplingIterations;
                evaluateGpu();
                if (energyConverged()) return true;
                maximumTemperatureDelta = energyCall([&] {
                    const auto delta = model.updateEnergyCoupling(stateFlux[0].sensible, stateFlux[1].sensible,
                        (urbanCanyon || shadowEnergy) ? &stateTemperature : nullptr);
                    if (coupling == 0) checkFacetGpuFault("eb-energy", node - startNode + 1);
                    return delta;
                });
                if (shadowEnergy) {
                    for (size_t side = 0; side < shadowNextTemperature.size(); ++side) {
                        const float difference = std::abs(stateTemperature[side / surfaceCount][side % surfaceCount] - shadowNextTemperature[side]);
                        const uint32_t updatedFacet = static_cast<uint32_t>((side % surfaceCount) / 2U);
                        // A leaf temperature is the root of the coupled leaf equation, which both
                        // solvers stop once a Newton correction is below 0.01 K (leafThermalToleranceK):
                        // rounding can move that exit by one iteration, so leaves get 1e-3 K.
                        const float updateTolerance = updatedFacet < scene.leafFacetCount &&
                            surfaceForFacet(scene, updatedFacet).vegetation ? 0.001f : 0.0002f;
                        if (!std::isfinite(difference) || difference > updateTolerance)
                            shadowMismatch(updatedFacet, int(side / surfaceCount),
                                "temperatureUpdate(K)", difference, shadowNextTemperature[side], stateTemperature[side / surfaceCount][side % surfaceCount]);
                        if (std::isfinite(difference)) shadowUpdateMaximum = std::max(shadowUpdateMaximum, difference);
                    }
                    ++shadowUpdates;
                }
                updateStability();
                if (urbanCanyon) {
                    updateUrbanAir();
                    energyCall([&] { model.setEnergyCanyon(canyonAir, static_cast<float>(canyonSurfaceH)); });
                }
                for (size_t side = 0; side < surfaceCount; side += 2)
                    fillExchangeInputs(exchange.data() + side, side);
                energyCall([&] { model.updateEnergyExchange(exchange); });
                couplingIterations = coupling + 1;
                return false;
            }, evaluateGpu);
            auto snapshot = energyCall([&] { return model.readEnergyState(true); });
            importGpuState(snapshot);
            // Verify the GPU reduction from the already downloaded final fluxes.
            // The GPU sums the residual in double, the host recount in float, so a facet
            // whose residual lies within rounding of the 2 W m-2 threshold can be counted
            // on one side only. Policy (2026-11-27): a difference of at most 1 % of the
            // facets is a warning; a node that used its whole iteration budget is never
            // aborted (the run comes first). 2026-12-05：更大的差异也不再中止整轮运行——
            // 记警告、取两者中较大的未收敛数（保守地标为“未收敛”），结果照常保留。
            {
                const uint32_t hostFailing = countFailingEnergyFacets();
                const uint32_t difference = hostFailing > failingEnergyFacets
                    ? hostFailing - failingEnergyFacets : failingEnergyFacets - hostFailing;
                failingCountCheck = {hostFailing, difference};
                if (difference != 0) {
                    const bool budgetExhausted = couplingIterations >= maximumCouplingIterations;
                    const bool withinTolerance = double(difference) <= 0.01 * double(scene.facetCount());
                    if (!withinTolerance && !budgetExhausted && nodeConvergence() != stream_engine::EnergyConvergence::Aborted) {
                        std::cerr << "faceteb: warning: CPU/GPU energy failing-facet count mismatch at node " << node
                                  << ": GPU " << failingEnergyFacets << ", host " << hostFailing << " of "
                                  << scene.facetCount() << " facets (above the 1 % tolerance); the larger count is used\n";
                        failingEnergyFacets = std::max(failingEnergyFacets, hostFailing);
                    }
                    std::cerr << "faceteb: warning: node " << node << " failing-facet count GPU " << failingEnergyFacets
                              << " vs host " << hostFailing << " (difference " << difference << " of "
                              << scene.facetCount() << " facets" << (withinTolerance ? ", within 1 %" : ", iteration budget exhausted")
                              << "); results kept\n";
                }
            }
            if (!sensitivityParameters.empty()) {
                // The canyon (urban air temperature and wall/road coefficient) stays frozen at its converged
                // state in the perturbed solves: beginEnergyNode takes the push constants as they are.
                // 敏感度使用末态阻抗，而非节点入口的参数。
                for (int state = 0; state < 2; ++state)
                    for (size_t side = 0; side < surfaceCount; ++side)
                        fillExchangeInputs(gpuInputs.data() + (size_t(state) * surfaceCount + side) * 12U + 4U, side);
                auto sensitivityPush = push;
                sensitivityPush.canyonAir = canyonAir;
                sensitivityPush.canyonSurface = static_cast<float>(canyonSurfaceH);
                const auto& baseTemperatures = snapshot.temperatures;
                writeSensitivity("gpu", [&](const SensitivityParameter& parameter, float factor, float& lastStep) {
                    std::vector<float> perturbed = gpuParameters;
                    std::vector<float> perturbedInputs = gpuInputs;
                    if (parameter.soilConductivity) {
                        // 与 gpuInputs 的组装相同的条件与槽位（见上方步骤“节点输入”）。
                        for (uint32_t facet = scene.leafFacetCount; facet < scene.facetCount(); ++facet) {
                            const auto& soil = surfaceForFacet(scene, facet);
                            if (!matchesSensitivity(parameter, facet)) continue;
                            for (int state = 0; state < 2; ++state)
                                for (size_t side = size_t(facet) * 2U; side < size_t(facet) * 2U + 2U; ++side) {
                                    float* data = perturbedInputs.data() + (size_t(state) * surfaceCount + side) * 12U;
                                    if (soil.soilTemperatureMethod == 2) {
                                        const size_t g = side - firstGroundSide;
                                        const auto response = perturbedSoil(state, g, soil, factor);
                                        data[7] = static_cast<float>(response.fluxSlope());
                                        data[8] = static_cast<float>(response.flux(0));
                                    } else {
                                        const float scale = std::sqrt(factor);
                                        data[7] *= scale;
                                        data[8] *= scale;
                                    }
                                }
                        }
                    } else {
                        for (uint32_t facet = 0; facet < scene.facetCount(); ++facet) {
                            if (!matchesSensitivity(parameter, facet)) continue;
                            perturbed[size_t(facet) * 32U + parameter.slot] *= factor;
                        }
                    }
                    model.beginEnergyNode(sensitivityPush, perturbed, perturbedInputs, baseTemperatures);
                    for (uint32_t iteration = 0; iteration < sensitivityIterations; ++iteration) {
                        (void)model.evaluateEnergy(skyLongwave);
                        lastStep = model.updateEnergyTemperature();
                    }
                    (void)model.evaluateEnergy(skyLongwave);
                    return model.readEnergyState();
                });
            }
            finalLongwaveOptics = std::move(snapshot.optics);
            finalLongwaveSolution = std::move(snapshot.radiation);
            finalLongwaveIncident = finalLongwaveSolution.incident;
            updateStability(false);
        };
        const auto tryGpuEnergy = [&] {
            // 热历史只在进入节点时推进一次。保留柱状态，设备故障时从本节点耦合入口重算，不回放产品或 ACK。
            const auto initialL = columnInverseL, initialHeat = columnSensible;
            const double initialVelocity = sceneConvectiveVelocity;
            try { solveGpuEnergy(); }
            catch (const EnergyDeviceError& error) {
                switchToCpu("energy", error);
                stateTemperature = previousStateTemperature;
                updateMeanTemperature();
                columnInverseL = initialL;
                columnSensible = initialHeat;
                sceneConvectiveVelocity = initialVelocity;
                std::fill(columnStabilityRelax.begin(), columnStabilityRelax.end(), 0.5);
                std::fill(columnStabilityError.begin(), columnStabilityError.end(), 0.0);
                stabilityUnconvergedColumns = couplingIterations = 0;
                maximumTemperatureDelta = 0.0f;
                for (size_t i = 0; i < columns.size(); ++i) updateColumnAerodynamics(i);
                updateUrbanExchange();
                updateObjectExchange();
                canyonAir = airTemperature;
                if (urbanCanyon) updateUrbanAir();
            }
        };
        const auto solveNodeEnergy = [&] {
            shortwaveDone = Clock::now();
            if (!(meteo.longwave > 0.0f)) {
                ++longwaveFilledNodes;
                if (filledLongwave.fellBack) ++longwaveSwinbankNodes;
            }
            prepareExchange();
            prepareEnergyFluxes();
            if (urbanCanyon) updateUrbanAir();
            if (gpuEnergy) tryGpuEnergy();
            if (gpuEnergy) return;
            // 步骤 E（CPU 路径）：同样的耦合迭代。每轮：按当前温度重解长波辐射度 → 入射 →
            // evaluateEnergyFluxes → 残差诊断 → 收敛则退出 → 逐面侧阻尼牛顿更新温度 →
            // 更新平均温度与稳定度（1/L）。2026-12-08：上限 couplingLimit，同 GPU 路径。
            physical_flow::couple(static_cast<int>(couplingLimit), [&](uint32_t coupling) {
                stabilityFrozen = coupling >= maximumCouplingIterations;
                const std::vector<facetvk::SurfaceOptics> longwaveOptics =
                    makeEnergyLongwaveOptics(scene, stateTemperature, sunlitPart);
                const facetvk::SolveResult longwaveSolution =
                    solveRadiation(longwaveOptics, skyLongwave, kIterations, 1.0f);
                const std::vector<float> longwaveIncident =
                    incidentRadiation(longwaveSolution, longwaveOptics, skyLongwave);
                evaluateEnergyFluxes(longwaveOptics, longwaveIncident);
                measureEnergyResidual(longwaveOptics);
                updateStability(false);
                // Test the same state that will be reported. A pre-update residual
                // cannot certify temperatures/resistances changed later in the step.
                if (energyConverged()) return true;
                maximumTemperatureDelta = advanceTemperature(stateTemperature, stateFlux, longwaveOptics);
                updateMeanTemperature();
                if (urbanCanyon) updateUrbanAir();
                updateStability();
                couplingIterations = coupling + 1U;
                return false;
            }, [&] {
                finalLongwaveOptics = makeEnergyLongwaveOptics(scene, stateTemperature, sunlitPart);
                finalLongwaveSolution = solveRadiation(finalLongwaveOptics, skyLongwave, kIterations, 1.0f);
                finalLongwaveIncident = incidentRadiation(finalLongwaveSolution, finalLongwaveOptics, skyLongwave);
                evaluateEnergyFluxes(finalLongwaveOptics, finalLongwaveIncident);
                measureEnergyResidual(finalLongwaveOptics);
                updateStability(false);
            });
            // CPU 敏感度：只修改局部温度、通量、集总热体和受扰动的土壤响应。保持短波、交换阻抗、街谷和热历史不变。
            writeSensitivity("cpu", [&](const SensitivityParameter& parameter, float factor, float& lastStep) {
                auto trial = stateTemperature;
                auto fluxes = stateFlux;
                auto bodies = lumpedBodies;
                Perturbation change;
                SoilResponses perturbedResponses;
                if (parameter.soilConductivity) {
                    change.thermal = factor;
                    perturbedResponses = soilResponses;
                    for (size_t g = 0; g < groundSides; ++g) {
                        const auto& soil = surfaceForFacet(scene, static_cast<uint32_t>((firstGroundSide + g) / 2));
                        if (soil.soilTemperatureMethod == 2)
                            for (int state = 0; state < 2; ++state)
                                perturbedResponses[state][g] = perturbedSoil(state, g, soil, factor);
                    }
                } else if (parameter.slot == 10U) change.vcmax = factor;
                else if (parameter.slot == 11U) change.ballBerry = factor;
                else change.resistance = factor;
                for (uint32_t i = 0; i <= sensitivityIterations; ++i) {
                    const auto optics = makeEnergyLongwaveOptics(scene, trial, sunlitPart);
                    const auto solution = solveRadiation(optics, skyLongwave, kIterations, 1.0f);
                    const auto incident = incidentRadiation(solution, optics, skyLongwave);
                    evaluateFluxState(optics, incident, trial, fluxes, bodies,
                                      parameter.soilConductivity ? perturbedResponses : soilResponses, &change);
                    if (i < sensitivityIterations) lastStep = advanceTemperature(trial, fluxes, optics);
                }
                // 仅填公共写出器使用的槽位。
                facetvk::EnergySnapshot result;
                result.temperatures.reserve(2 * surfaceCount);
                result.fluxes.resize(2 * surfaceCount * 12);
                for (size_t state = 0; state < 2; ++state) {
                    result.temperatures.insert(result.temperatures.end(), trial[state].begin(), trial[state].end());
                    for (size_t side = 0; side < surfaceCount; ++side) {
                        auto* v = result.fluxes.data() + (state * surfaceCount + side) * 12;
                        v[0] = fluxes[state].net[side];
                        v[1] = fluxes[state].sensible[side];
                        v[3] = fluxes[state].latent[side];
                        v[5] = fluxes[state].storage[side];
                    }
                }
                return result;
            });
        };
        physical_flow::runEnergyStep(solveNodeShortwave, solveNodeEnergy, commitEnergyFluxes);
        const auto convergence = nodeConvergence();
        const bool converged = convergence == stream_engine::EnergyConvergence::Passed;
        const bool couplingConverged = energyConverged();
        couplingDone = Clock::now();
        if (!converged) runConvergence = convergence;
        if (failingEnergyFacets > worstFailingFacets) {
            worstFailingFacets = failingEnergyFacets;
            worstConvergenceNode = node;
        }
        const auto convergenceFields = convergenceMetadata(failingEnergyFacets, convergence);
        ProjectJson::Json nodeRecord{
            {"node", node}, {"token", token}, {"julianTime", meteo.julianTime},
            {"solarZenith", scene.sunZenith}, {"solarAzimuth", scene.sunAzimuth},
            {"converged", converged}, {"couplingConverged", couplingConverged},
            {"iterations", couplingIterations}, {"iterationBudget", maximumCouplingIterations},
            {"energyFailingFacets", failingEnergyFacets}, {"energyTotalFacets", scene.facetCount()},
            {"energyFailingFacetFraction", convergenceFields["unconvergedFraction"]},
            {"temperatureDelta", maximumTemperatureDelta}, {"temperatureTolerance", temperatureTolerance},
            {"energyResidual", maximumEnergyResidual}, {"energyResidualUnits", "W m-2"},
            {"energyResidualTemperatureEquivalent", maximumEnergyResidualEquivalent},
            {"energyEquivalentFailingFacets", equivalentFailingFacets},
            {"convergenceCriterion", "quantile: facets with |R| >= 2 W m-2 and facets with |R|/(dR/dT) > 0.5 K each < 0.1 %; maxima are diagnostics"}
        };
        nodeRecord.update(convergenceFields);
        if (stabilityCorrection) {
            // 2026-12-08 收敛控制诊断（只在开 MOST 时写，关 MOST 的记录不变）：迭代上限（超出 iterationBudget 的轮次冻结 1/L）、
            // 是否进入冻结阶段、最后一次更新时 1/L 未满足判据的柱数。
            nodeRecord["iterationLimit"] = couplingLimit;
            nodeRecord["stabilityFrozenPhase"] = couplingIterations >= maximumCouplingIterations;
            nodeRecord["stabilityUnconvergedColumns"] = stabilityUnconvergedColumns;
        }
        if (!backendFallback.empty()) {
            nodeRecord["energyBackend"] = gpuEnergy ? "gpu" : "cpu";
            nodeRecord["radiationBackend"] = useCpuBackend ? "cpu" : "gpu";
        }
        if (gpuEnergy) {
            nodeRecord["energyFailingFacetsHostRecount"] = failingCountCheck.host;
            nodeRecord["energyFailingFacetCountDifference"] = failingCountCheck.difference;
        }
        ProjectJson::Json diagnostic{
            {"stabilityCorrection", stabilityCorrection},
            {"energyResidualThreshold_W_m2", facetphysics::facetEnergyResidualThreshold},
            {"maximumStabilityChange", maximumStabilityChange}, {"stomataFrozen", false},
            {"maximumStomatalLogMismatch", maximumStomatalMismatch}, {"maximumLeafEnergyResidual_W_m2", maximumLeafEnergyResidual},
            {"soilLayerEdges_m", facetphysics::soilEdges}, {"soilBottomBoundary", soilBottomFixed ? "fixed temperature (soilSet Tsoil) at 3 m (2026-12-09 method option)"
                                                                                   : "zero flux at 3 m (2026-12-08 formula unification)"},
            {"columns", ProjectJson::Json::array()}, {"soilProfiles", ProjectJson::Json::array()}};
        diagnostic.update(nodeRecord);
        diagnostic["lowerBoundary"] = groundEscapeJson(graph);
        diagnostic["lowerBoundary"]["longwaveGroundRadiosity_W_m2"] = finalLongwaveSolution.groundRadiosity;
        diagnostic["lowerBoundary"]["skyLongwave_W_m2"] = skyLongwave;
        const std::string diagnosticFile = "diagnostics/facet_physics_node=" + std::to_string(node) + ".json";
        // 节点诊断是附带产品：写不进去只警告（2026-12-05 起不再中止整轮运行）。
        const auto writeNodeDiagnostics = [&]() {
            try {
                const auto path = outputDirectory / diagnosticFile;
                std::filesystem::create_directories(path.parent_path());
                std::ofstream stream(path);
                stream << jsonDump(diagnostic, 2) << '\n';  // A1-1：编码兜底
                stream.close();
                if (!stream) throw std::runtime_error("cannot write " + diagnosticFile);
            } catch (const std::exception& error) {
                std::cerr << "faceteb: warning: node diagnostics not written (" << error.what() << "); continuing\n";
            }
        };
        if (!converged) {
            const bool exceeded = convergenceFields["exceedsMaxUnconvergedFraction"].get<bool>();
            std::cerr << "faceteb: warning: node " << node << " has " << failingEnergyFacets << " of " << scene.facetCount()
                      << " unconverged facets (" << convergenceFields["unconvergedFraction"].dump()
                      << ", maximum " << maxUnconvergedFraction << ")"
                      << (exceeded ? "; above the maximum - results are suspect, kept and flagged, the run continues" : "")
                      << "\n";
        }
        if (gpuEnergy && auditRequested) {
            ProjectJson::Json mismatches = ProjectJson::Json::array();
            for (const auto& [label, entry] : shadowMismatches)
                mismatches.push_back({{"class_field", label}, {"count", entry.count},
                    {"maxDifference", entry.maxDifference}, {"firstOrWorstNode", entry.node},
                    {"facet", entry.facet}, {"state", entry.state}, {"cpu", entry.cpu}, {"gpu", entry.gpu}});
            runIndex.value["energyVerification"] = {
                {"status", shadowMismatches.empty() ? "PASS" : "MISMATCH"}, {"sameRadiativeInputs", true},
                {"mode", shadowSurvey ? "survey" : "strict"},
                {"evaluations", shadowEvaluations}, {"updates", shadowUpdates},
                {"maxAbsIncident_W_m2", shadowIncidentMaximum},
                {"maxAbsFlux_W_m2", shadowFluxMaximum},
                {"maxAbsTemperatureUpdate_K", shadowUpdateMaximum},
                {"maxLeafResistanceDifference_ln", shadowResistanceMaximum},
                {"auditedFacetsByClass", shadowClassFacets}, {"mismatches", mismatches}};
        }
        // 2026-12-01 健壮优先：超过 maxUnconvergedFraction 的节点不再中止（nodeConvergence 已降为 Warning），
        // 本节点产品与诊断照常写出（见后面的 completed 记录），exceedsMaxUnconvergedFraction=true 标注结果可疑，
        // 运行继续到下一个节点。
        for (size_t i = 0; i < columns.size(); ++i)
            if (saveEnergyProcess) diagnostic["columns"].push_back({{"index", i}, {"inverseObukhovLength_m-1", columnInverseL[i]},
                {"leafResistance_s_m", columnAerodynamics[i].leafResistance}, {"soilResistance_s_m", columnAerodynamics[i].soilResistance}});
        // 步骤 G：土壤热量闭合检查（仅 soilTemperatureMethod == 2 的朝上地面侧；仅诊断，但有副作用）：
        // 对受光/阴影两态按受光比例加权，求表面通量 topFlux、底部通量 bottomFlux 与层储热 storage，
        // 闭合残差 = topFlux - bottomFlux - storage；同时把新土壤剖面写回 soilProfiles、
        // 把土柱热含量写入 previousSoilHeat，供下一节点使用。
        double maxSoilClosure = 0;
        // Heat-content closure across nodes (W m-2): change of the stored heat
        // of the whole surface, sum over states of p*C*T, from the end of the
        // preceding node minus the conducted/storage flux of this node. Zero
        // when the sunlit/shaded transfer conserves heat; equal to the legacy
        // jump / dt otherwise.
        double soilClosureArea = 0, soilClosureSum = 0, soilClosureAbs = 0, soilClosureMax = 0;
        // Area-weighted soil-column summary (method 2, upward side of the ground): conducted
        // flux into the column at the surface and out of it at the bottom, column heat, and
        // the bottom-layer temperature, for the multi-day drift/closure check.
        double columnArea = 0, columnTop = 0, columnBottom = 0, columnHeat = 0, columnCapacity = 0,
            columnLastLayer = 0, columnSurface = 0;
        ProjectJson::Json soilColumnSummary;
        double objectClosureArea = 0, objectClosureSum = 0, objectClosureAbs = 0, objectClosureMax = 0;
        const bool closureAvailable = node != startNode;
        for (size_t g = 0; g < groundSides; ++g) {
            const size_t side = firstGroundSide + g;
            const auto& soil = surfaceForFacet(scene, static_cast<uint32_t>(side / 2));
            if (soil.soilTemperatureMethod != 2) continue;
            if (side % 2U == groundDownSide(static_cast<uint32_t>(side / 2))) continue;
            double conducted = 0, heat = 0, topSum = 0, bottomSum = 0, lastSum = 0, surfaceSum = 0;
            for (int state = 0; state < 2; ++state) {
                const double weight = state == 0 ? sunlitPart[side] : 1.0 - sunlitPart[side];
                const auto next = soilResponses[state][g].profile(stateTemperature[state][side]);
                const double topFlux = soilResponses[state][g].flux(stateTemperature[state][side]);
                // 2026-12-08 公式统一（规范 §1.17）：下边界零通量。
                // 2026-12-09 方法选项（决定 #7）：fixedTemperature 时底部通量 = k/(½Δz_last)·(T_last − T_bottom)（向下为正）。
                const double lastWidth = facetphysics::soilEdges[facetphysics::soilLayers] -
                    facetphysics::soilEdges[facetphysics::soilLayers - 1];
                const double bottomFlux = soilBottomFixed
                    ? soil.thermalConductivity / (0.5 * lastWidth) * (next.back() - soilBottomTemperature[g]) : 0.0;
                (void)next;
                conducted += weight * (topFlux - bottomFlux);
                heat += weight * soilColumnHeat(soil, next);
                topSum += weight * topFlux; bottomSum += weight * bottomFlux;
                lastSum += weight * next.back(); surfaceSum += weight * stateTemperature[state][side];
                double storage = 0;
                for (size_t layer = 0; layer < facetphysics::soilLayers; ++layer)
                    storage += soil.specificHeat * soil.density * (facetphysics::soilEdges[layer + 1] - facetphysics::soilEdges[layer]) *
                        (next[layer] - soilProfiles[state][g][layer]) / dTime;
                maxSoilClosure = std::max(maxSoilClosure, std::abs(topFlux - bottomFlux - storage));
                if (saveEnergyProcess) diagnostic["soilProfiles"].push_back({{"side", side}, {"state", state},
                    {"temperature_K", next}, {"surfaceTemperature_K", stateTemperature[state][side]},
                    {"bottomTemperature_K", soilBottomTemperature[g]}, {"surfaceFlux_W_m2", topFlux},
                    {"bottomFlux_W_m2", bottomFlux}, {"storage_W_m2", storage}});
                soilProfiles[state][g] = next;
            }
            if (closureAvailable) {
                const double area = facetAreas[side / 2];
                const double residual = (heat - previousSoilHeat[g]) / dTime - conducted;
                soilClosureArea += area; soilClosureSum += area * residual; soilClosureAbs += area * std::abs(residual);
                soilClosureMax = std::max(soilClosureMax, std::abs(residual));
            }
            previousSoilHeat[g] = heat;
            {
                const double area = facetAreas[side / 2];
                columnArea += area; columnTop += area * topSum; columnBottom += area * bottomSum;
                columnHeat += area * heat; columnLastLayer += area * lastSum; columnSurface += area * surfaceSum;
                columnCapacity += area * soil.specificHeat * soil.density * facetphysics::soilEdges.back();
            }
        }
        // 土壤柱按面积加权的汇总（表面/底部通量、柱热量、平均温度），用于多日漂移与闭合检查。
        if (columnArea > 0) soilColumnSummary = {{"area_m2", columnArea},
            {"meanSurfaceTemperature_K", columnSurface / columnArea},
            {"meanSurfaceFlux_W_m2", columnTop / columnArea}, {"meanBottomFlux_W_m2", columnBottom / columnArea},
            {"meanColumnHeat_J_m2", columnHeat / columnArea},
            {"meanColumnTemperature_K", columnHeat / columnCapacity},
            {"meanBottomLayerTemperature_K", columnLastLayer / columnArea}};
        diagnostic["maximumSoilClosure_W_m2"] = maxSoilClosure;
        // 物体面元（墙体除外）的热含量闭合：热含量 = 单位面积热容 × 受光/阴影加权温度，
        // 残差 = Δ热含量/dTime - 储热通量；同时更新 previousObjectHeat（有副作用）。
        for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
            if (wallIndex[facet] >= 0) continue; // slab heat: buildingWalls closure below
            const size_t side = static_cast<size_t>(facet) * 2U;
            const double capacity = std::max(0.0f, surfaceForFacet(scene, facet).heatCapacityPerArea);
            const double heat = capacity * (sunlitPart[side] * static_cast<double>(stateTemperature[0][side]) +
                (1.0 - sunlitPart[side]) * static_cast<double>(stateTemperature[1][side]));
            if (closureAvailable && capacity > 0) {
                const double area = facetAreas[facet];
                const double residual = (heat - previousObjectHeat[facet]) / dTime - storageHeat[side];
                objectClosureArea += area; objectClosureSum += area * residual; objectClosureAbs += area * std::abs(residual);
                objectClosureMax = std::max(objectClosureMax, std::abs(residual));
            }
            previousObjectHeat[facet] = heat;
        }
        // 步骤 H：车辆座舱（及发动机舱）的隐式热平衡，在每个节点的表面温度解出后进行。
        // 流程：各车辆累计透射太阳功率 → 把壁板响应对室内温度线性化 → 解座舱空气/内饰
        // （部件模型再含发动机块与舱内空气）→ 用新的室内温度推进壁板剖面。方程与参数见 docs/vehicle-thermal.md。
        // Vehicle cabins: implicit lumped air + interior-mass step. The wall inner
        // heat flux is linear in the cabin air temperature (backward Euler
        // response), q(Ta) = q0 - K (Ta - Ta0), so the walls are coupled to the
        // cabin without iterating the surface solution; the slab profiles are then
        // advanced with the new cabin temperature (exact energy closure per slab).
        // 模块：一辆车在本节点的座舱计算数据。active 表示有壁板参与；parts 表示使用部件分建模。
        // qTrans 透过车窗的太阳功率（W）；qSolar 内饰吸收的太阳功率；qOcc 乘员代谢；
        // qWall0 / kWall 为壁板向室内传热的线性响应 q = q0 - K(T - Tref)（K 单位 W K-1）；
        // gVent 通风导热（W K-1）；ach 换气次数（h-1）；qAc 空调制冷功率（W）；airCap / interiorCap 热容（J K-1）；
        // *Old 为上一节点温度。其余为部件模型的节点数据（内饰 4 节点、发动机块与发动机舱）。
        struct CabinNode {
            bool active{false}, parts{false};
            double airOld{}, interiorOld{}, outdoor{}, qTrans{}, qSolar{}, qWall0{}, kWall{}, qOcc{}, gVent{}, ach{}, qAc{}, airCap{}, interiorCap{};
            // Parts model: node data of the step (interior nodes k = 0..3, air, engine block and bay).
            int m{0};
            double phi{0}, qFirewall{0}, gBay{0}, qEngine{0}, qBlock{0}, qRadiator{0}, qHood0{0}, kHood{0}, bayOld{0}, blockOld{0};
            std::array<double, 4> intOld{}, share{}, cap{}, hcA{}, w{}, qIn{};
            std::map<std::string, double> window;  // transmitted power per window group (W)
        };
        std::vector<CabinNode> cabinNodes(vehicles.size());
        std::vector<double> wallInnerK(wallFacets.size(), 0.0), wallOuterK(wallFacets.size(), 0.0), wallIndoorQ(wallFacets.size(), 0.0);
        // 步骤 H0：建筑分层室内。墙板对室内温度线性化（室内 +1 K 的响应差），与各层空气、蓄热体联立做向后欧拉：
        //   Ca dTa/dt = Gi(Tm-Ta) + Q墙(Ta) + (G窗+G风)(To-Ta) + 0.5 Q内
        //   Cm dTm/dt = Gi(Ta-Tm) + Q太阳 + 0.5 Q内 + Σ G板(Tm邻-Tm) + G地(Tg-Tm)
        // 消去 Ta 后，Tm 在楼层方向是三对角方程组。
        for (size_t first = 0; first < indoor.size(); first += size_t(scene.indoorZones[first].floors)) {
            const size_t floors = size_t(scene.indoorZones[first].floors);
            std::vector<double> airDiagonal(floors, 1.0), airRhs(floors, 0.0), diagonal(floors, 1.0), rhs(floors, 0.0), link(floors, 0.0);
            for (size_t k = 0; k < floors; ++k) {
                auto& zone = indoor[first + k];
                if (!zone.active) continue;
                const auto& p = *zone.p;
                zone.airOld = zone.airK;
                zone.massOld = zone.massK;
                zone.qWall0 = zone.kWall = zone.qSolar = 0;
                for (size_t w : zone.walls) {
                    const uint32_t f = wallFacets[w];
                    const size_t side = size_t(f) * 2U;
                    const double share = opaqueShare(zone, f) * facetAreas[f];
                    if (facetTilt(f) < 0.5f)
                        zone.qSolar += p.windowRatio * p.windowSHGC * facetAreas[f] * incidentShortwave[side + wallOuter[w]];
                    auto warmer = slabOf(w);
                    const double conductance = warmer.indoorConductance();
                    const size_t last = warmer.cells() - 1;
                    warmer.indoorK += 1.0;
                    for (int state = 0; state < 2; ++state) {
                        const double weight = state == 0 ? sunlitPart[side] : 1.0 - sunlitPart[side];
                        if (!(weight > 0)) continue;
                        const double surface = stateTemperature[state][side];
                        const auto& r0 = wallResponses[state][w];
                        const double t0 = r0.offset[last] + r0.slope[last] * surface;
                        const auto r1 = facetphysics::wallResponse(wallProfiles[state][w], warmer, dTime,
                            internalHeat.empty() ? 0.0 : double(internalHeat[f]));
                        const double t1 = r1.offset[last] + r1.slope[last] * surface;
                        zone.qWall0 += weight * share * conductance * (t0 - zone.airK);
                        zone.kWall += weight * share * conductance * (1.0 - (t1 - t0));
                    }
                }
                zone.airCap = double(airDensity) * physconst::kAirHeatCapacity * zone.volume;
                zone.massCap = p.indoorCapacity * zone.floorArea;
                zone.exchange = p.indoorExchange * zone.floorArea;
                zone.gWindow = p.windowRatio * p.windowU * zone.wallArea;
                // 开窗判断用上一节点的室内气温：室外更凉才开窗，否则只有基本换气。
                const double ach = airTemperature < zone.airOld ? std::max(p.indoorAch, p.indoorOpenAch) : p.indoorAch;
                zone.gVent = zone.airCap * ach / 3600.0;
                zone.qGain = p.indoorGain * zone.floorArea;
                airDiagonal[k] = zone.airCap / dTime + zone.exchange + zone.kWall + zone.gWindow + zone.gVent;
                airRhs[k] = zone.airCap / dTime * zone.airOld + zone.qWall0 + zone.kWall * zone.airOld +
                    (zone.gWindow + zone.gVent) * airTemperature + 0.5 * zone.qGain;
                diagonal[k] = zone.massCap / dTime + zone.exchange - zone.exchange * zone.exchange / airDiagonal[k];
                rhs[k] = zone.massCap / dTime * zone.massOld + zone.qSolar + 0.5 * zone.qGain +
                    zone.exchange * airRhs[k] / airDiagonal[k];
                if (k == 0) {
                    diagonal[k] += p.groundFloorU * zone.floorArea;
                    rhs[k] += p.groundFloorU * zone.floorArea * zone.groundK;
                }
            }
            for (size_t k = 0; k + 1 < floors; ++k) {
                if (!indoor[first + k].active || !indoor[first + k + 1].active) continue;
                link[k] = indoor[first].p->floorSlabU * std::min(indoor[first + k].floorArea, indoor[first + k + 1].floorArea);
                diagonal[k] += link[k];
                diagonal[k + 1] += link[k];
            }
            for (size_t k = 1; k < floors; ++k) {
                const double factor = link[k - 1] / diagonal[k - 1];
                diagonal[k] -= factor * link[k - 1];
                rhs[k] += factor * rhs[k - 1];
            }
            std::vector<double> mass(floors, 0.0);
            for (size_t k = floors; k-- > 0;)
                mass[k] = (rhs[k] + (k + 1 < floors ? link[k] * mass[k + 1] : 0.0)) / diagonal[k];
            for (size_t k = 0; k < floors; ++k) {
                auto& zone = indoor[first + k];
                if (!zone.active) continue;
                zone.massK = mass[k];
                zone.airK = (airRhs[k] + zone.exchange * mass[k]) / airDiagonal[k];
                zone.slabQ = (k > 0 ? link[k - 1] * (mass[k - 1] - mass[k]) : 0.0) +
                    (k + 1 < floors ? link[k] * (mass[k + 1] - mass[k]) : 0.0);
                zone.groundQ = k == 0 ? zone.p->groundFloorU * zone.floorArea * (zone.groundK - mass[k]) : 0.0;
                for (size_t w : zone.walls) {
                    wallIndoor[w] = zone.airK;
                    const auto slab = slabOf(w);
                    for (int state = 0; state < 2; ++state)
                        wallResponses[state][w] = facetphysics::wallResponse(wallProfiles[state][w], slab, dTime,
                            internalHeat.empty() ? 0.0 : double(internalHeat[wallFacets[w]]));
                }
            }
        }
        for (size_t vi = 0; vi < vehicles.size(); ++vi) {
            auto& v = vehicles[vi];
            if (v.walls.empty()) continue;
            const auto& b = *v.body;
            CabinNode& c = cabinNodes[vi];
            c.active = true;
            c.airOld = v.airK;
            c.interiorOld = v.interiorK;
            c.outdoor = airTemperature;
            // 壁板线性化用的室内参考温度：部件模型取壳体边界温度 boundaryK，否则取座舱空气温度。
            const double indoorRef = v.parts ? v.boundaryK : v.airK;
            // 步骤 1：累计透过车窗的太阳功率 qTrans（W）= Σ 面元面积 × 透射短波（取室外侧）；
            // 部件模型再按车窗网格组分别累计，用于逐窗输出。
            for (uint32_t f : v.glassFacets) {
                const int32_t gw = wallIndex[f];
                const size_t gside = size_t(f) * 2U + (gw >= 0 ? wallOuter[size_t(gw)] : 0U);
                const double watts = double(facetAreas[f]) * transmittedShortwave[gside];
                c.qTrans += watts;
                if (v.parts) c.window[surfaceForFacet(scene, f).meshName] += watts;
            }
            // 步骤 2：壁板线性化。对每块壁板把室内温度加 1 K 重新求一次壁板响应，得到向室内传热 q 对
            // 室内温度的斜率 K = G·(1 - dT_inner/dT_room)；受光/阴影两态按受光比例加权。
            // 这样壁板与座舱耦合时不需要迭代表面解。
            // Linear response of the slabs: q(T) = q0 - K (T - T_ref) for the cabin walls (T_ref = indoorRef)
            // and the bonnet slabs (T_ref = bay air).
            const auto linearize = [&](size_t w, double reference, double& q0, double& k) {
                const uint32_t f = wallFacets[w];
                const size_t side = size_t(f) * 2U;
                auto slab1 = slabOf(w);
                const double conductance = slab1.indoorConductance();
                slab1.indoorK += 1.0;
                const size_t last = slab1.cells() - 1;
                for (int state = 0; state < 2; ++state) {
                    const double weight = state == 0 ? sunlitPart[side] : 1.0 - sunlitPart[side];
                    if (!(weight > 0)) continue;
                    const double surface = stateTemperature[state][side];
                    const auto& r0 = wallResponses[state][w];
                    const double t0 = r0.offset[last] + r0.slope[last] * surface;
                    const auto r1 = facetphysics::wallResponse(wallProfiles[state][w], slab1, dTime,
                        internalHeat.empty() ? 0.0 : double(internalHeat[f]));
                    const double t1 = r1.offset[last] + r1.slope[last] * surface;
                    q0 += weight * facetAreas[f] * conductance * (t0 - reference);
                    k += weight * facetAreas[f] * conductance * (1.0 - (t1 - t0));
                }
            };
            for (size_t w : v.walls) linearize(w, indoorRef, c.qWall0, c.kWall);
            // 步骤 3：座舱热容与通风。airCap = ρ·cp·V（J K-1）；ACH 取设定通风与开窗缝换气中较大者；
            // 行驶时 ACH 不低于 clamp(8 + 1.2·v, 10, 30)；开空调时取内循环，ACH 上限 5；
            // gVent = airCap·ACH/3600（W K-1）；qSolar = 内饰吸收比例 × 透射太阳；qOcc = 人数 × 人均代谢。
            c.airCap = double(airDensity) * physconst::kAirHeatCapacity * b.cabinVolume;
            c.interiorCap = b.interiorCapacity;
            c.ach = b.windowCracked ? std::max(b.ventilationAch, b.crackedAch) : b.ventilationAch;
            if (b.vehicleSpeed > 0.0f) c.ach = std::max(c.ach, std::clamp(8.0 + 1.2 * double(b.vehicleSpeed), 10.0, 30.0));
            if (b.acOn) c.ach = std::min(c.ach, 5.0);
            c.gVent = c.airCap * c.ach / 3600.0;
            c.qSolar = b.absorbedFraction * c.qTrans;
            c.qOcc = double(b.occupants) * b.metabolicW;
            // 步骤 4a：部件分建模。未知数 x = [T_air, 内饰节点 k = 0..m-1, (T_block, T_bay)]；
            // 向后欧拉，稠密线性方程组（n <= 7）用部分主元高斯消元求解；phi 为壳体辐射份额，
            // 把壁板得热的一部分分配给内饰节点而不是空气。求解后写回车辆状态并推进壁板剖面。
            if (v.parts) {
                // Parts model: unknowns x = [T_air, T_interior k..., (T_block, T_bay)]; backward Euler, dense solve (n <= 7).
                c.parts = true;
                const bool engine = b.engineMulti;
                const int m = b.interiorMulti ? 4 : 1;
                c.m = m;
                double radSum = 0;
                for (int k = 0; k < m; ++k) {
                    c.share[k] = b.interiorMulti ? b.intShare[k] : 1.0;
                    c.cap[k] = b.interiorMulti ? b.intCapacity[k] : b.interiorCapacity;
                    c.hcA[k] = b.interiorMulti ? b.intHcA[k] : b.interiorH * b.interiorArea;
                    c.w[k] = b.interiorMulti ? b.intRadArea[k] : 0.0;
                    c.intOld[k] = v.intK[k];
                    radSum += c.w[k];
                }
                c.phi = b.interiorMulti && radSum > 0 ? b.shellRadFraction : 0.0;
                for (int k = 0; k < m; ++k) c.w[k] = radSum > 0 ? c.w[k] / radSum : 0.0;
                for (size_t w : v.hoodWalls) linearize(w, v.bayK, c.qHood0, c.kHood);
                c.bayOld = v.bayK;
                c.blockOld = v.blockK;
                const int n = 1 + m + (engine ? 2 : 0), iBlock = 1 + m, iBay = 2 + m;
                c.qEngine = engine && b.engineOn ? b.enginePowerW * b.engineShare : 0.0;
                c.qBlock = c.qEngine * b.engineSplit[1];
                c.qRadiator = c.qEngine * b.engineSplit[0] + (v.underArea > 0 ? 0.0 : c.qEngine * b.engineSplit[2]);
                c.gBay = engine ? double(airDensity) * physconst::kAirHeatCapacity * (b.bayVent0 + b.bayVentK * double(b.vehicleSpeed)) : 0.0;
                const double phi = c.phi, storeA = c.airCap / dTime, Tref = indoorRef;
                // 作用：组装并求解部件模型的线性方程组。行 0 为空气节点，行 1..m 为内饰节点，
                // iBlock / iBay 为发动机块与发动机舱空气；acGain·(acSet - T_air) 为比例空调项，
                // acFixed 为定功率制冷（W）。返回 x（单位 K）。
                const auto solve = [&](double acGain, double acSet, double acFixed) {
                    std::array<std::array<double, 8>, 8> a{};
                    std::array<double, 8> rhs{};
                    // Air row.
                    double hcSum = 0;
                    for (int k = 0; k < m; ++k) hcSum += c.hcA[k];
                    a[0][0] = storeA + hcSum + (1 - phi) * (1 - phi) * c.kWall + c.gVent + acGain + (engine ? b.firewallG : 0.0);
                    rhs[0] = storeA * v.airK + (1 - phi) * (c.qWall0 + c.kWall * Tref) + c.qOcc + c.gVent * airTemperature + acGain * acSet - acFixed;
                    for (int k = 0; k < m; ++k) a[0][1 + k] = -c.hcA[k] + (1 - phi) * c.kWall * phi * c.w[k];
                    if (engine) a[0][iBay] = -b.firewallG;
                    // Interior rows.
                    for (int k = 0; k < m; ++k) {
                        const double sk = c.cap[k] / dTime, wk = phi * c.w[k];
                        a[1 + k][0] = -c.hcA[k] + wk * c.kWall * (1 - phi);
                        for (int j = 0; j < m; ++j) a[1 + k][1 + j] = wk * c.kWall * phi * c.w[j];
                        a[1 + k][1 + k] += sk + c.hcA[k];
                        rhs[1 + k] = sk * v.intK[k] + c.share[k] * c.qSolar + wk * (c.qWall0 + c.kWall * Tref);
                    }
                    if (engine) {
                        const double sE = b.engineBlockCapacity / dTime, sB = b.engineBayCapacity / dTime;
                        a[iBlock][iBlock] = sE + b.engineBlockBay;
                        a[iBlock][iBay] = -b.engineBlockBay;
                        rhs[iBlock] = sE * v.blockK + c.qBlock;
                        a[iBay][iBay] = sB + b.engineBlockBay + c.gBay + b.firewallG + c.kHood;
                        a[iBay][iBlock] = -b.engineBlockBay;
                        a[iBay][0] = -b.firewallG;
                        rhs[iBay] = sB * v.bayK + c.qRadiator + c.gBay * airTemperature + c.qHood0 + c.kHood * c.bayOld;
                    }
                    for (int i = 0; i < n; ++i) {            // Gaussian elimination, partial pivoting
                        int p = i;
                        for (int r = i + 1; r < n; ++r) if (std::abs(a[r][i]) > std::abs(a[p][i])) p = r;
                        if (!(std::abs(a[p][i]) > 0)) throw std::runtime_error("Singular vehicle cabin system");
                        std::swap(a[i], a[p]); std::swap(rhs[i], rhs[p]);
                        for (int r = i + 1; r < n; ++r) {
                            const double factor = a[r][i] / a[i][i];
                            for (int cc = i; cc < n; ++cc) a[r][cc] -= factor * a[i][cc];
                            rhs[r] -= factor * rhs[i];
                        }
                    }
                    std::array<double, 8> x{};
                    for (int i = n - 1; i >= 0; --i) {
                        double s = rhs[i];
                        for (int cc = i + 1; cc < n; ++cc) s -= a[i][cc] * x[cc];
                        x[i] = s / a[i][i];
                    }
                    return x;
                };
                // 空调逻辑：先按无空调求解；若座舱空气高于设定温度 setpoint，先试比例控制
                // （增益 acPower/acBand），若结果仍高于 setpoint + acBand 则改为满功率 acPower；
                // qAc 记录实际制冷功率（W）。
                auto x = solve(0, 0, 0);
                if (b.acOn && b.acPower > 0) {
                    const double setpoint = b.acSetpointC + 273.15;
                    if (x[0] > setpoint) {
                        const double gain = b.acPower / b.acBandK;
                        const auto proportional = solve(gain, setpoint, 0);
                        if (proportional[0] <= setpoint + b.acBandK) { x = proportional; c.qAc = gain * (x[0] - setpoint); }
                        else { x = solve(0, 0, b.acPower); c.qAc = b.acPower; }
                    }
                }
                // 写回车辆状态：空气、各内饰节点、壳体边界温度 boundaryK = (1-phi)·T_air + phi·内饰辐射加权平均，
                // 以及发动机块/舱内空气；随后用新的室内边界温度重算各壁板（和引擎盖壁板）的响应。
                v.airK = x[0];
                for (int k = 0; k < m; ++k) v.intK[k] = x[1 + k];
                double radMean = 0;
                for (int k = 0; k < m; ++k) radMean += c.w[k] * v.intK[k];
                v.boundaryK = (1 - phi) * v.airK + phi * radMean;
                v.interiorK = v.intK[0];
                if (engine) { v.blockK = x[iBlock]; v.bayK = x[iBay]; }
                for (size_t w : v.walls) {
                    wallIndoor[w] = v.boundaryK;
                    const auto slab = slabOf(w);
                    for (int state = 0; state < 2; ++state)
                        wallResponses[state][w] = facetphysics::wallResponse(wallProfiles[state][w], slab, dTime,
                            internalHeat.empty() ? 0.0 : double(internalHeat[wallFacets[w]]));
                }
                for (size_t w : v.hoodWalls) {
                    wallIndoor[w] = v.bayK;
                    const auto slab = slabOf(w);
                    for (int state = 0; state < 2; ++state)
                        wallResponses[state][w] = facetphysics::wallResponse(wallProfiles[state][w], slab, dTime,
                            internalHeat.empty() ? 0.0 : double(internalHeat[wallFacets[w]]));
                }
                continue;
            }
            // 步骤 4b：集总座舱（无部件分建模）。内饰为单个热容节点：先对内饰做向后欧拉并消去，
            // 得到只含空气温度的单个方程 lhs·T_air = rhs；空调逻辑同上（比例控制 / 满功率）。
            const double conv = b.interiorH * b.interiorArea, storeI = c.interiorCap / dTime, storeA = c.airCap / dTime;
            const double total = storeI + conv, convEff = conv * storeI / total;
            const double rhs = storeA * v.airK + c.qWall0 + c.kWall * v.airK + c.qOcc + c.gVent * airTemperature +
                conv * (storeI * v.interiorK + c.qSolar) / total;
            const double lhs = storeA + c.kWall + c.gVent + convEff;
            double air = rhs / lhs;
            if (b.acOn && b.acPower > 0) {
                const double setpoint = b.acSetpointC + 273.15;
                if (air > setpoint) {
                    const double gain = b.acPower / b.acBandK;
                    const double proportional = (rhs + gain * setpoint) / (lhs + gain);
                    if (proportional <= setpoint + b.acBandK) { air = proportional; c.qAc = gain * (air - setpoint); }
                    else { air = (rhs - b.acPower) / lhs; c.qAc = b.acPower; }
                }
            }
            v.airK = air;
            v.interiorK = (storeI * c.interiorOld + c.qSolar + conv * air) / total;
            for (size_t w : v.walls) {
                wallIndoor[w] = air;
                const auto slab = slabOf(w);
                for (int state = 0; state < 2; ++state)
                    wallResponses[state][w] = facetphysics::wallResponse(wallProfiles[state][w], slab, dTime,
                        internalHeat.empty() ? 0.0 : double(internalHeat[wallFacets[w]]));
            }
        }
        // 步骤 I：把建筑/车辆壁板（wallFacets）推进到已求解的表面温度。副作用：更新 wallProfiles、
        // previousWallHeat、wallInnerK/OuterK/IndoorQ，并写入 diagnostic["buildingWalls"]（面积加权汇总与热量闭合）。
        if (!wallFacets.empty()) {
            // Advance the slabs to the solved surface temperatures. Closure per
            // facet: change of the area-weighted slab heat since the end of the
            // preceding node minus (surface conduction - indoor flux).
            double area = 0, indoorSum = 0, outerSum = 0, innerSum = 0, closureSum = 0, closureMax = 0;
            for (size_t w = 0; w < wallFacets.size(); ++w) {
                const uint32_t facet = wallFacets[w];
                const auto slab = slabOf(w);
                const size_t side = size_t(facet) * 2U;
                double heat = 0, conducted = 0, indoor = 0, inner = 0, outer = 0;
                for (int state = 0; state < 2; ++state) {
                    const double weight = state == 0 ? sunlitPart[side] : 1.0 - sunlitPart[side];
                    const double surface = stateTemperature[state][side];
                    const auto next = wallResponses[state][w].profile(surface);
                    conducted += weight * wallResponses[state][w].flux(surface);
                    indoor += weight * slab.indoorFlux(next);
                    inner += weight * slab.innerSurfaceK(next);
                    outer += weight * surface;
                    heat += weight * slab.heat(next);
                    wallProfiles[state][w] = next;
                }
                const double residual = (heat - previousWallHeat[w]) / dTime - (conducted - indoor) -
                    (internalHeat.empty() ? 0.0 : double(internalHeat[facet]));
                previousWallHeat[w] = heat;
                wallInnerK[w] = inner;
                wallOuterK[w] = outer;
                wallIndoorQ[w] = indoor;
                area += facetAreas[facet];
                indoorSum += facetAreas[facet] * indoor;
                outerSum += facetAreas[facet] * outer;
                innerSum += facetAreas[facet] * inner;
                closureSum += facetAreas[facet] * residual;
                closureMax = std::max(closureMax, std::abs(residual));
            }
            diagnostic["buildingWalls"] = {{"facets", wallFacets.size()}, {"area_m2", area},
                {"meanOuterSurfaceTemperature_K", outerSum / area}, {"meanInnerSurfaceTemperature_K", innerSum / area},
                {"meanIndoorFlux_W_m2", indoorSum / area},
                {"heatClosureMean_W_m2", closureAvailable ? closureSum / area : 0.0},
                {"heatClosureMaxAbs_W_m2", closureAvailable ? closureMax : 0.0}};
        }
        // 步骤 I2：分层室内输出。building_indoor.csv 每节点每层一行（分项单位 W，正值 = 本层得热），
        // 运行索引 buildingIndoor.summary 给出各层最高、最低、平均气温与最大相对闭合残差。
        if (!indoor.empty()) {
            std::ofstream csv(outputDirectory / "building_indoor.csv", node == startNode ? std::ios::trunc : std::ios::app);
            if (node == startNode)
                csv << "node,julianTime,building,floor,outdoorC,airC,massC,wallW,windowW,solarW,ventilationW,internalW,slabW,groundW,residualW\n";
            csv << std::setprecision(9);
            ProjectJson::Json summary = ProjectJson::Json::array();
            for (size_t z = 0; z < indoor.size(); ++z) {
                auto& zone = indoor[z];
                if (!zone.active) continue;
                double wallQ = 0;
                for (size_t w : zone.walls) wallQ += opaqueShare(zone, wallFacets[w]) * facetAreas[wallFacets[w]] * wallIndoorQ[w];
                const double windowQ = zone.gWindow * (airTemperature - zone.airK), ventQ = zone.gVent * (airTemperature - zone.airK);
                const double stored = (zone.airCap * (zone.airK - zone.airOld) + zone.massCap * (zone.massK - zone.massOld)) / dTime;
                const double residual = stored - (wallQ + windowQ + ventQ + zone.qSolar + zone.qGain + zone.slabQ + zone.groundQ);
                const double scale = std::max({1.0, std::abs(wallQ), std::abs(windowQ), std::abs(ventQ), zone.qSolar, zone.qGain,
                    std::abs(zone.slabQ), std::abs(zone.groundQ), std::abs(stored)});
                zone.maxClosure = std::max(zone.maxClosure, std::abs(residual) / scale);
                if (zone.airK > zone.maxAirK) { zone.maxAirK = zone.airK; zone.maxTime = meteo.julianTime; }
                zone.minAirK = std::min(zone.minAirK, zone.airK);
                zone.sumAirK += zone.airK;
                ++zone.samples;
                const auto& info = scene.indoorZones[z];
                csv << node << ',' << meteo.julianTime << ',' << info.building << ',' << info.floor + 1 << ','
                    << airTemperature - 273.15 << ',' << zone.airK - 273.15 << ',' << zone.massK - 273.15 << ',' << wallQ << ','
                    << windowQ << ',' << zone.qSolar << ',' << ventQ << ',' << zone.qGain << ',' << zone.slabQ << ','
                    << zone.groundQ << ',' << residual << '\n';
                summary.push_back({{"building", info.building}, {"floor", info.floor + 1}, {"maxAirTemperature_C", zone.maxAirK - 273.15},
                    {"maxTime", zone.maxTime}, {"minAirTemperature_C", zone.minAirK - 273.15},
                    {"meanAirTemperature_C", zone.sumAirK / zone.samples - 273.15}, {"maxRelativeClosure", zone.maxClosure}});
            }
            runIndex.value["buildingIndoor"]["summary"] = summary;
            runIndex.writeOrWarn();
        }
        // 步骤 J：输出车辆座舱诊断。每辆车一行 JSON（温度、能量平衡分项、相对闭合残差），
        // 写入 diagnostics/vehicle_cabin_node=<n>.json 并打印 VEHICLE_PARTS / VEHICLE_CABIN 日志行；
        // 同时更新各车的运行峰值（座舱最高温、内饰、发动机、最大相对闭合）供运行汇总使用。
        if (!vehicles.empty()) {
            // Cabin balance per vehicle (temperatures, no comfort indices):
            //   dE/dt = Q_wall + Q_occ + Q_solar - G_vent (Ta - Tout) - Q_ac.
            ProjectJson::Json rows = ProjectJson::Json::array();
            std::vector<double> wallQ(vehicles.size(), 0.0);
            for (size_t w = 0; w < wallFacets.size(); ++w)
                if (wallVehicle[w] >= 0 && cabinNodes[size_t(wallVehicle[w])].active)
                    wallQ[size_t(wallVehicle[w])] += facetAreas[wallFacets[w]] * wallIndoorQ[w];
            for (size_t vi = 0; vi < vehicles.size(); ++vi) {
                auto& v = vehicles[vi];
                const CabinNode& c = cabinNodes[vi];
                // mean(facets, which)：which = 0 为面元表面温度（受光/阴影加权）；1 / 2 对墙体面元分别取
                // 室外 / 室内表面温度；结果按面积加权，无面元时返回 NaN。
                // Area-weighted surface temperatures of the body / glass / underbody.
                const auto mean = [&](const std::vector<uint32_t>& facets, int which) {
                    double sum = 0, a = 0;
                    for (uint32_t f : facets) {
                        const size_t side = size_t(f) * 2U;
                        double value;
                        if (wallIndex[f] >= 0 && which >= 1) value = which == 1 ? wallOuterK[size_t(wallIndex[f])] : wallInnerK[size_t(wallIndex[f])];
                        else value = sunlitPart[side] * stateTemperature[0][side] + (1.0 - sunlitPart[side]) * stateTemperature[1][side];
                        sum += facetAreas[f] * value;
                        a += facetAreas[f];
                    }
                    return a > 0 ? sum / a : std::numeric_limits<double>::quiet_NaN();
                };
                ProjectJson::Json row{{"name", v.name}, {"node", node}, {"outdoorAirTemperature_K", double(airTemperature)},
                    {"speed_m_s", v.body ? v.body->vehicleSpeed : 0.0f},
                    {"bodyOuterSurface_K", mean(v.bodyFacets, 0)}, {"glassOuterSurface_K", mean(v.glassFacets, 0)},
                    {"underbodySurface_K", mean(v.underFacets, 0)}};
                // 部件模型的输出与闭合：每个内饰节点残差 = 储热 - (太阳吸收 - 对流到空气 + 壳体辐射得热)；
                // 空气残差同理；总残差除以各分项最大绝对值得相对闭合（取历史最大值 maxClosure）。
                // 发动机块 + 舱内空气另算一套闭合 engineResidual。
                if (c.active && c.parts) {
                    // Parts model: air + interior nodes (+ engine block and bay), every node closes separately.
                    const auto& b = *v.body;
                    const int m = c.m;
                    static const char* const names[4] = {"dashboard", "seat", "steeringWheel", "lining"};
                    double hoodQ = 0;
                    for (size_t w : v.hoodWalls) hoodQ += facetAreas[wallFacets[w]] * wallIndoorQ[w];
                    const double airStore = c.airCap * (v.airK - c.airOld) / dTime;
                    const double ventilation = c.gVent * (v.airK - airTemperature);
                    const double firewall = b.engineMulti ? b.firewallG * (v.bayK - v.airK) : 0.0;
                    const double qw = wallQ[vi];
                    double convection = 0, intStore = 0, intResidual = 0, capSum = 0, tempSum = 0, nodeScale = 1.0;
                    ProjectJson::Json nodes = ProjectJson::Json::array();
                    for (int k = 0; k < m; ++k) {
                        const double toAir = c.hcA[k] * (v.intK[k] - v.airK);
                        const double store = c.cap[k] * (v.intK[k] - c.intOld[k]) / dTime;
                        const double solar = c.share[k] * c.qSolar, shell = c.phi * c.w[k] * qw;
                        const double residualK = store - (solar - toAir + shell);
                        convection += toAir; intStore += store; intResidual += residualK;
                        capSum += c.cap[k]; tempSum += c.cap[k] * v.intK[k];
                        nodeScale = std::max({nodeScale, std::abs(solar), std::abs(toAir), std::abs(shell), std::abs(store)});
                        v.maxIntK[k] = std::max(v.maxIntK[k], v.intK[k]);
                        ProjectJson::Json node{{"name", b.interiorMulti ? names[k] : "lumped"}, {"temperature_K", v.intK[k]},
                            {"solarAbsorbed_W", solar}, {"convectionToAir_W", toAir}, {"shellRadiationGain_W", shell},
                            {"storage_W", store}, {"residual_W", residualK}};
                        if (b.interiorMulti && k == 1) {
                            // Seat surface temperature a bare hand/leg would touch: two semi-infinite bodies,
                            // T_c = (e_seat T_seat + e_skin T_skin) / (e_seat + e_skin), e_skin = 1100, T_skin = 34 C.
                            node["contactTemperature_K"] = (b.seatEffusivity * v.intK[k] + 1100.0 * 307.15) / (b.seatEffusivity + 1100.0);
                        }
                        nodes.push_back(std::move(node));
                    }
                    const double airResidual = airStore - (convection + (1.0 - c.phi) * qw + c.qOcc + firewall - ventilation - c.qAc);
                    const double residual = airResidual + intResidual;
                    const double scale = std::max({nodeScale, std::abs(qw), std::abs(c.qOcc), std::abs(ventilation), std::abs(c.qAc), std::abs(airStore), std::abs(firewall)});
                    v.maxClosure = std::max(v.maxClosure, std::abs(residual) / scale);
                    if (v.airK > v.maxAirK) { v.maxAirK = v.airK; v.maxAirNode = node; v.maxAirTime = meteo.julianTime; }
                    v.interiorK = capSum > 0 ? tempSum / capSum : v.intK[0];
                    v.maxInteriorK = std::max(v.maxInteriorK, v.interiorK);
                    double bodyInner = 0, bodyArea = 0, glassInner = 0, glassArea = 0;
                    for (size_t w : v.walls) {
                        const uint32_t f = wallFacets[w];
                        if (surfaceForFacet(scene, f).vehiclePart == 2) { glassInner += facetAreas[f] * wallInnerK[w]; glassArea += facetAreas[f]; }
                        else { bodyInner += facetAreas[f] * wallInnerK[w]; bodyArea += facetAreas[f]; }
                    }
                    row["cabinAirTemperature_K"] = v.airK;
                    row["interiorTemperature_K"] = v.interiorK;
                    row["cabinMinusOutdoor_K"] = v.airK - airTemperature;
                    row["bodyInnerSurface_K"] = bodyArea > 0 ? bodyInner / bodyArea : 0.0;
                    row["glassInnerSurface_K"] = glassArea > 0 ? glassInner / glassArea : 0.0;
                    row["ventilationACH"] = c.ach;
                    row["shellBoundaryTemperature_K"] = v.boundaryK;
                    row["interiorNodes"] = nodes;
                    ProjectJson::Json windows = ProjectJson::Json::object();
                    for (const auto& [name, watts] : c.window) {
                        windows[name] = watts;
                        v.maxWindowW[name] = std::max(v.maxWindowW[name], watts);
                    }
                    row["windowTransmitted_W"] = windows;
                    row["balance_W"] = {{"solarTransmitted", c.qTrans}, {"solarAbsorbedByInterior", c.qSolar},
                        {"wallToCabin", qw}, {"occupants", c.qOcc}, {"ventilationLoss", ventilation}, {"firewallFromBay", firewall},
                        {"airConditioning", c.qAc}, {"airStorage", airStore}, {"interiorStorage", intStore},
                        {"residual", residual}, {"relativeResidual", std::abs(residual) / scale}};
                    if (b.engineMulti) {
                        const double blockStore = b.engineBlockCapacity * (v.blockK - c.blockOld) / dTime;
                        const double bayStore = b.engineBayCapacity * (v.bayK - c.bayOld) / dTime;
                        const double blockToBay = b.engineBlockBay * (v.blockK - v.bayK);
                        const double bayLoss = c.gBay * (v.bayK - airTemperature);
                        const double engineResidual = blockStore + bayStore - (c.qBlock + c.qRadiator - bayLoss - firewall + hoodQ);
                        const double engineScale = std::max({1.0, std::abs(c.qEngine), std::abs(blockToBay), std::abs(bayLoss), std::abs(hoodQ), std::abs(blockStore), std::abs(bayStore)});
                        v.maxEngineClosure = std::max(v.maxEngineClosure, std::abs(engineResidual) / engineScale);
                        v.maxBlockK = std::max(v.maxBlockK, v.blockK);
                        v.maxBayK = std::max(v.maxBayK, v.bayK);
                        row["engine"] = {{"on", b.engineOn}, {"blockTemperature_K", v.blockK}, {"bayAirTemperature_K", v.bayK},
                            {"hoodOuterSurface_K", mean(v.hoodFacets, 0)}, {"hoodInnerSurface_K", mean(v.hoodFacets, 2)},
                            {"balance_W", {{"engineHeat", c.qEngine}, {"toBlock", c.qBlock}, {"toBayAir", c.qRadiator},
                                {"toExhaust", c.qEngine * b.engineSplit[2]}, {"blockToBay", blockToBay}, {"bayVentilationLoss", bayLoss},
                                {"firewallToCabin", firewall}, {"hoodFromSlabs", hoodQ}, {"blockStorage", blockStore}, {"bayStorage", bayStore},
                                {"residual", engineResidual}, {"relativeResidual", std::abs(engineResidual) / engineScale}}}};
                    }
                    std::cout << "VEHICLE_PARTS\tnode=" << node << "\tname=" << v.name << "\tcabinC=" << v.airK - 273.15;
                    for (int k = 0; k < m; ++k) std::cout << "\t" << (b.interiorMulti ? names[k] : "lumped") << "C=" << v.intK[k] - 273.15;
                    if (b.engineMulti) std::cout << "\tblockC=" << v.blockK - 273.15 << "\tbayC=" << v.bayK - 273.15;
                    std::cout << "\tqTrans=" << c.qTrans << std::endl;
                } else if (c.active) {
                    const double airStore = c.airCap * (v.airK - c.airOld) / dTime;
                    // 集总座舱的闭合：残差 = 空气与内饰储热 - (壁板 + 乘员 + 太阳 - 通风 - 空调)。
                    const double interiorStore = c.interiorCap * (v.interiorK - c.interiorOld) / dTime;
                    const double ventilation = c.gVent * (v.airK - airTemperature);
                    const double inputs = wallQ[vi] + c.qOcc + c.qSolar;
                    const double residual = airStore + interiorStore - (inputs - ventilation - c.qAc);
                    const double scale = std::max({1.0, std::abs(inputs), std::abs(ventilation), std::abs(c.qAc), std::abs(airStore + interiorStore)});
                    v.maxClosure = std::max(v.maxClosure, std::abs(residual) / scale);
                    if (v.airK > v.maxAirK) { v.maxAirK = v.airK; v.maxAirNode = node; v.maxAirTime = meteo.julianTime; }
                    v.maxInteriorK = std::max(v.maxInteriorK, v.interiorK);
                    double bodyInner = 0, bodyArea = 0, glassInner = 0, glassArea = 0;
                    for (size_t w : v.walls) {
                        const uint32_t f = wallFacets[w];
                        if (surfaceForFacet(scene, f).vehiclePart == 2) { glassInner += facetAreas[f] * wallInnerK[w]; glassArea += facetAreas[f]; }
                        else { bodyInner += facetAreas[f] * wallInnerK[w]; bodyArea += facetAreas[f]; }
                    }
                    row["cabinAirTemperature_K"] = v.airK;
                    row["interiorTemperature_K"] = v.interiorK;
                    row["cabinMinusOutdoor_K"] = v.airK - airTemperature;
                    row["bodyInnerSurface_K"] = bodyArea > 0 ? bodyInner / bodyArea : 0.0;
                    row["glassInnerSurface_K"] = glassArea > 0 ? glassInner / glassArea : 0.0;
                    row["ventilationACH"] = c.ach;
                    row["balance_W"] = {{"solarTransmitted", c.qTrans}, {"solarAbsorbedByInterior", c.qSolar},
                        {"wallToCabin", wallQ[vi]}, {"occupants", c.qOcc}, {"ventilationLoss", ventilation},
                        {"airConditioning", c.qAc}, {"airStorage", airStore}, {"interiorStorage", interiorStore},
                        {"residual", residual}, {"relativeResidual", std::abs(residual) / scale}};
                    std::cout << "VEHICLE_CABIN\tnode=" << node << "\tname=" << v.name << "\tcabinC=" << v.airK - 273.15
                              << "\tinteriorC=" << v.interiorK - 273.15 << "\toutdoorC=" << airTemperature - 273.15
                              << "\tqTrans=" << c.qTrans << "\tacW=" << c.qAc << std::endl;
                }
                rows.push_back(std::move(row));
            }
            diagnostic["vehicleCabin"] = rows;
            std::ofstream(outputDirectory / "diagnostics" / ("vehicle_cabin_node=" + std::to_string(node) + ".json")) << rows.dump(2);
            // 运行汇总：每辆车的最高座舱空气温度及其节点/时间、最高内饰温度、最大相对闭合；
            // 部件模型再含各内饰节点、各车窗透射、发动机块与舱内空气的峰值。
            ProjectJson::Json summary = ProjectJson::Json::array();
            for (const auto& v : vehicles) {
                summary.push_back({{"name", v.name}, {"maxCabinAirTemperature_C", v.maxAirK - 273.15}, {"maxCabinNode", v.maxAirNode},
                    {"maxCabinTime", v.maxAirTime}, {"maxInteriorTemperature_C", v.maxInteriorK - 273.15},
                    {"maxRelativeClosure", v.maxClosure}});
                if (v.parts) {
                    auto& entry = summary.back();
                    const int m = v.body->interiorMulti ? 4 : 1;
                    ProjectJson::Json maxima = ProjectJson::Json::array();
                    for (int k = 0; k < m; ++k) maxima.push_back(v.maxIntK[k] - 273.15);
                    entry["maxInteriorNodeTemperature_C"] = maxima;
                    ProjectJson::Json windows = ProjectJson::Json::object();
                    for (const auto& [name, watts] : v.maxWindowW) windows[name] = watts;
                    entry["maxWindowTransmitted_W"] = windows;
                    if (v.body->engineMulti) {
                        entry["maxEngineBlockTemperature_C"] = v.maxBlockK - 273.15;
                        entry["maxEngineBayTemperature_C"] = v.maxBayK - 273.15;
                        entry["maxEngineRelativeClosure"] = v.maxEngineClosure;
                    }
                }
            }
            runIndex.value["vehicleCabinSummary"] = summary;
            runIndex.writeOrWarn();
        }
        // 步骤 K：船体向水体的热反馈（滞后一个节点）：本节点湿润船体面元传给水体的热量，
        // 按水面面积摊成下一节点的水面热源 waterFeedbackSource（W m-2）。
        if (anyWaterFeedback && nodeWaterK >= 0) {
            // Heat the wetted hull gives the water this node (W): area-weighted
            // water-side flux of the solved surface temperatures, spread over the
            // water facets as the source of the next node (lagged one node).
            double heatToWater = 0;
            for (uint32_t facet = 0; facet < scene.leafFacetCount; ++facet) {
                if (!submergedFacet[facet]) continue;
                const auto& surface = surfaceForFacet(scene, facet);
                if (!surface.waterFeedback) continue;
                const size_t side = size_t(facet) * 2U;
                const double surfaceK = sunlitPart[side] * double(stateTemperature[0][side]) +
                    (1.0 - sunlitPart[side]) * double(stateTemperature[1][side]);
                heatToWater += facetAreas[facet] * wetFraction[facet] * surface.waterCoefficient * (surfaceK - nodeWaterK);
            }
            waterFeedbackSource = static_cast<float>(heatToWater / sceneWaterArea);
            diagnostic["shipWater"] = {{"heatToWater_W", heatToWater}, {"waterSource_W_m2", heatToWater / sceneWaterArea}};
        }
        {
            // 热历史与热量闭合诊断：thermalHistoryMode、受光/阴影状态转移的状态温差、legacy* 为旧算法
            // （状态切换时热量不守恒）下的热量跳变（J，仅作对照）；object/soil 闭合给出面积、均值、
            // 平均绝对值、最大绝对值（W m-2），均来自上面的步骤 G。
            const auto perArea = [](double value, double area) { return area > 0 ? value / area : 0.0; };
            diagnostic["thermalHistory"] = {
                {"mode", thermalHistoryMode}, {"changedSides", historyChangedSides},
                {"maximumStateGapOfChangedSides_K", historyMaximumGap},
                {"legacyObjectHeatJump_J", legacyObjectJump}, {"legacyObjectHeatJumpAbs_J", legacyObjectJumpAbs},
                {"legacySoilHeatJump_J", legacySoilJump}, {"legacySoilHeatJumpAbs_J", legacySoilJumpAbs},
                {"objectHeatClosureArea_m2", objectClosureArea},
                {"objectHeatClosureMean_W_m2", perArea(objectClosureSum, objectClosureArea)},
                {"objectHeatClosureMeanAbs_W_m2", perArea(objectClosureAbs, objectClosureArea)},
                {"objectHeatClosureMaxAbs_W_m2", objectClosureMax},
                {"soilHeatClosureArea_m2", soilClosureArea},
                {"soilHeatClosureMean_W_m2", perArea(soilClosureSum, soilClosureArea)},
                {"soilHeatClosureMeanAbs_W_m2", perArea(soilClosureAbs, soilClosureArea)},
                {"soilHeatClosureMaxAbs_W_m2", soilClosureMax}};
        }
        // 保存本节点的受光比例，下一节点据此做受光/阴影状态之间的温度与热量转移。
        previousSunlitPart = sunlitPart;
        // 集总热体（lumpedBodies）诊断：核心温度、输入功率、传到表皮的功率、空气损失、储热和核心残差；
        // 并比较“核心导出的热量 conductedW”与“各表皮面元收到的热量 exchanged”，得最大失配。
        // 最后把 diagnostic 写入 diagnostics/facet_physics_node=<n>.json。
        diagnostic["timeStepSeconds"]=dTime;
        diagnostic["elapsedSeconds"]=lumpedElapsedSeconds;
        diagnostic["lumpedThermal"]=ProjectJson::Json::array();
        double maxCoreResidual=0,maxExchangeMismatch=0;
        std::vector<double> exchanged(lumpedBodies.size(),0);
        for(uint32_t f=0;f<scene.facetCount();++f)if(lumpedFacet[f]>=0) {
            const size_t side=size_t(f)*2;const double sun=sunlitPart[side];
            exchanged[size_t(lumpedFacet[f])]+=facetAreas[f]*(sun*stateFlux[0].internal[side]+(1-sun)*stateFlux[1].internal[side]);
        }
        for(size_t i=0;i<lumpedBodies.size();++i) {
            const auto& b=lumpedBodies[i];const auto& s=b.step;
            maxCoreResidual=std::max(maxCoreResidual,std::abs(s.residualW));
            maxExchangeMismatch=std::max(maxExchangeMismatch,std::abs(s.conductedW-exchanged[i]));
            diagnostic["lumpedThermal"].push_back({{"id",b.id},{"coreTemperature_K",s.temperatureK},
                {"inputPower_W",s.powerW},{"conductedToSkin_W",s.conductedW},{"surfaceReceived_W",exchanged[i]},
                {"airLoss_W",s.airLossW},{"storage_W",s.storageW},{"coreResidual_W",s.residualW}});
        }
        diagnostic["lumpedThermalMaxCoreResidual_W"]=maxCoreResidual;
        diagnostic["lumpedThermalMaxSurfaceResidual_W_m2"]=lumpedSurfaceResidual;
        diagnostic["lumpedThermalMaxExchangeMismatch_W"]=maxExchangeMismatch;
        writeNodeDiagnostics();


        // 步骤 L：光伏输出。逐光伏面元写 photovoltaic_node_<n>.csv（面积 m2、温度 °C、入射/吸收/发电/
        // 残差/潜热/有效入射/净长波/显热/储热，W m-2），并累计面积加权汇总写入 photovoltaic_summary.csv；
        // pvEnergyKwh 累计发电量 = Σ 功率(W) × dTime / 3.6e6（kWh）。残差 = 净辐射 - 显热 - 潜热 - 储热 - 发电。
        std::ofstream pvCsv(outputDirectory/("photovoltaic_node_"+std::to_string(node)+".csv"));
        pvCsv << "area_m2,temperature_C,incident_W_m2,absorbed_W_m2,electric_W_m2,residual_W_m2,latent_W_m2,effective_W_m2,net_longwave_W_m2,sensible_W_m2,storage_W_m2,facet_index\n";
        double pa=0,pt=0,pg=0,pabs=0,pp=0,plw=0,ph=0,ps=0,pres=0;
        for(uint32_t f=0;f<scene.leafFacetCount;++f){
            const auto& mat=surfaceForFacet(scene,f);if(!mat.photovoltaic)continue;
            const size_t k=2U*f;const float a=facetArea(scene,f),ab=absorbedShortwave[k]+absorbedShortwave[k+1];
            const float inc=incidentShortwave[k]+incidentShortwave[k+1],power=photovoltaicPower[k];
            const float lw=netRadiation[k]-ab;
            const float res=streamBudgetResidual(netRadiation[k],sensibleHeat[k],latentHeat[k],storageHeat[k],0.0f,power);
            pvCsv << a << ',' << temperature[k]-273.15f << ',' << inc << ',' << ab << ',' << power << ',' << res << ',' << latentHeat[k] << ','
                  << incidentShortwave[k]+mat.pvBifaciality*incidentShortwave[k+1] << ',' << lw << ',' << sensibleHeat[k] << ',' << storageHeat[k] << ',' << f << '\n';
            pa+=a;pt+=a*(temperature[k]-273.15f);pg+=a*inc;pabs+=a*ab;pp+=a*power;plw+=a*lw;ph+=a*sensibleHeat[k];ps+=a*storageHeat[k];pres=std::max(pres,double(std::abs(res)));
        }
        if(pa>0){pvEnergyKwh+=pp*dTime/3600000.;pvSummary << node << ',' << token << ',' << pa << ',' << pt/pa << ',' << pg << ',' << pabs << ',' << pp << ',' << plw << ',' << ph << ',' << ps << ',' << pres << ',' << pvEnergyKwh << '\n';}
        // 合并短波与长波辐射度（逐侧相加）为总辐射度，供输出产品与最终节点结果使用。
        facetvk::SolveResult radiativeSolution =
            combineRadiativeSolutions(
                shortwaveSolution, finalLongwaveSolution);
        // 步骤 M：成像波段（传感器产品）。对 radiativeParameters.wavelengths 的每个波段独立求解，
        // 不使用能量平衡的宽带结果：光学波段用分谱短波辐照，热红外波段用 Planck 天空辐射 +
        // 2.5–6 um 的反射太阳；每个面侧输出（受光点、阴影点）两个状态值（见 appendSurfaceStates）。
        // Image bands must remain spectral even though the energy balance uses
        // broadband shortwave/longwave fluxes. Optical bands are normalized to
        // apparent reflectance; thermal bands retain spectral radiance. As in
        // FacetRT, each side has a sunlit-point and a shaded-point value
        // (per facet: front lit, front shaded, back lit, back shaded).
        const size_t bandCount = radiativeParameters.wavelengths.size();
        std::vector<std::vector<float>> spectralStates(bandCount);
        // 水面出图旁路：各波段图像状态里的法向直射 × 输出缩放（与下面 appendSurfaceStates 的两个参数之积相同）。
        ProjectJson::Json waterBeam = ProjectJson::Json::array();
        // Energy balance above uses integrated broadband shortwave/longwave
        // fluxes. Sensor products are a separate calculation: solve every
        // requested wavelength independently so a selected band is never an
        // interpolation of neighbouring bands.
        physical_flow::forBands(bandCount, [&](size_t band) {
            const float wavelength = radiativeParameters.wavelengths[band];
            const bool optical = isOpticalWavelength(wavelength);
            // 步骤 M1：本波段的照度。光学波段：直射/漫射 = Rin × 光谱表在该波长的值 × 0.001
            // （抵消光谱系数归一化时的 1000 倍缩放）；漫射再加上直射转法向时损失的份额 lostDirectFraction。
            const float directSpectralIrradiance = optical
                ? totalShortwave * shortwaveSpectrum.directAt(wavelength) * 0.001f
                : 0.0f;
            const float diffuseSpectralIrradiance = optical
                ? totalShortwave * shortwaveSpectrum.diffuseAt(wavelength) * 0.001f +
                    directSpectralIrradiance * lostDirectFraction
                : 0.0f;
            // Same illumination as the energy solve: horizontal direct
            // irradiance converted to the beam-normal value, sky diffuse plus
            // any direct share dropped by that conversion.
            // Thermal bands below 6 um reflect the same meteorological
            // shortwave (Rin x direct share, mwirSolarShape spectral shape,
            // as VoxelEB), in radiance units (/pi); exactly 0 above 6 um and
            // at night. The energy balance already holds this energy in Rin.
            const float mwirShape = optical ? 0.0f : mwirSolarShape(wavelength);
            const float mwirDirect = totalShortwave *
                std::clamp(directSpectrumIntegral, 0.0f, 1.0f) * mwirShape;
            const float mwirSky = mwirShape > 0.0f
                ? (totalShortwave * (1.0f - std::clamp(directSpectrumIntegral, 0.0f, 1.0f)) *
                       kMwirSkySolarRatio * mwirShape +
                   mwirDirect * lostDirectFraction) / kPi
                : 0.0f;
            const float directNormalSpectralIrradiance = optical
                ? directSpectralIrradiance * directNormalFactor
                : mwirDirect * directNormalFactor / kPi;
            // 步骤 M2：按两态温度与受光比例生成该波段的光学量与发射（stateEmission 为每侧受光/阴影两态
            // 的发射），spectralImage 保存图像产品所需的反射量；随后求解辐射度。
            std::vector<std::array<float, 2>> stateEmission;
            std::vector<ImageReflection> spectralImage;
            const std::vector<facetvk::SurfaceOptics> spectralOptics =
                makeStateSpectralOptics(
                    scene, sunlit, radiativeParameters, band,
                    stateTemperature, sunlitPart,
                    directNormalSpectralIrradiance, stateEmission, &spectralImage);
            // 天空项：光学波段为漫射辐照（W m-2）；热红外波段为 Planck(skyTemperature) + 2.5–6 um 反射太阳的
            // 天空份额（W m-2 sr-1 um-1）。
            const float skySpectralRadiance = optical
                ? diffuseSpectralIrradiance
                // 2026-12-08 公式统一（规范 §1.11）：反射天空一律用与能量平衡同一个 L↓ 推出的各向同性 T_sky = (L↓/σ)^¼
                // （原为固定 skyTemperature，缺省 250 K，与能量平衡的 meteo.longwave 不一致）。
                : planckRadiance(wavelength, static_cast<float>(stream::unified::skyTemperature(skyLongwave))) + mwirSky;
            // Same residual-based early exit as the shortwave windows, scaled
            // by the band's illumination (optical) or by the Planck radiance
            // at air temperature (thermal; r+t is small there).
            const float bandReference = optical
                ? directNormalSpectralIrradiance + diffuseSpectralIrradiance
                : std::max(skySpectralRadiance, planckRadiance(wavelength, airTemperature));
            const facetvk::SolveResult spectralSolution = solveShortwaveWindow(
                spectralOptics, skySpectralRadiance, bandReference);
            spectralStates[band].reserve(surfaceCount * 2U);
            if (optical) {
                // Reflectance factor relative to the global horizontal
                // irradiance actually applied (beam normal x cos + diffuse).
                const float referenceIrradiance =
                    directNormalSpectralIrradiance * std::max(cosineSolarZenith, 0.0f) +
                    diffuseSpectralIrradiance;
                const float stateScale = referenceIrradiance > 1.0e-8f ? 1.0f / referenceIrradiance : 0.0f;
                waterBeam.push_back(directNormalSpectralIrradiance * stateScale);
                appendSurfaceStates(
                    scene, spectralOptics, stateEmission, spectralSolution.radiosity,
                    directNormalSpectralIrradiance,
                    stateScale,
                    true, spectralStates[band], &spectralImage);
            } else {
                waterBeam.push_back(directNormalSpectralIrradiance);
                appendSurfaceStates(
                    scene, spectralOptics, stateEmission, spectralSolution.radiosity,
                    directNormalSpectralIrradiance, 1.0f, false, spectralStates[band], &spectralImage);
            }
        });
        bool nodeImagesWritten = false;
        if (imageSettings && imageScene) {
            // 本节点传感器成像：状态布局 [band][facet*4]（面侧 side=facet*2+面，每侧 受光、阴影），与
            // spectralStates[band][side*2+阴影] 相同；温度输出时用受光/阴影两态温度。
            try {
                const size_t sides = surfaceCount;
                const bool temperatureImage = imageSettings->temperatureOutput;
                const size_t imageBands = temperatureImage ? 1U : bandCount;
                std::vector<float> nodeStates(imageBands * sides * 2U);
                if (temperatureImage) {
                    for (size_t side = 0; side < sides; ++side) {
                        nodeStates[side * 2U] = stateTemperature[0][side];
                        nodeStates[side * 2U + 1U] = stateTemperature[1][side];
                    }
                } else {
                    for (size_t band = 0; band < bandCount; ++band)
                        std::copy_n(spectralStates[band].begin(), std::min(spectralStates[band].size(), sides * 2U),
                                    nodeStates.begin() + std::ptrdiff_t(band * sides * 2U));
                }
                facetimage::Request request;
                request.states = nodeStates.data();
                request.bandCount = imageBands;
                for (size_t band = 0; band < bandCount && !temperatureImage; ++band) {
                    request.bandThermal.push_back(isOpticalWavelength(radiativeParameters.wavelengths[band]) ? 0U : 1U);
                    request.beam.push_back(waterBeam[band].get<float>());
                }
                if ((!temperatureImage && !imageScene->surfaces.empty()) || !imageScene->microwaveMaterials.empty()) {
                    request.sideTemperature.resize(sides * 2U);
                    for (size_t side = 0; side < sides; ++side) {
                        request.sideTemperature[side * 2U] = stateTemperature[0][side];
                        request.sideTemperature[side * 2U + 1U] = stateTemperature[1][side];
                    }
                }
                request.windSpeed = meteo.windSpeed;
                request.sunZenith = scene.sunZenith;
                request.sunAzimuth = scene.sunAzimuth;
                request.time = static_cast<float>(meteo.julianTime);
                request.skyTemperature = static_cast<float>(stream::unified::skyTemperature(skyLongwave));
                request.airTemperature = airTemperature;
                const facetimage::Result images = facetimage::writeImages(
                    *imageSettings, *imageScene, request, outputDirectory.string(), imageIo,
                    facetImageGpu(useCpuBackend ? nullptr : &model, *imageScene), imageState);
                reportFacetImages(images, "faceteb");
                imageFiles += images.files.size();
                nodeImagesWritten = !images.files.empty();
                for (const std::string& file : images.files) runIndex.value["products"].push_back(file);
                for (const std::string& warning : images.warnings) imageWarnings.push_back(jsonUtf8(warning));  // A1-1
                if (!images.backend.empty() && imageBackends.find(images.backend) == std::string::npos)
                    imageBackends += (imageBackends.empty() ? "" : ",") + images.backend;
            } catch (const std::exception& error) {
                imageWarnings.push_back("node " + std::to_string(node) + " sensor images were not written: " + jsonUtf8(error.what()));  // A1-1
                std::cerr << "faceteb: warning: " << imageWarnings.back() << '\n';
            }
        }

        // 步骤 N：写节点二进制 .facet_steps/energy_T=<token>.bin。按面侧交错，每侧 11 个 float：
        // 平均温度、总/短波/长波辐射度、净辐射、显热、潜热、储热、受光比例、受光点温度、阴影点温度，
        // 其后依次接各成像波段的（受光点, 阴影点）两个值。
        // 2026-12-11 起影像由引擎写出，节点文件只在服务端可能还要出图时才写：逐节点握手（工具/旧流程）、
        // 或本节点引擎没能出图（服务端旧 JS 出图作为兜底，保留一个版本）。sensor.image = false 时不写。
        const bool writeNodeRecords = synchronizeStepOutput || (!imagesDisabled && !nodeImagesWritten);
        std::ofstream binary;
        if (writeNodeRecords) {
        const std::filesystem::path binaryPath =
            stepDirectory / ("energy_T=" + token + ".bin");
        binary.open(binaryPath, std::ios::binary | std::ios::trunc);
        if (!binary) {
            throw std::runtime_error(
                "FacetEB cannot write time-step energy file");
        }
        for (size_t side = 0; side < surfaceCount; ++side) {
            const float values[11] = {
                temperature[side],
                radiativeSolution.radiosity[side],
                shortwaveSolution.radiosity[side],
                finalLongwaveSolution.radiosity[side],
                netRadiation[side],
                sensibleHeat[side],
                latentHeat[side],
                storageHeat[side],
                sunlitPart[side],
                stateTemperature[0][side],
                stateTemperature[1][side]
            };
            binary.write(reinterpret_cast<const char*>(values), sizeof(values));
            for (const std::vector<float>& bandStates : spectralStates) {
                binary.write(
                    reinterpret_cast<const char*>(bandStates.data() + side * 2U),
                    2U * sizeof(float));
            }
        }
        }

        // 作用：写过程产品 process/<model>_T=<token>.bin 与 .json 并登记到 runIndex。type：
        // radiation（短波/长波辐射度、净辐射）、energy（潜热、显热、表面热通量、温度、净辐射、受光点/阴影点温度，
        // 每侧 7 个 float）、photovoltaic（发电功率、温度、吸收短波）；前两者之外只写每侧 3 个 float。
        // JSON 记录字段表与本节点的收敛信息（迭代数、温差、能量残差，W m-2）。
        const auto writeProcessMetadata = [&](const std::string& type) {
            // Radiation in FacetEB is a time sequence of FacetRT fields;
            // energy fluxes retain the FacetEB model name.
            const std::string processModel =
                type == "radiation" ? "facetrt" : "faceteb";
            const std::string processStem = processModel + (type == "photovoltaic" ? "_pv_T=" : "_T=") + token;
            const std::filesystem::path processDirectory = outputDirectory / "process";
            // PV results are also written when the optional RT/EB process flags
            // are off. Ensure their destination exists at the point of use.
            std::filesystem::create_directories(processDirectory);
            const std::filesystem::path processBinaryPath =
                processDirectory / (processStem + ".bin");
            const std::filesystem::path metadataPath =
                processDirectory / (processStem + ".json");
            runIndex.value["products"].push_back("process/" + processStem + ".bin");
            runIndex.value["products"].push_back("process/" + processStem + ".json");
            std::ofstream processBinary(
                processBinaryPath, std::ios::binary | std::ios::trunc);
            if (!processBinary) {
                throw std::runtime_error(
                    "FacetEB cannot write process data: " +
                    processBinaryPath.string());
            }
            for (size_t side = 0; side < surfaceCount; ++side) {
                const float values[7] = {
                    type == "photovoltaic" ? photovoltaicPower[side] : type == "radiation" ? shortwaveSolution.radiosity[side]
                                        : latentHeat[side],
                    type == "photovoltaic" ? temperature[side] : type == "radiation" ? finalLongwaveSolution.radiosity[side]
                                        : sensibleHeat[side],
                    type == "photovoltaic" ? absorbedShortwave[side] : type == "radiation" ? netRadiation[side]
                                        : storageHeat[side],
                    temperature[side], netRadiation[side],
                    stateTemperature[0][side], stateTemperature[1][side]
                };
                processBinary.write(
                    reinterpret_cast<const char*>(values), (type == "energy" ? 7 : 3) * sizeof(float));
            }
            processBinary.close();
            if (!processBinary) throw std::runtime_error("FacetEB cannot finish process binary");
            std::ofstream metadata(metadataPath, std::ios::trunc);
            metadata << std::setprecision(9)
                     << "{\n  \"kind\": \"facet-" << type << "-process\",\n"
                     << "  \"model\": \"" << processModel << "\",\n"
                     << "  \"processType\": \"" << type << "\",\n"
                     << "  \"geometry\": \"facet\",\n"
                     << "  \"node\": " << node << ",\n"
                     << "  \"julianTime\": " << meteo.julianTime << ",\n"
                     << "  \"time\": \"" << token << "\",\n"
                     << "  \"solarZenith\": " << scene.sunZenith << ",\n"
                     << "  \"solarAzimuth\": " << scene.sunAzimuth << ",\n"
                     << "  \"facetCount\": " << scene.facetCount() << ",\n"
                     << "  \"surfaceCount\": " << surfaceCount << ",\n"
                     << "  \"geometryFile\": \"../faceteb.json\",\n"
                     << "  \"componentFile\": \"../.facet_steps/components.bin\",\n"
                     << "  \"dataFile\": \""
                     << processBinaryPath.filename().string() << "\",\n"
                     << "  \"dataType\": \"float32-little-endian\",\n"
                     << "  \"layout\": \"surface-interleaved\",\n"
                     << "  \"recordFloats\": " << (type == "energy" ? 7 : 3) << ",\n"
                     << "  \"couplingIterations\": " << couplingIterations << ",\n"
                     << "  \"temperatureDelta\": "
                     << maximumTemperatureDelta
                     << ",\n  \"converged\": " << (converged ? "true" : "false")
                     << ",\n  \"energyResidual\": " << maximumEnergyResidual
                     << ",\n  \"energyResidualUnits\": \"W m-2\""
                     << ",\n  \"energyResidualTemperatureEquivalent\": " << maximumEnergyResidualEquivalent
                     << ",\n  \"temperatureTolerance\": " << temperatureTolerance
                     << ",\n  \"iterationBudget\": " << maximumCouplingIterations;
            for (const auto& [name, value] : convergenceFields.items())
                metadata << ",\n  \"" << name << "\": " << value.dump();
            metadata << ",\n  \"fields\": ";
            if (type == "photovoltaic") {
                metadata << "[{\"id\":\"photovoltaicPower\",\"label\":\"光伏功率 [W m⁻²]\",\"offset\":0},"
                            "{\"id\":\"temperature\",\"label\":\"温度 [K]\",\"offset\":1},"
                            "{\"id\":\"absorbedShortwave\",\"label\":\"单面吸收短波 [W m⁻²]\",\"offset\":2}]\n}\n";
            } else if (type == "radiation") {
                metadata << "[{\"id\":\"shortwaveRadiation\",\"label\":\"短波辐射 [W m⁻²]\",\"offset\":0},"
                            "{\"id\":\"longwaveRadiation\",\"label\":\"长波辐射 [W m⁻²]\",\"offset\":1},"
                            "{\"id\":\"netRadiation\",\"label\":\"净辐射 [W m⁻²]\",\"offset\":2}]\n}\n";
            } else {
                metadata << "[{\"id\":\"latentHeat\",\"label\":\"潜热 [W m⁻²]\",\"offset\":0},"
                            "{\"id\":\"sensibleHeat\",\"label\":\"显热 [W m⁻²]\",\"offset\":1},"
                            "{\"id\":\"surfaceHeatFlux\",\"label\":\"表面热通量 [W m⁻²]\",\"offset\":2},"
                            "{\"id\":\"temperature\",\"label\":\"温度 [K]\",\"offset\":3},"
                            "{\"id\":\"netRadiation\",\"label\":\"净辐射 [W m⁻²]\",\"offset\":4},"
                            "{\"id\":\"sunlitTemperature\",\"label\":\"光照部分温度 [K]\",\"offset\":5},"
                            "{\"id\":\"shadedTemperature\",\"label\":\"阴影部分温度 [K]\",\"offset\":6}]\n}\n";
            }
        };
        // 过程输出开关：radiation（saveRadiationProcess，另附 PAR 光子通量产品 facetpar：每侧入射/吸收
        // 各 1 个 float，umol m-2 s-1）、energy（saveEnergyProcess）、photovoltaic（存在光伏面元时）。
        if (saveRadiationProcess) {
            writeProcessMetadata("radiation");
            // Keep the existing radiation record layout stable. PAR is a
            // separate per-side product using the energy solver's 400-700 nm windows.
            const std::string stem = "facetpar_T=" + token;
            const auto directory = outputDirectory / "process";
            std::ofstream parBinary(directory / (stem + ".bin"), std::ios::binary | std::ios::trunc);
            if (!parBinary) throw std::runtime_error("FacetEB cannot create PAR process binary");
            for (size_t side = 0; side < surfaceCount; ++side) {
                const float values[2] = {incidentParPhotons[side], absorbedParPhotons[side]};
                parBinary.write(reinterpret_cast<const char*>(values), sizeof(values));
            }
            parBinary.close();
            if (!parBinary) throw std::runtime_error("FacetEB cannot finish PAR process binary");
            const ProjectJson::Json parMetadata = {
                {"kind", "facet-par-process"}, {"model", "faceteb"},
                {"processType", "par"}, {"geometry", "facet"},
                {"node", node}, {"julianTime", meteo.julianTime}, {"time", token},
                {"solarZenith", scene.sunZenith}, {"solarAzimuth", scene.sunAzimuth},
                {"facetCount", scene.facetCount()}, {"surfaceCount", surfaceCount},
                {"geometryFile", "../faceteb.json"}, {"dataFile", stem + ".bin"},
                {"dataType", "float32-little-endian"}, {"layout", "surface-interleaved"},
                {"recordFloats", 2}, {"units", "umol photons m-2 s-1"},
                {"wavelengthRange_nm", {400, 700}},
                {"spectralWindowWidth_nm", spectralAccelerationWidth},
                {"aggregation", "per side; sum both sides for whole-leaf incident or absorbed PAR"},
                {"fields", {{{"id", "incidentParPhotons"}, {"offset", 0}},
                            {{"id", "absorbedParPhotons"}, {"offset", 1}}}}
            };
            std::ofstream parJson(directory / (stem + ".json"), std::ios::trunc);
            parJson << parMetadata.dump(2);
            parJson.close();
            if (!parJson) throw std::runtime_error("FacetEB cannot finish PAR process metadata");
            runIndex.value["products"].push_back("process/" + stem + ".bin");
            runIndex.value["products"].push_back("process/" + stem + ".json");
        }
        if (saveEnergyProcess) writeProcessMetadata("energy");
        if (pa > 0) writeProcessMetadata("photovoltaic");

        if (writeNodeRecords) binary.close();
        pvCsv.close();
        pvSummary.flush();
        if ((writeNodeRecords && !binary) || !pvCsv || !pvSummary) {
            throw std::runtime_error("FacetEB cannot finish time-step output");
        }
        if (writeNodeRecords) runIndex.value["products"].push_back(".facet_steps/energy_T=" + token + ".bin");
        runIndex.value["products"].push_back("photovoltaic_node_" + std::to_string(node) + ".csv");
        // 登记本节点完成记录（收敛、迭代数、残差等）并写 run index；中断的运行可能留有旧节点文件，
        // 是否完成以此处记录为准。
        nodeRecord["diagnosticFile"] = diagnosticFile;
        if (!soilColumnSummary.is_null()) nodeRecord["soilColumn"] = soilColumnSummary;
        if (urbanCanyon) {
            nodeRecord["urbanCanyonAirTemperature_K"] = canyonAir;
            nodeRecord["urbanCanyonSurfaceCoefficient_W_m2_K"] = canyonSurfaceH;
            // 2026-12-08 公式统一：街谷改 Macdonald + DOE-2 + 路面对数律；记录路面系数、U_can、屋顶风、λp、λf。
            nodeRecord["urbanRoadCoefficient_W_m2_K"] = urbanExchange.road;
            nodeRecord["urbanCanyonWind_m_s"] = urbanExchange.canyonWind;
            nodeRecord["urbanPlanAreaIndex"] = urbanExchange.planAreaIndex;
            nodeRecord["urbanFrontalAreaIndex"] = urbanExchange.frontalAreaIndex;
            nodeRecord["urbanPlanAreaIndexSource"] = urbanIndices.planSource;
            nodeRecord["urbanFrontalAreaIndexSource"] = urbanIndices.frontalSource;
            nodeRecord["urbanWallArea_m2"] = canyonSurfaceArea - canyonRoadArea;
            nodeRecord["urbanCanyonConvectiveVelocity_m_s"] = canyonConvectiveVelocity;
            nodeRecord["urbanRoofWind_m_s"] = urbanExchange.roofWind;
            nodeRecord["urbanBuildingHeight_m"] = urbanCanyon.buildingHeight;
            nodeRecord["urbanStreetWidth_m"] = urbanCanyon.streetWidth;
        }
        if (!nodeSensitivity.is_null()) nodeRecord["sensitivity"] = nodeSensitivity;
        // A2-3：本节点叶片求根失败（已降级）的汇总：一条 warning + 节点记录 leafSolveFailures。
        {
            const std::uint64_t failures = leafSolveFailures.load() - leafSolveFailuresReported;
            if (failures > 0) {
                const auto facets = static_cast<std::uint64_t>(
                    std::count(leafSolveFailedFacet.begin(), leafSolveFailedFacet.end(), std::uint8_t{1}));
                leafSolveFailuresReported += failures;
                leafSolveFailedFacetTotal += facets;
                std::fill(leafSolveFailedFacet.begin(), leafSolveFailedFacet.end(), std::uint8_t{0});
                nodeRecord["leafSolveFailures"] = {{"facets", facets}, {"evaluations", failures}};
                std::cerr << "faceteb: warning: node " << node << ": leaf temperature/stomatal solve failed for "
                          << facets << " leaf facet(s) (" << failures << " evaluation(s)); degraded to the previous "
                          << "stomatal resistance (closed stomata if none) and the current leaf temperature\n";
            }
        }
        runIndex.value["products"].push_back(diagnosticFile);
        runIndex.value["completed"].push_back(std::move(nodeRecord));
        runIndex.value.update(convergenceMetadata(worstFailingFacets, runConvergence));
        runIndex.value["convergenceNode"] = worstConvergenceNode;
        runIndex.value["lastCompletedNode"] = node;
        runIndex.writeOrWarn();

        latestNode = node;
        if (useCpuBackend) latest.backend = "CPU raster Facet RT-EB coupled";
        latest.graph = graph;
        latest.sunlit = std::move(sunlit);
        latest.solution = std::move(radiativeSolution);
        latest.lightEnhancement = lightEnhancement(
            shortwaveSolution.radiosity, diffuseSolution.radiosity);
        latestTemperature = temperature;
        latestStateTemperature = stateTemperature;
        latestNetRadiation = std::move(netRadiation);
        latestSensibleHeat = std::move(sensibleHeat);
        latestLatentHeat = std::move(latentHeat);
        latestPhotovoltaicPower = std::move(photovoltaicPower);
        latestStorageHeat = std::move(storageHeat);
        latestCouplingIterations = couplingIterations;
        latestTemperatureDelta = maximumTemperatureDelta;
        latestEnergyResidual = maximumEnergyResidual;
        latestEnergyResidualEquivalent = maximumEnergyResidualEquivalent;
        latestTime = token;

        // 进度从 10% 线性推进到 96%，并打印 PROGRESS / FACET_CONVERGENCE / FACET_TIMING 日志行
        // （三段耗时：短波窗口、RT-EB 耦合、波段图像与产品，单位 s），由服务端解析。
        const int progress = 10 + static_cast<int>(
            86.0 * (node - startNode + 1) / (endNode - startNode));
        std::cout << "PROGRESS\t" << progress
                  << "\t面元 RT-EB 时间节点 " << (node - startNode + 1)
                  << "/" << (endNode - startNode) << " " << token
                  << "，迭代=" << couplingIterations
                  << "，最大温差=" << maximumTemperatureDelta << " K"
                  << std::endl;
        std::cout << "FACET_CONVERGENCE\t" << node << '\t' << (converged ? 1 : 0)
                  << '\t' << couplingIterations << '\t' << maximumTemperatureDelta
                  << '\t' << maximumEnergyResidual << '\t' << maximumEnergyResidualEquivalent << std::endl;
        {
            const auto seconds = [](Clock::time_point a, Clock::time_point b) {
                return std::chrono::duration<double>(b - a).count();
            };
            const auto nodeEnd = Clock::now();
            ebNodeTimings.push_back({node, milliseconds(nodeBegin, shortwaveDone),
                                     milliseconds(shortwaveDone, couplingDone), milliseconds(couplingDone, nodeEnd)});
            // Per-node phase timing (s): shortwave windows, RT-EB coupling,
            // band images + products. Parsed by the server for ETA/diagnostics.
            std::cout << "FACET_TIMING\t" << node << '\t'
                      << seconds(nodeBegin, shortwaveDone) << '\t'
                      << seconds(shortwaveDone, couplingDone) << '\t'
                      << seconds(couplingDone, nodeEnd) << std::endl;
        }
        }
        // 步骤 P：逐节点输出同步。打印 FACET_STEP 后阻塞等待父进程回复 FACET_ACK，
        // 以免下一节点的 GPU 求解与当前节点的 CPU 图像缓冲重叠（背压）。
        if (synchronizeStepOutput) {
            // Backpressure: never overlap the next GPU solve with the current
            // node's CPU image buffers. EOF or any reply other than the ACK stops the
            // remaining nodes gracefully (2026-12-05: the summary of the committed nodes
            // is still written below instead of aborting the whole run).
            std::cout << "FACET_STEP\t" << node << '\t' << token << '\t'
                      << std::setprecision(9) << meteo.julianTime << '\t'
                      << scene.sunZenith << '\t' << scene.sunAzimuth << std::endl;
            std::string acknowledgment;
            if (!std::getline(std::cin, acknowledgment) ||
                acknowledgment != "FACET_ACK\t" + std::to_string(node)) {
                nodeLoopError = acknowledgment.rfind("FACET_ERROR", 0) == 0
                    ? "time-step output failed in the server; remaining nodes were not computed"
                    : "time-step output handshake was interrupted; remaining nodes were not computed";
                failedNode = node + 1 < endNode ? node + 1 : -1;
                std::cerr << "faceteb: " << nodeLoopError << " (after node " << node << ")\n";
                return false;
            }
        }
        return true;
    };
    const bool interrupted = !physical_flow::forEnergyNodes(startNode, endNode, [&](int node) {
        try {
            return runNode(node);
        } catch (const std::exception& error) {
            nodeLoopError = jsonUtf8(error.what());  // A1-1：写进 faceteb_run.json 的 error/stopped.reason
            failedNode = node;
            std::cerr << "faceteb: node " << node << " failed: " << error.what()
                      << "; stopping and keeping the " << (latestNode - startNode + 1) << " committed node(s)\n";
            return false;
        }
    });
    // 没有任何已提交节点：没有可写的汇总，按原样失败。
    if (interrupted && latestNode < startNode) throw std::runtime_error(nodeLoopError);

    // The result fields describe the last committed node; the policy fields
    // summarize the worst node, including a stopped node.
    const bool convergenceAborted = runConvergence == stream_engine::EnergyConvergence::Aborted;
    const bool allNodesConverged = runConvergence == stream_engine::EnergyConvergence::Passed;
    const auto runConvergenceFields = convergenceMetadata(worstFailingFacets, runConvergence);
    const auto lastCompletedNode = latestNode >= startNode ? ProjectJson::Json(latestNode) : ProjectJson::Json(nullptr);
    latest.totalMs = milliseconds(totalBegin, Clock::now());
    latest.solveMs = latest.totalMs;

    // 配置级激光雷达 / 毫米波雷达：全部节点之后运行一次，水体温度取最后一个已完成节点（未启用时直接返回）。
    if (input.extension() == ".json" || input.extension() == ".JSON") {
        try {
            const ProjectJson project = ProjectJson::load(input.string(), "faceteb");
            // 2026-12-15：主动传感器实际写出的文件（LAS、波形、光斑、摘要、毫米波点表、距离–方位图）登记到 products。
            const auto activeProducts = runFacetActiveSensors(project, scene, latestNode >= startNode ? &latestStateTemperature : nullptr,
                                                              outputDirectory, "faceteb");
            for (const auto& product : activeProducts) runIndex.value["products"].push_back(product);
        } catch (const std::exception& error) {
            std::cerr << "faceteb: warning: LiDAR/mmWave were not simulated (" << error.what() << ")\n";
        }
    }

    const auto ebWriteBegin = Clock::now();
    const bool binaryOutput = binaryOutputFromInput(xml);
    std::ofstream output(resultFile, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("FacetEB cannot write result: " + resultFile);
    }
    BinarySidecar sidecar(resultFile, binaryOutput);
    NumberSlot binaryBytesSlot{};
    output << std::setprecision(9) << "{\n";
    if (binaryOutput) {
        output << "  \"format\": \"binary\",\n  \"formatVersion\": 1,\n  \"binaryFile\": \"" << sidecar.name()
               << "\",\n  \"binaryBytes\": ";
        binaryBytesSlot = reserveNumber(output);
        output << ",\n";
    }
    output << "  \"backend\": \"" << latest.backend << "\",\n"
           << "  \"componentFile\": \".facet_steps/components.bin\",\n"
           << "  \"facetCount\": " << scene.facetCount() << ",\n"
           << "  \"leafFacetCount\": " << scene.leafFacetCount << ",\n"
           << "  \"time\": \"" << latestTime << "\",\n"
           << "  \"vertexPositions\": ";
    if (binaryOutput) {
        output << sidecar.begin(scene.vertices.size() * 3U, {scene.facetCount(), 3U, 3U});
        appendVertexPositions(sidecar, scene);
    } else {
        output << '[';
        for (size_t index = 0; index < scene.vertices.size(); ++index) {
            if (index != 0U) output << ',';
            const auto& vertex = scene.vertices[index];
            output << vertex.position[0] << ',' << vertex.position[1] << ','
                   << vertex.position[2];
        }
        output << ']';
    }
    output << ",\n"
           << "  \"graph\": {\"directedEdges\":"
           << latest.graph.directedEdgeCount
           << ",\"closureError\":" << latest.graph.maxClosureError
           << ",\"fragmentOverflow\":" << latest.graph.fragmentOverflow
           << ",\"hashOverflow\":" << latest.graph.hashOverflow
           << ",\"lowerBoundary\":" << groundEscapeJson(latest.graph).dump() << "},\n"
           << "  \"iterations\": " << latest.solution.iterations << ",\n"
           << "  \"maxDelta\": " << latest.solution.maxDelta << ",\n"
           << "  \"couplingIterations\": " << latestCouplingIterations << ",\n"
           << "  \"temperatureDelta\": " << latestTemperatureDelta << ",\n";
    output << "  \"converged\": " << (allNodesConverged ? "true" : "false") << ",\n"
           << "  \"lastCompletedNode\": " << lastCompletedNode.dump() << ",\n"
           << "  \"convergenceNode\": " << worstConvergenceNode << ",\n"
           << "  \"energyResidual\": " << latestEnergyResidual << ",\n"
           << "  \"energyResidualUnits\": \"W m-2\",\n"
           << "  \"energyResidualTemperatureEquivalent\": " << latestEnergyResidualEquivalent << ",\n"
           << "  \"temperatureTolerance\": " << temperatureTolerance << ",\n"
           << "  \"iterationBudget\": " << maximumCouplingIterations << ",\n";
    for (const auto& [name, value] : runConvergenceFields.items())
        output << "  \"" << name << "\": " << value.dump() << ",\n";

    // 作用：把逐面侧 float 数组写成一个 JSON 数组字段；comma 指示末尾是否加逗号。
    const auto writeArray = [&output, &sidecar, &scene](
        const char* name, const std::vector<float>& values, bool comma) {
        output << "  \"" << name << "\": ";
        if (sidecar.takes(values.size())) {
            output << sidecar.write(values.data(), values.size(), {size_t(scene.facetCount()) * 2U})
                   << (comma ? "," : "") << '\n';
            return;
        }
        output << '[';
        // 2026-12-01 健壮优先：非有限值（NaN/Inf）写成 null，而不是 nan/inf 这种非法 JSON——否则整个结果文件前端无法解析。
        // 读取端（server/facet-result.mjs）把 null 读成 NaN；二进制格式（缺省）本来就原样保存 float，不受影响。
        for (size_t index = 0; index < values.size(); ++index) {
            if (index != 0U) output << ',';
            if (std::isfinite(values[index])) output << values[index];
            else output << "null";
        }
        output << ']' << (comma ? "," : "") << '\n';
    };
    // 以下逐面侧数组长度均为 surfaceCount（= 2 × 面元数）：温度为 K，通量为 W m-2，
    // 其中 temperature* 为最终状态，其余通量取最后一个节点。
    // Actual engine band list and per-side record width of the node files
    // (11 scalars + lit/shaded per band), so readers need not rebuild them.
    writeArray("wavelengths", radiativeParameters.wavelengths, true);
    output << "  \"stepRecordFloats\": " << (11U + 2U * radiativeParameters.wavelengths.size()) << ",\n";
    // （wavelengths 为波段列表，不是逐面侧数组；从 sunlit 起才是逐面侧数组。）
    writeArray("sunlit", latest.sunlit, true);
    writeArray("radiosity", latest.solution.radiosity, true);
    writeArray("lightEnhancement", latest.lightEnhancement, true);
    writeArray("temperature", latestTemperature, true);
    writeArray("temperatureSunlit", latestStateTemperature[0], true);
    writeArray("temperatureShaded", latestStateTemperature[1], true);
    writeArray("netRadiation", latestNetRadiation, true);
    writeArray("sensibleHeat", latestSensibleHeat, true);
    writeArray("latentHeat", latestLatentHeat, true);
    writeArray("storageHeat", latestStorageHeat, true);
    writeArray("photovoltaicPower", latestPhotovoltaicPower, false);
    output << "}\n";
    sidecar.close();
    if (binaryOutput) patchNumber(output, binaryBytesSlot, static_cast<double>(sidecar.bytes()), true);

    // 收尾：关闭结果文件，登记产品，状态记为 completed / non_converged，写完成时间；
    // 开启影子审计时把审计汇总打印到标准错误。
    output.close();
    if (!output) throw std::runtime_error("FacetEB cannot finish result output");
    const double ebOutputWriteMs = milliseconds(ebWriteBegin, Clock::now());
    runIndex.value["products"].push_back(std::filesystem::path(resultFile).filename().generic_string());
    if (binaryOutput) runIndex.value["products"].push_back(sidecar.name());
    runIndex.value["execution"]["outputFormat"] = binaryOutput ? "binary" : "json";
    {
        // Per-stage timing (ms). nodes: shortwave windows / RT-EB coupling / band images + products.
        double shortwave = 0.0, coupling = 0.0, nodeOutput = 0.0;
        ProjectJson::Json nodes = ProjectJson::Json::array();
        for (const auto& t : ebNodeTimings) {
            shortwave += t.shortwaveMs; coupling += t.couplingMs; nodeOutput += t.outputMs;
            nodes.push_back({{"node", t.node}, {"shortwaveMs", t.shortwaveMs}, {"couplingMs", t.couplingMs},
                             {"outputMs", t.outputMs}});
        }
        const double wall = milliseconds(ebProcessBegin, Clock::now());
        runIndex.value["timing"] = {
            {"wallMs", wall}, {"setupMs", ebSetupMs},
            {"setupStages", {{"objReadMs", g_setupStages.objReadMs}, {"instanceExpandMs", g_setupStages.expandMs},
                             {"placements", g_setupStages.placements}, {"groundMs", g_setupStages.groundMs},
                             {"finalizeMs", g_setupStages.finalizeMs}}},
            {"gpuInitMs", ebGpuInitMs}, {"visibilityMs", ebVisibilityMs},
            {"visibilityStages", {{"backend", graph.visibilityBackend}, {"accelerationBuildMs", graph.accelerationBuildMs},
                                  {"passesMs", graph.visibilityPassesMs}, {"countReadbackMs", graph.countReadbackMs},
                                  {"graphBuild", graph.graphBuild}, {"csrBuildMs", graph.graphBuildMs},
                                  {"finalizeMs", graph.graphFinalizeMs}}},
            {"sunlightMs", ebSunlitMs}, {"sunlightCalls", ebSunlitCalls},
            {"radiationMs", ebRadiationMs}, {"radiationSolves", ebRadiationCalls},
            {"nodeShortwaveMs", shortwave}, {"nodeCouplingMs", coupling}, {"nodeOutputMs", nodeOutput},
            {"nodes", nodes}, {"finalOutputWriteMs", ebOutputWriteMs}};
    }
    runIndex.value.update(runConvergenceFields);
    runIndex.value["convergenceNode"] = worstConvergenceNode;
    runIndex.value["lastCompletedNode"] = lastCompletedNode;
    runIndex.value["status"] = interrupted ? "failed" : convergenceAborted ? "aborted" : allNodesConverged ? "completed" : "non_converged";
    if (interrupted) {
        runIndex.value["error"] = nodeLoopError;
        runIndex.value["stopped"] = {{"node", failedNode >= 0 ? ProjectJson::Json(failedNode) : ProjectJson::Json(nullptr)},
                                     {"reason", nodeLoopError}, {"resultsFrom", "last committed node"}};
    }
    if (!sensitivityFailures.empty()) runIndex.value["sensitivityFailures"] = sensitivityFailures;
    runIndex.value["finishedAt"] = utcTimestamp();
    {
        // 叶片求根未收敛次数（temperatureRoot：叶温牛顿-二分；coupledLeaf：叶温-气孔阻抗耦合二分）。
        // 计数 > 0 表示有若干叶片面元的叶温/气孔阻抗取了未完全收敛的值（括号 [220,360] K 外的根或迭代用尽）。
        const auto& diagnostics = facetphysics::solverDiagnostics();
        const std::uint64_t rootCalls = diagnostics.temperatureRootCalls.load();
        const std::uint64_t rootUnconverged = diagnostics.temperatureRootUnconverged.load();
        const std::uint64_t leafCalls = diagnostics.coupledLeafCalls.load();
        const std::uint64_t leafUnconverged = diagnostics.coupledLeafUnconverged.load();
        runIndex.value["solverDiagnostics"] = {
            {"temperatureRootCalls", rootCalls}, {"temperatureRootUnconverged", rootUnconverged},
            {"coupledLeafCalls", leafCalls}, {"coupledLeafUnconverged", leafUnconverged}};
        // A2-3：叶片求根抛异常而降级的次数与面元数（各节点之和）；只在发生时写，正常运行的索引不变。
        // FACET_SOLVER_DIAG 行格式保持不变（服务端按列解析）。
        if (leafSolveFailures.load() > 0) {
            runIndex.value["solverDiagnostics"]["leafSolveFailures"] = leafSolveFailures.load();
            runIndex.value["solverDiagnostics"]["leafSolveFailedFacets"] = leafSolveFailedFacetTotal;
        }
        std::cout << "FACET_SOLVER_DIAG\t" << rootCalls << '\t' << rootUnconverged
                  << '\t' << leafCalls << '\t' << leafUnconverged << std::endl;
    }
    // 2026-12-09 方法选项：本次运行实际使用的方法（canonical 名）与晴空长波回退计数（运行摘要 faceteb_run.json）。
    runIndex.value["methodOptions"] = {
        {"stabilityCorrection", stabilityCorrection},
        {"heatRoughnessKb", heatRoughnessKbOverride},
        {"urbanRoughnessMethod", ueo::optionName(urbanCanyon.roughnessMethod)},
        {"windMethod", urbanCanyon ? "canyon" : "uniform"},
        {"longwaveFallback", ueo::optionName(longwaveFallbackOption)},
        {"canopyResistanceNetwork", ueo::optionName(canopyNetworkOption)},
        {"soilBottomBoundary", soilBottomFixed ? "fixedTemperature" : "zeroFlux"},
        {"photosynthesisModel", vegetationTemperatureMethod == 1 ? "md12" : "collatz"},
        {"diffuseSplit", diffuseFractionMode == shortwave_split::kModeErbs ? "erbs" : "fixed"}};
    if (longwaveFilledNodes > 0) {
        std::cerr << "stream-engine: warning: " << longwaveFilledNodes
                  << " node(s) without downwelling longwave; clear-sky estimate used (longwaveFallback = "
                  << ueo::optionName(longwaveFallbackOption) << "; no clouds)";
        if (longwaveSwinbankNodes > 0) std::cerr << ", " << longwaveSwinbankNodes << " of them without humidity (Swinbank 1963)";
        std::cerr << "\n";
        runIndex.value["methodOptions"]["longwaveFilledNodes"] = longwaveFilledNodes;
        runIndex.value["methodOptions"]["longwaveSwinbankNodes"] = longwaveSwinbankNodes;
    }
    if (soilBottomFallbackSides > 0)
        std::cerr << "stream-engine: warning: soilBottomBoundary = fixedTemperature: " << soilBottomFallbackSides
                  << " ground side(s) without a valid soilSet Tsoil (175-380 K) use the initial surface temperature\n";
    // 传感器成像摘要（2026-12-11 起由引擎出图）：写出的影像数、实际后端（gpu / cpu / gpu+cpu）与 warning。
    runIndex.value["sensorImages"] = {{"files", imageFiles}, {"backend", imageBackends},
                                      {"warnings", imageWarnings}};
    runIndex.write();
    if (auditRequested && shadowEvaluations > 0) {
        std::cerr << "faceteb: audited facets by class:";
        for (const auto& [label, count] : shadowClassFacets) std::cerr << " " << label << "=" << count;
        std::cerr << "\n";
        std::cerr << "faceteb: CPU/GPU energy audit " << (shadowMismatches.empty() ? "PASS" : "MISMATCH")
                  << ", evaluations " << shadowEvaluations << ", temperature updates " << shadowUpdates
                  << ", max |flux| " << shadowFluxMaximum << " W m-2, max |T update| " << shadowUpdateMaximum << " K, max leaf ln(rs) free-vs-GPU " << shadowResistanceMaximum << "\n";
        for (const auto& [label, entry] : shadowMismatches)
            std::cerr << "faceteb:   " << label << ": " << entry.count << " mismatches, max " << entry.maxDifference
                      << ", at node " << entry.node << " facet " << entry.facet << " state " << entry.state
                      << " CPU " << entry.cpu << " GPU " << entry.gpu << "\n";
    }
    if (interrupted)
        std::cout << "PROGRESS\t100\t面元计算在节点 " << (failedNode >= 0 ? failedNode : latestNode + 1)
                  << " 处停止，已保留前 " << (latestNode - startNode + 1) << " 个节点的结果" << std::endl;
    else if (!convergenceAborted)
        std::cout << "PROGRESS\t100\t" << (allNodesConverged ? "面元辐射传输与能量平衡计算完成" : "面元计算完成：存在收敛警告，结果已保留") << std::endl;
    const auto history = runIndex.value.find("visibilityHistory");
    if (history == runIndex.value.end()) printFacetStages("faceteb", requestedBackend, runIndex.value.at("execution"));
    else printFacetStages("faceteb", requestedBackend, runIndex.value.at("execution"), *history);
    std::cout << "RESULT\t" << resultFile << std::endl;
    if (interrupted) return 1;   // 部分结果已写出；服务端按“引擎中途失败、保留已有结果”处理
    if (convergenceAborted) return stream_engine::kEnergyConvergenceAbortExit;
    if (!shadowMismatches.empty()) return 3;
    return allNodesConverged ? 0 : stream_engine::kEnergyConvergenceWarningExit;
} catch (const std::exception& error) {
    std::cerr << "faceteb: " << error.what() << '\n';
    return 1;
}
