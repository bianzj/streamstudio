// ==========================================================================
// 文件：energy_gpu.cpp
// 功能：像元 EB 的 GPU 执行器实现（声明见 energy_gpu.h）。通用设备层 shared/imaging/vulkan_compute（单精度）。
//   缓冲按整个场景分配（映射内存），每个时次按批 dispatch（push 常量给偏移与个数）；批大小限制单次 dispatch 的时长
//   （Windows TDR 约 2 s），STREAM_ENGINE_PIXEL_EB_GPU_BATCH 可调。
// ==========================================================================
#include "energy_gpu.h"

#include "../shared/imaging/vulkan_compute.h"
#include "energy_kernels.h"
#include "../shared/io/engine_environment.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace stream {

void packEnergySurface(const pxd::PxeSurface& s, float* o)
{
    o[0] = static_cast<float>(s.lai);
    o[1] = static_cast<float>(s.height);
    o[2] = static_cast<float>(s.leafWidth);
    o[3] = static_cast<float>(s.leafEmissivity);
    o[4] = static_cast<float>(s.soilMoisture);
    o[5] = static_cast<float>(s.moistureResistance ? 1.0 : 0.0);
    o[6] = static_cast<float>(s.fixedResistance);
    o[7] = static_cast<float>(s.saturatedMoisture);
    o[8] = static_cast<float>(s.soilEmissivity);
    o[9] = static_cast<float>(s.conductivity);
    o[10] = static_cast<float>(s.volumetricCapacity);
    o[11] = static_cast<float>(s.heatRoughnessKb);
    o[12] = static_cast<float>(s.heatRoughnessScheme);
    o[13] = static_cast<float>(s.fixedBottom ? 1.0 : 0.0);
    o[14] = static_cast<float>(s.bottomTemperature);
    o[15] = static_cast<float>(s.pathway);
    o[16] = static_cast<float>(s.vcmax);
    o[17] = static_cast<float>(s.ballBerrySlope);
    o[18] = static_cast<float>(s.respiration);
    o[19] = static_cast<float>(s.stress);
    o[20] = static_cast<float>(s.moistureStress ? 1.0 : 0.0);
    o[21] = static_cast<float>(s.stressWilting);
    o[22] = static_cast<float>(s.stressCritical);
    o[23] = static_cast<float>(s.temperatureCorrection ? 1.0 : 0.0);
    for (int k = 0; k < 5; ++k) o[24 + k] = static_cast<float>(s.leafTemperature[k]);
    o[29] = static_cast<float>(s.cd);
    o[30] = static_cast<float>(s.cd1);
    o[31] = static_cast<float>(s.cr);
    o[32] = static_cast<float>(s.psicor);
    o[33] = static_cast<float>(s.cssoil);
    o[34] = static_cast<float>(s.soilBoundary);
    o[35] = static_cast<float>(s.minWindSpeed);
    o[36] = static_cast<float>(s.maxResistance);
    o[37] = static_cast<float>(s.referenceHeight);
    o[38] = static_cast<float>(s.co2);
    o[39] = static_cast<float>(s.o2);
    o[40] = static_cast<float>(s.stomatalG0);
    o[41] = static_cast<float>(s.soilHeatMethod);
    o[42] = static_cast<float>(s.robustTemperature ? 1.0 : 0.0);
    o[43] = static_cast<float>(s.soilHeatFraction);
    o[44] = static_cast<float>(s.maxIterations);
    o[45] = static_cast<float>(s.temperatureCap);
    o[46] = static_cast<float>(s.stabilityCorrection ? 1.0 : 0.0);
    o[47] = static_cast<float>(s.canopyNetwork);
    o[49] = static_cast<float>(s.cb6f ? 1.0 : 0.0);
    o[50] = static_cast<float>(s.cb6fRatio);
    o[48] = static_cast<float>(s.stressG0 ? 1.0 : 0.0);  // 2026-12-20 leafStressTarget = vcmaxG0
    o[51] = static_cast<float>(s.groundRoughness);
    o[52] = static_cast<float>(s.boundaryKb);
    o[53] = static_cast<float>(s.canopyUnstable);
    o[54] = static_cast<float>(s.canopyStable);
}

void packEnergyNode(const pxd::PxeNode& node, float* o)
{
    o[0] = static_cast<float>(node.forcing.ta);
    o[1] = static_cast<float>(node.forcing.ea);
    o[2] = static_cast<float>(node.forcing.p);
    o[3] = static_cast<float>(node.forcing.wind);
    o[4] = static_cast<float>(node.forcing.shortwave);
    o[5] = static_cast<float>(node.forcing.longwave);
    o[6] = static_cast<float>(node.shortwave.soilDirect);
    o[7] = static_cast<float>(node.shortwave.soilDiffuseSun);
    o[8] = static_cast<float>(node.shortwave.soilDiffuseShade);
    o[9] = static_cast<float>(node.shortwave.leafDirect);
    o[10] = static_cast<float>(node.shortwave.leafDiffuseSun);
    o[11] = static_cast<float>(node.shortwave.leafDiffuseShade);
    o[12] = static_cast<float>(node.shortwave.parSun);
    o[13] = static_cast<float>(node.shortwave.parShade);
    o[14] = static_cast<float>(node.shortwave.soilSunlitFraction);
    o[15] = static_cast<float>(node.shortwave.laiSunlit);
    o[16] = static_cast<float>(node.szaDeg);
    o[17] = static_cast<float>(node.sunlit ? 1.0 : 0.0);
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < 5; ++k) o[18 + c * 5 + k] = static_cast<float>(node.operatorMatrix[c][k]);
    o[38] = static_cast<float>(node.soilArea);
    o[39] = 1.0f;  // 本时次求解（调用方对无效像元改成 0）
    o[40] = 0.0f;  // 长波方式（调用方按地表给出）
}

void unpackEnergySurface(const float* in, pxd::PxeSurface& s)
{
    s.lai = in[0];
    s.height = in[1];
    s.leafWidth = in[2];
    s.leafEmissivity = in[3];
    s.soilMoisture = in[4];
    s.moistureResistance = in[5] != 0.0f;
    s.fixedResistance = in[6];
    s.saturatedMoisture = in[7];
    s.soilEmissivity = in[8];
    s.conductivity = in[9];
    s.volumetricCapacity = in[10];
    s.heatRoughnessKb = in[11];
    s.heatRoughnessScheme = static_cast<int>(in[12]);
    s.fixedBottom = in[13] != 0.0f;
    s.bottomTemperature = in[14];
    s.pathway = static_cast<int>(in[15]);
    s.vcmax = in[16];
    s.ballBerrySlope = in[17];
    s.respiration = in[18];
    s.stress = in[19];
    s.moistureStress = in[20] != 0.0f;
    s.stressWilting = in[21];
    s.stressCritical = in[22];
    s.temperatureCorrection = in[23] != 0.0f;
    for (int k = 0; k < 5; ++k) s.leafTemperature[k] = in[24 + k];
    s.cd = in[29];
    s.cd1 = in[30];
    s.cr = in[31];
    s.psicor = in[32];
    s.cssoil = in[33];
    s.soilBoundary = in[34];
    s.minWindSpeed = in[35];
    s.maxResistance = in[36];
    s.referenceHeight = in[37];
    s.co2 = in[38];
    s.o2 = in[39];
    s.stomatalG0 = in[40];
    s.soilHeatMethod = static_cast<int>(in[41]);
    s.robustTemperature = in[42] != 0.0f;
    s.soilHeatFraction = in[43];
    s.maxIterations = static_cast<int>(in[44]);
    s.temperatureCap = in[45];
    s.stabilityCorrection = in[46] != 0.0f;
    s.canopyNetwork = static_cast<int>(in[47]);
    s.stressG0 = in[48] != 0.0f;
    s.cb6f = in[49] != 0.0f;
    s.cb6fRatio = in[50];
    s.groundRoughness = in[51];
    s.boundaryKb = in[52];
    s.canopyUnstable = in[53];
    s.canopyStable = in[54];
    s.longwaveMode = 0;
}

void unpackEnergyNode(const float* in, pxd::PxeNode& node, int& longwaveMode)
{
    node.forcing = pxd::PxeForcing{in[0], in[1], in[2], in[3], in[4], in[5]};
    node.shortwave.soilDirect = in[6];
    node.shortwave.soilDiffuseSun = in[7];
    node.shortwave.soilDiffuseShade = in[8];
    node.shortwave.leafDirect = in[9];
    node.shortwave.leafDiffuseSun = in[10];
    node.shortwave.leafDiffuseShade = in[11];
    node.shortwave.parSun = in[12];
    node.shortwave.parShade = in[13];
    node.shortwave.soilSunlitFraction = in[14];
    node.shortwave.laiSunlit = in[15];
    node.szaDeg = in[16];
    node.sunlit = in[17] != 0.0f;
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < 5; ++k) node.operatorMatrix[c][k] = in[18 + c * 5 + k];
    node.soilArea = in[38];
    longwaveMode = static_cast<int>(in[40]);
}

namespace {
void packSoil(const pxd::PxeSoil& soil, float* o)
{
    if (soil.historyCount > kGpuHistory) throw std::runtime_error("soil heat history longer than the GPU state");
    for (int k = 0; k < kGpuHistory; ++k) o[k] = static_cast<float>(k < soil.historyCount ? soil.history[k] : 0.0);
    o[kGpuHistory] = static_cast<float>(soil.historyCount);
    for (int k = 0; k < PXE_COLUMN; ++k) o[kGpuHistory + 1 + k] = static_cast<float>(k < soil.profileCount ? soil.profile[k] : 0.0);
    o[kGpuHistory + 1 + PXE_COLUMN] = static_cast<float>(soil.profileCount);
}
void unpackSoil(const float* in, pxd::PxeSoil& soil)
{
    for (int k = 0; k < kGpuHistory; ++k) soil.history[k] = in[k];
    soil.historyCount = static_cast<int>(in[kGpuHistory]);
    for (int k = 0; k < PXE_COLUMN; ++k) soil.profile[k] = in[kGpuHistory + 1 + k];
    soil.profileCount = static_cast<int>(in[kGpuHistory + 1 + PXE_COLUMN]);
}
static_assert(6 + 2 * (kGpuHistory + 1 + PXE_COLUMN + 1) == kEnergyStateFloats, "state layout");
}  // namespace

void packEnergyState(const pxd::PxeState& s, float* o)
{
    o[0] = static_cast<float>(s.soilSunlit);
    o[1] = static_cast<float>(s.soilShaded);
    o[2] = static_cast<float>(s.leafSunlit);
    o[3] = static_cast<float>(s.leafShaded);
    o[4] = static_cast<float>(s.inverseObukhov);
    o[5] = static_cast<float>(s.sceneSensible);
    packSoil(s.sun, o + 6);
    packSoil(s.shade, o + 6 + 44);
}

void unpackEnergyState(const float* in, pxd::PxeState& s)
{
    s.soilSunlit = in[0];
    s.soilShaded = in[1];
    s.leafSunlit = in[2];
    s.leafShaded = in[3];
    s.inverseObukhov = in[4];
    s.sceneSensible = in[5];
    unpackSoil(in + 6, s.sun);
    unpackSoil(in + 6 + 44, s.shade);
}

pxd::PxeDiagnostics unpackEnergyDiagnostics(const float* in)
{
    pxd::PxeDiagnostics d{};
    d.netRadiation = in[0];
    d.sensible = in[1];
    d.latent = in[2];
    d.ground = in[3];
    d.residual = in[4];
    d.stabilityResidual = in[5];
    d.gustResidual = in[6];
    d.soilSunlitFraction = in[7];
    d.laiSunlit = in[8];
    d.airDensity = in[9];
    d.ustar = in[10];
    d.displacement = in[11];
    d.roughness = in[12];
    d.canopyWeight = in[13];
    d.obukhovLength = in[14];
    d.meltFlux = in[15];
    d.iterations = static_cast<int>(in[16]);
    const auto flags = static_cast<std::uint32_t>(in[17]);
    d.meltLimited = flags & 1u;
    d.valid = flags & 2u;
    d.converged = flags & 4u;
    d.stabilityConverged = flags & 8u;
    d.stabilityLimited = flags & 16u;
    d.fallbackUsed = flags & 32u;
    d.jointUsed = flags & 64u;
    return d;
}

// ---- 城市（2026-12-12）：布局与 pixel_urban_energy.comp 的 main 一一对应。
void packUrbanNode(const pxd::PxeUrbanNode& u, float* o)
{
    const double forcing[6] = {u.forcing.ta, u.forcing.ea, u.forcing.p, u.forcing.wind, u.forcing.shortwave, u.forcing.longwave};
    int at = 0;
    for (const double v : forcing) o[at++] = static_cast<float>(v);
    o[at++] = static_cast<float>(u.density);
    for (int k = 0; k < 8; ++k) o[at++] = static_cast<float>(u.absorbed[k]);
    o[at++] = static_cast<float>(u.parSun);
    o[at++] = static_cast<float>(u.parShade);
    for (int k = 0; k < 8; ++k)
        for (int j = 0; j < 7; ++j) o[at++] = static_cast<float>(u.longwave[k][j]);
    for (int k = 0; k < 6; ++k) o[at + k] = static_cast<float>(u.groundA[k]);
    for (int k = 0; k < 6; ++k) o[at + 6 + k] = static_cast<float>(u.groundB[k]);
    for (int k = 0; k < 6; ++k) o[at + 12 + k] = static_cast<float>(u.groundSlope[k]);
    at += 18;
    for (int k = 0; k < 8; ++k) o[at + k] = static_cast<float>(u.weights[k]);
    for (int k = 0; k < 8; ++k) o[at + 8 + k] = static_cast<float>(u.emissivity[k]);
    at += 16;
    const double scalars[11] = {u.hc, u.width, u.z, u.displacement, u.roughness, u.heatRoughnessKb, u.lai, u.leafWidth, u.minWind,
                                u.maxResistance, u.soilHeatFraction};
    for (const double v : scalars) o[at++] = static_cast<float>(v);
    o[at++] = u.leaves ? 1.0f : 0.0f;
    o[at++] = u.neutral ? 1.0f : 0.0f;
    o[at++] = u.streetDirect ? 1.0f : 0.0f;
    o[at++] = static_cast<float>(u.maxIterations);
    if (at != kUrbanNodeFloats) throw std::logic_error("urban node layout");
}

void unpackUrbanNode(const float* in, pxd::PxeUrbanNode& u)
{
    int at = 0;
    u.forcing.ta = in[at++];
    u.forcing.ea = in[at++];
    u.forcing.p = in[at++];
    u.forcing.wind = in[at++];
    u.forcing.shortwave = in[at++];
    u.forcing.longwave = in[at++];
    u.density = in[at++];
    for (int k = 0; k < 8; ++k) u.absorbed[k] = in[at++];
    u.parSun = in[at++];
    u.parShade = in[at++];
    for (int k = 0; k < 8; ++k)
        for (int j = 0; j < 7; ++j) u.longwave[k][j] = in[at++];
    for (int k = 0; k < 6; ++k) u.groundA[k] = in[at + k];
    for (int k = 0; k < 6; ++k) u.groundB[k] = in[at + 6 + k];
    for (int k = 0; k < 6; ++k) u.groundSlope[k] = in[at + 12 + k];
    at += 18;
    for (int k = 0; k < 8; ++k) u.weights[k] = in[at + k];
    for (int k = 0; k < 8; ++k) u.emissivity[k] = in[at + 8 + k];
    at += 16;
    double* scalars[11] = {&u.hc, &u.width, &u.z, &u.displacement, &u.roughness, &u.heatRoughnessKb, &u.lai, &u.leafWidth, &u.minWind,
                           &u.maxResistance, &u.soilHeatFraction};
    for (double* v : scalars) *v = in[at++];
    u.leaves = in[at++] != 0.0f;
    u.neutral = in[at++] != 0.0f;
    u.streetDirect = in[at++] != 0.0f;
    u.maxIterations = static_cast<int>(in[at++]);
    if (at != kUrbanNodeFloats) throw std::logic_error("urban node layout");
}

void packUrbanState(const pxd::PxeUrbanState& s, float* o)
{
    for (int k = 0; k < 8; ++k) o[k] = static_cast<float>(s.t[k]);
    o[8] = static_cast<float>(s.inverseObukhov);
    o[9] = static_cast<float>(s.sceneSensible);
}

void unpackUrbanState(const float* in, pxd::PxeUrbanState& s)
{
    for (int k = 0; k < 8; ++k) s.t[k] = in[k];
    s.inverseObukhov = in[8];
    s.sceneSensible = in[9];
}

pxd::PxeUrbanResult unpackUrbanResult(const float* in)
{
    pxd::PxeUrbanResult r{};
    r.netRadiation = in[0];
    r.sensible = in[1];
    r.latent = in[2];
    r.ground = in[3];
    r.residual = in[4];
    r.ustar = in[5];
    r.obukhovLength = in[6];
    r.airDensity = in[7];
    r.gustResidual = in[8];
    r.stabilityResidual = in[9];
    r.iterations = static_cast<int>(in[10]);
    const auto flags = static_cast<std::uint32_t>(in[11]);
    r.converged = flags & 1u;
    r.valid = flags & 2u;
    return r;
}

#if STREAM_PIXEL_VULKAN
namespace {
constexpr std::uint32_t spirv[] =
#include "pixel_energy_spv.inc"
;
constexpr std::uint32_t urbanSpirv[] =
#include "pixel_urban_energy_spv.inc"
;
constexpr std::uint32_t prepSpirv[] =
#include "pixel_energy_prep_spv.inc"
;
constexpr std::uint32_t meteoSpirv[] =
#include "pixel_energy_meteo_spv.inc"
;
constexpr int kPrepJobFloats = 8;
}  // namespace

class PixelEnergyGpu::Implementation {
public:
    Implementation() : device({false, "STREAM pixel EB"})
    {
        kernel = device.kernel(spirv, sizeof(spirv), 6, 16, "pixel_energy");
        urbanKernel = device.kernel(urbanSpirv, sizeof(urbanSpirv), 4, 4, "pixel_urban_energy");
        prepKernel = device.kernel(prepSpirv, sizeof(prepSpirv), 8, 20, "pixel_energy_prep");
        meteoKernel = device.kernel(meteoSpirv, sizeof(meteoSpirv), 7, 8, "pixel_energy_meteo");
        meteoSharedBuffer = device.buffer(sizeof(float) * kMeteoSharedFloats);
        device.bind(meteoKernel, 2, meteoSharedBuffer);
        if (const char* text = stream_engine::environment("STREAM_ENGINE_PIXEL_EB_GPU_DEFER")) {
            const long value = std::atol(text);
            if (value > 0) deferAfter = static_cast<std::uint32_t>(value);
        }
        shared = device.buffer(sizeof(float) * (2 + kGpuHistory));
        device.bind(kernel, 4, shared);
        if (const char* text = stream_engine::environment("STREAM_ENGINE_PIXEL_EB_GPU_BATCH")) {
            const long value = std::atol(text);
            if (value > 0) batchLimit = static_cast<std::size_t>(value);
        }
        batchLimit = std::min(batchLimit, device.maxGroups() * std::size_t(64));
    }

    using Buffer = std::shared_ptr<stream_engine::gpu::VulkanCompute::Buffer>;
    // 一块像元槽的缓冲：地表、时次记录、状态、诊断、第二遍下标、前置作业、前置的像元静态与节点表。
    struct Chunk {
        std::size_t begin = 0, count = 0;
        Buffer surface, node, state, diagnostic, index, job, slots, nodes, meteoStatic, meteoOut, meteoMarch;
    };

    void allocate(std::size_t n)
    {
        // 块大小：每种缓冲都不超过一个存储缓冲的上限（最大的是状态 94 个 float / 槽）。
        const std::size_t range = device.maxStorageRange();
        std::size_t limit = range / (sizeof(float) * std::max({kEnergyStateFloats, kEnergyNodeFloats, kEnergySurfaceFloats, 2 * kPrepNodeFloats}));
        if (const char* text = stream_engine::environment("STREAM_ENGINE_PIXEL_EB_GPU_CHUNK")) {
            const long value = std::atol(text);
            if (value > 0) limit = std::min(limit, static_cast<std::size_t>(value));
        }
        chunkSize = std::max<std::size_t>(limit, 1);
        chunkList.clear();
        for (std::size_t begin = 0; begin < std::max<std::size_t>(n, 1); begin += chunkSize) {
            Chunk c;
            c.begin = begin;
            c.count = std::min(chunkSize, std::max<std::size_t>(n, 1) - begin);
            c.surface = device.buffer(c.count * sizeof(float) * kEnergySurfaceFloats);
            // 时次记录与短波作业：主要由 GPU 读写（CPU 只写），放显存里可映射的部分（ReBAR；没有时退回映射内存）。
            c.node = device.deviceBuffer(c.count * sizeof(float) * kEnergyNodeFloats);
            // 状态（94 个 float）每个时次由 GPU 读写：放显存里可映射的部分。CPU 只在起点写入；求解后的温度从诊断第 18–21 项读。
            c.state = device.deviceBuffer(c.count * sizeof(float) * kEnergyStateFloats);
            c.diagnostic = device.buffer(c.count * sizeof(float) * kEnergyDiagFloats, true);
            c.index = device.buffer(c.count * sizeof(std::uint32_t));
            c.job = device.deviceBuffer(c.count * sizeof(float) * kPrepJobFloats);
            std::memset(c.job->data(), 0, c.count * sizeof(float) * kPrepJobFloats);
            chunkList.push_back(std::move(c));
        }
        pixels = n;
    }

    Chunk& chunkOf(std::size_t slot) { return chunkList[slot / chunkSize]; }
    const Chunk& chunkOf(std::size_t slot) const { return chunkList[slot / chunkSize]; }
    float* at(const Buffer& buffer, std::size_t local, int stride) const { return static_cast<float*>(buffer->data()) + local * stride; }

    void bindChunk(const Chunk& c)
    {
        device.bind(kernel, 0, c.surface);
        device.bind(kernel, 1, c.node);
        device.bind(kernel, 2, c.state);
        device.bind(kernel, 3, c.diagnostic);
        device.bind(kernel, 5, c.index);
    }

    void step(double dt, const pxd::PxeIntervals& intervals)
    {
        ++calls;
        if (const char* failAt = stream_engine::environment("STREAM_ENGINE_PIXEL_EB_GPU_FAIL");
            failAt && *failAt && std::strtoul(failAt, nullptr, 10) == calls)
            throw std::runtime_error("STREAM_ENGINE_PIXEL_EB_GPU_FAIL test failure");
        auto* sharedData = static_cast<float*>(shared->data());
        sharedData[0] = static_cast<float>(dt);
        if (intervals.count > kGpuHistory) throw std::runtime_error("soil heat history longer than the GPU state (time step too short)");
        sharedData[1] = static_cast<float>(intervals.count);
        for (int k = 0; k < kGpuHistory; ++k) sharedData[2 + k] = static_cast<float>(intervals.values[k]);
        // 两遍：第一遍所有像元只做普通迭代（长尾像元推迟，状态不变）；第二遍只算推迟的像元（下标表），一个 warp 不再等最慢的像元。
        const bool singlePass = stream_engine::environment("STREAM_ENGINE_PIXEL_EB_GPU_SINGLE_PASS") != nullptr;
        const auto started = std::chrono::steady_clock::now();
        double firstSeconds = 0.0;
        lastDeferred = 0;
        for (const Chunk& c : chunkList) {
            if (pixels == 0) break;
            bindChunk(c);
            const auto chunkStarted = std::chrono::steady_clock::now();
            run(c.count, singlePass ? 2u : 0u);
            firstSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - chunkStarted).count();
            if (singlePass) continue;
            auto* index = static_cast<std::uint32_t*>(c.index->data());
            const auto* diagnostics = static_cast<const float*>(c.diagnostic->data());
            std::size_t deferred = 0;
            for (std::size_t i = 0; i < c.count; ++i)
                if (diagnostics[i * kEnergyDiagFloats + 17] == 128.0f) index[deferred++] = static_cast<std::uint32_t>(i);
            lastDeferred += deferred;
            if (deferred) run(deferred, 1u);
        }
        if (stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_PROFILE"))
            std::fprintf(stderr, "pixel EB GPU step: %zu chunk(s), first pass %.3f s (%zu pixels), total %.3f s (%zu deferred)\n",
                         chunkList.size(), firstSeconds, pixels,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), lastDeferred);
    }

    void run(std::size_t total, std::uint32_t mode)
    {
        for (std::size_t offset = 0; offset < total;) {
            const std::size_t n = std::min(batchLimit, total - offset);
            const std::uint32_t push[4] = {static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(n), mode, deferAfter};
            device.dispatch(kernel, static_cast<std::uint32_t>((n + 63) / 64), push, sizeof(push));
            offset += n;
        }
    }

    void setPrepTables(const std::vector<float>& sun, int bins, double directTotal, double diffuseTotal, const std::vector<float>& leaf,
                       const std::vector<float>& soil, const std::vector<float>& slots, const std::vector<float>& nodeTable,
                       const std::vector<float>& shapes)
    {
        const auto upload = [&](const float* values, std::size_t count) {
            auto buffer = device.buffer(std::max<std::size_t>(count, 1) * sizeof(float));
            if (count) std::memcpy(buffer->data(), values, count * sizeof(float));
            return buffer;
        };
        prepTables[0] = upload(sun.data(), sun.size());
        prepTables[1] = upload(leaf.data(), leaf.size());
        prepTables[2] = upload(soil.data(), soil.size());
        prepTables[5] = upload(shapes.data(), shapes.size());
        for (int k : {0, 1, 2}) device.bind(prepKernel, k, prepTables[k]);
        device.bind(prepKernel, 5, prepTables[5]);
        // 像元静态与节点表按块切开（核里按块内下标取：像元 i 的节点为 2i、2i+1）。
        constexpr std::size_t kSlotFloats = 18;
        for (Chunk& c : chunkList) {
            const std::size_t slotBegin = c.begin * kSlotFloats, slotCount = c.count * kSlotFloats;
            c.slots = upload(slots.size() >= slotBegin + slotCount ? slots.data() + slotBegin : nullptr,
                             slots.size() >= slotBegin + slotCount ? slotCount : 0);
            const std::size_t nodeBegin = c.begin * 2 * kPrepNodeFloats, nodeCount = c.count * 2 * kPrepNodeFloats;
            const bool haveNodes = nodeTable.size() >= nodeBegin + nodeCount;
            c.nodes = upload(haveNodes ? nodeTable.data() + nodeBegin : nullptr, haveNodes ? nodeCount : 0);
        }
        prepBins = bins;
        prepDirectTotal = static_cast<float>(directTotal);
        prepDiffuseTotal = static_cast<float>(diffuseTotal);
        prepReady = true;
    }

    void prepare()
    {
        if (!prepReady) throw std::logic_error("STREAM pixel EB Vulkan: prepare() before setPrepTables()");
        const auto started = std::chrono::steady_clock::now();
        for (const Chunk& c : chunkList) {
            if (pixels == 0) break;
            device.bind(prepKernel, 3, c.slots);
            device.bind(prepKernel, 4, c.nodes);
            device.bind(prepKernel, 6, c.job);
            device.bind(prepKernel, 7, c.node);
            for (std::size_t offset = 0; offset < c.count;) {
                const std::size_t n = std::min(batchLimit, c.count - offset);
                struct { std::uint32_t offset, count; std::int32_t bins; float directTotal, diffuseTotal; } push{
                    static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(n), prepBins, prepDirectTotal, prepDiffuseTotal};
                device.dispatch(prepKernel, static_cast<std::uint32_t>((n + 63) / 64), &push, sizeof(push));
                offset += n;
            }
        }
        if (stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_PROFILE"))
            std::fprintf(stderr, "pixel EB GPU prep: %.3f s (%zu pixels)\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), pixels);
    }
    void setMeteoStatic(const std::vector<float>& table, const std::vector<float>& marching)
    {
        if (table.size() < pixels * kMeteoStaticFloats || marching.size() < pixels) throw std::logic_error("meteo static table size");
        for (Chunk& c : chunkList) {
            c.meteoStatic = device.deviceBuffer(std::max<std::size_t>(c.count, 1) * sizeof(float) * kMeteoStaticFloats);
            c.meteoOut = device.deviceBuffer(std::max<std::size_t>(c.count, 1) * sizeof(float) * kMeteoOutputFloats);
            c.meteoMarch = device.deviceBuffer(std::max<std::size_t>(c.count, 1) * sizeof(float));  // “仍在行进”：GPU 读写
            if (pixels == 0) continue;
            std::memcpy(c.meteoMarch->data(), marching.data() + c.begin, c.count * sizeof(float));
            std::memcpy(c.meteoStatic->data(), table.data() + c.begin * kMeteoStaticFloats, c.count * sizeof(float) * kMeteoStaticFloats);
            auto* out = static_cast<float*>(c.meteoOut->data());
            for (std::size_t i = 0; i < c.count; ++i) {
                out[i * kMeteoOutputFloats + 0] = 0.0f;
                out[i * kMeteoOutputFloats + 1] = 0.0f;
                out[i * kMeteoOutputFloats + 2] = 0.0f;
                out[i * kMeteoOutputFloats + 3] = marching[c.begin + i];
            }
        }
        meteoReady = true;
    }

    float* meteoFrames(std::size_t floats)
    {
        if (!meteoFrameBuffer || meteoFrameFloats < floats) {
            meteoFrameBuffer = device.deviceBuffer(std::max<std::size_t>(floats, 1) * sizeof(float));
            meteoFrameFloats = floats;
            device.bind(meteoKernel, 1, meteoFrameBuffer);
        }
        return static_cast<float*>(meteoFrameBuffer->data());
    }

    void runMeteo()
    {
        if (!meteoReady || !meteoFrameBuffer) throw std::logic_error("STREAM pixel EB Vulkan: runMeteo() before setMeteoStatic() / meteoFrames()");
        const auto started = std::chrono::steady_clock::now();
        for (const Chunk& c : chunkList) {
            if (pixels == 0) break;
            device.bind(meteoKernel, 0, c.meteoStatic);
            device.bind(meteoKernel, 3, c.node);
            device.bind(meteoKernel, 4, c.job);
            device.bind(meteoKernel, 5, c.meteoOut);
            device.bind(meteoKernel, 6, c.meteoMarch);
            for (std::size_t offset = 0; offset < c.count;) {
                const std::size_t n = std::min(batchLimit, c.count - offset);
                const std::uint32_t push[2] = {static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(n)};
                device.dispatch(meteoKernel, static_cast<std::uint32_t>((n + 63) / 64), push, sizeof(push));
                offset += n;
            }
        }
        if (stream_engine::environment("STREAM_ENGINE_PIXEL_GPU_PROFILE"))
            std::fprintf(stderr, "pixel EB GPU meteo: %.3f s (%zu pixels)\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), pixels);
    }

    void allocateUrban(std::size_t n)
    {
        const std::size_t size = std::max<std::size_t>(n, 1);
        urbanSurfaceBuffer = device.buffer(size * sizeof(float) * kEnergySurfaceFloats);
        urbanNodeBuffer = device.buffer(size * sizeof(float) * kUrbanNodeFloats);
        urbanStateBuffer = device.buffer(size * sizeof(float) * kUrbanStateFloats, true);
        urbanResultBuffer = device.buffer(size * sizeof(float) * kUrbanResultFloats, true);
        device.bind(urbanKernel, 0, urbanSurfaceBuffer);
        device.bind(urbanKernel, 1, urbanNodeBuffer);
        device.bind(urbanKernel, 2, urbanStateBuffer);
        device.bind(urbanKernel, 3, urbanResultBuffer);
        urbanPixels = n;
    }

    void stepUrban(std::size_t count)
    {
        ++calls;
        if (const char* failAt = stream_engine::environment("STREAM_ENGINE_PIXEL_EB_GPU_FAIL");
            failAt && *failAt && std::strtoul(failAt, nullptr, 10) == calls)
            throw std::runtime_error("STREAM_ENGINE_PIXEL_EB_GPU_FAIL test failure");
        if (count > urbanPixels) throw std::logic_error("urban GPU records exceed the allocation");
        // 城市像元少：一次 dispatch（时次记录由 CPU 按槽紧排；超过一次 dispatch 的上限时抛出，调用方回退 CPU）。
        if (count == 0) return;
        if (count > device.maxGroups() * std::size_t(64)) throw std::runtime_error("STREAM pixel EB Vulkan: too many urban pixels for one dispatch");
        const std::uint32_t pixels = static_cast<std::uint32_t>(count);
        device.dispatch(urbanKernel, (pixels + 63) / 64, &pixels, sizeof(pixels));
    }

    stream_engine::gpu::VulkanCompute device;
    int kernel = -1, urbanKernel = -1, prepKernel = -1, meteoKernel = -1;
    std::shared_ptr<stream_engine::gpu::VulkanCompute::Buffer> meteoSharedBuffer, meteoFrameBuffer;
    std::size_t meteoFrameFloats = 0;
    bool meteoReady = false;
    std::shared_ptr<stream_engine::gpu::VulkanCompute::Buffer> prepTables[6];
    std::vector<Chunk> chunkList;
    std::size_t chunkSize = 1;
    bool prepReady = false;
    std::int32_t prepBins = 0;
    float prepDirectTotal = 0.0f, prepDiffuseTotal = 0.0f;
    std::shared_ptr<stream_engine::gpu::VulkanCompute::Buffer> urbanSurfaceBuffer, urbanNodeBuffer, urbanStateBuffer, urbanResultBuffer;
    std::size_t urbanPixels = 0;
    std::shared_ptr<stream_engine::gpu::VulkanCompute::Buffer> shared;
    std::size_t lastDeferred = 0;
    std::uint32_t deferAfter = 20;  // 第一遍的迭代门限（STREAM_ENGINE_PIXEL_EB_GPU_DEFER）；只影响速度，不影响结果
    std::size_t pixels = 0, batchLimit = 262144;
    unsigned long calls = 0;
};

PixelEnergyGpu::PixelEnergyGpu() : m_impl(std::make_unique<Implementation>()) {}
PixelEnergyGpu::~PixelEnergyGpu() = default;
const std::string& PixelEnergyGpu::deviceName() const { return m_impl->device.deviceName(); }
void PixelEnergyGpu::allocate(std::size_t count) { m_impl->allocate(count); }
std::size_t PixelEnergyGpu::count() const { return m_impl->pixels; }
std::size_t PixelEnergyGpu::chunks() const { return m_impl->chunkList.size(); }
void PixelEnergyGpu::setMeteoStatic(const std::vector<float>& table, const std::vector<float>& marching) { m_impl->setMeteoStatic(table, marching); }
float* PixelEnergyGpu::meteoFrames(std::size_t floats) { return m_impl->meteoFrames(floats); }
float* PixelEnergyGpu::meteoShared() { return static_cast<float*>(m_impl->meteoSharedBuffer->data()); }
void PixelEnergyGpu::runMeteo() { m_impl->runMeteo(); }
void PixelEnergyGpu::copyMeteoOutputs(std::vector<float>& out) const
{
    out.resize(m_impl->pixels * kMeteoOutputFloats);
    for (const auto& c : m_impl->chunkList) {
        if (m_impl->pixels == 0) break;
        std::memcpy(out.data() + c.begin * kMeteoOutputFloats, c.meteoOut->data(), c.count * sizeof(float) * kMeteoOutputFloats);
    }
}
const float* PixelEnergyGpu::meteoOutput(std::size_t slot) const
{
    const auto& c = m_impl->chunkOf(slot);
    return m_impl->at(c.meteoOut, slot - c.begin, kMeteoOutputFloats);
}
float* PixelEnergyGpu::surface(std::size_t slot)
{
    const auto& c = m_impl->chunkOf(slot);
    return m_impl->at(c.surface, slot - c.begin, kEnergySurfaceFloats);
}
float* PixelEnergyGpu::node(std::size_t slot)
{
    const auto& c = m_impl->chunkOf(slot);
    return m_impl->at(c.node, slot - c.begin, kEnergyNodeFloats);
}
float* PixelEnergyGpu::state(std::size_t slot)
{
    const auto& c = m_impl->chunkOf(slot);
    return m_impl->at(c.state, slot - c.begin, kEnergyStateFloats);
}
const float* PixelEnergyGpu::diagnostic(std::size_t slot) const
{
    const auto& c = m_impl->chunkOf(slot);
    return m_impl->at(c.diagnostic, slot - c.begin, kEnergyDiagFloats);
}
void PixelEnergyGpu::step(double dt, const pxd::PxeIntervals& intervals) { m_impl->step(dt, intervals); }
std::size_t PixelEnergyGpu::deferredPixels() const { return m_impl->lastDeferred; }
void PixelEnergyGpu::allocateUrban(std::size_t count) { m_impl->allocateUrban(count); }
void PixelEnergyGpu::setPrepTables(const std::vector<float>& sun, int bins, double directTotal, double diffuseTotal,
                                   const std::vector<float>& leaf, const std::vector<float>& soil, const std::vector<float>& slots,
                                   const std::vector<float>& nodeTable, const std::vector<float>& shapes)
{
    m_impl->setPrepTables(sun, bins, directTotal, diffuseTotal, leaf, soil, slots, nodeTable, shapes);
}
float* PixelEnergyGpu::prepJob(std::size_t slot)
{
    const auto& c = m_impl->chunkOf(slot);
    return m_impl->at(c.job, slot - c.begin, kPrepJobFloats);
}
void PixelEnergyGpu::prepare() { m_impl->prepare(); }
std::size_t PixelEnergyGpu::urbanCount() const { return m_impl->urbanPixels; }
float* PixelEnergyGpu::urbanSurfaces() { return static_cast<float*>(m_impl->urbanSurfaceBuffer->data()); }
float* PixelEnergyGpu::urbanNodes() { return static_cast<float*>(m_impl->urbanNodeBuffer->data()); }
float* PixelEnergyGpu::urbanStates() { return static_cast<float*>(m_impl->urbanStateBuffer->data()); }
const float* PixelEnergyGpu::urbanResults() const { return static_cast<const float*>(m_impl->urbanResultBuffer->data()); }
void PixelEnergyGpu::stepUrban(std::size_t count) { m_impl->stepUrban(count); }

#else

class PixelEnergyGpu::Implementation {};
PixelEnergyGpu::PixelEnergyGpu() { throw std::runtime_error("STREAM was built without Vulkan"); }
PixelEnergyGpu::~PixelEnergyGpu() = default;
const std::string& PixelEnergyGpu::deviceName() const { throw std::logic_error("Vulkan is unavailable"); }
void PixelEnergyGpu::allocate(std::size_t) { throw std::logic_error("Vulkan is unavailable"); }
std::size_t PixelEnergyGpu::count() const { return 0; }
std::size_t PixelEnergyGpu::chunks() const { return 0; }
void PixelEnergyGpu::setMeteoStatic(const std::vector<float>&, const std::vector<float>&) { throw std::logic_error("Vulkan is unavailable"); }
float* PixelEnergyGpu::meteoFrames(std::size_t) { return nullptr; }
float* PixelEnergyGpu::meteoShared() { return nullptr; }
void PixelEnergyGpu::runMeteo() { throw std::logic_error("Vulkan is unavailable"); }
void PixelEnergyGpu::copyMeteoOutputs(std::vector<float>& out) const { out.clear(); }
const float* PixelEnergyGpu::meteoOutput(std::size_t) const { return nullptr; }
float* PixelEnergyGpu::surface(std::size_t) { return nullptr; }
float* PixelEnergyGpu::node(std::size_t) { return nullptr; }
float* PixelEnergyGpu::state(std::size_t) { return nullptr; }
const float* PixelEnergyGpu::diagnostic(std::size_t) const { return nullptr; }
void PixelEnergyGpu::step(double, const pxd::PxeIntervals&) { throw std::logic_error("Vulkan is unavailable"); }
std::size_t PixelEnergyGpu::deferredPixels() const { return 0; }
void PixelEnergyGpu::allocateUrban(std::size_t) { throw std::logic_error("Vulkan is unavailable"); }
void PixelEnergyGpu::setPrepTables(const std::vector<float>&, int, double, double, const std::vector<float>&, const std::vector<float>&,
                                   const std::vector<float>&, const std::vector<float>&, const std::vector<float>&)
{
    throw std::logic_error("Vulkan is unavailable");
}
float* PixelEnergyGpu::prepJob(std::size_t) { return nullptr; }
void PixelEnergyGpu::prepare() { throw std::logic_error("Vulkan is unavailable"); }
std::size_t PixelEnergyGpu::urbanCount() const { return 0; }
float* PixelEnergyGpu::urbanSurfaces() { return nullptr; }
float* PixelEnergyGpu::urbanNodes() { return nullptr; }
float* PixelEnergyGpu::urbanStates() { return nullptr; }
const float* PixelEnergyGpu::urbanResults() const { return nullptr; }
void PixelEnergyGpu::stepUrban(std::size_t) { throw std::logic_error("Vulkan is unavailable"); }

#endif

}  // namespace stream
