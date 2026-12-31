// 与光追着色器对应的逐像元采样器：独立维护 PCG 状态及按样本编号访问的置乱 Sobol 序列。

#pragma once

#include <array>
#include <cstdint>

namespace histream::raytracing {

// Match random.glsl and sampler_qmc.glsl so a pixel's sample stream is
// independent of both the host thread count and the raster work order.
class PixelSampler {
public:
    // 从像元编号和工程种子派生两路不同的随机状态，不依赖线程调度顺序。
    PixelSampler(std::uint32_t pixel, std::uint32_t seed, bool sobol)
        : m_pcg(tea(pixel, seed)), m_qmc(tea(pixel ^ 0x5bd1e995U, seed + 0x2545f491U)), m_sobol(sobol) {}

    // 取 PCG 的高 23 位映射到 [0, 1)，不会采到右端点。
    float uniform() { return static_cast<float>(pcg(m_pcg) >> 9) * (1.0f / 8388608.0f); }
    // 启用 Sobol 时仅前两个散射顶点用低差异点对，深层路径仍走 PCG。
    bool quasiRandom(int depth) const { return m_sobol && depth < 2; }
    // 设置当前样本序号，切换 Sobol 点而不重置 PCG 流。
    void sample(std::uint32_t sample) { m_sample = sample; }

    // 返回像元内的二维相机抖动；传统采样的首条射线穿过像元中心。
    std::array<float, 2> primary()
    {
        if (m_sobol) return pair(0);
        return m_sample == 0 ? std::array<float, 2>{0.5f, 0.5f} : std::array<float, 2>{uniform(), uniform()};
    }

    // 为天空或散射方向取二维样本，同时保留传统反射与透射选择消耗的随机数。
    std::array<float, 2> scatter(int depth, std::uint32_t channel)
    {
        roundUniform(); // SampleBSDF also draws the reflection/transmission choice.
        const std::array<float, 2> fallback{roundUniform(), roundUniform()};
        return quasiRandom(depth) ? pair(channel + 3U * depth) : fallback;
    }

    // 始终推进 PCG，再按深度选择低差异点或备用均匀数作为轮盘赌样本。
    float roulette(int depth)
    {
        const float fallback = uniform();
        return quasiRandom(depth) ? pair(3U + 3U * depth)[0] : fallback;
    }

private:
    // 通过 16 轮 TEA 混合像元编号和种子，生成采样器的初态。
    static std::uint32_t tea(std::uint32_t a, std::uint32_t b)
    {
        std::uint32_t sum = 0;
        for (int i = 0; i < 16; ++i) {
            sum += 0x9e3779b9U;
            a += ((b << 4) + 0xa341316cU) ^ (b + sum) ^ ((b >> 5) + 0xc8013ea4U);
            b += ((a << 4) + 0xad90777dU) ^ (a + sum) ^ ((a >> 5) + 0x7e95761eU);
        }
        return a;
    }

    // 推进一步整数状态，置换后返回 32 位样本。
    static std::uint32_t pcg(std::uint32_t& state)
    {
        state = state * 747796405U + 2891336453U;
        const std::uint32_t word = ((state >> ((state >> 28U) + 4U)) ^ state) * 277803737U;
        return (word >> 22U) ^ word;
    }

    // 将置换输出写回状态并转换为浮点样本，与散射路径的随机数推进顺序一致。
    float roundUniform()
    {
        const auto next = pcg(m_pcg);
        m_pcg = next;
        return static_cast<float>(next) * (1.0f / 4294967296.0f);
    }

    // 逐级交换位组，反转 32 位顺序供 Sobol 和嵌套置乱使用。
    static std::uint32_t reverse(std::uint32_t value)
    {
        value = ((value & 0x55555555U) << 1U) | ((value >> 1U) & 0x55555555U);
        value = ((value & 0x33333333U) << 2U) | ((value >> 2U) & 0x33333333U);
        value = ((value & 0x0f0f0f0fU) << 4U) | ((value >> 4U) & 0x0f0f0f0fU);
        value = ((value & 0x00ff00ffU) << 8U) | ((value >> 8U) & 0x00ff00ffU);
        return (value << 16U) | (value >> 16U);
    }

    // 混合点对编号与像元种子，分离不同采样维度的置乱序列。
    static std::uint32_t hash(std::uint32_t value)
    {
        value ^= value >> 16U;
        value *= 0x7feb352dU;
        value ^= value >> 15U;
        value *= 0x846ca68bU;
        return value ^ (value >> 16U);
    }

    // 在反转位序上执行带种子的置乱，再恢复原位序。
    static std::uint32_t scramble(std::uint32_t value, std::uint32_t seed)
    {
        value = reverse(value) + seed;
        value ^= value * 0x6c50b47cU;
        value ^= value * 0xb82f1e52U;
        value ^= value * 0xc7afe638U;
        value ^= value * 0x8d22f6e6U;
        return reverse(value);
    }

    // 根据点对编号与当前样本序号生成独立置乱的二维 Sobol 点。
    std::array<float, 2> pair(std::uint32_t id) const
    {
        const std::uint32_t seed = hash(m_qmc ^ (id * 0x9e3779b9U + 0x7f4a7c15U));
        const std::uint32_t index = scramble(m_sample, seed);
        std::uint32_t y = 0, direction = 1U << 31U;
        for (auto i = index; i != 0; i >>= 1U) {
            if (i & 1U) y ^= direction;
            direction ^= direction >> 1U;
        }
        constexpr float unit = 1.0f / 16777216.0f;
        return {static_cast<float>(scramble(reverse(index), hash(seed ^ 0x68bc21ebU)) >> 8U) * unit,
                static_cast<float>(scramble(y, hash(seed ^ 0x02e5be93U)) >> 8U) * unit};
    }

    std::uint32_t m_pcg;
    std::uint32_t m_qmc;
    std::uint32_t m_sample = 0;
    bool m_sobol;
};

} // namespace histream::raytracing
