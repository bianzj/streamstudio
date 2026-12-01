#pragma once

#include <array>
#include <cstdint>

namespace histream::raytracing {

// Match random.glsl and sampler_qmc.glsl so a pixel's sample stream is
// independent of both the host thread count and the raster work order.
class PixelSampler {
public:
    PixelSampler(std::uint32_t pixel, std::uint32_t seed, bool sobol)
        : m_pcg(tea(pixel, seed)), m_qmc(tea(pixel ^ 0x5bd1e995U, seed + 0x2545f491U)), m_sobol(sobol) {}

    float uniform() { return static_cast<float>(pcg(m_pcg) >> 9) * (1.0f / 8388608.0f); }
    bool quasiRandom(int depth) const { return m_sobol && depth < 2; }
    void sample(std::uint32_t sample) { m_sample = sample; }

    std::array<float, 2> primary()
    {
        if (m_sobol) return pair(0);
        return m_sample == 0 ? std::array<float, 2>{0.5f, 0.5f} : std::array<float, 2>{uniform(), uniform()};
    }

    std::array<float, 2> scatter(int depth, std::uint32_t channel)
    {
        roundUniform(); // SampleBSDF also draws the reflection/transmission choice.
        const std::array<float, 2> fallback{roundUniform(), roundUniform()};
        return quasiRandom(depth) ? pair(channel + 3U * depth) : fallback;
    }

    float roulette(int depth)
    {
        const float fallback = uniform();
        return quasiRandom(depth) ? pair(3U + 3U * depth)[0] : fallback;
    }

private:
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

    static std::uint32_t pcg(std::uint32_t& state)
    {
        state = state * 747796405U + 2891336453U;
        const std::uint32_t word = ((state >> ((state >> 28U) + 4U)) ^ state) * 277803737U;
        return (word >> 22U) ^ word;
    }

    float roundUniform()
    {
        const auto next = pcg(m_pcg);
        m_pcg = next;
        return static_cast<float>(next) * (1.0f / 4294967296.0f);
    }

    static std::uint32_t reverse(std::uint32_t value)
    {
        value = ((value & 0x55555555U) << 1U) | ((value >> 1U) & 0x55555555U);
        value = ((value & 0x33333333U) << 2U) | ((value >> 2U) & 0x33333333U);
        value = ((value & 0x0f0f0f0fU) << 4U) | ((value >> 4U) & 0x0f0f0f0fU);
        value = ((value & 0x00ff00ffU) << 8U) | ((value >> 8U) & 0x00ff00ffU);
        return (value << 16U) | (value >> 16U);
    }

    static std::uint32_t hash(std::uint32_t value)
    {
        value ^= value >> 16U;
        value *= 0x7feb352dU;
        value ^= value >> 15U;
        value *= 0x846ca68bU;
        return value ^ (value >> 16U);
    }

    static std::uint32_t scramble(std::uint32_t value, std::uint32_t seed)
    {
        value = reverse(value) + seed;
        value ^= value * 0x6c50b47cU;
        value ^= value * 0xb82f1e52U;
        value ^= value * 0xc7afe638U;
        value ^= value * 0x8d22f6e6U;
        return reverse(value);
    }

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
