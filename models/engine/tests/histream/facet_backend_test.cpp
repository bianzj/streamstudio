// Test Facet backend dispatch without device initialization, plus the shared radiative-response formula.
#include "../../shared/physics/facet_backend.h"
#include "../../shared/shader/histream/facet_thermal_shared.h"

#include <iostream>
#include <stdexcept>
#include <string>

// Throw on the first violated invariant so the test reports the original diagnostic.
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

// Compare the exact callback order and distinguish device failures from physical audit failures.
int main()
{
    using namespace histream::facet;
    try {
        std::string calls;
        // Record a successful CPU dispatch with a distinct return code.
        const auto cpu = [&] { calls += "cpu"; return 1; };
        // Record GPU success to detect unnecessary CPU fallback.
        const auto gpu = [&] { calls += "gpu"; return 2; };
        // Simulate device initialization failure after recording the GPU attempt.
        const auto failGpu = [&]() -> int { calls += "gpu"; throw std::runtime_error("missing device"); };
        // Check the original diagnostic and mark the transition between the two attempts.
        const auto fallback = [&](const std::exception& error) {
            require(std::string(error.what()) == "missing device", "fallback diagnostic changed");
            calls += ":";
        };
        require(runBackend(Backend::Cpu, cpu, failGpu, fallback) == 1 && calls == "cpu", "CPU attempted device initialization");
        calls.clear();
        require(runBackend(Backend::Auto, cpu, gpu, fallback) == 2 && calls == "gpu", "auto skipped an available GPU");
        calls.clear();
        require(runBackend(Backend::Auto, cpu, failGpu, fallback) == 1 && calls == "gpu:cpu", "auto did not retry on CPU");
        calls.clear();
        require(runBackend(Backend::Gpu, cpu, failGpu, fallback) == 1 && calls == "gpu:cpu", "explicit GPU did not retry on CPU");
        calls.clear();
        // Make the fallback fail as well; its error must reach the caller without a retry.
        const auto failCpu = [&]() -> int { calls += "cpu"; throw std::runtime_error("CPU failed"); };
        try {
            runBackend(Backend::Gpu, failCpu, failGpu, fallback);
            require(false, "CPU failure swallowed");
        } catch (const std::runtime_error& error) {
            require(std::string(error.what()) == "CPU failed" && calls == "gpu:cpu", "retried or masked CPU failure");
        }
        calls.clear();
        try {
            runBackend(Backend::Auto, cpu, []() -> int { throw AuditMismatch("spectral audit"); }, fallback);
            require(false, "audit mismatch swallowed");
        } catch (const AuditMismatch&) {
            require(calls.empty(), "audit mismatch treated as device failure");
        }
        for (const float temperature : {225.0f, 300.0f, 365.0f}) {
            require(facetphysics::facetRadiativeResponse(2.0f, 0.962f, temperature) ==
                2.0f * 0.962f * 5.670374419e-8f * std::pow(temperature, 3.0f),
                "shared Facet radiative response changed the CPU arithmetic");
        }
        std::cout << "Facet backend and radiative response checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
