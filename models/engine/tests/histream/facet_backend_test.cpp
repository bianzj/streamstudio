#include "../../shared/physics/facet_backend.h"
#include "../../shared/shader/histream/facet_thermal_shared.h"

#include <iostream>
#include <stdexcept>
#include <string>

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

int main()
{
    using namespace histream::facet;
    try {
        std::string calls;
        const auto cpu = [&] { calls += "cpu"; return 1; };
        const auto gpu = [&] { calls += "gpu"; return 2; };
        const auto failGpu = [&]() -> int { calls += "gpu"; throw std::runtime_error("missing device"); };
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
        bool failed = false;
        try {
            runBackend(Backend::Gpu, cpu, failGpu, fallback);
        } catch (const std::runtime_error&) {
            failed = true;
        }
        require(failed && calls == "gpu", "explicit GPU failure fell back to CPU");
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
