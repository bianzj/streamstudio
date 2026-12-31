// CPU scheduler regression: coverage, cooperative cancellation and bounded OpenMP parallelism.
#include "../../shared/compute/cpu_executor.h"
#include "native_threads.h"

#include <omp.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Use local callbacks and counters rather than scheduling a physical simulation.
namespace {

// Throw on the first violated invariant so the test reports the original diagnostic.
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

// Require exactly one visit per item, even with a short final chunk, huge ranges or no work.
void testRanges()
{
    std::array<std::atomic<int>, 19> visits{};
    for (auto& visit : visits) visit.store(0);
    const bool done = histream::cpu::parallelRanges(visits.size(), 4, 3,
        [&](std::size_t begin, std::size_t end) {
            require(omp_get_num_threads() <= 3, "thread budget exceeded");
            require(begin % 4 == 0 && end > begin && end - begin <= 4 && end <= visits.size(), "invalid range");
            for (std::size_t index = begin; index < end; ++index) ++visits[index];
        });
    require(done, "full traversal did not complete");
    for (const auto& visit : visits) require(visit == 1, "range missing or repeated");

    const auto limit = std::numeric_limits<std::size_t>::max();
    std::vector<std::array<std::size_t, 2>> ranges;
    require(histream::cpu::parallelRanges(limit, limit - 2, 1, [&](auto begin, auto end) {
        ranges.push_back({begin, end});
    }), "large ranges did not complete");
    require(ranges == std::vector<std::array<std::size_t, 2>>{{0, limit - 2}, {limit - 2, limit}}, "large range overflowed");
    require(histream::cpu::parallelRanges(0, 4, 1, [](auto, auto) {
        throw std::runtime_error("empty traversal called its callback");
    }), "empty traversal did not complete");
}

// Verify that cancellation skips remaining chunks and worker exceptions reach the caller.
void testCancellationAndExceptions()
{
    std::atomic<bool> cancelled{false};
    int visits = 0;
    const bool completed = histream::cpu::parallelRanges(10, 0, 1, [&](auto begin, auto end) {
        require(end - begin == 1, "zero grain did not become one");
        ++visits;
        cancelled.store(true);
    }, &cancelled);
    require(!completed && visits == 1, "cancellation did not skip subsequent chunks");
    require(!histream::cpu::parallelRanges(10, 1, 2, [](auto, auto) {
        throw std::runtime_error("pre-cancelled traversal called its callback");
    }, &cancelled), "pre-cancelled traversal was reported as complete");

    cancelled.store(false);
    std::atomic<int> parallelVisits{0};
    require(!histream::cpu::parallelRanges(128, 1, 3, [&](auto, auto) {
        ++parallelVisits;
        cancelled.store(true);
    }, &cancelled), "cancelled parallel traversal was reported as complete");
    require(parallelVisits > 0 && parallelVisits < 128, "parallel cancellation did not stop any chunks");

    // The virtual range is intentionally too large for a scheduler that continues
    // assigning chunks after cancellation or the first exception.
    const auto huge = (std::numeric_limits<std::size_t>::max)() / 8;
    cancelled.store(false);
    require(!histream::cpu::parallelRanges(huge, 1, 1, [&](auto, auto) {
        cancelled.store(true);
    }, &cancelled), "large cancelled traversal was reported as complete");

    try {
        histream::cpu::parallelRanges(huge, 1, 1, [](auto, auto) { throw std::logic_error("chunk failed"); });
        throw std::runtime_error("chunk exception swallowed");
    } catch (const std::logic_error& error) {
        require(std::string(error.what()) == "chunk failed", "wrong exception rethrown");
    }
}

// Exercise the thread limit independently of range partitioning.
void testThreadBudget()
{
    require(stream_engine::parseThreadCount("32") == 32, "valid thread count rejected");
    for (const auto* value : {"", "-1", "0", "4.5", "2xyz", "2147483648"})
        require(!stream_engine::parseThreadCount(value), "invalid thread count accepted");
    require(stream_engine::boundThreadCount(9, 4) == 4, "thread count did not respect logical processor limit");
    require(stream_engine::boundThreadCount(9, 0) == 1, "unknown processor count did not fall back to one");
    histream::cpu::applyThreadCount(2);
    require(omp_get_max_threads() == 2, "thread budget was not applied to the OpenMP runtime");
}

} // namespace

// Run the scheduler checks and report failures to the invoking test process.
int main()
{
    try {
        testRanges();
        testCancellationAndExceptions();
        testThreadBudget();
        std::cout << "CPU executor checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
