// Production schedules shared by the three spatial discretisations. Callbacks
// own their physical arrays and solver policy; the schedule owns ordering.
#pragma once

#include <cstddef>
#include <type_traits>

namespace physical_flow {

namespace detail {
// A stage can fail explicitly or throw. Never interpret an integer return
// code, iteration count or convergence metric as permission to commit state.
template<class Stage>
inline bool run(Stage& stage)
{
    using Result = decltype(stage());
    if constexpr (std::is_void_v<Result>) {
        stage();
        return true;
    } else {
        static_assert(std::is_same_v<Result, bool>, "physical stage must return void or bool");
        return stage();
    }
}
} // namespace detail

// RT carries prescribed thermal states. A cached illumination/transport result
// may serve more than one direction; observation never precedes transport.
template<class Prepare, class Transport, class Observe>
inline bool runTransfer(Prepare&& prepare, Transport&& transport, Observe&& observe)
{
    return detail::run(prepare) && detail::run(transport) && detail::run(observe);
}

// EB: prepare node shortwave (including PAR), couple longwave, exchange and
// storage, then publish the accepted state once. A solver may explicitly
// accept a retained state; lack of convergence alone is not a stage error.
template<class Shortwave, class Solve, class Commit>
inline bool runEnergyStep(Shortwave&& shortwave, Solve&& solve, Commit&& commit)
{
    return detail::run(shortwave) && detail::run(solve) && detail::run(commit);
}

// The final evaluation reads the last accepted temperature without taking
// another step, including on budget exhaustion. It does not advance history.
template<class Iterate, class Finalize>
inline bool couple(int limit, Iterate&& iterate, Finalize&& finalize)
{
    bool closed = false;
    for (int i = 0; i < limit; ++i) {
        if (iterate(i)) {
            closed = true;
            break;
        }
    }
    finalize();
    return closed;
}

// Half-open interval supports warm-up, checkpoint restart and cancellation.
template<class Node>
inline bool forEnergyNodes(int first, int end, Node&& advance)
{
    for (int i = first; i < end; ++i) {
        if (!advance(i)) return false;
    }
    return true;
}

template<class Band>
inline void forBands(std::size_t count, Band&& transfer)
{
    for (std::size_t i = 0; i < count; ++i) transfer(i);
}

} // namespace physical_flow
