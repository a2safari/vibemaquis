#pragma once

#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <functional>
#include <span>

namespace vibemaquis::dmrg_detail {

// The roots a refinement has finished so far, in root order, for a caller that saves results
// before the run ends.
struct RefinedRoots {
    const InputSummary& input;
    std::span<const RootResult> roots;           // energies and status; their `wf` is not set yet
    std::function<WF(std::size_t)> wavefunction; // a copy of root i's state
};
using RefinedRootsCommit = std::function<void(const RefinedRoots&)>;

} // namespace vibemaquis::dmrg_detail
