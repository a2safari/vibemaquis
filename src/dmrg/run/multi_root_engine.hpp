#pragma once

#include "dmrg/support/errors.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vibemaquis {
class PlannedBackend;
class LocalAlgebra;
class MpsTensor;
} // namespace vibemaquis

namespace vibemaquis::dmrg_detail {

class RootSetControl;
struct ScalarPhaseTiming;

[[nodiscard]] constexpr std::uint64_t root_seed(std::uint64_t base, std::uint64_t root) noexcept {
    if (root == 0U)
        return base;
    constexpr std::uint64_t domain = UINT64_C(0x4558434954454431);
    constexpr std::uint64_t gamma = UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t value = (base ^ domain) + root * gamma;
    value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31U);
}

[[nodiscard]] bool normalized_gram_has_full_rank(std::span<const double> gram, std::size_t nroots);
void validate_final_normalized_gram(PlannedBackend&, std::span<const StateCapture>,
                                    std::span<const LocalAlgebra>);

class Su2PreparedDMRG;
struct RunContext;
void solve_sequential(const Su2PreparedDMRG&, const DMRGOpts&, RootSetControl&, RunContext,
                      DMRGResult&);
// `references`: states every root stays orthogonal to (projected out of each local solve), for a
// refinement group above earlier groups; the stability check is then off.
void solve_state_avg(const Su2PreparedDMRG&, const DMRGOpts&, RootSetControl&, RunContext,
                     DMRGResult&, bool warmup = false,
                     std::optional<std::size_t> initial_bond_dim = {},
                     std::span<const std::span<const MpsTensor>> references = {});
// Refinement of a state-averaged checkpoint (DMRGOpts::refinement): the checkpoint is the run
// context's initial checkpoint.
void solve_refinement(const Su2PreparedDMRG&, const DMRGOpts&, RootSetControl&, const RunContext&,
                      DMRGResult&);
} // namespace vibemaquis::dmrg_detail
