#pragma once

#include "dmrg/run/refined_roots.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vibemaquis {
namespace dmrg_detail {
struct ParsedInput;
} // namespace dmrg_detail
} // namespace vibemaquis

namespace vibemaquis::detail {

class DMRGFrontendAccess {
public:
    using PreparedInput = std::shared_ptr<const dmrg_detail::ParsedInput>;

    static void set_prepared_input(DMRGOpts& opts, PreparedInput input) noexcept;
    [[nodiscard]] static const PreparedInput& prepared_input(const DMRGOpts& opts) noexcept;
    static void attach_fcidump_input(DMRGOpts& opts, dmrg_detail::ParsedInput&& input);
    static void attach_direct_input(DMRGOpts& opts, dmrg_detail::ParsedInput&& input);
    // Energy of a state from its G1 and G2 and the integrals `opts` carries (its prepared input).
    [[nodiscard]] static double rdm_energy(const DMRGOpts& opts, std::span<const double> rdm1,
                                           std::span<const double> rdm2);
    static void validate_common_controls(const DMRGOpts& opts);
    // Two stages of the same run, so direct bindings validate before converting integrals.
    [[nodiscard]] static bool validate_controls(const DMRGOpts&, DMRGResult&) noexcept;
    [[nodiscard]] static DMRGResult run_validated(const DMRGOpts&, DMRGResult) noexcept;
    static void set_ci_deas_pilot(DMRGOpts& opts, std::vector<double> entropies, double seconds) {
        opts.ci_deas_entropies_ = std::move(entropies);
        opts.ci_deas_pilot_seconds_ = seconds;
    }
    static std::span<const double> ci_deas_entropies(const DMRGOpts& opts) {
        return opts.ci_deas_entropies_;
    }
    static double ci_deas_pilot_seconds(const DMRGOpts& opts) {
        return opts.ci_deas_pilot_seconds_;
    }
    // `refined_commit` is called after each group of a refinement, on every rank.
    [[nodiscard]] static DMRGResult
    run(const DMRGOpts& opts, dmrg_detail::ScalarPhaseTiming* phase_timing,
        const std::function<void(std::string_view)>& result_commit = {},
        std::string_view result_configuration = {},
        const dmrg_detail::RefinedRootsCommit& refined_commit = {}) noexcept;
    [[nodiscard]] static WF load_wf(std::string_view path, std::optional<std::size_t> root);
    // The Fiedler order of the roots' mutual information, averaged with weights (equal when
    // empty). Each root is measured on `execution`, as the run. `root_orders` receives each
    // root's own Fiedler order, `entropies` the averaged one-orbital entropies.
    [[nodiscard]] static std::vector<std::size_t>
    fiedler_order(const DMRGResult& result, std::span<const double> weights,
                  const Execution& execution,
                  std::vector<std::vector<std::size_t>>* root_orders = nullptr,
                  std::vector<double>* entropies = nullptr);
};

} // namespace vibemaquis::detail
