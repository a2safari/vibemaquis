#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/roots/root_publication.hpp"
#include "dmrg/roots/root_set_control.hpp"
#include "dmrg/run/checkpoint_session.hpp"
#include "dmrg/run/multi_root_engine.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/run/su2_sweep_driver.hpp"
#include "dmrg/runtime/progress_event.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/support/weights.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis {
namespace {

using dmrg_detail::RestartState;
using dmrg_detail::StateCapture;
using dmrg_detail::Su2RetainedState;
using dmrg_detail::ValidationError;

// The sequential method's acceptance of an orthogonal root.
constexpr double overlap_tolerance = 1.0e-8;
// Publication's root order: a refined root may end below an earlier one (a warning tells), so
// the order is not a publication gate.
constexpr double unordered = std::numeric_limits<double>::max();

const Su2RetainedState& retained(const StateCapture& capture) {
    return std::get<Su2RetainedState>(capture.state);
}

// The checkpoint's common sites with root `root`'s centre.
std::vector<MpsTensor> checkpoint_sites(const RestartState& stored, std::size_t root) {
    const auto& roots = *stored.roots;
    const auto& common = retained(stored.capture).sites;
    std::vector<MpsTensor> sites;
    sites.reserve(common.size());
    for (std::size_t site = 0U; site < common.size(); ++site)
        sites.push_back(site == roots.center_site ? roots.centers[root].clone()
                                                  : common[site].clone());
    return sites;
}

// Moves a single root's centre to site 0 (`at_last` false) or to the last site, leaving every
// other site an isometry: where a sweep starting in that direction expects it.
void move_center(std::vector<MpsTensor>& sites, bool at_last) {
    if (at_last) {
        for (std::size_t site = 0U; site + 1U < sites.size(); ++site) {
            auto gauge = sites[site].left_normalize();
            sites[site + 1U].absorb_left_gauge(gauge);
        }
        return;
    }
    for (std::size_t site = sites.size(); site-- > 1U;) {
        auto gauge = sites[site].right_normalize();
        sites[site - 1U].absorb_right_gauge(gauge);
    }
}

// A copy of a single root with the fewest bond multiplets that hold it, its centre at the end
// `at_last` names. A root of a state-averaged group keeps that group's bonds, up to the number
// of roots times wider near the ends than a single root needs. Two lossless SVD passes, toward
// the other end and back, leave each bond its Schmidt rank (the second pass splits pairs between
// orthonormal sides), which a sequential checkpoint's bond bounds admit.
std::vector<MpsTensor> minimal_single_root(std::span<const MpsTensor> stored, bool at_last) {
    std::vector<MpsTensor> sites;
    sites.reserve(stored.size());
    for (const auto& site : stored)
        sites.push_back(site.clone());
    const auto lossless = [](const MpsTensor& left) {
        return TruncationLimits{.maximum = reduced_bond_dimension(left.right_index()),
                                .discarded_weight_cutoff =
                                    std::numeric_limits<double>::denorm_min()};
    };
    const auto rightward = [&] {
        for (std::size_t bond = 0U; bond + 1U < sites.size(); ++bond) {
            auto split =
                TwoSiteTensor(sites[bond], sites[bond + 1U]).split_l2r(lossless(sites[bond]));
            sites[bond] = std::move(split.left);
            sites[bond + 1U] = std::move(split.right);
        }
    };
    const auto leftward = [&] {
        for (std::size_t bond = sites.size() - 1U; bond-- > 0U;) {
            auto split =
                TwoSiteTensor(sites[bond], sites[bond + 1U]).split_r2l(lossless(sites[bond]));
            sites[bond] = std::move(split.left);
            sites[bond + 1U] = std::move(split.right);
        }
    };
    if (at_last) {
        leftward();
        rightward();
    } else {
        rightward();
        leftward();
    }
    return sites;
}

// One root of the checkpoint as a single-root start: the centre at site 0, where the first
// sweep (left to right) begins, normalized.
StateCapture single_root_start(const RestartState& stored, std::size_t root, const DMRGOpts& opts) {
    const auto& common = retained(stored.capture);
    auto sites = checkpoint_sites(stored, root);
    move_center(sites, false);
    const double norm = sites.front().norm();
    if (!std::isfinite(norm) || !(norm > 0.0))
        throw ValidationError("state-averaged checkpoint root has an invalid norm: root " +
                              vm::base::text(root) + " norm " + vm::base::text(norm) + ": " +
                              opts.init_chkp);
    sites.front().scale(1.0 / norm);
    StateCapture capture;
    capture.metadata =
        dmrg_detail::make_wavefunction_metadata(Sym::su2, opts.orbital_order, common.irreps, 1.0);
    capture.state = Su2RetainedState{std::move(sites), common.irreps, common.target};
    return capture;
}

// Roots first to last of the checkpoint as a state-averaged start: the common sites, those
// roots' centres where the checkpoint keeps them, and the checkpoint's sweep direction.
RestartState group_start(const RestartState& stored, std::size_t first, std::size_t last) {
    const auto& roots = *stored.roots;
    const auto& common = retained(stored.capture);
    RestartState out;
    out.kind = RestartKind::started;
    out.next_sweep = 0U;
    out.sweep_origin = stored.sweep_origin;
    out.previous_energy = roots.energies[first];
    out.capture.metadata = stored.capture.metadata;
    out.capture.state =
        Su2RetainedState{checkpoint_sites(stored, first), common.irreps, common.target};
    auto& group = out.roots.emplace();
    group.center_site = roots.center_site;
    for (std::size_t root = first; root <= last; ++root) {
        group.centers.push_back(roots.centers[root].clone());
        group.energies.push_back(roots.energies[root]);
    }
    return out;
}

// A published root's state, owned anew.
StateCapture owned_capture(const WF& wavefunction) {
    const auto snapshot = detail::WFAccess::snapshot(wavefunction);
    const auto& state = std::get<Su2RetainedState>(snapshot.state());
    StateCapture capture;
    capture.metadata = snapshot.metadata();
    std::vector<MpsTensor> sites;
    sites.reserve(state.sites.size());
    for (const auto& site : state.sites)
        sites.push_back(site.clone());
    capture.state = Su2RetainedState{std::move(sites), state.irreps, state.target};
    return capture;
}

// The refined roots as a finished sequential run's checkpoint: every root but the last accepted,
// the last one active and complete. It is read like one (load_wf, dmrg.init.chkp_root).
void write_refined_checkpoint(dmrg_detail::ChkpRuntime& runtime,
                              const dmrg_detail::Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                              DMRGResult& output, std::span<const StateCapture> accepted) {
    const bool writes = runtime.options != nullptr && runtime.options->output;
    if (!writes && !runtime.result_commit)
        return;
    auto sequential = opts;
    sequential.refinement.clear();
    sequential.excited_method = MultiRootMethod::sequential;
    sequential.weights.clear();
    sequential.init_method = InitMethod::random; // the session reads no checkpoint
    sequential.init_chkp.clear();
    dmrg_detail::begin_chkp_session(runtime, sequential, prepared.integral_identity(),
                                    prepared.irreps(), prepared.target(), nullptr,
                                    {.method = dmrg_detail::CheckpointMethod::sequential,
                                     .nroots = accepted.size(),
                                     .weights = {}});
    runtime.record.input = output.input;
    runtime.record.restart = RestartKind::started;
    const auto last = accepted.size() - 1U;
    auto& section = *runtime.roots;
    // The section views the earlier roots: their compact copies live until the write is done.
    std::vector<std::vector<MpsTensor>> earlier;
    earlier.reserve(last);
    for (std::size_t root = 0U; root < last; ++root) {
        earlier.push_back(minimal_single_root(retained(accepted[root]).sites, false));
        section.accepted.emplace_back(earlier.back());
        section.accepted_norms.push_back(accepted[root].metadata.norm_squared);
        section.accepted_energies.push_back(*output.roots[root].energy);
        section.accepted_converged.push_back(succeeded(output.roots[root].status) ? 1U : 0U);
    }
    section.active_root = last;
    section.objective_ever_converged = succeeded(output.roots[last].status);
    dmrg_detail::record_sweep(runtime, output.roots);
    if (writes) {
        const auto& root = output.roots[last];
        const auto& state = retained(accepted[last]);
        const auto sweeps = std::clamp<std::size_t>(root.sweeps.size(), 1U,
                                                    std::max<std::size_t>(opts.max_sweeps, 1U));
        // A continuation's next sweep runs in the direction its index gives and starts from the
        // centre at that end; the solvers publish their roots in either gauge.
        const auto sites = minimal_single_root(state.sites, !dmrg_detail::sweep_rightward(sweeps));
        dmrg_detail::write_chkp(runtime, *runtime.identity, accepted[last].metadata, sites,
                                state.irreps, state.target, sweeps, *root.energy, std::nullopt,
                                succeeded(root.status));
    }
    dmrg_detail::commit_sweep_result(runtime);
    section.accepted.clear(); // no view outlives `earlier`
}

} // namespace

void dmrg_detail::solve_refinement(const Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                                   RootSetControl& root_control, const RunContext& context,
                                   DMRGResult& output) {
    const auto nroots = opts.nroots;
    const auto* stored = context.initial_checkpoint;
    if (stored == nullptr || !stored->roots || stored->roots->centers.size() != nroots ||
        stored->roots->energies.size() != nroots)
        throw ValidationError("dmrg.roots.refinement requires a state-averaged checkpoint of " +
                              vm::base::text(nroots) + " roots: " + opts.init_chkp);
    // Every group's weights are the run's, renormalized over the group.
    const auto weights = output.weights.empty()
                             ? normalize_weights({}, nroots, WeightSupport::positive)
                             : output.weights;
    output.excited_method = MultiRootMethod::sequential;
    output.weights.clear();
    output.restart = RestartKind::started;
    output.roots.clear();
    output.roots.reserve(nroots);
    std::vector<StateCapture> accepted;
    accepted.reserve(nroots);
    std::vector<double> norms;
    norms.reserve(nroots);
    const auto fail = [&](Status status, const std::string& message) {
        output.status = status;
        output.message = message;
    };

    for (std::size_t g = 0U; g < opts.refinement.size(); ++g) {
        const auto [first, last] = opts.refinement[g];
        const auto size = last - first + 1U;
        std::vector<std::span<const MpsTensor>> references;
        references.reserve(accepted.size());
        for (const auto& capture : accepted)
            references.emplace_back(retained(capture).sites);
        // Each group keeps its own (unwritten) checkpoint session.
        ChkpRuntime runtime;
        auto execution = context;
        execution.chkp = &runtime;
        execution.initial_checkpoint = nullptr;
        execution.initial_state = nullptr;
        execution.state_capture = nullptr;
        execution.seed = root_seed(context.seed, first);
        auto sub = opts;
        sub.refinement.clear();
        sub.nroots = size;
        std::vector<RootResult> results;
        std::vector<StateCapture> captures;

        if (size == 1U) {
            sub.excited_method = MultiRootMethod::sequential;
            sub.weights.clear();
            sub.init_method = InitMethod::random;
            sub.init_chkp.clear();
            auto start = single_root_start(*stored, first, opts);
            execution.initial_state = &start;
            root_control.emit(progress_root_transition(ProgressStage::root_begin, first));
            StateCapture capture;
            RootResult result;
            if (accepted.empty()) {
                DMRGResult single;
                single.input = output.input;
                single.roots.emplace_back();
                execution.state_capture = &capture;
                run_su2_ground_root(prepared, sub, root_control, single, execution);
                result = std::move(single.roots.front());
                result.objective_kind = RootObjective::physical;
            } else {
                // No order gate: the root's order is reported after the refinement.
                auto solved = run_su2_orthogonal_root(
                    prepared, sub, references, norms, first, overlap_tolerance, 0.0,
                    -std::numeric_limits<double>::infinity(), root_control, execution, result);
                if (published(result.status)) {
                    capture.metadata = make_wavefunction_metadata(
                        Sym::su2, opts.orbital_order, prepared.irreps(), solved.norm_squared);
                    capture.state = Su2RetainedState{
                        std::move(solved.state),
                        std::vector<PG>(prepared.irreps().begin(), prepared.irreps().end()),
                        prepared.target()};
                }
            }
            result.root_index = first;
            const bool ok = published(result.status);
            if (ok)
                root_control.emit(progress_root_transition(ProgressStage::root_accepted, first));
            results.push_back(std::move(result));
            if (ok)
                captures.push_back(std::move(capture));
        } else {
            sub.excited_method = MultiRootMethod::state_avg;
            sub.weights.assign(weights.begin() + static_cast<std::ptrdiff_t>(first),
                               weights.begin() + static_cast<std::ptrdiff_t>(last + 1U));
            auto start = group_start(*stored, first, last);
            execution.initial_checkpoint = &start;
            DMRGResult group;
            group.input = output.input;
            group.excited_method = MultiRootMethod::state_avg;
            group.weights = normalize_weights(sub.weights, size, WeightSupport::positive);
            // Progress: the group's events belong to its first root.
            root_control.emit(progress_root_transition(ProgressStage::root_begin, first));
            solve_state_avg(prepared, sub, root_control, execution, group, false, std::nullopt,
                            references);
            if (published(group.status))
                for (std::size_t root = first; root <= last; ++root)
                    root_control.emit(progress_root_transition(ProgressStage::root_accepted, root));
            for (std::size_t i = 0U; i < group.roots.size(); ++i) {
                auto& result = group.roots[i];
                result.root_index = first + i;
                if (published(group.status) && result.wf)
                    captures.push_back(owned_capture(*result.wf));
                result.wf.reset();
                results.push_back(std::move(result));
            }
            if (!published(group.status)) {
                for (auto& result : results) {
                    result.status = group.status;
                    result.message = group.message;
                }
            }
        }

        for (auto& result : results) {
            result.refinement_group = g;
            result.state_avg_energy = stored->roots->energies[result.root_index];
            output.roots.push_back(std::move(result));
        }
        if (captures.size() != size) {
            const auto& failed = output.roots.back();
            fail(failed.status, "refinement group " + vm::base::text(g) + " (roots " +
                                    vm::base::text(first) + " to " + vm::base::text(last) +
                                    "): " + failed.message);
            return;
        }
        for (auto& capture : captures) {
            norms.push_back(capture.metadata.norm_squared);
            accepted.push_back(std::move(capture));
        }
    }

    OperationRegion publication_region(OperationPhase::publication);
    root_control.emit(progress_final_gram_begin());
    {
        OperationRegion validation_region(OperationPhase::final_validation);
        validate_final_normalized_gram(context.engine->get(), accepted, prepared.algebra());
    }
    root_control.emit(FinalGramCompleteProgress{});
    write_refined_checkpoint(*context.chkp, prepared, opts, output, accepted);
    detail::RootPublication::publish(output, std::move(accepted), unordered);
}

} // namespace vibemaquis
