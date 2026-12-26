#include "frontend/run.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "dmrg/api/application.hpp"
#include "dmrg/api/timing.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/tensor/csf_mps.hpp"
#include "execution/communicator.hpp"
#include "execution/task_executor.hpp"
#include "frontend/configuration.hpp"
#include "frontend/human_progress.hpp"
#include "frontend/multi_root_progress.hpp"
#include "frontend/output.hpp"
#include "frontend/resolved_json.hpp"
#include "io/checkpoint.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <utility>
#include <variant>
#include <vector>

namespace vm::frontend {
namespace {

class ExecutionStateRestore {
public:
    explicit ExecutionStateRestore(vibemaquis::DMRGOpts& opts)
        : opts_(opts), original_callback_(std::move(opts.progress_callback)) {}
    ExecutionStateRestore(const ExecutionStateRestore&) = delete;
    ExecutionStateRestore& operator=(const ExecutionStateRestore&) = delete;
    ~ExecutionStateRestore() { opts_.progress_callback = std::move(original_callback_); }

private:
    vibemaquis::DMRGOpts& opts_;
    vibemaquis::ProgressCallback original_callback_;
};

const vibemaquis::WF& retained_wf(const vibemaquis::DMRGResult& result, std::size_t index) {
    const auto& root = result.roots.at(index);
    if (!root.energy || !root.wf)
        throw std::runtime_error(
            "root " + vm::base::text(index) + " has no retained wavefunction (energy " +
            std::string(root.energy ? "present" : "missing") + ", wavefunction " +
            std::string(root.wf ? "present" : "missing") + ")");
    return *root.wf;
}

using vibemaquis::dmrg_detail::MeasurementGroup;
using vibemaquis::dmrg_detail::MeasurementRow;
using vibemaquis::dmrg_detail::RefinedRoots;

// The selected measurements of a run's roots and their file. A run is measured once it ends; a
// refinement after each group, when only its first roots exist: each call measures what those
// roots add and replaces the file. Rows keep the order of the request, whatever order they were
// measured in. Every rank measures; only the writing rank has a reservation and commits the file.
// The engine-aware entry shares the public implementation, preserving rank selection,
// normalization and Python conventions.
class MeasurementWriter {
public:
    explicit MeasurementWriter(const ResolvedConfiguration& config) : config_(config) {
        const auto count = config.opts.nroots;
        roots_ = config.measure_roots;
        if (roots_.empty())
            for (std::size_t root = 0U; root < count; ++root)
                roots_.push_back(root);
        output_.configuration_json = resolved_configuration_to_json(config);
        output_.fock_diagonal = config.fock_diagonal;
        output_.bond_dim = config.measure_bond_dim;
        if (config.writes)
            reserve();
        if (config.measure_bond_dim) {
            compression_.emplace();
            compression_->bond_dim = *config.measure_bond_dim;
        }
    }

    // Each measured pair's cost, and the compression of the high-rank roots, when requested.
    [[nodiscard]] const std::vector<vm::io::MeasurementTiming>& timings() const noexcept {
        return timings_;
    }
    [[nodiscard]] const std::optional<vm::io::MeasurementCompression>&
    compression() const noexcept {
        return compression_;
    }

    // Compresses each selected high-rank root among `available` once, independently, exactly as
    // vm.compress does. All ranks operate on their retained wavefunctions; no checkpoint or MPI
    // barrier is needed.
    void compress(const RefinedRoots& available) {
        if (!compression_)
            return;
        std::vector<std::size_t> selected;
        if (config_.measure_rdm3 || config_.measure_rdm3_fock)
            selected = roots_;
        for (const auto& pairs : {config_.measure_trdm3, config_.measure_trdm3_fock})
            for (const auto& [bra, ket] : pairs) {
                selected.push_back(bra);
                selected.push_back(ket);
            }
        const auto started = std::chrono::steady_clock::now();
        try {
            for (const auto root : selected)
                if (root < available.roots.size() && !compressed_.contains(root))
                    compressed_.emplace(root, vibemaquis::compress(available.wavefunction(root),
                                                                   compression_->bond_dim,
                                                                   config_.opts.execution));
        } catch (const std::exception& error) {
            throw FrontendIoError(std::string("measurement SVD compression failed: ") +
                                  error.what());
        }
        compression_->roots.clear();
        for (const auto& [root, wf] : compressed_)
            compression_->roots.push_back(root);
        compression_->wall_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    // Measures what `available` adds and, if anything, replaces the file.
    void measure(const RefinedRoots& available) {
        try {
            output_.norbitals = available.input.nsites;
            output_.orbital_order = available.input.orbital_order;
            added_ = false;
            dense(available);
            high_rank(available, false);
            high_rank(available, true);
            orbital_information(available);
            spin_densities(available);
            if (added_ && reservation_) {
                vibemaquis::dmrg_detail::OperationRegion write_region(
                    vibemaquis::OperationPhase::measurement_write);
                index_fock_rows();
                write_measurements_file(*reservation_, output_);
                reservation_.reset();
                reserve();
            }
        } catch (const std::exception& error) {
            throw FrontendIoError(std::string("measurement output failed: ") + error.what());
        }
    }

private:
    using Pair = std::pair<std::size_t, std::size_t>;

    void reserve() {
        try {
            reservation_.emplace(*config_.measurements_output);
        } catch (const std::exception& error) {
            throw FrontendIoError(std::string("measurement output failed: ") + error.what());
        }
    }

    [[nodiscard]] static bool exists(const RefinedRoots& available, const Pair& pair) {
        return std::max(pair.first, pair.second) < available.roots.size();
    }

    [[nodiscard]] const MeasurementGroup* find(std::string_view name) const {
        const auto found = std::ranges::find(output_.groups, name, &MeasurementGroup::name);
        return found == output_.groups.end() ? nullptr : &*found;
    }

    [[nodiscard]] bool measured(std::string_view name, const Pair& pair) const {
        const auto* group = find(name);
        return group != nullptr && std::ranges::any_of(group->rows, [&](const MeasurementRow& row) {
                   return Pair{row.bra, row.ket} == pair;
               });
    }

    // Adds a pair's row where `order`, the request, places it, to its group: `shape`, without
    // rows, when it is the first.
    void add(const MeasurementGroup& shape, std::span<const Pair> order, const Pair& pair,
             const RefinedRoots& available, std::vector<std::vector<double>> tensors,
             std::optional<double> rdm_energy = {}) {
        // The groups' order in the file, whichever is measured first.
        constexpr std::array<std::string_view, 8U> names{
            "rdm1", "rdm2", "trdm12", "rdm3", "rdm3_fock", "trdm3", "trdm3_fock", "spin_density"};
        const auto place = [&](std::string_view name) {
            return std::ranges::find(names, name) - names.begin();
        };
        auto group = std::ranges::find_if(output_.groups, [&](const MeasurementGroup& other) {
            return place(other.name) >= place(shape.name);
        });
        if (group == output_.groups.end() || group->name != shape.name)
            group = output_.groups.insert(group, shape);
        const auto requested = [&](const Pair& item) {
            return std::ranges::find(order, item) - order.begin();
        };
        const auto next = std::ranges::find_if(group->rows, [&](const MeasurementRow& row) {
            return requested({row.bra, row.ket}) > requested(pair);
        });
        group->rows.insert(next,
                           {pair.first, pair.second, *available.roots[pair.first].energy,
                            *available.roots[pair.second].energy, std::move(tensors), rdm_energy});
        added_ = true;
    }

    vibemaquis::measurement_detail::RDMValues densities(std::string kind, const Pair& pair,
                                                        const vibemaquis::WF& bra,
                                                        const vibemaquis::WF& ket,
                                                        unsigned dense_ranks, bool rank3,
                                                        std::span<const double> fock = {}) {
        const std::array pairs{vibemaquis::measurement_detail::SweepPair{&bra, &ket}};
        vibemaquis::measurement_detail::SweepTiming sweep;
        auto values = vibemaquis::measurement_detail::rdm_densities(
            pairs, dense_ranks, rank3, fock, config_.opts.execution, false, &sweep);
        timings_.push_back({std::move(kind), pair.first, pair.second, sweep.wall_seconds,
                            sweep.step_flops, std::move(sweep.report.stream_seconds),
                            std::move(sweep.report.host_seconds), std::move(sweep.report.flops),
                            std::move(sweep.report.bytes), std::move(sweep.sweep_seconds),
                            std::move(sweep.counts)});
        return std::move(values.front());
    }

    // The diagonal pairs of the selected roots, in request order.
    [[nodiscard]] std::vector<Pair> diagonal() const {
        std::vector<Pair> pairs;
        pairs.reserve(roots_.size());
        for (const auto root : roots_)
            pairs.emplace_back(root, root);
        return pairs;
    }

    static std::vector<std::vector<double>> one_tensor(std::vector<double> values) {
        std::vector<std::vector<double>> tensors;
        tensors.push_back(std::move(values));
        return tensors;
    }

    void dense(const RefinedRoots& available) {
        const auto L = output_.norbitals;
        const bool one = config_.measure_rdm1 || config_.measure_rdm12;
        const bool two = config_.measure_rdm2 || config_.measure_rdm12;
        const MeasurementGroup g1{"rdm1", false, false, false, {"values"}, {{L, L}}, {}, {}};
        const MeasurementGroup g2{"rdm2", false, false, false, {"values"}, {{L, L, L, L}}, {}, {}};
        const auto order = diagonal();
        if (one || two)
            for (const auto& pair : order) {
                if (!exists(available, pair) || measured(one ? "rdm1" : "rdm2", pair))
                    continue;
                const auto wf = available.wavefunction(pair.first);
                auto result = densities(one && two ? "rdm12"
                                        : one      ? "rdm1"
                                                   : "rdm2",
                                        pair, wf, wf, two ? 3U : 1U, false);
                // The energy needs G1 as well, stored or not.
                std::optional<double> energy;
                if (two)
                    energy = vibemaquis::detail::DMRGFrontendAccess::rdm_energy(
                        config_.opts, result.rdm1, result.rdm2);
                if (one)
                    add(g1, order, pair, available, one_tensor(std::move(result.rdm1)));
                if (two)
                    add(g2, order, pair, available, one_tensor(std::move(result.rdm2)), energy);
            }
        const MeasurementGroup transition{
            "trdm12", true, false, false, {"rdm1", "rdm2"}, {{L, L}, {L, L, L, L}}, {}, {}};
        const std::vector<Pair> transitions(config_.measure_trdm12.begin(),
                                            config_.measure_trdm12.end());
        for (const auto& pair : transitions) {
            if (!exists(available, pair) || measured("trdm12", pair))
                continue;
            auto result = densities("trdm12", pair, available.wavefunction(pair.first),
                                    available.wavefunction(pair.second), 3U, false);
            auto tensors = one_tensor(std::move(result.rdm1));
            tensors.push_back(std::move(result.rdm2));
            add(transition, transitions, pair, available, std::move(tensors));
        }
    }

    void high_rank(const RefinedRoots& available, bool transition) {
        std::vector<Pair> selected, fock_pairs;
        if (transition) {
            selected.assign(config_.measure_trdm3.begin(), config_.measure_trdm3.end());
            fock_pairs.assign(config_.measure_trdm3_fock.begin(), config_.measure_trdm3_fock.end());
        } else {
            if (config_.measure_rdm3)
                selected = diagonal();
            if (config_.measure_rdm3_fock)
                fock_pairs = diagonal();
        }
        for (const auto& pair : fock_pairs)
            if (std::ranges::find(selected, pair) == selected.end())
                selected.push_back(pair);
        const auto P = vibemaquis::PackedRDM3::packed_size(output_.norbitals);
        const auto shape = [&](const char* name) {
            return MeasurementGroup{name,       transition, true, compression_.has_value(),
                                    {"values"}, {{P}},      {},   {}};
        };
        const auto three = shape(transition ? "trdm3" : "rdm3");
        const auto fock = shape(transition ? "trdm3_fock" : "rdm3_fock");
        const auto copy = [](std::span<const double> values) {
            return one_tensor({values.begin(), values.end()});
        };
        // Measure each ordered pair once. Fock selectors return G3 as well, so reuse it.
        // Fock rows keep that selector's order even when G3 rows have a different order.
        for (const auto& pair : selected) {
            if (!exists(available, pair) || measured(three.name, pair))
                continue;
            const auto state = [&](std::size_t root) {
                return compression_ ? compressed_.at(root) : available.wavefunction(root);
            };
            // One object for a diagonal pair: the sweep recognizes it by address.
            const auto bra = state(pair.first);
            std::optional<vibemaquis::WF> other;
            if (pair.second != pair.first)
                other.emplace(state(pair.second));
            const auto& ket = other ? *other : bra;
            const bool with_fock = std::ranges::find(fock_pairs, pair) != fock_pairs.end();
            const auto result =
                densities(with_fock ? fock.name : three.name, pair, bra, ket, 0U, true,
                          with_fock ? std::span<const double>(config_.fock_diagonal)
                                    : std::span<const double>{});
            add(three, selected, pair, available, copy(result.rdm3->values()));
            if (with_fock)
                add(fock, fock_pairs, pair, available, copy(result.fock_contracted_rdm4->values()));
        }
    }

    // Fock rows refer to their pair's G3 row.
    void index_fock_rows() {
        for (const auto* name : {"rdm3", "trdm3"}) {
            const auto* three = find(name);
            const auto fock = std::ranges::find(output_.groups, std::string(name) + "_fock",
                                                &MeasurementGroup::name);
            if (three == nullptr || fock == output_.groups.end())
                continue;
            fock->rdm3_rows.clear();
            for (const auto& row : fock->rows)
                fock->rdm3_rows.push_back(std::ranges::find_if(three->rows,
                                                               [&](const MeasurementRow& other) {
                                                                   return other.bra == row.bra &&
                                                                          other.ket == row.ket;
                                                               }) -
                                          three->rows.begin());
        }
    }

    void orbital_information(const RefinedRoots& available) {
        if (!config_.measure_orb_q_info)
            return;
        const auto position = [&](std::size_t root) {
            return std::ranges::find(roots_, root) - roots_.begin();
        };
        auto& rows = output_.orb_q_info;
        using Row = vibemaquis::dmrg_detail::OrbQInfoRoot;
        for (const auto root : roots_) {
            if (root >= available.roots.size() ||
                std::ranges::find(rows, root, &Row::root) != rows.end())
                continue;
            const auto wf = available.wavefunction(root);
            const auto started = std::chrono::steady_clock::now();
            Row row{root, *available.roots[root].energy,
                    vibemaquis::orb_q_info(wf, config_.opts.execution)};
            timings_.push_back({"orb_q_info", root, root, seconds_since(started)});
            rows.insert(
                std::ranges::find_if(
                    rows, [&](const Row& other) { return position(other.root) > position(root); }),
                std::move(row));
            added_ = true;
        }
    }

    void spin_densities(const RefinedRoots& available) {
        if (!config_.measure_spin_density)
            return;
        const auto L = output_.norbitals;
        const MeasurementGroup group{"spin_density", false,    false, false,
                                     {"values"},     {{L, L}}, {},    {}};
        const auto order = diagonal();
        for (const auto& pair : order) {
            if (!exists(available, pair) || measured(group.name, pair))
                continue;
            const auto wf = available.wavefunction(pair.first);
            const auto started = std::chrono::steady_clock::now();
            const auto density = vibemaquis::spin_density(wf, config_.opts.execution);
            timings_.push_back({"spin_density", pair.first, pair.first, seconds_since(started)});
            const auto values = density.values();
            add(group, order, pair, available, one_tensor({values.begin(), values.end()}));
        }
    }

    [[nodiscard]] static double seconds_since(std::chrono::steady_clock::time_point started) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    const ResolvedConfiguration& config_;
    std::vector<std::size_t> roots_; // selected for the diagonal measurements
    vibemaquis::dmrg_detail::MeasurementOutput output_;
    std::optional<vibemaquis::dmrg_detail::ChkpReservation> reservation_;
    std::map<std::size_t, vibemaquis::WF> compressed_;
    std::optional<vm::io::MeasurementCompression> compression_;
    std::vector<vm::io::MeasurementTiming> timings_;
    bool added_ = false;
};

} // namespace

vibemaquis::DMRGResult
execute_configuration(ResolvedConfiguration& config, std::ostream& human_progress,
                      const std::function<void(std::string_view)>& json_progress_callback,
                      std::string* serialized_result) {
    using vibemaquis::OperationPhase;
    using vibemaquis::dmrg_detail::OperationRegion;
    vibemaquis::dmrg_detail::OperationScope operation(OperationPhase::cleanup);
    auto completed = [&] {
        ExecutionStateRestore restore(config.opts);
        const auto resolved = resolved_configuration_to_json(config);
        const bool serialize_result =
            config.writes && (config.result_yaml || serialized_result != nullptr);
        std::optional<detail::AtomicOutput> result_output;
        std::optional<detail::ExclusiveOutput> progress;
        std::optional<MeasurementWriter> measurements;
        if (config.measurements_output)
            measurements.emplace(config);
        if (config.writes) {
            if (config.result_yaml)
                result_output.emplace(*config.result_yaml);
            if (config.progress_jsonl)
                progress.emplace(*config.progress_jsonl);
        }

        std::unique_ptr<MultiRootProgressNormalizer> normalizer;
        if (config.opts.nroots > 1U)
            normalizer = std::make_unique<MultiRootProgressNormalizer>(config.opts);
        HumanProgress human(config, human_progress);
        {
            OperationRegion output_region(OperationPhase::progress_output);
            human.start();
        }
        std::string callback_output_failure;
        config.opts.progress_callback = [&](const vibemaquis::ProgressEvent& progress_event) {
            std::optional<vibemaquis::ProgressContext> context;
            if (normalizer)
                context = normalizer->normalize(progress_event);
            std::string event;
            if (progress || json_progress_callback)
                event = vibemaquis::progress_event_to_json(progress_event, context);
            if (progress) {
                try {
                    progress->append_line(event);
                } catch (const FrontendIoError& error) {
                    callback_output_failure = error.what();
                    throw;
                }
            }
            try {
                human.consume(progress_event, context);
            } catch (const FrontendIoError& error) {
                callback_output_failure = error.what();
                throw;
            }
            if (json_progress_callback)
                json_progress_callback(event);
        };

        vibemaquis::dmrg_detail::ScalarPhaseTiming phase_timing;
        std::function<void(std::string_view)> commit_sweep;
        if (config.writes && config.result_yaml)
            commit_sweep = [&](std::string_view yaml) {
                if (result_output) {
                    try {
                        result_output->commit(yaml);
                        result_output.reset();
                        result_output.emplace(*config.result_yaml);
                    } catch (const FrontendIoError& error) {
                        callback_output_failure = error.what();
                        throw;
                    }
                }
            };
        // A rank that does not write runs without the checkpoint output rank 0 writes.
        auto run_opts = config.opts;
        if (!config.writes)
            run_opts.chkp.output.reset();
        // A refinement can run for days: its roots are measured as soon as they are refined.
        vibemaquis::dmrg_detail::RefinedRootsCommit commit_roots;
        if (measurements && !config.opts.refinement.empty())
            commit_roots = [&](const RefinedRoots& refined) {
                try {
                    {
                        OperationRegion compression_region(OperationPhase::compression);
                        measurements->compress(refined);
                    }
                    OperationRegion measurement_region(OperationPhase::measurements);
                    measurements->measure(refined);
                } catch (const FrontendIoError& error) {
                    callback_output_failure = error.what();
                    throw;
                }
            };
        auto result = vibemaquis::detail::DMRGFrontendAccess::run(
            run_opts, &phase_timing, commit_sweep, resolved, commit_roots);
        if (!callback_output_failure.empty())
            throw FrontendIoError(callback_output_failure);
        if (progress) {
            OperationRegion output_region(OperationPhase::progress_output);
            progress->close();
            progress.reset();
        }
        // Publish the original run before compression or measurement can fail. Successful SVD
        // compression adds provenance, never a replacement result or new state energies.
        const auto publish_result = [&](const vm::io::MeasurementCompression* compression,
                                        std::span<const vm::io::MeasurementTiming> timings = {},
                                        const vm::io::CsfCoefficients* csf_coefficients = nullptr) {
            if (!serialize_result)
                return;
            vibemaquis::dmrg_detail::record_operation(
                result, operation.snapshot("before_result_serialization"));
            OperationRegion output_region(OperationPhase::result_output);
            auto yaml = vm::io::dmrg_result_to_yaml(result, &phase_timing, resolved, compression,
                                                    false, timings, csf_coefficients);
            if (config.writes && config.result_yaml) {
                if (!result_output)
                    result_output.emplace(*config.result_yaml);
                result_output->commit(yaml);
                result_output.reset();
            }
            if (serialized_result != nullptr)
                *serialized_result = std::move(yaml);
        };
        if ((config.measurements_output || !config.measure_csfs.empty()) &&
            vibemaquis::published(result.status))
            publish_result(nullptr);
        const RefinedRoots all{
            .input = result.input, .roots = result.roots, .wavefunction = [&](std::size_t root) {
                return retained_wf(result, root);
            }};
        const vm::io::MeasurementCompression* compression = nullptr;
        if (measurements && measurements->compression() && vibemaquis::published(result.status)) {
            {
                OperationRegion compression_region(OperationPhase::compression);
                measurements->compress(all);
            }
            compression = &*measurements->compression();
            publish_result(compression);
        }
        {
            std::vector<vm::io::MeasurementTiming> timings;
            if (measurements && vibemaquis::published(result.status)) {
                OperationRegion measurement_region(OperationPhase::measurements);
                measurements->measure(all);
                timings = measurements->timings();
            }
            std::optional<vm::io::CsfCoefficients> csf_coefficients;
            if (!config.measure_csfs.empty() && vibemaquis::published(result.status)) {
                OperationRegion measurement_region(OperationPhase::measurements);
                const auto started = std::chrono::steady_clock::now();
                auto& table = csf_coefficients.emplace();
                table.csfs = config.measure_csfs;
                try {
                    for (const auto root : config.measure_roots) {
                        const auto& wf = retained_wf(result, root);
                        table.roots.push_back(root);
                        table.coefficients.push_back(
                            vibemaquis::csf_coefficients(wf, config.measure_csfs));
                        // The roots of a run share its order; the CSFs are read in it.
                        auto order = wf.orbital_order();
                        if (table.orbital_order.empty() &&
                            !std::ranges::equal(order,
                                                std::views::iota(std::size_t{0}, order.size()))) {
                            table.orbital_order = std::move(order);
                            // A checkpoint start or restart keeps the checkpoint's order (its
                            // Fiedler pre-run is skipped); an explicit permutation is the input's.
                            const bool from_checkpoint =
                                config.opts.init_method == vibemaquis::InitMethod::chkp ||
                                config.opts.chkp.restart.has_value();
                            table.order_source = !config.opts.orbital_order.empty()
                                                     ? "system.orbital_order"
                                                 : config.opts.fiedler_order && !from_checkpoint
                                                     ? "the Fiedler order"
                                                     : "the checkpoint's order";
                        }
                    }
                } catch (const vibemaquis::dmrg_detail::CsfListError& error) {
                    // A CSF the order known only now rules out (its irrep): rejected input.
                    throw ConfigurationError(csf_label(config, error.index) + error.reason +
                                             " in the MPS site order");
                } catch (const std::exception& error) {
                    throw FrontendIoError(std::string("CSF coefficients failed: ") + error.what());
                }
                table.wall_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                        .count();
            }
            HumanProgress::MemoryMetrics memory;
            struct rusage usage{};
            if (::getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
                constexpr bool maximum_rss_is_bytes = true;
#else
                constexpr bool maximum_rss_is_bytes = false;
#endif
                memory.peak_host_rss_bytes = detail::normalize_peak_host_rss_bytes(
                    static_cast<long long>(usage.ru_maxrss), maximum_rss_is_bytes);
            }
            vibemaquis::dmrg_detail::record_operation(result,
                                                      operation.snapshot("before_run_summary"));
            {
                OperationRegion output_region(OperationPhase::progress_output);
                human.finish(result, memory, &phase_timing);
                if (compression)
                    human.compression(compression->bond_dim, compression->roots.size(),
                                      compression->wall_seconds);
                human.measurements(timings);
                if (csf_coefficients)
                    human.csf_coefficients(*csf_coefficients);
            }
            normalizer.reset();
            publish_result(compression, timings, csf_coefficients ? &*csf_coefficients : nullptr);
        }
        return result;
    }();
    vibemaquis::dmrg_detail::record_operation(completed, operation.snapshot());
    return completed;
}

} // namespace vm::frontend
