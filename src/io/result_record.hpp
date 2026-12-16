#pragma once

#include "dmrg/runtime/telemetry.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vibemaquis::dmrg_detail {
struct ScalarPhaseTiming;
}

namespace vm::io {

// The compressed state the unified measurement file’s high-rank groups measured
// (`measure.bond_dim`).
struct MeasurementCompression {
    std::size_t bond_dim = 0U;
    std::vector<std::size_t> roots;
    double wall_seconds = 0.0;
};

// One public measurement call (one bra/ket pair): its wall through assembly and teardown,
// its planned steps' FLOPs, and its engine's per-device time by phase, FLOPs
// and memory. `orb_q_info` and `spin_density` record their wall time only.
struct MeasurementTiming {
    std::string kind; // rdm1, rdm2, rdm12, trdm12, rdm3, rdm3_fock, trdm3, trdm3_fock, orb_q_info,
                      // spin_density
    std::size_t bra = 0U, ket = 0U;
    double wall_seconds = 0.0, step_flops = 0.0;
    vibemaquis::dmrg_detail::DeviceTable stream_seconds{}, host_seconds{}, flops{}, bytes{};
    std::vector<std::pair<std::string, double>> sweep_seconds{}, counts{};
};

// The CI coefficients of the requested CSFs (`measure.csf_coefficients` or `measure.csf_file`)
// in the Condon-Shortley convention: one table, a row per CSF in request order and a column per
// root.
struct CsfCoefficients {
    std::vector<std::string> csfs; // in the MPS site order
    std::vector<std::size_t> roots;
    std::vector<std::vector<double>> coefficients; // [root column][CSF row]
    double wall_seconds = 0.0;
    // For an MPS whose orbital order is not the input order: the input orbital at each site and
    // where the order came from ("the Fiedler order", ...). Empty for the input order.
    std::vector<std::size_t> orbital_order;
    std::string order_source;
};

// The warning for coefficients of a reordered MPS; empty for the input order.
[[nodiscard]] std::string csf_order_warning(const CsfCoefficients& table);
// A coefficient or weight as written: 8 decimals, never "-0.00000000".
[[nodiscard]] std::string csf_decimal(double value);
// The sum of squares of a root column's (unrounded) coefficients.
[[nodiscard]] double csf_weight_sum(std::span<const double> coefficients);

[[nodiscard]] std::string
dmrg_result_to_yaml(const vibemaquis::DMRGResult& result,
                    const vibemaquis::dmrg_detail::ScalarPhaseTiming* phase_timing = nullptr,
                    std::string_view resolved_configuration = {},
                    const MeasurementCompression* measurement_compression = nullptr,
                    bool running = false,
                    std::span<const MeasurementTiming> measurement_timing = {},
                    const CsfCoefficients* csf_coefficients = nullptr);

using ResultHistory = std::shared_ptr<const YAML::Node>;

// Read the current result schema, discarding unconsumed matrix-shape census rows.
[[nodiscard]] ResultHistory parse_result_history(std::string_view record);

[[nodiscard]] std::optional<vibemaquis::WarmupResult> warmup_from_record(const ResultHistory&);

// Whether a stored result record (empty: none) carries the operation timing its continuation
// merges.
[[nodiscard]] bool has_operation_timing(const ResultHistory& record);

// Only the warmup and last two scalar sweep records, for distributed restart controls.
[[nodiscard]] std::string compact_result_history(const ResultHistory& record);

// Each root's energy one sweep before the checkpoint, when two sweeps completed.
[[nodiscard]] std::vector<std::optional<double>> earlier_root_energies(const ResultHistory& record);

// Each root's last completed sweep maximum discarded weight, for adaptive noise.
[[nodiscard]] std::vector<double> previous_root_discarded_weights(const ResultHistory& record);

} // namespace vm::io
