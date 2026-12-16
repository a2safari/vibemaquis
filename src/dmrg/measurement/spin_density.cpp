// Spin-density matrix of the highest-weight (M = S) member of an SU(2) multiplet, from the
// spin-free 1- and 2-RDM (Spada et al., "Spin-Density Calculation via the Graphical Unitary
// Group Approach", Eq. (20)):
//
//     Q[p,q] = ((2 - N/2) G1[p,q] - sum_k G2[p,k,k,q]) / (S + 1),
//
// with G1[p,q] = <E_pq> and G2[p,q,r,s] = <E_pq E_rs - delta_qr E_ps>, the stored spin-summed
// convention. Only the L^2 1-RDM elements and the L^3 exchange-contracted 2-RDM elements are
// measured, never the full 2-RDM.
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/measurement/dense_rdm_tensor_access.hpp"
#include "dmrg/measurement/rdm_measurement.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis {
namespace measurement_detail {

std::vector<double> spin_density_from_rdm12(std::span<const double> rdm1,
                                            std::span<const double> exchange, std::size_t l,
                                            int particle_number, int spin_twice) {
    if (rdm1.size() != l * l || exchange.size() != l * l)
        throw std::invalid_argument(
            "spin density needs L x L inputs: got " + vm::base::text(rdm1.size()) + " and " +
            vm::base::text(exchange.size()) + " values for L = " + vm::base::text(l));
    if (spin_twice < 0 || particle_number < 0)
        throw std::invalid_argument(
            "spin density needs N >= 0 and 2S >= 0: got N = " + vm::base::text(particle_number) +
            ", 2S = " + vm::base::text(spin_twice));
    std::vector<double> q(l * l, 0.0);
    // A singlet has no M = S != 0 member: the spin density vanishes identically (Eq. (22)).
    if (spin_twice == 0)
        return q;
    const double s = 0.5 * spin_twice;
    const double charge = 2.0 - 0.5 * particle_number;
    for (std::size_t pq = 0; pq < l * l; ++pq)
        q[pq] = (charge * rdm1[pq] - exchange[pq]) / (s + 1.0);
    return q;
}

} // namespace measurement_detail

namespace {
measurement_detail::SweepElement element(std::uint8_t rank, std::array<std::size_t, 8> axes,
                                         std::size_t slot) {
    return {.rank = rank, .axes = axes, .slot = slot};
}
} // namespace

DenseRDMTensor spin_density(const WF& wavefunction, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    const auto snapshot = detail::WFAccess::snapshot(wavefunction);
    if (!snapshot)
        throw std::runtime_error(
            "spin density requires a valid retained wavefunction: the wavefunction is empty or "
            "its retained state was released");
    const auto& metadata = snapshot.metadata();
    const auto* su2 = std::get_if<dmrg_detail::Su2RetainedState>(&snapshot.state());
    if (metadata.symmetry != Sym::su2 || su2 == nullptr)
        throw std::runtime_error(std::string("spin density requires a retained SU2 state: ") +
                                 (metadata.symmetry != Sym::su2
                                      ? "the wavefunction is not SU2 symmetric"
                                      : "the retained state holds another symmetry"));
    const std::size_t l = metadata.norbitals;
    constexpr auto most = std::numeric_limits<std::size_t>::max();
    if (!l || l > most / l || l * l > most / (l + 1))
        throw std::length_error("spin-density layout overflow: " + vm::base::text(l) + " orbitals");
    const int n = su2->target.particle_number;
    const int spin_twice = su2->target.spin_twice;
    std::vector<double> rdm1(l * l, 0.0), exchange(l * l, 0.0);
    if (spin_twice != 0) {
        // Slots: G1[p,q] at p*L+q and sum_k G2[p,k,k,q] at L^2 + p*L+q, for p <= q in the
        // same irrep (others vanish by point-group symmetry); the k sum accumulates in the slot.
        const auto irrep = [&](std::size_t orbital) {
            return su2->irreps[metadata.original_to_internal[orbital]];
        };
        std::vector<measurement_detail::SweepElement> elements;
        elements.reserve(l * (l + 1) / 2 * (l + 1));
        for (std::size_t p = 0; p < l; ++p)
            for (std::size_t q = p; q < l; ++q) {
                if (irrep(p) != irrep(q))
                    continue;
                elements.push_back(element(1, {p, q}, p * l + q));
                for (std::size_t k = 0; k < l; ++k)
                    elements.push_back(element(2, {p, k, k, q}, l * l + p * l + q));
            }
        const auto values =
            measurement_detail::measure_rdm_sweep(
                wavefunction, {.elements = elements, .nslots = 2 * l * l, .engine = execution})
                .values;
        for (std::size_t p = 0; p < l; ++p)
            for (std::size_t q = p; q < l; ++q) {
                const double one = values[p * l + q], two = values[l * l + p * l + q];
                if (!std::isfinite(one) || !std::isfinite(two))
                    throw measurement_detail::SweepNumericalError(
                        "spin-density RDM elements are nonfinite: orbitals " + vm::base::text(p) +
                        "," + vm::base::text(q));
                rdm1[p * l + q] = rdm1[q * l + p] = one;
                exchange[p * l + q] = exchange[q * l + p] = two;
            }
    }
    auto q = measurement_detail::spin_density_from_rdm12(rdm1, exchange, l, n, spin_twice);
    // Tr Q = 2S for any spin eigenfunction, so a truncated SU(2) MPS keeps it too.
    double trace = 0.0, scale = 1.0;
    for (std::size_t p = 0; p < l; ++p) {
        trace += q[p * l + p];
        scale = std::max(scale, std::abs(rdm1[p * l + p]));
    }
    constexpr double ulps = 65536.0; // numeric-literal: 2^16 ulp validation tolerance
    const double tolerance = ulps * std::numeric_limits<double>::epsilon() *
                             static_cast<double>(l * l) * std::max(scale, n / 2.0);
    if (std::abs(trace - spin_twice) > tolerance)
        throw measurement_detail::SweepNumericalError(
            "spin-density trace failed: got " + vm::base::text(trace) + ", expected 2S = " +
            vm::base::text(spin_twice) + " within " + vm::base::text(tolerance));
    return detail::DenseRDMTensorAccess::make(std::move(q), l, 1U);
}

} // namespace vibemaquis
