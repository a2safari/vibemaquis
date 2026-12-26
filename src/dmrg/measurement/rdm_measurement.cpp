#include "dmrg/measurement/rdm_measurement.hpp"
#include "base/text.hpp"
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>
namespace vibemaquis::measurement_detail {
namespace {
double tolerance(double a, double b, std::size_t k) {
    return 65536.0 * std::numeric_limits<double>::epsilon() * // numeric-literal: 2^16 ulp
           static_cast<double>(std::max<std::size_t>(1, k)) *
           std::max({1.0, std::abs(a), std::abs(b)});
}
} // namespace
void validate_rdm12(const WF& wavefunction, std::span<const double> rdm1,
                    std::span<const double> rdm2) {
    const auto snapshot = detail::WFAccess::snapshot(wavefunction);
    const auto& m = snapshot.metadata();
    const auto& s = std::get<dmrg_detail::Su2RetainedState>(snapshot.state());
    const auto k = m.norbitals;
    const std::array ranks{rdm1, rdm2};
    for (std::size_t rank = 1; rank <= ranks.size(); ++rank) {
        const auto v = ranks[rank - 1U];
        std::vector<std::size_t> a(2U * rank);
        for (std::size_t o = 0; o < v.size(); ++o) {
            if (!std::isfinite(v[o]))
                throw SweepNumericalError("SU2 RDM output is nonfinite: rank " +
                                          vm::base::text(rank) + " element " + vm::base::text(o) +
                                          " value " + vm::base::text(v[o]));
            auto q = o;
            for (std::size_t i = a.size(); i-- > 0U;) {
                a[i] = q % k;
                q /= k;
            }
            PG pg{};
            for (auto x : a)
                pg = pg + s.irreps[m.original_to_internal[x]];
            if (pg != PG{} && v[o] != 0.0)
                throw SweepNumericalError("SU2 RDM PG zero failed: rank " + vm::base::text(rank) +
                                          " element " + vm::base::text(o) + " value " +
                                          vm::base::text(v[o]) +
                                          " violates the point-group selection rule");
        }
    }
    if (rdm1.empty() || rdm2.empty())
        return;
    const auto electrons_left = static_cast<double>(s.target.particle_number - 1);
    for (std::size_t pq = 0; pq < k * k; ++pq) {
        double sum = 0;
        for (std::size_t x = 0; x < k; ++x)
            sum += rdm2[(pq * k + x) * k + x];
        const double expected = electrons_left * rdm1[pq];
        if (!std::isfinite(sum) || std::abs(sum - expected) > tolerance(sum, expected, k))
            throw SweepNumericalError("SU2 RDM paired contraction failed: pair index " +
                                      vm::base::text(pq) + ", sum of rdm2 " + vm::base::text(sum) +
                                      ", expected " + vm::base::text(expected) + ", tolerance " +
                                      vm::base::text(tolerance(sum, expected, k)));
    }
}
double rdm_energy(const FcidumpData& integrals, std::span<const double> rdm1,
                  std::span<const double> rdm2) {
    const auto l = integrals.norb;
    const auto& two_body = integrals.two_body.data;
    if (rdm1.size() != l * l || rdm2.size() != two_body.size())
        throw std::invalid_argument("RDM energy needs G1 and G2 over the integrals' " +
                                    vm::base::text(l) + " orbitals: got " +
                                    vm::base::text(rdm1.size()) + " and " +
                                    vm::base::text(rdm2.size()) + " elements");
    double one = 0.0, two = 0.0;
    for (std::size_t p = 0; p < l; ++p)
        for (std::size_t q = 0; q < l; ++q)
            one += integrals.one_body(p, q) * rdm1[p * l + q];
    for (std::size_t i = 0; i < two_body.size(); ++i)
        two += two_body[i] * rdm2[i];
    return integrals.core_energy + (one + 0.5 * two);
}
std::vector<double> measure_selected(const WF& wavefunction, std::vector<SweepElement> elements,
                                     const Execution& execution) {
    for (std::size_t i = 0; i < elements.size(); ++i)
        elements[i].slot = i;
    auto values =
        measure_rdm_sweep(wavefunction,
                          {.elements = elements, .nslots = elements.size(), .engine = execution})
            .values;
    for (const double x : values)
        if (!std::isfinite(x))
            throw SweepNumericalError("selected SU2 RDM output is nonfinite: value " +
                                      vm::base::text(x) + " of " + vm::base::text(values.size()) +
                                      " selected elements");
    return values;
}
} // namespace vibemaquis::measurement_detail
