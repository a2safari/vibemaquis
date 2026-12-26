#pragma once
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "vibemaquis/dmrg.hpp"
#include <cstddef>
#include <span>
#include <vector>
namespace vibemaquis::measurement_detail {
// Checks a diagonal G1 and/or G2 of `wavefunction` (row-major over original orbitals; an empty
// span is not checked): finite values, zeros outside the totally symmetric point-group sector,
// and, given both, the paired contraction sum_x G2[p,q,x,x] = (N - 1) G1[p,q]. Throws
// SweepNumericalError.
void validate_rdm12(const WF& wavefunction, std::span<const double> rdm1,
                    std::span<const double> rdm2);
// Energy of a state from its spin-summed G1 and G2 (row-major, in the integrals' orbital order):
// E_core + sum_pq h[p,q] G1[p,q] + 1/2 sum_pqrs (pq|rs) G2[p,q,r,s].
[[nodiscard]] double rdm_energy(const FcidumpData& integrals, std::span<const double> rdm1,
                                std::span<const double> rdm2);
// The elements' values in request order (element i lands in slot i) from one host sweep that
// takes the wavefunction's lease. Throws SweepNumericalError on a nonfinite value.
[[nodiscard]] std::vector<double> measure_selected(const WF& wavefunction,
                                                   std::vector<SweepElement> elements,
                                                   const Execution& execution);
// Chain order of a symmetric row-major L x L mutual-information matrix: the orbitals sorted by
// the second eigenvector of its graph Laplacian (the Fiedler vector), as OrbQInfo::fiedler_order.
[[nodiscard]] std::vector<std::size_t> fiedler_order(std::span<const double> mutual_info,
                                                     std::size_t l);
// Spin-density matrix Q[p,q] = <a+(p,a) a(q,a) - a+(p,b) a(q,b)> of the M = S multiplet member,
// row-major L x L: ((2 - N/2) G1[p,q] - X[p,q]) / (S + 1) with the exchange contraction
// X[p,q] = sum_k G2[p,k,k,q] of the spin-summed 2-RDM. Exactly zero for 2S = 0.
[[nodiscard]] std::vector<double> spin_density_from_rdm12(std::span<const double> rdm1,
                                                          std::span<const double> exchange,
                                                          std::size_t l, int particle_number,
                                                          int spin_twice);
} // namespace vibemaquis::measurement_detail
