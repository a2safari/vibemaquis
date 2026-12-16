#pragma once

#include "dmrg/tensor/mps.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Configuration state functions (CSFs) as bond-dimension-one SU(2) MPS. A CSF is a step vector
// over the orbitals in coupling order: '0' empty, 'u' singly occupied raising the running spin
// by 1/2, 'd' singly occupied lowering it by 1/2 and '2' doubly occupied. The MPS with unit
// reduced elements is the genealogical CSF in the Condon-Shortley convention of the symmetric
// group approach: each orbital is appended to the right of the creation string (alpha before
// beta within an orbital) and its spin is coupled to the running spin with Condon-Shortley
// Clebsch-Gordan coefficients (the Yamanouchi-Kotani state). This is not the UGA (Gelfand-
// Tsetlin, Shavitt GUGA) convention that OpenMolcas prints: a UGA coefficient converts to this
// one by (-1)^(n_d + 2 sum_k S_{k-1}), n_d being the number of 'd' steps and the sum running
// over the levels k with a 'd' or '2' step, S_{k-1} the spin coupled over the orbitals before k.
// The two factors are Paldus's (-1)^N2 and Drake and Schlesinger's (-1)^D relating the
// Yamanouchi-Kotani and Gelfand-Tsetlin phases. Checked against OpenMolcas (Split-GUGA and
// LUCIA) CI vectors of N2 CAS(6,6) and a Mn3O4 CAS(9,9) quartet.
namespace vibemaquis::dmrg_detail {

enum class CsfStep : std::uint8_t { empty, up, down, doubly };

// The step vector of `text`, one character per orbital; throws std::invalid_argument with the
// reason for a character outside "0ud2".
[[nodiscard]] std::vector<CsfStep> parse_csf(std::string_view text);
[[nodiscard]] std::string format_csf(std::span<const CsfStep> steps);

// The charge after each orbital: entry k couples orbitals [0, k), so entry 0 is the vacuum and
// the last entry is the CSF's total charge. Throws std::invalid_argument when the running spin
// would become negative. `irreps` are the orbitals' irreps in coupling order.
[[nodiscard]] std::vector<ReducedCharge> csf_charges(std::span<const CsfStep> steps,
                                                     std::span<const PG> irreps);

// Throws std::invalid_argument, naming the first failed condition, unless `steps` is a CSF of
// the target: one step per orbital, a nonnegative running spin and the target's electron
// count, spin and irrep.
void validate_csf(std::span<const CsfStep> steps, std::span<const PG> irreps, ReducedCharge target);

// A bad entry of a CSF list: `index` is its position and `reason` what is wrong with it
// ("is repeated", or the parse_csf or validate_csf reason); what() is "CSF <index> '<csf>'
// <reason>".
class CsfListError : public std::invalid_argument {
public:
    CsfListError(std::size_t index, const std::string& csf, std::string reason);
    std::size_t index;
    std::string reason;
};

// The step vectors of `csfs`, each parsed and validated against the target; throws
// CsfListError for the first entry that is malformed, invalid for the target or repeated.
[[nodiscard]] std::vector<std::vector<CsfStep>>
parse_csfs(std::span<const std::string> csfs, std::span<const PG> irreps, ReducedCharge target);

// The normalized CSF as an MPS on the given physical sites (coupling order), every reduced
// element one (the Condon-Shortley convention above). Throws std::invalid_argument as
// validate_csf does.
[[nodiscard]] std::vector<MpsTensor> csf_mps(std::span<const CsfStep> steps,
                                             std::span<const ReducedIndex> physical,
                                             std::span<const PG> irreps, ReducedCharge target);

// <CSF|ket> for each step vector (valid for the ket's target), contracted directly: the CSF MPS
// has one charge of dimension one on each bond and unit reduced elements, so the overlap is the
// row vector of the vacuum carried through one block of each ket site, that of the CSF's step
// and charges, at O(m_left * m_right) per site. The identity transfer's SU(2) factors depend
// only on the charges, which bra and ket share, and their product over a CSF is its unit
// norm, so none appears. CSFs are contracted in sorted order, a shared prefix once. A charge
// the ket lacks gives zero. On the host; the ket is not normalized.
[[nodiscard]] std::vector<double> csf_overlaps(std::span<const std::vector<CsfStep>> csfs,
                                               std::span<const MpsTensor> ket,
                                               std::span<const PG> irreps);

} // namespace vibemaquis::dmrg_detail
