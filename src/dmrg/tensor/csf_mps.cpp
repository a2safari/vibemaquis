#include "dmrg/tensor/csf_mps.hpp"

#include "base/text.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace vibemaquis::dmrg_detail {

namespace {

// The local basis charge of one step on an orbital of irrep `irrep`.
ReducedCharge local_charge(CsfStep step, PG irrep) noexcept {
    switch (step) {
    case CsfStep::empty:
        return {0, 0, PG{0}};
    case CsfStep::up:
    case CsfStep::down:
        return {1, 1, irrep};
    case CsfStep::doubly:
        return {0, 2, irrep + irrep};
    }
    return {};
}

char step_char(CsfStep step) noexcept {
    switch (step) {
    case CsfStep::empty:
        return '0';
    case CsfStep::up:
        return 'u';
    case CsfStep::down:
        return 'd';
    case CsfStep::doubly:
        return '2';
    }
    return '?';
}

} // namespace

std::vector<CsfStep> parse_csf(std::string_view text) {
    std::vector<CsfStep> steps;
    steps.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        switch (text[i]) {
        case '0':
            steps.push_back(CsfStep::empty);
            break;
        case 'u':
            steps.push_back(CsfStep::up);
            break;
        case 'd':
            steps.push_back(CsfStep::down);
            break;
        case '2':
            steps.push_back(CsfStep::doubly);
            break;
        default:
            throw std::invalid_argument("character " + vm::base::text(i) + " is '" +
                                        std::string(1U, text[i]) +
                                        "', not one of the steps 0, u, d, 2");
        }
    }
    return steps;
}

std::string format_csf(std::span<const CsfStep> steps) {
    std::string out;
    out.reserve(steps.size());
    for (const auto step : steps)
        out.push_back(step_char(step));
    return out;
}

std::vector<ReducedCharge> csf_charges(std::span<const CsfStep> steps, std::span<const PG> irreps) {
    if (steps.size() != irreps.size())
        throw std::invalid_argument("has " + vm::base::text(steps.size()) + " steps for " +
                                    vm::base::text(irreps.size()) + " orbitals");
    std::vector<ReducedCharge> charges;
    charges.reserve(steps.size() + 1U);
    charges.push_back({0, 0, PG{0}});
    for (std::size_t k = 0; k < steps.size(); ++k) {
        auto next = charges.back();
        const auto local = local_charge(steps[k], irreps[k]);
        next.particle_number += local.particle_number;
        next.point_group = next.point_group + local.point_group;
        if (steps[k] == CsfStep::up)
            ++next.spin_twice;
        else if (steps[k] == CsfStep::down) {
            if (next.spin_twice == 0)
                throw std::invalid_argument("lowers the spin below zero at orbital " +
                                            vm::base::text(k));
            --next.spin_twice;
        }
        charges.push_back(next);
    }
    return charges;
}

namespace {

// csf_charges of a CSF of the target; throws as validate_csf does.
std::vector<ReducedCharge> target_charges(std::span<const CsfStep> steps,
                                          std::span<const PG> irreps, ReducedCharge target) {
    auto charges = csf_charges(steps, irreps);
    const auto& total = charges.back();
    if (total.particle_number != target.particle_number)
        throw std::invalid_argument("has " + vm::base::text(total.particle_number) +
                                    " electrons, the target has " +
                                    vm::base::text(target.particle_number));
    if (total.spin_twice != target.spin_twice)
        throw std::invalid_argument("couples to 2S = " + vm::base::text(total.spin_twice) +
                                    ", the target has 2S = " + vm::base::text(target.spin_twice));
    if (!(total.point_group == target.point_group))
        // Irreps are reported in FCIDUMP numbering (1-8).
        throw std::invalid_argument("is symmetry-forbidden: its irrep is " +
                                    vm::base::text(static_cast<int>(total.point_group.irrep) + 1) +
                                    ", the target irrep is " +
                                    vm::base::text(static_cast<int>(target.point_group.irrep) + 1));
    return charges;
}

} // namespace

void validate_csf(std::span<const CsfStep> steps, std::span<const PG> irreps,
                  ReducedCharge target) {
    (void)target_charges(steps, irreps, target);
}

CsfListError::CsfListError(std::size_t index, const std::string& csf, std::string reason)
    : std::invalid_argument("CSF " + vm::base::text(index) + " '" + csf + "' " + reason),
      index(index), reason(std::move(reason)) {}

std::vector<std::vector<CsfStep>> parse_csfs(std::span<const std::string> csfs,
                                             std::span<const PG> irreps, ReducedCharge target) {
    std::vector<std::vector<CsfStep>> steps;
    steps.reserve(csfs.size());
    std::unordered_set<std::string_view> seen;
    seen.reserve(csfs.size());
    for (std::size_t i = 0; i < csfs.size(); ++i) {
        if (!seen.insert(csfs[i]).second)
            throw CsfListError(i, csfs[i], "is repeated");
        try {
            steps.push_back(parse_csf(csfs[i]));
            validate_csf(steps.back(), irreps, target);
        } catch (const std::invalid_argument& error) {
            throw CsfListError(i, csfs[i], error.what());
        }
    }
    return steps;
}

std::vector<double> csf_overlaps(std::span<const std::vector<CsfStep>> csfs,
                                 std::span<const MpsTensor> ket, std::span<const PG> irreps) {
    const auto sites = ket.size();
    if (sites == 0U || irreps.size() != sites)
        throw std::invalid_argument(
            "CSF overlaps need one irrep per site: " + vm::base::text(irreps.size()) +
            " irreps for " + vm::base::text(sites) + " sites");
    const auto& vacuum = ket.front().left_index().sectors();
    if (vacuum.size() != 1U || vacuum.front().reduced_dimension != 1U ||
        !(vacuum.front().charge == ReducedCharge{0, 0, PG{0}}))
        throw std::invalid_argument("CSF overlaps need a ket starting from the vacuum");
    std::vector<std::size_t> order(csfs.size());
    for (std::size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return csfs[a] < csfs[b]; });

    // rows[k]: the vacuum carried through sites [0, k) along the current CSF; empty once a
    // charge the ket lacks has made it zero.
    std::vector<std::vector<double>> rows(sites + 1U);
    rows.front() = {1.0};
    std::span<const CsfStep> previous;
    std::vector<double> out(csfs.size(), 0.0);
    for (const auto index : order) {
        const auto& steps = csfs[index];
        if (steps.size() != sites)
            throw std::invalid_argument("CSF has " + vm::base::text(steps.size()) + " steps for " +
                                        vm::base::text(sites) + " sites");
        std::size_t shared = 0U;
        while (shared < previous.size() && steps[shared] == previous[shared])
            ++shared;
        const auto charges = csf_charges(steps, irreps);
        for (std::size_t k = shared; k < sites; ++k) {
            auto& next = rows[k + 1U];
            next.clear();
            const auto& row = rows[k];
            if (row.empty())
                continue;
            const auto& site = ket[k];
            const auto local = local_charge(steps[k], irreps[k]);
            const auto* left = site.left_index().find(charges[k]);
            const auto* right = site.right_index().find(charges[k + 1U]);
            const auto* slice = site.left_product_basis().find(local, charges[k], charges[k + 1U]);
            const auto* block = site.data().find_block(charges[k + 1U], charges[k + 1U]);
            if (left == nullptr || right == nullptr || slice == nullptr || block == nullptr)
                continue;
            if (left->reduced_dimension != row.size())
                throw std::logic_error("CSF overlap bond mismatch at site " + vm::base::text(k));
            // next[r] = sum_l row[l] * B(slice + l, r): a column of B is contiguous.
            next.assign(right->reduced_dimension, 0.0);
            for (std::size_t r = 0; r < next.size(); ++r) {
                const double* column = block->data() + r * block->ld() + slice->offset;
                double sum = 0.0;
                for (std::size_t l = 0; l < row.size(); ++l)
                    sum += row[l] * column[l];
                next[r] = sum;
            }
        }
        const auto& last = rows.back();
        if (last.size() > 1U)
            throw std::logic_error("CSF overlap ends on a bond of dimension " +
                                   vm::base::text(last.size()));
        out[index] = last.empty() ? 0.0 : last.front();
        previous = steps;
    }
    return out;
}

std::vector<MpsTensor> csf_mps(std::span<const CsfStep> steps,
                               std::span<const ReducedIndex> physical, std::span<const PG> irreps,
                               ReducedCharge target) {
    if (physical.size() != steps.size())
        throw std::invalid_argument("CSF has " + vm::base::text(steps.size()) + " steps for " +
                                    vm::base::text(physical.size()) + " sites");
    const auto charges = target_charges(steps, irreps, target);
    std::vector<MpsTensor> sites;
    sites.reserve(steps.size());
    for (std::size_t k = 0; k < steps.size(); ++k) {
        ReducedIndex left, right;
        left.insert(charges[k], 1U);
        right.insert(charges[k + 1U], 1U);
        MpsTensor site(physical[k], left, right);
        site.element(local_charge(steps[k], irreps[k]), charges[k], charges[k + 1U], 0U, 0U, 0U) =
            1.0;
        sites.push_back(std::move(site));
    }
    return sites;
}

} // namespace vibemaquis::dmrg_detail
