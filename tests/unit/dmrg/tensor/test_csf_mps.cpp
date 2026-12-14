#include "dmrg/tensor/csf_mps.hpp"

#include "dense_overlap.hpp"
#include "dmrg/backend/host_planned_backend.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/transition.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis_dense_test_utils.hpp"
#include "vibemaquis_su2_test_oracles.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace vibemaquis;
using namespace vibemaquis::dmrg_detail;
using Catch::Approx;

namespace {

// Every step vector of `norb` orbitals coupling to `target` (C1).
std::vector<std::string> all_csfs(std::size_t norb, ReducedCharge target) {
    std::vector<std::string> out;
    std::string csf;
    std::function<void(int, int)> visit = [&](int electrons, int spin) {
        if (csf.size() == norb) {
            if (electrons == target.particle_number && spin == target.spin_twice)
                out.push_back(csf);
            return;
        }
        for (const char step : {'0', 'u', 'd', '2'}) {
            const int e = electrons + (step == '0' ? 0 : step == '2' ? 2 : 1);
            const int s = spin + (step == 'u' ? 1 : step == 'd' ? -1 : 0);
            if (s < 0 || e > target.particle_number)
                continue;
            csf.push_back(step);
            visit(e, s);
            csf.pop_back();
        }
    };
    visit(0, 0);
    return out;
}

// Independent Condon-Shortley oracle: the highest-weight component of the genealogical CSF as
// a determinant vector, determinants being creation strings in ascending mode order (mode 2k
// alpha, 2k+1 beta, the dense test layout). Each orbital is appended on the right of the
// string, so adding it never reorders operators, and its spin is coupled to the running spin by a
// Condon-Shortley Clebsch-Gordan coefficient.
std::vector<double> condon_shortley_vector(const std::string& csf) {
    // Running state: two_m -> (determinant, amplitude).
    std::map<int, std::map<std::size_t, double>> state{{0, {{0U, 1.0}}}};
    int spin = 0;
    for (std::size_t k = 0; k < csf.size(); ++k) {
        const std::size_t alpha = std::size_t{1} << (2U * k);
        const std::size_t beta = alpha << 1U;
        if (csf[k] == '0')
            continue;
        if (csf[k] == '2') {
            for (auto& [m, terms] : state) {
                std::map<std::size_t, double> next;
                for (const auto& [det, amplitude] : terms)
                    next[det | alpha | beta] += amplitude;
                terms = std::move(next);
            }
            continue;
        }
        const int coupled = spin + (csf[k] == 'u' ? 1 : -1);
        std::map<int, std::map<std::size_t, double>> next;
        for (const auto& [m, terms] : state)
            for (const int pm : {+1, -1}) {
                const double cg = vibemaquis_test::clebsch_gordan(spin, m, 1, pm, coupled, m + pm);
                if (cg == 0.0)
                    continue;
                for (const auto& [det, amplitude] : terms)
                    next[m + pm][det | (pm > 0 ? alpha : beta)] += cg * amplitude;
            }
        state = std::move(next);
        spin = coupled;
    }
    std::vector<double> out(vibemaquis_test::fock_dimension(csf.size()), 0.0);
    for (const auto& [det, amplitude] : state.at(spin))
        out[det] = amplitude;
    return out;
}

// (-1)^(n_d + 2 sum S_{k-1}) taking a UGA (Shavitt GUGA, OpenMolcas) coefficient to the
// Condon-Shortley convention of the MPS: n_d counts the d steps, and the sum runs over the levels
// k with step d or 2, S_{k-1} the spin coupled over the orbitals before k (Paldus's (-1)^N2 and
// Drake and Schlesinger's (-1)^D).
double uga_to_condon_shortley(const std::string& csf) {
    int spin_twice = 0, exponent = 0;
    for (const char step : csf) {
        if (step == 'd' || step == '2')
            exponent += spin_twice;
        if (step == 'd')
            ++exponent;
        if (step == 'u')
            ++spin_twice;
        else if (step == 'd')
            --spin_twice;
    }
    return exponent % 2 != 0 ? -1.0 : 1.0;
}

std::vector<LocalAlgebra> algebra(std::size_t n) {
    std::vector<LocalAlgebra> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
        out.emplace_back(PG{});
    return out;
}

std::vector<ReducedIndex> physical(std::span<const LocalAlgebra> a) {
    std::vector<ReducedIndex> out;
    for (const auto& x : a)
        out.push_back(x.physical_index());
    return out;
}

// OpenMolcas GUGA RASSCF (CIONLY on SCF orbitals, PRWF 0) for N2 at 1.6 Angstrom, STO-3G,
// CAS(6,6), nosym: its UGA CI coefficients of at least 1e-3, printed to five decimals. Triplet
// roots 1 and 2 are degenerate and left out.
struct MolcasRoot {
    int spin_twice;
    std::size_t root;
    double energy;
    std::vector<std::pair<std::string, double>> csfs;
};
const std::vector<MolcasRoot>& molcas_n2() {
    static const std::vector<MolcasRoot> roots{
        {0,
         0,
         -107.513395,
         {{"222000", 0.81037},  {"220200", -0.03046}, {"220ud0", 0.01331},  {"220020", -0.3008},
          {"220002", -0.01626}, {"2ud200", -0.01331}, {"2udud0", 0.27034},  {"2ud020", 0.01331},
          {"u2du0d", 0.00352},  {"u2d0ud", -0.10134}, {"202200", -0.3008},  {"202ud0", -0.01331},
          {"202020", -0.03046}, {"202002", -0.01626}, {"ud2u0d", 0.10134},  {"ud20ud", 0.00352},
          {"022200", -0.03021}, {"022020", -0.03021}, {"022002", -0.08828}, {"2uudd0", 0.02761},
          {"u2ud0d", 0.00175},  {"u2u0dd", -0.05042}, {"uu2d0d", 0.05042},  {"uu20dd", 0.00175},
          {"200220", 0.16627},  {"200202", 0.0076},   {"200022", 0.0076},   {"ud02ud", -0.00211},
          {"ud0u2d", 0.06064},  {"020220", 0.01473},  {"020202", 0.00542},  {"020ud2", -0.00246},
          {"020022", 0.05536},  {"u0d2ud", -0.06064}, {"u0du2d", -0.00211}, {"0ud202", 0.00246},
          {"0udud2", -0.04994}, {"0ud022", -0.00246}, {"002220", 0.01473},  {"002202", 0.05536},
          {"002ud2", 0.00246},  {"002022", 0.00542},  {"uu02dd", -0.0013},  {"uu0d2d", 0.03739},
          {"u0u2dd", -0.03739}, {"u0ud2d", -0.0013},  {"000222", -0.05541}}},
        {0,
         1,
         -107.326202,
         {{"22ud00", -0.66138}, {"22u0d0", -0.02299}, {"2u2d00", 0.02299},  {"2u20d0", -0.66138},
          {"2u02d0", 0.17412},  {"2u0d20", 0.00605},  {"2u00d2", -0.02402}, {"u2020d", -0.00487},
          {"u20dud", 0.05597},  {"u20udd", 0.08182},  {"u2002d", 0.00487},  {"20u2d0", -0.00605},
          {"20ud20", 0.17412},  {"20ud02", 0.02402},  {"udu20d", -0.05558}, {"ududud", -0.00243},
          {"uduudd", -0.00421}, {"udu02d", 0.04327},  {"02u2d0", -0.00177}, {"02ud20", 0.05104},
          {"02ud02", 0.07034},  {"02u0d2", 0.00245},  {"uud20d", -0.08205}, {"uuddud", -0.00421},
          {"uududd", -0.0073},  {"uud02d", 0.08915},  {"u0220d", 0.00487},  {"u02dud", -0.04288},
          {"u02udd", -0.08938}, {"u0202d", -0.00487}, {"0u22d0", -0.05104}, {"0u2d20", -0.00177},
          {"0u2d02", -0.00245}, {"0u20d2", 0.07034},  {"0u02d2", -0.06169}, {"0u0d22", -0.00214},
          {"00u2d2", 0.00214},  {"00ud22", -0.06169}}},
        {0,
         2,
         -107.294862,
         {{"222000", -0.34845}, {"220200", 0.18976},  {"220ud0", 0.02185},  {"220020", -0.25402},
          {"220002", 0.0196},   {"2ud200", -0.02185}, {"2udud0", 0.44379},  {"2ud020", 0.02185},
          {"u2d0ud", -0.00943}, {"202200", -0.25402}, {"202ud0", -0.02185}, {"202020", 0.18976},
          {"202002", 0.0196},   {"ud2u0d", 0.00943},  {"022200", 0.04289},  {"022020", 0.04289},
          {"022002", 0.00266},  {"2uudd0", 0.64494},  {"u2ud0d", -0.00343}, {"u2u0dd", 0.09868},
          {"uu2d0d", -0.09868}, {"uu20dd", -0.00343}, {"200220", 0.06037},  {"200202", -0.00646},
          {"200022", -0.00646}, {"ud0u2d", 0.0129},   {"020220", -0.01763}, {"020202", -0.03289},
          {"020ud2", -0.00374}, {"020022", 0.04299},  {"u0d2ud", -0.0129},  {"0ud202", 0.00374},
          {"0udud2", -0.07589}, {"0ud022", -0.00374}, {"002220", -0.01763}, {"002202", 0.04299},
          {"002ud2", 0.00374},  {"002022", -0.03289}, {"uu02dd", 0.00228},  {"uu0d2d", -0.06563},
          {"u0u2dd", 0.06563},  {"u0ud2d", 0.00228},  {"0uudd2", -0.11597}, {"000222", 0.01196}}},
        {2,
         0,
         -107.464917,
         {{"22uu00", -0.02171}, {"22u0u0", 0.62459},  {"2u2u00", -0.62459}, {"2u20u0", -0.02171},
          {"u2200u", 0.07552},  {"2u02u0", 0.00994},  {"2u0u20", -0.28586}, {"2u0u02", -0.01249},
          {"u20duu", 0.001},    {"u20udu", 0.00174},  {"u2002u", -0.0415},  {"20u2u0", 0.28586},
          {"20uu20", 0.00994},  {"20u0u2", -0.01249}, {"udu20u", -0.001},   {"ududuu", 0.05996},
          {"uduudu", -0.01108}, {"udu02u", 0.001},    {"uduuud", -0.08454}, {"02u2u0", 0.0237},
          {"02uu02", 0.00297},  {"02u0u2", -0.08536}, {"uud20u", -0.00174}, {"uudduu", -0.01108},
          {"uududu", 0.04717},  {"uud02u", 0.00174},  {"uuduud", 0.04881},  {"u0220u", -0.0415},
          {"u02duu", -0.001},   {"u02udu", -0.00174}, {"0u2u20", 0.0237},   {"0u2u02", 0.08536},
          {"0u20u2", 0.00297},  {"uuuddu", -0.02553}, {"uuudud", 0.04914},  {"uuuudd", -0.03806},
          {"u0022u", 0.02621},  {"0u02u2", -0.00236}, {"0u0u22", 0.0678},   {"00u2u2", -0.0678},
          {"00uu22", -0.00236}}},
    };
    return roots;
}

} // namespace

TEST_CASE("CSF step vectors parse and validate against the target", "[csf]") {
    REQUIRE(format_csf(parse_csf("2ud0")) == "2ud0");
    REQUIRE_THROWS_WITH(parse_csf("2a"), Catch::Matchers::ContainsSubstring("character 1 is 'a'"));
    const std::vector<PG> c1(4U, PG{});
    REQUIRE_NOTHROW(validate_csf(parse_csf("2ud0"), c1, {0, 4, PG{}}));
    REQUIRE_THROWS_WITH(validate_csf(parse_csf("2du0"), c1, {0, 4, PG{}}),
                        Catch::Matchers::ContainsSubstring("below zero at orbital 1"));
    REQUIRE_THROWS_WITH(validate_csf(parse_csf("2ud"), c1, {0, 4, PG{}}),
                        Catch::Matchers::ContainsSubstring("3 steps for 4 orbitals"));
    REQUIRE_THROWS_WITH(validate_csf(parse_csf("2u00"), c1, {1, 4, PG{}}),
                        Catch::Matchers::ContainsSubstring("3 electrons"));
    REQUIRE_THROWS_WITH(validate_csf(parse_csf("2uu0"), c1, {0, 4, PG{}}),
                        Catch::Matchers::ContainsSubstring("2S = 2"));
    const std::vector<PG> d2h{PG{0}, PG{1}, PG{2}, PG{0}};
    REQUIRE_NOTHROW(validate_csf(parse_csf("ud20"), d2h, {0, 4, PG{1}}));
    REQUIRE_THROWS_WITH(validate_csf(parse_csf("ud20"), d2h, {0, 4, PG{0}}),
                        Catch::Matchers::ContainsSubstring("symmetry-forbidden: its irrep is 2"));

    // A list names its first bad entry by position.
    const std::vector<std::string> good{"2ud0", "u2d0", "0220"};
    REQUIRE(dmrg_detail::parse_csfs(good, c1, {0, 4, PG{}}).size() == 3U);
    const auto list_error = [&](std::vector<std::string> csfs, std::size_t index,
                                std::string_view reason) {
        try {
            (void)dmrg_detail::parse_csfs(csfs, c1, {0, 4, PG{}});
            FAIL("bad CSF list accepted");
        } catch (const dmrg_detail::CsfListError& error) {
            REQUIRE(error.index == index);
            REQUIRE(error.reason.find(reason) != std::string::npos);
            REQUIRE(std::string(error.what())
                        .starts_with("CSF " + std::to_string(index) + " '" + csfs[index] + "' "));
        }
    };
    list_error({"2ud0", "u2d0", "2ud0"}, 2U, "is repeated");
    list_error({"2ud0", "2x00"}, 1U, "character 1 is 'x'");
    list_error({"2uu0"}, 0U, "2S = 2");
    // csf_mps validates on its own.
    const auto a = algebra(4U);
    REQUIRE_THROWS_WITH(csf_mps(parse_csf("2uu0"), physical(a), c1, {0, 4, PG{}}),
                        Catch::Matchers::ContainsSubstring("2S = 2"));
}

TEST_CASE("CSF MPS are the orthonormal Condon-Shortley genealogical CSFs", "[csf]") {
    const auto a = algebra(4U);
    const auto p = physical(a);
    const std::vector<PG> irreps(4U, PG{});
    HostPlannedBackend host;
    for (const ReducedCharge target : {ReducedCharge{0, 4, PG{}}, ReducedCharge{2, 4, PG{}},
                                       ReducedCharge{1, 3, PG{}}, ReducedCharge{3, 5, PG{}}}) {
        const auto csfs = all_csfs(4U, target);
        REQUIRE(csfs.size() > 3U);
        std::vector<std::vector<MpsTensor>> states;
        for (const auto& csf : csfs) {
            INFO(csf);
            states.push_back(csf_mps(parse_csf(csf), p, irreps, target));
            const auto expanded = su2_test::expand_highest_weight(states.back(), target);
            const auto expected = condon_shortley_vector(csf);
            for (std::size_t i = 0; i < expected.size(); ++i)
                REQUIRE(expanded[i] == Approx(expected[i]).margin(1.0e-14));
        }
        for (std::size_t i = 0; i < states.size(); ++i)
            for (std::size_t j = 0; j < states.size(); ++j)
                REQUIRE(dmrg_detail::overlap(host, states[i], states[j], a) ==
                        Approx(i == j ? 1.0 : 0.0).margin(1.0e-14));
    }
}

TEST_CASE("CSF coefficients reproduce OpenMolcas GUGA CI vectors of N2 CAS(6,6)", "[csf][dmrg]") {
    for (const int spin_twice : {0, 2}) {
        DMRGOpts opts{FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                  "tests/data/csf/n2_r1.6_sto3g_cas66.fcidump"},
                      Su2Sector{spin_twice}};
        opts.nroots = spin_twice == 0 ? 3U : 1U;
        // OpenMolcas couples the CSFs in FCIDUMP order: optimize in that (identity) order, so
        // the step vectors read in site order are the reference's.
        const std::vector<std::size_t> identity{0U, 1U, 2U, 3U, 4U, 5U};
        opts.orbital_order = identity;
        opts.max_bond_dims = {64U};
        opts.energy_tol = 1.0e-10;
        opts.davidson_tol = 1.0e-8;
        opts.execution.cpu_threads = 1U;
        const auto result = run(opts);
        INFO(result.message);
        REQUIRE(result.status == Status::converged);
        for (const auto& reference : molcas_n2()) {
            if (reference.spin_twice != spin_twice)
                continue;
            INFO("2S " << spin_twice << " root " << reference.root);
            const auto& root = result.roots.at(reference.root);
            REQUIRE(root.wf->orbital_order() == identity);
            REQUIRE(*root.energy == Approx(reference.energy).margin(2.0e-6));
            std::vector<std::string> csfs;
            csfs.reserve(reference.csfs.size());
            for (const auto& entry : reference.csfs)
                csfs.push_back(entry.first);
            const auto c = csf_coefficients(*root.wf, csfs);
            // Molcas prints UGA coefficients; the MPS gives Condon-Shortley ones.
            std::vector<double> expected;
            expected.reserve(reference.csfs.size());
            for (const auto& [csf, value] : reference.csfs)
                expected.push_back(uga_to_condon_shortley(csf) * value);
            // A root's overall sign is arbitrary: fix it on the leading CSF.
            const double sign = c.front() * expected.front() > 0.0 ? 1.0 : -1.0;
            for (std::size_t i = 0; i < csfs.size(); ++i) {
                INFO(csfs[i]);
                REQUIRE(sign * c[i] == Approx(expected[i]).margin(1.0e-5));
            }
        }
    }
}

TEST_CASE("CSF coefficients sum to one, follow a reordered MPS and reject bad CSFs",
          "[csf][dmrg]") {
    DMRGOpts opts{FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                              "tests/data/h4_square_r2.0.fcidump"},
                  Su2Sector{0}};
    opts.max_bond_dims = {32U};
    opts.energy_tol = 1.0e-10;
    opts.execution.cpu_threads = 1U;
    const auto result = run(opts);
    REQUIRE(result.status == Status::converged);
    const auto& wf = *result.roots.front().wf;
    const auto csfs = all_csfs(4U, {0, 4, PG{}});
    const auto c = csf_coefficients(wf, csfs);
    double weight = 0.0;
    for (const auto x : c)
        weight += x * x;
    REQUIRE(weight == Approx(1.0).margin(1.0e-10));

    const std::vector<std::string> repeated{"2200", "2200"};
    REQUIRE_THROWS_WITH(csf_coefficients(wf, repeated),
                        Catch::Matchers::ContainsSubstring("CSF 1 '2200' is repeated"));
    const std::vector<std::string> triplet{"2uu0"};
    REQUIRE_THROWS_WITH(csf_coefficients(wf, triplet),
                        Catch::Matchers::ContainsSubstring("CSF 0 '2uu0' couples to 2S = 2"));

    // A reordered MPS reads the step vectors in its site order, without recoupling. Site j holds
    // input orbital order[j]; a 3-cycle, so that reading the order the wrong way round shows.
    opts.orbital_order = {1U, 2U, 0U, 3U};
    const auto reordered = run(opts);
    REQUIRE(reordered.status == Status::converged);
    const auto& moved = *reordered.roots.front().wf;
    const auto order = moved.orbital_order();
    REQUIRE(order == std::vector<std::size_t>{1U, 2U, 0U, 3U});
    // Closed shells, and two open shells coupled to a singlet, are the same state in either
    // coupling order: site CSF s equals the input-order CSF with s[j] on orbital order[j].
    std::vector<std::string> site_csfs;
    std::vector<double> expected;
    for (const auto& site : csfs) {
        if (std::ranges::count_if(site, [](char s) { return s == 'u' || s == 'd'; }) > 2)
            continue;
        std::string input(site.size(), '0');
        for (std::size_t j = 0; j < site.size(); ++j)
            input[order[j]] = site[j];
        if (input.find('d') < input.find('u'))
            continue; // the singlet is "ud" in either order, but the input string would be "du"
        site_csfs.push_back(site);
        expected.push_back(
            c[static_cast<std::size_t>(std::ranges::find(csfs, input) - csfs.begin())]);
    }
    REQUIRE(site_csfs.size() > 6U);
    const auto moved_c = csf_coefficients(moved, site_csfs);
    const double sign = moved_c.front() * expected.front() < 0.0 ? -1.0 : 1.0;
    for (std::size_t i = 0; i < site_csfs.size(); ++i) {
        INFO(site_csfs[i]);
        // Two separately converged runs (energy_tol 1e-10) agree to about 1e-6.
        REQUIRE(sign * moved_c[i] == Approx(expected[i]).margin(1.0e-5));
    }
    // The site-order CSF basis is complete too.
    const auto all_moved = csf_coefficients(moved, csfs);
    double moved_weight = 0.0;
    for (const auto x : all_moved)
        moved_weight += x * x;
    REQUIRE(moved_weight == Approx(1.0).margin(1.0e-10));
}

TEST_CASE("CSF overlaps contracted directly match the planned and dense overlaps",
          "[csf][overlap]") {
    // Mixed irreps; random kets truncated to M = 3 and nearly complete at M = 64.
    std::vector<LocalAlgebra> a;
    std::vector<PG> irreps;
    for (const auto irrep : {PG{0}, PG{1}, PG{1}, PG{0}, PG{1}, PG{0}}) {
        a.emplace_back(irrep);
        irreps.push_back(irrep);
    }
    const auto p = physical(a);
    HostPlannedBackend host;
    for (const ReducedCharge target : {ReducedCharge{1, 5, PG{0}}, ReducedCharge{0, 6, PG{1}}}) {
        std::vector<std::string> csfs;
        for (const auto& csf : all_csfs(6U, target)) {
            try {
                validate_csf(parse_csf(csf), irreps, target);
                csfs.push_back(csf);
            } catch (const std::invalid_argument&) {
            }
        }
        REQUIRE(csfs.size() > 20U);
        // Out of order, so that sorting and shared prefixes are exercised.
        std::ranges::reverse(csfs);
        std::swap(csfs[1], csfs[csfs.size() / 2U]);
        const auto steps = dmrg_detail::parse_csfs(csfs, irreps, target);
        for (const std::size_t bond : {3U, 64U}) {
            INFO("target 2S " << target.spin_twice << " N " << target.particle_number << " M "
                              << bond);
            const auto ket = initialize_canonical_mps(p, target, bond, 2U, 4101U + bond);
            const auto direct = dmrg_detail::csf_overlaps(steps, ket, irreps);
            double weight = 0.0;
            for (std::size_t i = 0; i < csfs.size(); ++i) {
                INFO(csfs[i]);
                const auto bra = csf_mps(steps[i], p, irreps, target);
                REQUIRE(direct[i] ==
                        Approx(dmrg_detail::overlap(host, bra, ket, a)).margin(1.0e-12));
                REQUIRE(direct[i] == Approx(dense_overlap(bra, ket, a)).margin(1.0e-12));
                weight += direct[i] * direct[i];
            }
            // The CSFs of the sector are a complete orthonormal basis.
            REQUIRE(weight == Approx(dmrg_detail::overlap(host, ket, ket, a)).epsilon(1.0e-12));
        }
        // A CSF as the ket lacks the charges of every other CSF: those overlaps are zero.
        const auto single = csf_mps(steps[1], p, irreps, target);
        const auto delta = dmrg_detail::csf_overlaps(steps, single, irreps);
        for (std::size_t i = 0; i < csfs.size(); ++i)
            REQUIRE(delta[i] == (i == 1U ? 1.0 : 0.0));
    }
}

TEST_CASE("CSF coefficients of state-averaged roots each sum to one", "[csf][dmrg]") {
    DMRGOpts opts{FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                              "tests/data/h4_square_r2.0.fcidump"},
                  Su2Sector{0}};
    opts.nroots = 3U;
    opts.max_bond_dims = {32U};
    opts.energy_tol = 1.0e-10;
    opts.execution.cpu_threads = 1U;
    const auto result = run(opts);
    REQUIRE(result.status == Status::converged);
    const auto csfs = all_csfs(4U, {0, 4, PG{}});
    std::vector<std::vector<double>> roots;
    for (const auto& root : result.roots) {
        roots.push_back(csf_coefficients(*root.wf, csfs));
        double weight = 0.0;
        for (const auto c : roots.back())
            weight += c * c;
        REQUIRE(weight == Approx(1.0).margin(1.0e-10));
    }
    // The roots are orthogonal in the CSF basis too.
    for (std::size_t i = 0; i < roots.size(); ++i)
        for (std::size_t j = i + 1U; j < roots.size(); ++j) {
            double dot = 0.0;
            for (std::size_t k = 0; k < csfs.size(); ++k)
                dot += roots[i][k] * roots[j][k];
            REQUIRE(dot == Approx(0.0).margin(1.0e-8));
        }
}

TEST_CASE("CSF coefficients reject symmetry-forbidden CSFs", "[csf][dmrg]") {
    DMRGOpts opts{FcidumpText{"&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,2, ISYM=1 &END\n"
                              " -1.0 1 1 0 0\n -0.5 2 2 0 0\n 0.3 1 1 1 1\n 0.3 2 2 2 2\n"
                              " 0.1 1 1 2 2\n 0.05 1 2 1 2\n 0.0 0 0 0 0\n"},
                  Su2Sector{0, 1}};
    opts.max_bond_dims = {4U};
    opts.execution.cpu_threads = 1U;
    const auto result = run(opts);
    REQUIRE(result.status == Status::converged);
    const auto& wf = *result.roots.front().wf;
    const std::vector<std::string> allowed{"20", "02"};
    const auto c = csf_coefficients(wf, allowed);
    REQUIRE(c[0] * c[0] + c[1] * c[1] == Approx(1.0).margin(1.0e-10));
    const std::vector<std::string> forbidden{"20", "ud"};
    REQUIRE_THROWS_WITH(
        csf_coefficients(wf, forbidden),
        Catch::Matchers::ContainsSubstring("CSF 1 'ud' is symmetry-forbidden: its irrep is 2"));
}
