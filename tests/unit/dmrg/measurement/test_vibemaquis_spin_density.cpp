// Spin-density matrices of the M = S member from the spin-free 1- and 2-RDM: exact limits,
// agreement with the full 2-RDM partial trace, and determinant-FCI references.
#include "dmrg/measurement/rdm_measurement.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace api = vibemaquis;

// Three orbitals with mixing one-body terms, so the open-shell densities are not diagonal.
std::string three_orbitals(int nelec, int ms2) {
    return "&FCI NORB=3, NELEC=" + std::to_string(nelec) + ", MS2=" + std::to_string(ms2) +
           ", ORBSYM=1,1,1, ISYM=1 &END\n"
           " 0.70 1 1 1 1\n 0.60 2 2 2 2\n 0.65 3 3 3 3\n"
           " 0.40 1 1 2 2\n 0.35 1 1 3 3\n 0.38 2 2 3 3\n"
           " 0.08 1 2 1 2\n 0.06 1 3 1 3\n 0.07 2 3 2 3\n"
           " 0.03 1 1 1 2\n 0.02 2 2 2 3\n"
           " -1.20 1 1 0 0\n -0.90 2 2 0 0\n -0.70 3 3 0 0\n"
           " -0.15 1 2 0 0\n -0.10 2 3 0 0\n 0.05 1 3 0 0\n"
           " 0.0 0 0 0 0\n";
}

api::DMRGResult solve(api::FcidumpSource source, std::size_t nroots, std::size_t bond_dim) {
    api::DMRGOpts opts{std::move(source), api::Su2Sector{}};
    opts.max_bond_dims = {bond_dim};
    opts.nroots = nroots;
    opts.energy_tol = 1.0e-11;
    opts.davidson_tol = 1.0e-9;
    opts.discarded_weight_cutoff = 0.0;
    opts.max_sweeps = 40U;
    auto result = api::run(opts);
    if (!api::succeeded(result.status) || result.roots.size() != nroots)
        throw std::runtime_error("spin-density fixture did not converge");
    return result;
}

std::vector<double> values(const api::DenseRDMTensor& tensor) {
    return {tensor.values().begin(), tensor.values().end()};
}

// Eigenvalues of a symmetric row-major n x n matrix by cyclic Jacobi rotations, ascending.
std::vector<double> eigenvalues(std::vector<double> a, std::size_t n) {
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = p + 1; q < n; ++q)
                off += a[p * n + q] * a[p * n + q];
        if (off < 1e-30)
            break;
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = p + 1; q < n; ++q) {
                if (std::abs(a[p * n + q]) < 1e-300)
                    continue;
                const double theta = (a[q * n + q] - a[p * n + p]) / (2 * a[p * n + q]);
                const double t =
                    (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (std::size_t k = 0; k < n; ++k) {
                    const double kp = a[k * n + p], kq = a[k * n + q];
                    a[k * n + p] = c * kp - s * kq;
                    a[k * n + q] = s * kp + c * kq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double pk = a[p * n + k], qk = a[q * n + k];
                    a[p * n + k] = c * pk - s * qk;
                    a[q * n + k] = s * pk + c * qk;
                }
            }
    }
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i)
        out[i] = a[i * n + i];
    std::ranges::sort(out);
    return out;
}

// Checks every property the spin density of any spin eigenfunction must have.
void check_invariants(std::span<const double> q, std::size_t l, int spin_twice) {
    double trace = 0.0;
    for (std::size_t p = 0; p < l; ++p) {
        trace += q[p * l + p];
        for (std::size_t r = 0; r < l; ++r)
            CHECK(q[p * l + r] == q[r * l + p]);
    }
    CHECK(std::abs(trace - spin_twice) < 1e-9);
    for (const double mu : eigenvalues({q.begin(), q.end()}, l)) {
        CHECK(mu >= -1.0 - 1e-9);
        CHECK(mu <= 1.0 + 1e-9);
    }
}

// Q from the measured full 2-RDM: the formula applied to rdm12(), independently of the probes.
std::vector<double> from_rdm12(const api::WF& wf, int nelec, int spin_twice) {
    const auto rdms = api::rdm12(wf);
    const auto l = wf.norbitals();
    const auto g2 = rdms.rdm2.values();
    std::vector<double> exchange(l * l, 0.0);
    for (std::size_t p = 0; p < l; ++p)
        for (std::size_t q = 0; q < l; ++q)
            for (std::size_t k = 0; k < l; ++k)
                exchange[p * l + q] += g2[((p * l + k) * l + k) * l + q];
    return api::measurement_detail::spin_density_from_rdm12(rdms.rdm1.values(), exchange, l, nelec,
                                                            spin_twice);
}
} // namespace

TEST_CASE("spin density of a high-spin single CSF is the identity on its open shells",
          "[vibemaquis][spin-density]") {
    // CAS(3,3) quartet: one CSF, every orbital singly occupied with parallel spins.
    const auto result = solve(api::FcidumpText{three_orbitals(3, 3)}, 1U, 8U);
    const auto q = values(api::spin_density(*result.roots[0].wf));
    REQUIRE(q.size() == 9U);
    for (std::size_t p = 0; p < 3; ++p)
        for (std::size_t r = 0; r < 3; ++r)
            CHECK(std::abs(q[p * 3 + r] - (p == r ? 1.0 : 0.0)) < 1e-10);
}

TEST_CASE("spin density matches the partial trace of the full 2-RDM",
          "[vibemaquis][spin-density]") {
    // CAS(3,3) doublets: correlated, with off-diagonal spin density.
    const auto result = solve(api::FcidumpText{three_orbitals(3, 1)}, 2U, 16U);
    for (const auto& root : result.roots) {
        const auto tensor = api::spin_density(*root.wf);
        REQUIRE(tensor.particle_rank() == 1U);
        REQUIRE(tensor.norbitals() == 3U);
        const auto q = values(tensor);
        const auto expected = from_rdm12(*root.wf, 3, 1);
        double off_diagonal = 0.0;
        for (std::size_t i = 0; i < q.size(); ++i) {
            CHECK(std::abs(q[i] - expected[i]) < 1e-10);
            if (i % 4 != 0)
                off_diagonal = std::max(off_diagonal, std::abs(q[i]));
        }
        CHECK(off_diagonal > 1e-4);
        check_invariants(q, 3, 1);
    }
}

TEST_CASE("spin density of the N2 singlet vanishes everywhere", "[vibemaquis][spin-density]") {
    const auto result = solve(
        api::FcidumpPath{VM_TEST_SOURCE_DIR "/tests/data/spin_density/n2_r1.6_sto3g_cas66.fcidump"},
        1U, 256U);
    const auto& wf = *result.roots[0].wf;
    for (const double x : values(api::spin_density(wf)))
        CHECK(x == 0.0);
    // The shortcut is the theory: (2 - N/2) G1[p,q] = sum_k G2[p,k,k,q] for any singlet, here
    // from the measured 2-RDM of a strongly correlated (stretched) N2.
    const auto rdms = api::rdm12(wf);
    const std::size_t l = 6;
    const auto g1 = rdms.rdm1.values();
    const auto g2 = rdms.rdm2.values();
    for (std::size_t p = 0; p < l; ++p)
        for (std::size_t q = 0; q < l; ++q) {
            double exchange = 0.0;
            for (std::size_t k = 0; k < l; ++k)
                exchange += g2[((p * l + k) * l + k) * l + q];
            CHECK(std::abs((2.0 - 6.0 / 2) * g1[p * l + q] - exchange) < 1e-9);
        }
}

TEST_CASE("spin densities of the four state-averaged Mn3O4 quartets match determinant FCI",
          "[vibemaquis][spin-density]") {
    // OpenMolcas CAS(9,9) of a Mn3O4 cluster; the four lowest quartets lie within 0.9 mEh.
    // The references are rho_alpha - rho_beta at M = 3/2 from PySCF determinant FCI
    // (direct_spin1 with fix_spin_, conv_tol 1e-13): the diagonal and the spectrum per root.
    // D = 512 holds the CAS(9,9) quartet space exactly.
    const std::array<double, 4> energies{-4978.4089666569, -4978.4085482427, -4978.4082524098,
                                         -4978.4081118197};
    const std::array<std::array<double, 9>, 4> diagonals{{
        {0.8011862357, 0.7973466290, 0.8000288960, 0.7973589166, 0.8000644864, 0.8012075448,
         -0.5986738977, -0.5986778066, -0.5998410042},
        {0.4048919430, 0.3964650018, 0.3973360851, 0.3969027915, 0.3978347632, 0.4053273359,
         0.1961148424, 0.1961365811, 0.2089906560},
        {0.1344548656, 0.1313134115, 0.1308261085, 0.1339820784, 0.1335198673, 0.1371456517,
         0.7303936698, 0.7304317935, 0.7379325536},
        {0.0032097177, 0.0002992678, 0.0026447432, -0.0028645757, -0.0005040765, 0.0000282708,
         0.9987866930, 0.9987667869, 0.9996331727},
    }};
    const std::array<std::array<double, 9>, 4> spectra{{
        {-0.5998764986, -0.5990173687, -0.5983018109, 0.7935404633, 0.7949405504, 0.8011750833,
         0.8012058958, 0.8030269666, 0.8033067188},
        {0.1932580087, 0.1987863706, 0.2091963823, 0.3960846980, 0.3967066342, 0.3969794548,
         0.3975019482, 0.4055106606, 0.4059758425},
        {0.1292919045, 0.1319854288, 0.1324658158, 0.1347792109, 0.1352277377, 0.1374858169,
         0.7286073887, 0.7320986573, 0.7380580393},
        {-0.0056001138, -0.0024559521, 0.0000266120, 0.0022250950, 0.0032088004, 0.0053990433,
         0.9985156435, 0.9990218337, 0.9996590379},
    }};
    const auto result =
        solve(api::FcidumpPath{VM_TEST_SOURCE_DIR "/examples/mn3o4_cas99.fcidump"}, 4U, 512U);
    REQUIRE(result.roots.size() == 4U);
    constexpr std::size_t l = 9;
    for (std::size_t root = 0; root < 4; ++root) {
        INFO("root " << root);
        CHECK(std::abs(*result.roots[root].energy - energies[root]) < 1e-7);
        const auto q = values(api::spin_density(*result.roots[root].wf));
        REQUIRE(q.size() == l * l);
        check_invariants(q, l, 3);
        for (std::size_t p = 0; p < l; ++p)
            CHECK(std::abs(q[p * l + p] - diagonals[root][p]) < 1e-6);
        const auto mu = eigenvalues(q, l);
        for (std::size_t p = 0; p < l; ++p)
            CHECK(std::abs(mu[p] - spectra[root][p]) < 1e-6);
    }
}
