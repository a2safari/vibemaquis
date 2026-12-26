#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
using namespace vibemaquis;

// CAS(5,3) doublet: three CSFs, 22u, 2u2 and u22. Exact diagonalization gives a degenerate
// pair spanned by 22u and u22 and, 2.44 mEh above it, 2u2 alone.
const std::filesystem::path fcidump =
    std::filesystem::path(VM_TEST_SOURCE_DIR) / "tests/data/refinement/cas3_5_doublet.fcidump";
constexpr double degenerate_energy = -18266.341399;
constexpr double upper_energy = -18266.338960;
// The references are given to six decimals.
constexpr double reference_tolerance = 2.0e-6;

std::filesystem::path temporary(std::string_view name) {
    return std::filesystem::temp_directory_path() /
           ("vibemaquis-refinement-" + std::to_string(::getpid()) + "-" + std::string(name));
}

void cleanup(const std::filesystem::path& path) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(path.string() + ".tmp", ignored);
}

DMRGOpts doublet_opts() {
    DMRGOpts request{FcidumpPath{fcidump}, Su2Sector{1}};
    request.max_bond_dims = {16U};
    request.max_sweeps = 20U;
    request.energy_tol = 1.0e-10;
    request.davidson_tol = 1.0e-10;
    request.davidson_max_iterations = 64U;
    request.execution.cpu_threads = 1U;
    request.nroots = 3U;
    request.excited_method = MultiRootMethod::state_avg;
    return request;
}

// The state-averaged run a refinement starts from: its checkpoint at `path`.
DMRGResult state_averaged(const std::filesystem::path& path) {
    cleanup(path);
    auto request = doublet_opts();
    request.chkp.output = path;
    auto result = run(request);
    INFO(result.message);
    REQUIRE(succeeded(result.status));
    return result;
}

DMRGOpts refinement_opts(const std::filesystem::path& checkpoint,
                         std::vector<RefinementGroup> groups) {
    auto request = doublet_opts();
    request.init_method = InitMethod::chkp;
    request.init_chkp = checkpoint.string();
    request.refinement = std::move(groups);
    return request;
}

void require_orthonormal_roots(const DMRGResult& result) {
    for (std::size_t i = 0U; i < result.roots.size(); ++i)
        for (std::size_t j = 0U; j < i; ++j)
            REQUIRE(std::abs(overlap(*result.roots[i].wf, *result.roots[j].wf)) < 1.0e-8);
}

void require_refined_from(const DMRGResult& result, const DMRGResult& averaged) {
    for (std::size_t root = 0U; root < result.roots.size(); ++root) {
        const auto& refined = result.roots[root];
        REQUIRE(refined.root_index == root);
        REQUIRE(refined.state_avg_energy);
        REQUIRE(*refined.state_avg_energy == Catch::Approx(*averaged.roots[root].energy));
        // A refined root is variational in a space that contains its starting state.
        REQUIRE(*refined.energy <= *refined.state_avg_energy + 1.0e-9);
    }
}

} // namespace

TEST_CASE("refinement validates its groups before reading the checkpoint",
          "[vibemaquis][refinement][validation]") {
    const auto fails = [](const DMRGOpts& request, std::string_view expected) {
        const auto result = run(request);
        INFO(result.message);
        REQUIRE(result.status == Status::validation_failed);
        REQUIRE(result.message.find(expected) != std::string::npos);
    };
    const auto missing = temporary("never-written.h5");
    auto request = refinement_opts(missing, {{0U, 0U}, {1U, 2U}});

    auto fresh = request;
    fresh.init_method = InitMethod::random;
    fresh.init_chkp.clear();
    fails(fresh, "requires dmrg.init.method = \"chkp\"");

    auto one_root = request;
    one_root.init_chkp_root = 1U;
    fails(one_root, "takes no dmrg.init.chkp_root");

    auto sequential = request;
    sequential.excited_method = MultiRootMethod::sequential;
    fails(sequential, "dmrg.roots.method = \"state_avg\"");

    auto gap = request;
    gap.refinement = {{0U, 0U}, {2U, 2U}};
    fails(gap, "group 1 of [0, 2] should start at root 1");

    auto overlapping = request;
    overlapping.refinement = {{0U, 1U}, {1U, 2U}};
    fails(overlapping, "group 1 of [[0, 1], [1, 2]] should start at root 2");

    auto reversed = request;
    reversed.refinement = {{0U, 0U}, {2U, 1U}};
    fails(reversed, "should start at root 1");

    auto beyond = request;
    beyond.refinement = {{0U, 0U}, {1U, 3U}};
    fails(beyond, "should start at root 1");

    auto short_of = request;
    short_of.refinement = {{0U, 1U}};
    fails(short_of, "ends at root 1");

    REQUIRE(state_specific_refinement(3U) ==
            std::vector<RefinementGroup>{{0U, 0U}, {1U, 1U}, {2U, 2U}});
}

TEST_CASE("refinement keeps a degenerate pair together and refines the next root alone",
          "[vibemaquis][refinement]") {
    const auto checkpoint = temporary("doublet-sa.h5");
    const auto refined_path = temporary("doublet-refined.h5");
    const auto averaged = state_averaged(checkpoint);
    cleanup(refined_path);
    auto request = refinement_opts(checkpoint, {{0U, 1U}, {2U, 2U}});
    request.chkp.output = refined_path;
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(result.status == Status::converged);
    REQUIRE(result.restart == RestartKind::started);
    REQUIRE(result.excited_method == MultiRootMethod::sequential);
    REQUIRE(result.weights.empty());
    REQUIRE(result.warnings.empty());
    REQUIRE(result.roots.size() == 3U);

    REQUIRE(*result.roots[0].energy ==
            Catch::Approx(degenerate_energy).margin(reference_tolerance));
    REQUIRE(*result.roots[1].energy ==
            Catch::Approx(degenerate_energy).margin(reference_tolerance));
    REQUIRE(*result.roots[2].energy == Catch::Approx(upper_energy).margin(reference_tolerance));
    REQUIRE(result.roots[0].refinement_group == 0U);
    REQUIRE(result.roots[1].refinement_group == 0U);
    REQUIRE(result.roots[2].refinement_group == 1U);
    REQUIRE(result.roots[0].objective_kind == RootObjective::state_avg);
    REQUIRE(result.roots[2].objective_kind == RootObjective::constrained);
    require_refined_from(result, averaged);
    require_orthonormal_roots(result);

    // In this space only 2u2 has orbital 1 singly occupied: root 2 is 2u2 alone, occupations
    // (2, 1, 2), and the pair lies in the plane of 22u and u22, orbital 1 doubly occupied. The
    // pair is a rotation of the exact one, (0.72865, -0.68488) and (0.68488, 0.72865) on 22u
    // and u22: any orthonormal basis of that plane.
    const auto occupations = [](const WF& wf) {
        const auto density = rdm1(wf);
        const auto values = density.values();
        return std::array{values[0], values[4], values[8]};
    };
    const auto upper = occupations(*result.roots[2].wf);
    REQUIRE(upper[0] == Catch::Approx(2.0).margin(1.0e-8));
    REQUIRE(upper[1] == Catch::Approx(1.0).margin(1.0e-8));
    REQUIRE(upper[2] == Catch::Approx(2.0).margin(1.0e-8));
    for (std::size_t root = 0U; root < 2U; ++root) {
        const auto pair = occupations(*result.roots[root].wf);
        REQUIRE(pair[1] == Catch::Approx(2.0).margin(1.0e-8));
        REQUIRE(pair[0] + pair[2] == Catch::Approx(3.0).margin(1.0e-8));
    }

    // The checkpoint holds every refined root, readable one at a time.
    for (std::size_t root = 0U; root < 3U; ++root) {
        const auto stored = load_wf(refined_path.string(), root);
        REQUIRE(stored.energy());
        REQUIRE(*stored.energy() == Catch::Approx(*result.roots[root].energy).margin(1.0e-10));
        REQUIRE(std::abs(overlap(stored, *result.roots[root].wf)) ==
                Catch::Approx(1.0).margin(1.0e-10));
    }
    cleanup(checkpoint);
    cleanup(refined_path);
}

TEST_CASE("refinement projects a state-averaged group against the roots refined before it",
          "[vibemaquis][refinement]") {
    const auto checkpoint = temporary("doublet-sa-split.h5");
    const auto averaged = state_averaged(checkpoint);
    // The degenerate pair split between groups: correct energies, and a warning.
    const auto result = run(refinement_opts(checkpoint, {{0U, 0U}, {1U, 2U}}));
    INFO(result.message);
    REQUIRE(result.status == Status::converged);
    REQUIRE(*result.roots[0].energy ==
            Catch::Approx(degenerate_energy).margin(reference_tolerance));
    REQUIRE(*result.roots[1].energy ==
            Catch::Approx(degenerate_energy).margin(reference_tolerance));
    REQUIRE(*result.roots[2].energy == Catch::Approx(upper_energy).margin(reference_tolerance));
    REQUIRE(result.roots[0].objective_kind == RootObjective::physical);
    REQUIRE(result.roots[1].refinement_group == 1U);
    REQUIRE(result.roots[2].refinement_group == 1U);
    require_refined_from(result, averaged);
    require_orthonormal_roots(result);
    REQUIRE(result.warnings.size() == 1U);
    REQUIRE(result.warnings.front().kind == WarningKind::refinement);
    REQUIRE(result.warnings.front().message.find("roots 0 and 1 are degenerate") !=
            std::string::npos);
    cleanup(checkpoint);
}

TEST_CASE("refinement needs a state-averaged checkpoint of its root count",
          "[vibemaquis][refinement][validation]") {
    const auto checkpoint = temporary("doublet-sa-count.h5");
    (void)state_averaged(checkpoint);
    auto request = refinement_opts(checkpoint, {{0U, 0U}, {1U, 1U}});
    request.nroots = 2U;
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(result.status == Status::validation_failed);
    REQUIRE(result.message.find("root count") != std::string::npos);
    cleanup(checkpoint);
}

TEST_CASE("a state-averaged group after a refined root matches sequential roots without truncation",
          "[vibemaquis][refinement]") {
    // C2 CAS(6,6): six sites, so the projections of earlier roots are carried through real
    // environments. The refinement's bond dimension is above the exact one, so its roots must be
    // the sequential method's eigenstates, including the degenerate pair 1 and 2.
    DMRGOpts request{FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                 "tests/data/c2-ccpvdz-cas66.fcidump"},
                     Su2Sector{0}};
    request.max_bond_dims = {200U};
    request.max_sweeps = 10U;
    request.energy_tol = 1.0e-10;
    request.davidson_tol = 1.0e-9;
    request.execution.cpu_threads = 1U;
    request.nroots = 4U;

    auto sequential = request;
    sequential.excited_method = MultiRootMethod::sequential;
    const auto exact = run(sequential);
    INFO(exact.message);
    REQUIRE(exact.status == Status::converged);

    const auto checkpoint = temporary("c2-sa.h5");
    cleanup(checkpoint);
    // A truncated state-averaged start: the refined root 0 then differs from the stored one, so
    // the group starts with a component along it that only the projection removes. Below 24 the
    // start lacks sectors that sweeps from it cannot reach, and root 0 converges above the
    // ground state, as from any checkpoint start of a single root.
    auto averaged = request;
    averaged.max_bond_dims = {24U};
    averaged.chkp.output = checkpoint;
    const auto start = run(averaged); // converged or stopped at max_sweeps: either is a start
    INFO(start.message);
    REQUIRE((start.status == Status::converged || start.status == Status::max_sweeps));
    REQUIRE(std::filesystem::exists(checkpoint));

    auto refinement = request;
    refinement.init_method = InitMethod::chkp;
    refinement.init_chkp = checkpoint.string();
    refinement.refinement = {{0U, 0U}, {1U, 3U}};
    const auto result = run(refinement);
    INFO(result.message);
    REQUIRE(result.status == Status::converged);
    REQUIRE(result.roots.size() == 4U);
    for (std::size_t root = 0U; root < 4U; ++root) {
        INFO("root " << root);
        REQUIRE(*result.roots[root].energy ==
                Catch::Approx(*exact.roots[root].energy).margin(1.0e-8));
        // Converged in a few sweeps, not stalled at max_sweeps.
        REQUIRE(result.roots[root].sweeps.size() <= 8U);
    }
    require_orthonormal_roots(result);
    cleanup(checkpoint);
}

TEST_CASE("an unconverged refinement's checkpoint continues as a sequential run",
          "[vibemaquis][refinement][chkp]") {
    // The roots of a state-averaged group keep that group's wider bonds; the checkpoint must
    // hold them as single roots, the last one gauged for the sweep its cursor names.
    const std::filesystem::path c2 =
        std::filesystem::path(VM_TEST_SOURCE_DIR) / "tests/data/c2-ccpvdz-cas66.fcidump";
    DMRGOpts request{FcidumpPath{c2}, Su2Sector{0}};
    request.max_bond_dims = {200U};
    request.energy_tol = 1.0e-10;
    request.davidson_tol = 1.0e-9;
    request.execution.cpu_threads = 1U;
    request.nroots = 4U;

    const auto start = temporary("c2-sa-continued.h5");
    cleanup(start);
    auto averaged = request;
    averaged.max_bond_dims = {24U};
    averaged.max_sweeps = 10U;
    averaged.chkp.output = start;
    (void)run(averaged);
    REQUIRE(std::filesystem::exists(start));

    for (const std::size_t sweeps : {2U, 3U}) {
        for (const auto& groups : {std::vector<RefinementGroup>{{0U, 0U}, {1U, 3U}},
                                   std::vector<RefinementGroup>{{0U, 0U}, {1U, 2U}, {3U, 3U}}}) {
            INFO("sweeps " << sweeps << ", groups " << groups.size());
            const auto refined_path = temporary("c2-refined-continued.h5");
            cleanup(refined_path);
            auto refinement = request;
            refinement.max_sweeps = sweeps;
            refinement.init_method = InitMethod::chkp;
            refinement.init_chkp = start.string();
            refinement.refinement = groups;
            refinement.chkp.output = refined_path;
            const auto refined = run(refinement);
            INFO(refined.message);
            REQUIRE(refined.status == Status::max_sweeps);
            for (std::size_t root = 0U; root < 4U; ++root)
                REQUIRE(std::abs(overlap(load_wf(refined_path.string(), root),
                                         *refined.roots[root].wf)) ==
                        Catch::Approx(1.0).margin(1.0e-10));

            auto continuation = request;
            continuation.excited_method = MultiRootMethod::sequential;
            continuation.max_sweeps = 20U;
            continuation.chkp.restart = refined_path;
            const auto continued = run(continuation);
            INFO(continued.message);
            REQUIRE(continued.restart == RestartKind::continued);
            REQUIRE(
                (continued.status == Status::converged || continued.status == Status::max_sweeps));
            // The last root resumes where the refinement left it.
            REQUIRE(*continued.roots.back().energy ==
                    Catch::Approx(*refined.roots.back().energy).margin(1.0e-8));
            cleanup(refined_path);
        }
    }
    cleanup(start);
}

TEST_CASE("a refined state-averaged group with projections reports no stability check",
          "[vibemaquis][refinement]") {
    const auto checkpoint = temporary("doublet-sa-stability.h5");
    (void)state_averaged(checkpoint);
    auto request = refinement_opts(checkpoint, {{0U, 0U}, {1U, 2U}});
    request.stability_check = true;
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(result.status == Status::converged);
    REQUIRE(result.roots[0].instabilities == 0U); // checked: the root was refined alone
    REQUIRE_FALSE(result.roots[1].instabilities); // not checked: projected group
    REQUIRE_FALSE(result.roots[2].instabilities);
    auto first = refinement_opts(checkpoint, {{0U, 1U}, {2U, 2U}});
    first.stability_check = true;
    const auto leading = run(first);
    INFO(leading.message);
    REQUIRE(leading.status == Status::converged);
    // A group with no earlier roots has nothing projected out and is checked.
    REQUIRE(leading.roots[0].instabilities == 0U);
    REQUIRE(leading.roots[1].instabilities == 0U);
    cleanup(checkpoint);
}

TEST_CASE("a refinement saves every refined group and resumes after the saved ones",
          "[vibemaquis][refinement][chkp]") {
    DMRGOpts request{FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                 "tests/data/c2-ccpvdz-cas66.fcidump"},
                     Su2Sector{0}};
    request.max_bond_dims = {200U};
    request.max_sweeps = 20U;
    request.energy_tol = 1.0e-10;
    request.davidson_tol = 1.0e-9;
    request.execution.cpu_threads = 1U;
    request.nroots = 4U;
    const auto start = temporary("c2-sa-resume.h5");
    const auto saved = temporary("c2-refined-resume.h5");
    cleanup(start);
    auto averaged = request;
    averaged.max_bond_dims = {24U};
    averaged.max_sweeps = 10U;
    averaged.chkp.output = start;
    (void)run(averaged);
    REQUIRE(std::filesystem::exists(start));

    const std::vector<RefinementGroup> groups{{0U, 0U}, {1U, 2U}, {3U, 3U}};
    auto refinement = request;
    refinement.init_method = InitMethod::chkp;
    refinement.init_chkp = start.string();
    refinement.refinement = groups;
    const auto whole = run(refinement);
    INFO(whole.message);
    REQUIRE(whole.status == Status::converged);
    refinement.chkp.output = saved;

    // The run dies when it begins the group of root `next`: every group before it is on disk.
    for (const std::size_t next : {1U, 3U}) {
        INFO("stopped before root " << next);
        cleanup(saved);
        auto stopped = refinement;
        stopped.progress_callback = [&](const ProgressEvent& event) {
            if (progress_stage(event) == ProgressStage::root_begin &&
                progress_root_index(event) == next)
                throw std::runtime_error("stopped");
        };
        REQUIRE_FALSE(published(run(stopped).status));
        for (std::size_t root = 0U; root < 4U; ++root) {
            if (root >= next) {
                REQUIRE_THROWS(load_wf(saved.string(), root));
                continue;
            }
            const auto stored = load_wf(saved.string(), root);
            REQUIRE(*stored.energy() == Catch::Approx(*whole.roots[root].energy).margin(1.0e-10));
            REQUIRE(stored.converged() == true);
        }

        auto resumed = refinement;
        resumed.chkp.restart = saved;
        std::vector<std::size_t> swept;
        resumed.progress_callback = [&](const ProgressEvent& event) {
            if (progress_stage(event) == ProgressStage::root_begin)
                swept.push_back(*progress_root_index(event));
        };
        const auto result = run(resumed);
        INFO(result.message);
        REQUIRE(result.status == Status::converged);
        REQUIRE(result.restart == RestartKind::continued);
        REQUIRE(result.warnings.size() == whole.warnings.size());
        REQUIRE(result.roots.size() == 4U);
        for (std::size_t root = 0U; root < 4U; ++root) {
            INFO("root " << root);
            const auto& refined = result.roots[root];
            // The saved roots are not swept again.
            REQUIRE(refined.sweeps.empty() == (root < next));
            REQUIRE(*refined.energy == Catch::Approx(*whole.roots[root].energy).margin(1.0e-9));
            REQUIRE(refined.objective_kind == whole.roots[root].objective_kind);
            REQUIRE(*refined.objective ==
                    Catch::Approx(*whole.roots[root].objective).margin(1.0e-9));
            REQUIRE(refined.refinement_group == whole.roots[root].refinement_group);
            REQUIRE(refined.state_avg_energy == whole.roots[root].state_avg_energy);
        }
        require_orthonormal_roots(result);
        // The finished checkpoint holds every root; resuming it sweeps nothing.
        const auto again = run(resumed);
        INFO(again.message);
        REQUIRE(again.status == Status::converged);
        for (std::size_t root = 0U; root < 4U; ++root) {
            REQUIRE(again.roots[root].sweeps.empty());
            REQUIRE(std::abs(overlap(*again.roots[root].wf, *result.roots[root].wf)) ==
                    Catch::Approx(1.0).margin(1.0e-10));
        }
    }

    // Later groups and the controls of the roots still to refine may change; the saved roots stay.
    cleanup(saved);
    auto stopped = refinement;
    stopped.progress_callback = [&](const ProgressEvent& event) {
        if (progress_stage(event) == ProgressStage::root_begin && progress_root_index(event) == 1U)
            throw std::runtime_error("stopped");
    };
    (void)run(stopped);
    auto changed = refinement;
    changed.chkp.restart = saved;
    changed.refinement = {{0U, 0U}, {1U, 3U}};
    changed.energy_tol = 1.0e-8;
    const auto regrouped = run(changed);
    INFO(regrouped.message);
    REQUIRE(regrouped.status == Status::converged);
    REQUIRE(regrouped.roots[0].sweeps.empty());
    REQUIRE(regrouped.roots[3].refinement_group == 1U);
    bool told = false;
    for (const auto& warning : regrouped.warnings)
        told |= warning.kind == WarningKind::restart &&
                warning.message.find("dmrg.sweeps.energy_tol") != std::string::npos;
    REQUIRE(told);
    cleanup(start);
    cleanup(saved);
}

TEST_CASE("a refinement resumes only from a refinement with the same leading groups",
          "[vibemaquis][refinement][validation]") {
    const auto start = temporary("doublet-sa-reject.h5");
    const auto saved = temporary("doublet-refined-reject.h5");
    (void)state_averaged(start);
    cleanup(saved);
    const auto fails = [](const DMRGOpts& request, std::string_view expected) {
        const auto result = run(request);
        INFO(result.message);
        REQUIRE(result.status == Status::validation_failed);
        REQUIRE(result.message.find(expected) != std::string::npos);
    };
    auto request = refinement_opts(start, {{0U, 1U}, {2U, 2U}});
    // Each group replaces the output: it must not be the start a resumed run reads again.
    auto overwriting = request;
    overwriting.chkp.output = start;
    fails(overwriting, "would overwrite its state-averaged checkpoint");

    request.chkp.output = saved;
    REQUIRE(succeeded(run(request).status));
    auto regrouped = request;
    regrouped.chkp.restart = saved;
    regrouped.refinement = {{0U, 0U}, {1U, 2U}};
    fails(regrouped, "must begin with the groups the checkpoint has refined, [[0, 1], 2]");

    // A plain sequential run's checkpoint has no refined groups.
    auto sequential = doublet_opts();
    sequential.excited_method = MultiRootMethod::sequential;
    sequential.chkp.output = saved;
    cleanup(saved);
    (void)run(sequential); // converged or not, it leaves a checkpoint
    REQUIRE(std::filesystem::exists(saved));
    auto resumed = request;
    resumed.chkp.restart = saved;
    fails(resumed, "requires the checkpoint of an earlier refinement");
    // Without a refinement, input.restart still excludes a checkpoint start.
    auto plain = resumed;
    plain.refinement.clear();
    fails(plain, "input.restart requires default dmrg.init");
    cleanup(start);
    cleanup(saved);
}

TEST_CASE("a refinement's states do not depend on writing its checkpoint",
          "[vibemaquis][refinement][chkp]") {
    // Only the writing rank of an MPI run has an output; every rank projects against its own copy
    // of the refined roots.
    DMRGOpts request{FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                 "tests/data/c2-ccpvdz-cas66.fcidump"},
                     Su2Sector{0}};
    request.max_bond_dims = {24U};
    request.max_sweeps = 10U;
    request.execution.cpu_threads = 1U;
    request.nroots = 4U;
    const auto start = temporary("c2-sa-written.h5");
    const auto saved = temporary("c2-refined-written.h5");
    cleanup(start);
    cleanup(saved);
    auto averaged = request;
    averaged.chkp.output = start;
    (void)run(averaged);
    request.max_bond_dims = {200U};
    request.init_method = InitMethod::chkp;
    request.init_chkp = start.string();
    request.refinement = {{0U, 0U}, {1U, 2U}, {3U, 3U}};
    const auto unwritten = run(request);
    request.chkp.output = saved;
    const auto written = run(request);
    INFO(written.message);
    REQUIRE(published(written.status));
    for (std::size_t root = 0U; root < 4U; ++root) {
        INFO("root " << root);
        REQUIRE(*written.roots[root].energy == *unwritten.roots[root].energy);
        const auto actual = rdm1(*written.roots[root].wf),
                   expected = rdm1(*unwritten.roots[root].wf);
        REQUIRE(std::ranges::equal(actual.values(), expected.values()));
    }
    cleanup(start);
    cleanup(saved);
}

TEST_CASE("a resumed refinement keeps an unconverged root and accepts a lower sweep limit",
          "[vibemaquis][refinement][chkp]") {
    const auto start = temporary("doublet-sa-limit.h5");
    const auto saved = temporary("doublet-refined-limit.h5");
    (void)state_averaged(start);
    cleanup(saved);
    auto request = refinement_opts(start, {{0U, 1U}, {2U, 2U}});
    request.chkp.output = saved;
    request.max_sweeps = 3U; // the shortest run that can converge has four
    auto stopped = request;
    stopped.progress_callback = [](const ProgressEvent& event) {
        if (progress_stage(event) == ProgressStage::root_begin && progress_root_index(event) == 2U)
            throw std::runtime_error("stopped");
    };
    REQUIRE_FALSE(published(run(stopped).status));
    request.chkp.restart = saved;
    request.max_sweeps = 2U;
    const auto result = run(request);
    INFO(result.message);
    REQUIRE(result.status == Status::max_sweeps);
    REQUIRE(result.roots.size() == 3U);
    REQUIRE(result.roots[0].status == Status::max_sweeps);
    REQUIRE(result.roots[0].sweeps.empty());
    REQUIRE(result.roots[2].sweeps.size() == 2U);
    std::size_t kept = 0U;
    for (const auto& warning : result.warnings)
        kept +=
            warning.message.find("is kept from the checkpoint unconverged") != std::string::npos;
    REQUIRE(kept == 2U);
    cleanup(start);
    cleanup(saved);
}
