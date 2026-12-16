# Agent instructions

## Commits

Write commit messages in the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
format.

Mark a breaking change with `!` after the type (`feat!:`, `fix!:`) and a `BREAKING CHANGE:` footer
that says what users must change. A change is breaking when existing inputs, scripts or files stop
working or start meaning something else:

- TOML keys: renamed, removed, a new meaning, or a new default that changes results
- Python API: `vibemaquis` and `vibemaquis.pyscf` names, arguments and return values
- C++ API: anything in `include/vibemaquis/`
- Output files: the result YAML, measurement HDF5 files, and checkpoints an older version wrote
- CLI options and exit codes

Additions that leave existing use unchanged are `feat:`. Every user-visible change, breaking or not,
gets a line for the release notes in the pull request description.

## Common changes and the files they touch

A change is complete only when every place in its row is updated in the same pull request.

| Change | Touch | Then check |
| --- | --- | --- |
| New or changed TOML key | `src/frontend/frontend_schema.hpp` (type, default, description), `src/frontend/configuration.cpp` (mapping to `DMRGOpts`), the key's section in `docs/user/input.md` | `scripts/generate_toml_docs.py --check`, then regenerate `docs/outputs/params.txt` |
| Same option in Python | `include/vibemaquis/dmrg.hpp`, `python/bindings/dmrg_options_bindings.cpp`, `python/vibemaquis/__init__.py` (and `python/vibemaquis/pyscf.py` when `DMRGCI`/`DMRGSCF` pass it on) | `tests/python`, `docs/user/python.md` |
| New user-facing feature | the code, one terse entry in `docs/user/features.md`, detailed rules in the reference page | `make docs` |
| New measurement | `src/dmrg/measurement`, the `measure.*` keys, `docs/user/output.md` | RDM tests in `tests/unit`, compare against a single-process run |
| Change to what the CLI prints | `src/frontend` | regenerate `docs/outputs/*.txt` |

## Generated files

Never edit these by hand: change the generator or its input, regenerate, and commit both.

| Files | Regenerate with | Checked by |
| --- | --- | --- |
| SU(2) tables, `src/**/*_table.inc` and `su2_rdm_tables.inc` | the generators in `tools/su2_local_oracle` and `tools/su2_rdm_codegen` | `make check-tables` (identical output), `make check-oracles` (symbolic suite) |
| Key tables in `docs/user/input.md`, between the `GENERATED TOML KEYS` markers | `python3 scripts/generate_toml_docs.py` | CTest `vibemaquis_toml_docs_current` |
| Example outputs in `docs/outputs/*.txt` | `python3 scripts/regenerate_doc_outputs.py --executable build/default/vibemaquis` | CTest `vibemaquis_doc_outputs` |
| `uv.lock` | `uv lock` after changing `pyproject.toml` | review the diff |

The prose around the generated key tables in `input.md` is written by hand: a new key needs its own
place and description there.

## Correctness

A change that can move energies or RDMs needs evidence that they did not move, or a stated reason why
they should.

| Change | Evidence |
| --- | --- |
| Solver, sweep, Hamiltonian or symmetry code | `make check-cas44` (pinned CAS(4,4) energies, static and shared builds) |
| Anything that changes results on small systems | `benchmarks/accuracy`: 42 active spaces against full-CI energies, with `run_dmrg.py` then `compare.py` |
| GPU or multi-GPU code | the same input as one CPU process and as the GPU or multi-rank run; converged energies agree to about 1e-9 Eh |
| Measurements and RDMs | RDM tests in `tests/unit`, plus the same comparison against one process |

- Compare converged runs only: short, unconverged multi-rank runs can differ by up to about 1e-5 Eh
  because GPUs sum in varying order.
- A reference value changes only with the reason in the commit message.

## Performance

Judge a performance change from the per-phase timing tables in the result YAML of a fixed reference
case, before and after the change on the same hardware.

- Reference cases: the one-sweep inputs in `benchmarks/perf` (N2 D7000, coronene D6000, FeMoco
  CAS(54,54) and CAS(113,76) at D3072, P450 D4096), or a smaller case of your own that you keep fixed.
- Compare the phase that changed (for example Davidson, planning, boundary, split), not only the total
  wall time.
- Report seconds and the energy of both runs: a faster run with a different energy is a different
  computation.
- Restarting both runs from the same checkpoint gives a fair one-sweep comparison.
- Differences of about 2 % are within node-to-node noise: do not claim them without repeats.

## Build and test

Run the smallest selection while iterating, and `make lint` plus `make check` once the diff is stable.

```sh
uv sync --extra test --extra pyscf                 # .venv with PyYAML, pytest, PySCF
make lint
make check STRICT="-DVM_WARNINGS_AS_ERRORS=ON -DPython3_EXECUTABLE=$PWD/.venv/bin/python"
make focus TEST='<ctest regex>'                    # while iterating
uv run pytest -q tests/python                      # Python and PySCF
make docs                                          # docs-only changes
```

- GPU code: `cmake --preset cuda` and `ctest --test-dir build/cuda`. Several GPUs or MPI: add
  `-DVM_ENABLE_MPI=ON` and run on a node with at least two GPUs.
- Changes to GPU memory handling or the NCCL version: also run `distributed-cuda-one-process` on two
  GPUs connected over PCIe with peer access. NVLink pairs pass even when NCCL is broken.
- On Slurm, start ctest through a shell, `srun … bash -c 'ctest …'`: a process started directly by
  `srun` has SIGCHLD blocked, and ctest then waits forever for finished tests.
- CI builds with GCC 11 to 14, Clang 16 and newer, libc++ 19 and Apple Clang. Use `JoiningThread`,
  not `std::jthread`. On macOS `Word` and `std::size_t` are different types, so never mix them in one
  `auto` declaration or one `std::max` list.
