"""Compare a world split over MPI processes with the same world on one process.

The cases are in mpi/dist_case.py. They run with mpirun on one GPU (the
processes share it), so this checks correctness, not speed.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from mumaxplus import _cpp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "mpi"))
import dist_case  # noqa: E402

needs_mpirun = pytest.mark.skipif(
    not _cpp.MPI or shutil.which("mpirun") is None,
    reason="needs a build with MUMAXPLUS_MPI=1 and mpirun",
)

CASE_SCRIPT = os.path.join(os.path.dirname(__file__), "mpi", "dist_case.py")


def run_split(case, nproc, tmp_path):
    out = tmp_path / f"{case}-{nproc}.npz"
    # only the launcher environment: pytest may run under another MPI job
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMI"))}
    cmd = ["mpirun", "--oversubscribe", "-np", str(nproc), sys.executable, CASE_SCRIPT]
    result = subprocess.run(
        cmd + [case, str(out)], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return np.load(out)


# values that must be bitwise equal; the rest are sums in a different order
EXACT = {"m", "grid", "h", "geometry", "regions", "time", "timestep"}
EXACT |= {"msat", "dmi", "exchange", "ovf_m", "ovf_msat", "h_mel", "u", "v"}
EXACT |= {"force0", "stress0", "poynting0"}


@needs_mpirun
@pytest.mark.parametrize("nproc", [2, 3])
@pytest.mark.parametrize(
    "case",
    [
        "roundtrip",
        "exchange",
        "evolve",
        "evolve_pbc",
        "dmi_callable",
        "magnetoelastic_rigid",
        "elastic_evolve",
        "elastic_evolve_pbc",
        "ovf",
    ],
)
def test_split_equals_single(case, nproc, tmp_path, monkeypatch):
    split = run_split(case, nproc, tmp_path)
    monkeypatch.setattr(dist_case, "WORKDIR", str(tmp_path))
    single = dist_case.run(case, False)
    for key, wanted in single.items():
        if key in EXACT:
            assert np.array_equal(split[key], wanted), key
        else:
            assert np.allclose(split[key], wanted, rtol=1e-5, atol=0), key


@needs_mpirun
@pytest.mark.parametrize("nproc", [2, 3])
def test_minimize_split_equals_single(nproc, tmp_path):
    # not bitwise: the minimizer step uses sums over all cells, in another order
    split = run_split("minimize", nproc, tmp_path)
    single = dist_case.run("minimize", False)
    assert np.allclose(split["m"], single["m"], rtol=0, atol=1e-6)
    assert np.allclose(split["energy"], single["energy"], rtol=1e-5, atol=0)


@needs_mpirun
@pytest.mark.parametrize("nproc", [2, 3, 5])
@pytest.mark.parametrize(
    "case", ["demag", "demag_pbc", "demag_thin", "demag_narrow", "evolve_demag"]
)
def test_demag_split_equals_single(case, nproc, tmp_path):
    # another FFT: equal up to rounding, relative to the largest value
    split = run_split(case, nproc, tmp_path)
    single = dist_case.run(case, False)
    for key, wanted in single.items():
        error = np.max(np.abs(split[key] - wanted)) / np.max(np.abs(wanted))
        assert error < 2e-6, (key, error)


@needs_mpirun
def test_refusals(tmp_path):
    messages = run_split("refusals", 2, tmp_path)
    assert "rows (y) per MPI rank" in str(messages["few_rows"])
    assert "only the demag field" in str(messages["stray_field_on_grid"])
    assert "one ferromagnet only" in str(messages["two_magnets"])
    assert "periodic boundaries must be given" in str(messages["set_pbc"])


def test_distributed_on_one_process():
    # without mpirun, distributed=True is the plain world
    split, single = dist_case.run("evolve", True), dist_case.run("evolve", False)
    for key, wanted in single.items():
        assert np.array_equal(split[key], wanted), key


def test_gpu_memory_pool():
    from mumaxplus import Ferromagnet, Grid, World

    world = World((1e-9, 1e-9, 1e-9))
    magnet = Ferromagnet(world, Grid((32, 16, 2)))
    magnet.demag_field.eval()
    allocated, peak = _cpp.gpu_memory_pool()
    assert allocated >= 3 * 32 * 16 * 2 * 4  # at least m in single precision
    assert peak >= allocated
