"""Compare a world split over MPI processes with the same world on one process.

The cases are in mpi/dist_case.py. They run with mpirun on one GPU (the
processes share it), so this checks correctness, not speed.
"""

import json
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


def launcher_env():
    # only the launcher environment: pytest may run under another MPI job; keep
    # the MCA settings (such as OMPI_MCA_pml=ucx)
    return {
        k: v
        for k, v in os.environ.items()
        if k.startswith("OMPI_MCA_") or not k.startswith(("OMPI_", "PMI"))
    }


def run_split(case, nproc, tmp_path, extra_env={}):
    out = tmp_path / "-".join([case, str(nproc), *extra_env.values()])
    out = out.with_suffix(".npz")
    env = launcher_env()
    env.update(extra_env)
    cmd = ["mpirun", "--oversubscribe", "-np", str(nproc), sys.executable, CASE_SCRIPT]
    result = subprocess.run(
        cmd + [case, str(out)], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return np.load(out)


# values that must be bitwise equal; the rest are sums in a different order
EXACT = {"m", "grid", "h", "geometry", "regions", "time", "timestep"}
EXACT |= {"msat", "dmi", "exchange", "ovf_m", "ovf_msat", "h_mel", "u", "v"}
EXACT |= {"force0", "stress0", "poynting0", "h_anis", "stt", "torque"}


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
        "more_terms",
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
@pytest.mark.parametrize("case", ["demag", "demag_pbc", "evolve_demag"])
def test_demag_half_transfer(case, tmp_path):
    # the all-to-all in halved precision: bfloat16 rounding (2^-9) in a single
    # precision build, float rounding in a double precision build
    split = run_split(case, 3, tmp_path, {"MUMAXPLUS_HALF_TRANSFER": "1"})
    single = dist_case.run(case, False)
    tol = 1e-2 if _cpp.FP_PRECISION == 1 else 1e-5  # 1: single precision
    for key, wanted in single.items():
        error = np.max(np.abs(split[key] - wanted)) / np.max(np.abs(wanted))
        assert error < tol, (key, error)


@needs_mpirun
@pytest.mark.parametrize("case", ["more_terms", "demag_thin", "elastic_evolve"])
def test_eight_ranks(case, tmp_path):
    # 8 processes, as on one node with 8 GPUs; the processes share the GPU here
    split = run_split(case, 8, tmp_path)
    single = dist_case.run(case, False)
    for key, wanted in single.items():
        if case.startswith("demag"):  # another FFT: equal up to rounding
            error = np.max(np.abs(split[key] - wanted)) / np.max(np.abs(wanted))
            assert error < 2e-6, (key, error)
        elif key in EXACT:
            assert np.array_equal(split[key], wanted), key
        else:
            assert np.allclose(split[key], wanted, rtol=1e-5, atol=0), key


@needs_mpirun
@pytest.mark.parametrize("case, nproc, groups", [("sweep", 4, 2), ("sweep_one", 2, 2)])
def test_groups_equal_single(case, nproc, groups, tmp_path, monkeypatch):
    # one mpirun runs several simulations with other parameters (mpi_split)
    env = launcher_env()
    cmd = ["mpirun", "--oversubscribe", "-np", str(nproc), sys.executable, CASE_SCRIPT]
    cmd += [case, str(tmp_path / "out.npz")]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    monkeypatch.setattr(dist_case, "WORKDIR", str(tmp_path))
    for g in range(groups):
        split = np.load(tmp_path / f"out-g{g}.npz")
        assert split["group"] == g and split["size"] == nproc // groups
        single = dist_case.case_sweep(False, group=g)
        assert np.array_equal(split["ovf_m"], single["ovf_m"])
        error = np.max(np.abs(split["m"] - single["m"]))
        assert error < 1e-5, error
        assert np.allclose(split["energy"], single["energy"], rtol=1e-4, atol=0)
    # the groups ran with other parameters
    m0, m1 = (np.load(tmp_path / f"out-g{g}.npz")["m"] for g in (0, 1))
    assert not np.allclose(m0, m1)


@needs_mpirun
def test_split_refusals(tmp_path):
    env = launcher_env()
    cmd = ["mpirun", "--oversubscribe", "-np", "3", sys.executable, CASE_SCRIPT]
    cmd += ["split_refusals", str(tmp_path / "out.npz")]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    messages = np.load(tmp_path / "out.npz")
    assert "must be a multiple" in str(messages["not_multiple"])
    assert "before the first World" in str(messages["too_late"])


def test_split_on_one_process():
    # in a new process: the MPI state is global, so the order of tests matters
    code = "from mumaxplus import mpi_split; assert mpi_split(1) == 0"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=300)


@needs_mpirun
@pytest.mark.parametrize("nproc", [2, 4])
def test_thermal_noise_statistics(nproc, tmp_path):
    # 3 x 6144 values per component: the standard deviation is known to about 1 %
    split = run_split("thermal", nproc, tmp_path)
    single = dist_case.run("thermal", False)
    assert np.allclose(split["std"], single["std"], rtol=0.05, atol=0)
    assert np.all(np.abs(split["mean"]) < 0.05 * single["std"])


@needs_mpirun
def test_refusals(tmp_path):
    messages = run_split("refusals", 2, tmp_path)
    assert "rows (y) per MPI rank" in str(messages["few_rows"])
    assert "only the demag field" in str(messages["stray_field_on_grid"])
    assert "one ferromagnet only" in str(messages["two_magnets"])
    assert "periodic boundaries must be given" in str(messages["set_pbc"])


@needs_mpirun
@pytest.mark.parametrize("case", ["evolve_pbc", "demag", "elastic_evolve", "ovf"])
def test_cuda_aware_equals_host(case, tmp_path):
    # MPI sends GPU buffers directly or copies through the host: the same values.
    # Open MPI without the cuda accelerator component (conda-forge) reports no
    # CUDA support; force the GPU path through UCX with
    # OMPI_MCA_pml=ucx MUMAXPLUS_CUDA_AWARE=1 pytest test/test_distributed.py -k cuda
    if not run_split("cuda_aware", 2, tmp_path)["aware"]:
        pytest.skip("the MPI library is not CUDA-aware")
    host = run_split(case, 3, tmp_path, {"MUMAXPLUS_CUDA_AWARE": "0"})
    gpu = run_split(case, 3, tmp_path, {"MUMAXPLUS_CUDA_AWARE": "1"})
    for key, wanted in host.items():
        assert np.array_equal(gpu[key], wanted), key


@needs_mpirun
def test_cuda_aware_bad_value(tmp_path):
    env = launcher_env()
    env["MUMAXPLUS_CUDA_AWARE"] = "yes"
    cmd = ["mpirun", "--oversubscribe", "-np", "2", sys.executable, CASE_SCRIPT]
    cmd += ["evolve", str(tmp_path / "bad.npz")]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode != 0
    assert "MUMAXPLUS_CUDA_AWARE should be 0 or 1" in result.stderr + result.stdout


@needs_mpirun
def test_bench_distributed():
    script = os.path.join(os.path.dirname(__file__), "mpi", "bench_distributed.py")
    env = launcher_env()
    cmd = [sys.executable, script, "--np", "1,2", "--grid", "32,16,2", "--steps", "2"]
    cmd += ["--mpirun", "mpirun --oversubscribe", "--verbose"]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    ranks = [json.loads(line) for line in result.stdout.splitlines() if "{" in line]
    assert len(ranks) == 3
    for r in ranks:
        assert r["demag"] > 0 and r["step"] > r["demag"]
        assert (r["halo"] > 0) == (r["np"] > 1)
        assert (r["alltoall"] > 0) == (r["np"] > 1)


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
