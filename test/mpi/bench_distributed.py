"""Time a distributed run: exchange, demag and uniaxial anisotropy.

Driver (starts one mpirun per process count and prints a table)::

    python bench_distributed.py --scaling strong --np 1,2,4,8 --grid 4096,4096,16
    python bench_distributed.py --scaling weak --np 1,2,4,8 --grid 4096,512,16

Strong scaling keeps the grid; weak scaling multiplies ny by the process count.
One run (what the driver starts on every rank)::

    mpirun -np 4 python bench_distributed.py --run --grid 256,256,4

Every rank prints one ``BENCH {json}`` line with its times per step in seconds:
``step`` (total), ``halo`` (halo exchange), ``demag`` (FFT, kernel product and
all-to-all), ``alltoall`` (the all-to-all part of demag) and ``rest`` (step -
halo - demag). The times come from timers in C++ that wait for the GPU, so
they make the run a little slower. The driver prints the maximum over the ranks
of each column, goes on after a failed run (for example out of memory), and
exits with an error at the end if a run failed.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

os.environ.setdefault("MUMAXPLUS_DIST_TIMERS", "1")


def run(grid, steps):
    from mumaxplus import Ferromagnet, Grid, World, _cpp

    world = World((4e-9, 4e-9, 4e-9), distributed=True)
    magnet = Ferromagnet(world, Grid(grid))
    magnet.msat = 800e3
    magnet.aex = 13e-12
    magnet.alpha = 0.02
    magnet.ku1 = 5e4
    magnet.anisU = (1, 0, 0)
    magnet.magnetization = (1, 0.1, 0.05)  # uniform: no global array on the host
    world.bias_magnetic_field = (0, 0.01, 0)
    solver = world.timesolver
    solver.adaptive_timestep = False
    solver.timestep = 1e-13
    solver.steps(1)  # warm up: demag kernel, FFT plans, memory pool
    _cpp.dist_timers(reset=True)
    start = time.perf_counter()
    solver.steps(steps)
    magnet.magnetization.average()  # waits for the GPU and for all ranks
    total = (time.perf_counter() - start) / steps
    t = {k: v / steps for k, v in _cpp.dist_timers().items()}
    t["step"] = total
    t["rest"] = total - t["halo"] - t["demag"]
    t.update(rank=_cpp.mpi_rank(), np=_cpp.mpi_size(), grid=list(grid))
    t["cuda_aware"] = _cpp.mpi_cuda_aware()
    print("BENCH " + json.dumps(t), flush=True)


def drive(args):
    nx, ny, nz = args.grid
    keys = ["step", "halo", "demag", "alltoall", "rest"]
    print(
        f"{args.scaling} scaling, {args.steps} steps; times in ms per step, "
        "maximum over ranks, per column"
    )
    print(f"{'np':>3} {'grid':>18} " + " ".join(f"{k:>9}" for k in keys))
    failed = []
    for n in args.np:
        grid = (nx, ny * n if args.scaling == "weak" else ny, nz)
        cmd = shlex.split(args.mpirun) + ["-np", str(n), sys.executable, __file__]
        cmd += ["--run", "--steps", str(args.steps), "--grid", ",".join(map(str, grid))]
        out = subprocess.run(cmd, capture_output=True, text=True)
        rows = [
            json.loads(line[6:])
            for line in out.stdout.splitlines()
            if line.startswith("BENCH ")
        ]
        if out.returncode != 0 or len(rows) != n:
            print(out.stdout[-2000:], out.stderr[-2000:], file=sys.stderr)
            print(f"{n:>3} {'x'.join(map(str, grid)):>18}   FAILED", flush=True)
            failed.append(n)
            continue
        slowest = {k: 1e3 * max(r[k] for r in rows) for k in keys}
        print(
            f"{n:>3} {'x'.join(map(str, grid)):>18} "
            + " ".join(f"{slowest[k]:9.3f}" for k in keys),
            flush=True,
        )
        if args.verbose:
            for r in sorted(rows, key=lambda r: r["rank"]):
                print("    " + json.dumps(r))
    if failed:
        sys.exit(f"runs with np {failed} failed")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--grid",
        default="128,128,4",
        type=lambda s: tuple(int(v) for v in s.split(",")),
        help="nx,ny,nz (weak scaling: the grid of one process)",
    )
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--run", action="store_true", help="one run (under mpirun)")
    p.add_argument("--scaling", choices=["strong", "weak"], default="strong")
    p.add_argument(
        "--np", default="1,2,4,8", type=lambda s: [int(v) for v in s.split(",")]
    )
    p.add_argument(
        "--mpirun",
        default="mpirun",
        help="launcher and its options, e.g. 'mpirun --bind-to numa'",
    )
    p.add_argument("--verbose", action="store_true", help="print every rank")
    args = p.parse_args()
    if args.run:
        run(args.grid, args.steps)
    else:
        drive(args)


if __name__ == "__main__":
    main()
