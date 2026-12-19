"""How much faster does a large run get on more GPUs?

Runs the same spin-wave film (exchange, demag, anisotropy, a field) with a
fixed time step on 1, 2, 4, ... GPUs, one MPI process per GPU, and prints the
time per step, the speed-up and the parallel efficiency. Needs a build with
MPI (the pip wheels, or ``pixi run -e mpi build``) and one GPU per process.

    python distributed_scaling.py                              # 1,2,4,8 GPUs, 4096x4096x16
    python distributed_scaling.py --np 1,2 --grid 2048,2048,8  # smaller
    sbatch distributed_scaling.slurm                           # under Slurm

The speed-up is near N on N GPUs when each GPU has a large part of the grid
(millions of cells) and the GPUs exchange data quickly (NCCL over NVLink,
or CUDA-aware MPI). Small grids, or GPUs that share PCIe or that talk over the network,
give less. A grid that does not fit on one GPU starts at the smallest count
that fits: the speed-up is then relative to that count.
"""

import argparse
import json
import shlex
import subprocess
import sys
import time


def run(grid, steps):
    """One run, on every MPI process: prints the time per step on rank 0."""
    from mumaxplus import Ferromagnet, Grid, World, _cpp

    world = World((4e-9, 4e-9, 4e-9), distributed=True)
    magnet = Ferromagnet(world, Grid(grid))
    magnet.msat = 800e3
    magnet.aex = 13e-12
    magnet.alpha = 0.02
    magnet.ku1 = 5e4
    magnet.anisU = (1, 0, 0)
    magnet.magnetization = (1, 0.1, 0.05)
    world.bias_magnetic_field = (0, 0.01, 0)

    solver = world.timesolver
    solver.adaptive_timestep = False  # the same work on every GPU count
    solver.timestep = 1e-13
    solver.steps(2)  # warm up: demag kernel, FFT plans, memory pool
    magnet.magnetization.average()  # waits for the GPU and all processes
    start = time.perf_counter()
    solver.steps(steps)
    magnet.magnetization.average()
    per_step = (time.perf_counter() - start) / steps
    nccl = _cpp.mpi_nccl()
    if _cpp.mpi_rank() == 0:
        comm = "nccl" if nccl else "cuda-aware mpi" if _cpp.mpi_cuda_aware() else "host mpi"
        print("RESULT " + json.dumps({"step": per_step, "comm": comm}))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--np", default="1,2,4,8", help="GPU counts, e.g. 1,2,4,8")
    p.add_argument("--grid", default="4096,4096,16", help="nx,ny,nz")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--launcher", default="mpirun -n {n}", help="{n} is the GPU count")
    p.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    grid = tuple(int(v) for v in args.grid.split(","))
    if args.run:
        return run(grid, args.steps)

    cells = grid[0] * grid[1] * grid[2]
    print(f"grid {'x'.join(map(str, grid))} ({cells / 1e6:.0f} M cells), {args.steps} steps")
    print(f"{'GPUs':>5} {'ms/step':>10} {'speed-up':>9} {'efficiency':>11}  note")
    base = None
    for n in (int(v) for v in args.np.split(",")):
        cmd = shlex.split(args.launcher.format(n=n)) + [sys.executable, __file__, "--run"]
        cmd += ["--grid", args.grid, "--steps", str(args.steps)]
        out = subprocess.run(cmd, capture_output=True, text=True)
        lines = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
        if out.returncode != 0 or not lines:
            tail = (out.stderr or out.stdout).strip().splitlines()[-1:] or [""]
            print(f"{n:>5} {'failed':>10}  {tail[0][:100]}", flush=True)
            continue
        r = json.loads(lines[0][7:])
        if base is None:
            base = (n, r["step"])
        speedup = base[1] / r["step"] * base[0]  # relative to one GPU, or to the first count
        note = "" if n == 1 else r["comm"]
        if note == "host mpi":
            note += ": data goes through the host (pip install nvidia-nccl-cu12)"
        print(f"{n:>5} {1e3 * r['step']:10.2f} {speedup:9.2f} {speedup / n:10.0%}  {note}", flush=True)


if __name__ == "__main__":
    main()
