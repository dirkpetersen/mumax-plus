"""Spin waves in a thin film, on one GPU or split over several with MPI.

One process:   python distributed_spinwaves.py
N processes:   mpirun -np N python distributed_spinwaves.py

The film is split along y, one part per process. Every process runs this whole
script: all calls that read or write quantities are collective. Each snapshot is
one OVF file that all processes write together; it is the same file as a run on
one process writes. Read it with pyovf, mumax3-convert or ``load_ovf``.

Exchange, demag and a uniaxial anisotropy act on the film. A sinc field pulse
excites spin waves in a strip at the center, and a larger damping at the edges
absorbs them, so that they do not reflect.
"""

import argparse
import os

import numpy as np

from mumaxplus import Ferromagnet, Grid, World, mpi_rank, mpi_size

parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, nargs=3, default=(256, 128, 1))
parser.add_argument("--snapshots", type=int, default=40)  # 40/ns = 2 fmax
parser.add_argument("--out", default="spinwaves.out")
args = parser.parse_args()

nx, ny, nz = args.size
cellsize = (5e-9, 5e-9, 5e-9)
fmax = 20e9  # largest frequency in the pulse (Hz)
T = 1e-9  # simulated time (s)
edge = min(20, nx // 8, ny // 8)  # width of the absorbing edges (cells)

world = World(cellsize, distributed=True)
world.bias_magnetic_field = (0.05, 0, 0)

magnet = Ferromagnet(world, Grid((nx, ny, nz)))
magnet.msat = 800e3
magnet.aex = 13e-12
magnet.ku1 = 5e3
magnet.anisU = (1, 0, 0)

# damping: 0.01 in the film, up to 1 at the edges (x and y)
x, y = np.arange(nx), np.arange(ny)
dx = np.maximum(0, edge - np.minimum(x, nx - 1 - x)) / max(edge, 1)
dy = np.maximum(0, edge - np.minimum(y, ny - 1 - y)) / max(edge, 1)
ramp = np.maximum(dx[None, :], dy[:, None]) ** 2
magnet.alpha = np.broadcast_to(0.01 + 0.99 * ramp, (1, nz, ny, nx)).copy()

# a sinc pulse along y, in a strip of 2 cells at the center of x
mask = np.zeros((3, nz, ny, nx))
mask[:, :, :, nx // 2 - 1 : nx // 2 + 1] = 1
magnet.bias_magnetic_field.add_time_term(
    lambda t: (0, 0.01 * np.sinc(2 * fmax * (t - 0.1e-9)), 0), mask
)

magnet.magnetization = (1, 0, 0)
magnet.minimize()  # ground state, before the pulse starts

os.makedirs(args.out, exist_ok=True)  # on every process: it must exist on all
if mpi_rank() == 0:  # guard only prints and own files, never mumax+ calls
    print(f"{nx}x{ny}x{nz} cells on {mpi_size()} process(es)")

for i in range(args.snapshots + 1):
    if i > 0:
        world.timesolver.run(T / args.snapshots)
    # collective: every process writes its own rows into the one file
    magnet.magnetization.save_ovf(os.path.join(args.out, f"m{i:06d}.ovf"))
    my = magnet.magnetization.average()[1]  # collective too
    if mpi_rank() == 0:
        print(f"t = {world.timesolver.time:.3e} s, <my> = {my:.3e}")
