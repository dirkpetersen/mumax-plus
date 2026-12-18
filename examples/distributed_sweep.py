"""A parameter sweep: several simulations in one MPI run.

mpirun -np 8 python distributed_sweep.py --groups 4

The 8 processes form 4 groups of 2. Each group runs one simulation, split over
its 2 processes (and GPUs), with its own anisotropy constant. Rank 0 of each
group prints the result and writes an OVF file with the group in its name.
"""

import argparse

from mumaxplus import Ferromagnet, Grid, World, mpi_rank, mpi_split

parser = argparse.ArgumentParser()
parser.add_argument("--groups", type=int, default=1)
args = parser.parse_args()

group = mpi_split(args.groups)  # before the first World with distributed=True
ku1 = 2e5 * (1 + group)  # in-plane for small ku1, out of plane for large

world = World((4e-9, 4e-9, 4e-9), distributed=True)  # the processes of the group
world.bias_magnetic_field = (0.05, 0, 0)
magnet = Ferromagnet(world, Grid((128, 64, 1)))
magnet.msat = 800e3
magnet.aex = 13e-12
magnet.ku1 = ku1
magnet.anisU = (0, 0, 1)
magnet.magnetization = (1, 0.1, 1)
magnet.minimize()

m = magnet.magnetization.average()  # on all processes of the group
magnet.magnetization.save_ovf(f"sweep_group{group}.ovf")  # a name per group
if mpi_rank() == 0:
    print(f"group {group}: ku1 = {ku1:.1e} J/m3, <m> = {m}")
