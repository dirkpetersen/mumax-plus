"""GPU memory per rank of a distributed run: exchange, demag, anisotropy, RK45.

Run as ``mpirun -np N python memory.py nx ny nz``. Each rank prints one line:
nx ny nz ranks rank, the MiB that its memory pool holds after each stage
(start fields demag heff solver), the peak of the pool, and
the device memory in use (all processes on the GPU, so only useful on an
otherwise idle GPU).
"""

import ctypes
import os
import sys

from mumaxplus import Ferromagnet, Grid, World, _cpp


def device_used():
    lib = ctypes.CDLL(os.path.join(os.environ["CONDA_PREFIX"], "lib", "libcudart.so"))
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    return total.value - free.value


nx, ny, nz = (int(a) for a in sys.argv[1:4])
stages = {"start": _cpp.gpu_memory_pool()[0]}
world = World((5e-9, 5e-9, 5e-9), distributed=True)
world.timesolver.adaptive_timestep = False  # else the new magnet evaluates its torque
magnet = Ferromagnet(world, Grid((nx, ny, nz)))
world.timesolver.adaptive_timestep = True
magnet.msat = 800e3
magnet.aex = 13e-12
magnet.ku1 = 5e5
magnet.anisU = (0, 0, 1)
magnet.magnetization = (1, 0.1, 0.2)
stages["fields"] = _cpp.gpu_memory_pool()[0]
magnet.demag_field.eval()
stages["demag"] = _cpp.gpu_memory_pool()[0]
magnet.effective_field.eval()
stages["heff"] = _cpp.gpu_memory_pool()[0]
world.timesolver.steps(3)
stages["solver"] = _cpp.gpu_memory_pool()[0]
peak = _cpp.gpu_memory_pool()[1]
mib = [f"{v / 2**20:.1f}" for v in [*stages.values(), peak, device_used()]]
print(nx, ny, nz, _cpp.mpi_size(), _cpp.mpi_rank(), *mib, flush=True)
