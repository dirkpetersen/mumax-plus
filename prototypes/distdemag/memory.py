"""GPU memory per rank of a distributed run: exchange, demag, anisotropy, RK45.

Run as ``mpirun -np N python memory.py nx ny nz [elastic] [geo]``. ``elastic``
adds magnetoelastic coupling and elastodynamics, ``geo`` gives a geometry and a
regions array. Each rank prints one line: nx ny nz ranks rank, the MiB that its
memory pool holds after each stage (start fields demag heff solver), the peak
of the pool, and the device memory in use (all processes on the GPU, so only
useful on an otherwise idle GPU). Rank 0 first prints the cuFFT work area of
the DistFFT plans of the rank with the most rows.
"""

import ctypes
import os
import sys

import numpy as np

from mumaxplus import Ferromagnet, Grid, World, _cpp


def cuda_lib(versions):
    prefix = os.path.join(os.environ.get("CONDA_PREFIX", ""), "lib")
    for v in versions:
        try:
            return ctypes.CDLL(os.path.join(prefix, v))
        except OSError:
            pass
        try:
            return ctypes.CDLL(v)
        except OSError:
            pass
    return None


def device_used():
    lib = cuda_lib(["libcudart.so", "libcudart.so.13", "libcudart.so.12"])
    if lib is None:
        return float("nan")
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    return total.value - free.value


def cufft_work(nx, ny, nz, ranks):
    """Work area in bytes of the plans of DistFFT (strayfielddist.cu): forward,
    backward and y of the magnet, and forward of the kernel build."""
    lib = cuda_lib(["libcufft.so", "libcufft.so.12", "libcufft.so.11"])
    if lib is None:
        return None
    single = _cpp.FP_PRECISION == 1  # SINGLE
    r2c, c2r, c2c = (0x2A, 0x2C, 0x29) if single else (0x6A, 0x6C, 0x69)

    def pad(n):  # StrayFieldKernel::kernelGrid
        return 2 * n - 1 + (1 if 2 * n - 1 > 5 and (2 * n - 1) % 2 else 0)

    def work(dims, batch, kind, embed=None, stride=1, idist=0, odist=0):
        h = ctypes.c_int()
        lib.cufftCreate(ctypes.byref(h))
        lib.cufftSetAutoAllocation(h, 0)
        ll = ctypes.c_longlong
        n = (ll * len(dims))(*dims)
        emb = None if embed is None else (ll * 1)(*embed)
        size = ctypes.c_size_t()
        lib.cufftMakePlanMany64(h, len(dims), n, emb, ll(stride), ll(idist), emb,
                                ll(stride), ll(odist), kind, ll(batch),
                                ctypes.byref(size))
        lib.cufftDestroy(h)
        return size.value

    px, py, pz = pad(nx), pad(ny), pad(nz)
    pxc = px // 2 + 1
    rows, krows, cols = -(-ny // ranks), -(-py // ranks), -(-pxc // ranks)
    dims = [pz, px] if pz > 1 else [px]
    return {
        "forward": work(dims, rows, r2c, idist=pz * px, odist=pz * pxc),
        "backward": work(dims, rows, c2r, idist=pz * pxc, odist=pz * px),
        "y": work([py], pz * cols, c2c, [py], pz * cols, 1, 1) if py > 1 else 0,
        "kernel": work(dims, krows, r2c, idist=pz * px, odist=pz * pxc),
    }


nx, ny, nz = (int(a) for a in sys.argv[1:4])
elastic, geo = "elastic" in sys.argv[4:], "geo" in sys.argv[4:]
if _cpp.mpi_rank() == 0:
    work = cufft_work(nx, ny, nz, _cpp.mpi_size())
    print("cufft work MiB", {k: round(v / 2**20, 1) for k, v in (work or {}).items()})
kwargs = {}
if geo:
    kwargs["geometry"] = np.ones((nz, ny, nx), dtype=bool)
    kwargs["regions"] = np.zeros((nz, ny, nx), dtype=int)
stages = {"start": _cpp.gpu_memory_pool()[0]}
world = World((5e-9, 5e-9, 5e-9), distributed=True)
world.timesolver.adaptive_timestep = False  # else the new magnet evaluates its torque
magnet = Ferromagnet(world, Grid((nx, ny, nz)), **kwargs)
magnet.msat = 800e3
magnet.aex = 13e-12
magnet.ku1 = 5e5
magnet.anisU = (0, 0, 1)
magnet.magnetization = (1, 0.1, 0.2)
if elastic:
    magnet.B1, magnet.B2 = -8.8e6, -4.4e6
    magnet.enable_elastodynamics = True
    magnet.C11, magnet.C12, magnet.C44 = 283e9, 58e9, 166e9
    magnet.rho = 8e3
world.timesolver.adaptive_timestep = True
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
