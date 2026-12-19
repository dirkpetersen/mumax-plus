"""GPU accelerated micromagnetic simulator."""

import argparse as _argparse
import os as _os
import sys as _sys
import warnings as _warnings

## Determine and use the desired floating point precision
_FP_allowed_vals = {
    i: k
    for k, v in {
        "SINGLE": ["SINGLE", "1", "32"],
        "DOUBLE": ["DOUBLE", "2", "64"],
    }.items()
    for i in v
}

# Was a command line argument passed?
_parser = _argparse.ArgumentParser()
_parser.add_argument(
    "--mumaxplus-fp-precision",
    dest="fp_precision",
    type=str,
    nargs="?",
    default=None,
    help="Let mumax+ use single (FP_PRECISION = SINGLE, 1 or 32) or double "
    "(DOUBLE, 2 or 64) precision. This argument takes precedence over the "
    "environment variable MUMAXPLUS_FP_PRECISION.",
)
_args, _ = _parser.parse_known_args()
FP_PRECISION: str = _args.fp_precision  # Can be None

# If not, was an environment variable set?
if not FP_PRECISION:
    FP_PRECISION = _os.environ.get("MUMAXPLUS_FP_PRECISION")
# Both envvar and CLI arg were set: warn user of this
elif mfpenv := _os.environ.get("MUMAXPLUS_FP_PRECISION"):
    if _FP_allowed_vals.get(mfpenv.upper()) != _FP_allowed_vals.get(
        FP_PRECISION.upper()
    ):
        _warnings.warn(
            f"\n\tCLI arg --mumaxplus-fp-precision ({FP_PRECISION}) and envvar "
            + f"MUMAXPLUS_FP_PRECISION ({_os.environ.get('MUMAXPLUS_FP_PRECISION')}) "
            + "differ.\n\tThe CLI arg takes precedence, so using "
            + f"FP_PRECISION={FP_PRECISION}.",
            stacklevel=2,
        )

# If not, default to single precision.
if not FP_PRECISION:
    FP_PRECISION = "SINGLE"

# Release wheels for Linux do not bundle cuFFT and cuRAND. Load them from the
# nvidia-*-cu12 pip packages if these are installed, else the system CUDA is used.
# NCCL (optional, mumaxplus[nccl]) moves the data of distributed runs over NVLink.
try:
    import ctypes as _ctypes
    import glob as _glob

    import nvidia as _nvidia

    for _lib in (
        "cufft/lib/libcufft.so.*",
        "curand/lib/libcurand.so.*",
        "nccl/lib/libnccl.so.*",
    ):
        for _path in _nvidia.__path__:
            for _file in _glob.glob(_os.path.join(_path, _lib)):
                _ctypes.CDLL(_file, mode=_ctypes.RTLD_GLOBAL)
except (ImportError, OSError):
    pass

# Release wheels link to libmpi.so.40 of the openmpi pip package, which puts it
# in <prefix>/lib (the venv, or ~/.local with --user). Skip this if an MPI
# library is loaded already (LD_PRELOAD), so that the MPI of a cluster can be
# used instead. MPI starts only with World(distributed=True).
# Local scope (not RTLD_GLOBAL): the extension finds it by its soname, and the
# symbols cannot mix with an MPI that another module loaded.
if _sys.platform == "linux":
    try:
        import ctypes as _ctypes
        from importlib.metadata import files as _files

        if not hasattr(_ctypes.CDLL(None), "MPI_Init"):
            for _file in _files("openmpi") or []:
                if _file.name == "libmpi.so.40":
                    _ctypes.CDLL(str(_file.locate()))
    except (ImportError, OSError):  # PackageNotFoundError is an ImportError
        pass

# Load the appropriate C++ binary
match _FP_allowed_vals.get(FP_PRECISION.upper()):
    case "SINGLE":
        _cppname = "_mumaxpluscpp_single"
    case "DOUBLE":
        _cppname = "_mumaxpluscpp_double"
    case _:
        raise RuntimeError(f"Unknown MUMAXPLUS_FP_PRECISION='{FP_PRECISION}'")
try:
    _cpp = __import__(_cppname)
except ImportError as _e:
    if "libmpi" in str(_e):
        raise ImportError(
            f"{_e}. The release wheels need the openmpi package: pip install openmpi"
        ) from _e
    raise

## Populate the "mumaxplus." namespace
from .altermagnet import Altermagnet
from .antiferromagnet import Antiferromagnet
from .dmitensor import DmiTensor
from .ferromagnet import Ferromagnet
from .fieldquantity import FieldQuantity
from .grid import Grid
from .interparameter import InterParameter
from .magnet import Magnet
from .ncafm import NcAfm
from .parameter import Parameter
from .poissonsystem import PoissonSystem
from .scalarquantity import ScalarQuantity
from .strayfield import StrayField
from .timesolver import TimeSolver
from .traction import BoundaryTraction
from .variable import Variable
from .window import Window
from .world import World

from . import util  # isort: skip


FP_PRECISION = {1: "SINGLE", 2: "DOUBLE"}.get(
    _cpp.FP_PRECISION, "UNKNOWN"
)  # Use _cpp value, as that is certainly the correct one

mpi_rank = _cpp.mpi_rank  # rank of this process in a distributed run (0 if not)
mpi_size = _cpp.mpi_size  # number of processes in a distributed run (1 if not)


def mpi_split(groups):
    """Split the processes of an MPI run into groups, one simulation each.

    Use it for parameter sweeps: ``mpirun -np 8`` with ``mpi_split(4)`` runs 4
    simulations, each on 2 processes. Consecutive ranks form a group. After the
    call, :func:`mpi_rank` and :func:`mpi_size` refer to the group, and a World
    with ``distributed=True`` uses only the processes of its group. Call it once,
    before any World. All processes must call it, with the same ``groups``.
    Before the call, :func:`mpi_size` is 1 (MPI is not started yet): take the
    number of processes from the launcher, for example ``OMPI_COMM_WORLD_SIZE``.

    Parameters
    ----------
    groups : int
        The number of groups. The number of processes must be a multiple of it.

    Returns
    -------
    int
        The group of this process, from 0 to ``groups - 1``. Use it to select
        the parameters of the simulation and to make file names that differ per
        group.
    """
    from .world import _abort_all_ranks_on_error

    group = _cpp.mpi_split(groups)
    _abort_all_ranks_on_error()  # an error in one group stops all groups
    return group


__all__ = [
    "_cpp",
    "Altermagnet",
    "Antiferromagnet",
    "BoundaryTraction",
    "DmiTensor",
    "Ferromagnet",
    "FieldQuantity",
    "Grid",
    "InterParameter",
    "Magnet",
    "NcAfm",
    "Parameter",
    "ScalarQuantity",
    "StrayField",
    "TimeSolver",
    "Variable",
    "World",
    "Window",
    "PoissonSystem",
    "util",
    "FP_PRECISION",
    "mpi_rank",
    "mpi_size",
    "mpi_split",
]
__version__ = "1.2.2+dp4"
