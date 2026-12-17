"""FieldQuantity implementation."""

import os
import struct
from pathlib import Path

import numpy as _np
import pyovf

from .grid import Grid


class FieldQuantity:
    """A functor representing a physical field quantity."""

    _ovf_counts = {}  # It keeps resetting to 0 if it is in the __init__

    def __init__(self, impl):
        self._impl = impl

    def __repr__(self):
        """Return FieldQuantity string representation."""
        return (
            f"FieldQuantity(grid={self.grid}, name='{self.name}', "
            f"ncomp={self.ncomp}, unit={self.unit})"
        )

    @property
    def name(self) -> str:
        """Return instance's name."""
        return self._impl.name

    @property
    def unit(self) -> str:
        """Return the unit of the quantity.

        Returns
        -------
        unit : str
            The unit of the quantity, the default value is an empty string.
        """
        return self._impl.unit

    @property
    def ncomp(self) -> int:
        """Return the number of components of the quantity.

        In most cases this would be either 1 (scalar field) or 3 (vector fields).

        Returns
        -------
        ncomp : int
            The number of components of the quantity.
        """
        return self._impl.ncomp

    @property
    def grid(self) -> Grid:
        """Return grid on which the quantity will be evaluated.

        Returns
        -------
        grid : Grid
            The grid on which the quantity will be evaluated.
        """
        return Grid._from_impl(self._impl.grid)

    @property
    def shape(self):
        """Return the shape of the output numpy array of this quantity.

        Returns
        -------
        shape : tuple of ints
            The shape of the output numpy array of this quantity.
        """
        return (self.ncomp, *self.grid.shape)

    def eval(self, rank0_only=False):
        """Evaluate the quantity.

        Parameters
        ----------
        rank0_only : bool (default=False)
            In a distributed world, give the whole array on MPI rank 0 only, and
            None on the other ranks. Then the other ranks need no memory for the
            whole array. By default every rank gets the whole array. In both cases
            the call is collective: all ranks must make it. No effect when the
            world is not split.
        """
        return self._impl.eval(rank0_only=rank0_only)

    def __call__(self):
        """Evaluate the quantity."""
        return self.eval()

    def average(self) -> float:
        """Evaluate the quantity and return the average of each component."""
        # TODO add return type.
        return self._impl.average()

    def get_rgb(self):
        """Evaluate the vector field quantity and return its rgb representation
        as a numpy ndarray of the same shape (3, nz, ny, nx).

        Note
        ----
        The final color scheme is different from mumax³. In this case, the
        saturation does not depend on the z-component anymore, meaning the z=0 plane
        remains unchanged, but other colors will appear slightly less saturated.
        This ensures that the color sphere is continuous everywhere, particularly
        when crossing the xz- or yz-plane with a normalized length less than 1,
        where the colors will fade through gray.
        """
        assert (
            self.ncomp == 3
        ), "The rgb representation can only be calculated for vector fields."
        return self._impl.get_rgb().get()  # Field to ndarray

    @property
    def meshgrid(self):
        """Return a numpy meshgrid with the x, y, and z coordinate of each cell."""
        # TODO: it might make more sense to put this somewhere else
        nx, ny, nz = self.grid.size
        cellsize = self._impl.system.cellsize
        origin = self._impl.system.origin  # of the whole grid, also when split

        mgrid_idx = _np.flip(_np.mgrid[0:nz, 0:ny, 0:nx], axis=0)

        mgrid = _np.zeros(mgrid_idx.shape, dtype=_np.float32)
        for c in [0, 1, 2]:
            mgrid[c] = origin[c] + mgrid_idx[c] * cellsize[c]

        return mgrid

    def _bench(self, ntimes=100):
        import time

        start = time.time()
        for i in range(ntimes):
            self._impl.exec()
        stop = time.time()
        return (stop - start) / ntimes

    def save_ovf(self, name=""):
        """Save the FieldQuantity as an OVF file.

        Parameters
        ----------
        name : str (default="")
            The name of the OVF file. If the name is empty (the default), the name of
            the FieldQuantity will be used appended with an integer of 6 digits.

        Warning
        -------
        The shape of the array in the OVF file is (nz, ny, nx, ncomp) and not
        (ncomp, nz, ny, nx) in order to have the correct metadata.

        Warning
        -------
        self.name returns a string with colons (:). To avoid issues on Windows, these
        colons are changed to underscores (_).

        Note
        ----
        In a distributed world the call is collective: all ranks must make it, with
        the same name, and must not guard it with ``mpi_rank() == 0``. Each rank
        writes its own rows into the one file (MPI-IO), so no rank holds the whole
        array. The file is the same, byte for byte, as the one from one process.
        """
        system = self._impl.system
        if system.is_split:
            name = name or self._next_ovf_name()
            header, footer = _ovf_header(
                self.name, self.ncomp, self.grid.size, system.cellsize, system.time
            )
            self._impl.write_ovf_rows(os.fspath(name), header, footer)
            return
        cx, cy, cz = system.cellsize
        ovf = pyovf.create(
            _np.moveaxis(self.eval(), 0, -1),
            xstepsize=cx,
            ystepsize=cy,
            zstepsize=cz,
            title=self.name,
        )
        ovf.TotalSimTime = self._impl.system.time
        pyovf.write(name or self._next_ovf_name(), ovf)

    def _next_ovf_name(self):
        count = self._ovf_counts.get(self.name, 0)
        self._ovf_counts[self.name] = count + 1
        return self.name.replace(":", "_") + f"_{count:06d}.ovf"

    def load_ovf(self, name=""):
        """Load an OVF file as a FieldQuantity.

        Parameters
        ----------
        name : str (default="")
            The name of the OVF file. If the name is empty (the default), it will look
            for the most recently saved file with this FieldQuantity name.
        """
        if name == "":
            name_replace = self.name.replace(":", "_")
            files = Path(".").glob(f"{name_replace}*.ovf")
            try:
                name = str(
                    max(
                        filter(lambda f: f.stem[-6:].isnumeric(), files),
                        key=lambda f: int(f.stem[-6:]),
                    )
                )
            except ValueError:
                raise FileNotFoundError(
                    f"No files matching '_{name_replace}*.ovf' found."
                )
        ovf = pyovf.read(name)
        if self.ncomp == 1:
            data = _np.array([ovf.data])
        else:
            # _np.ascontiguousarray is used so data is the transformed array.
            # Otherwise the C++ layer still uses ovf.data
            data = _np.ascontiguousarray(_np.moveaxis(ovf.data, -1, 0))
        self.set(data)


def _ovf_header(title, ncomp, size, cellsize, time):
    """Return the header and footer bytes of an OVF 2.0 Binary 4 file, the same
    bytes as pyovf writes (its C++ writer), so both writers give equal files."""
    labels, units = {
        1: (title, "1"),
        3: {
            "B_ext": ("B_ext_x B_ext_y B_ext_z", "T T T"),
            "J": ("J_x J_y J_z", "A/m^2 A/m^2 A/m^2"),
        }.get(title, ("m_x m_y m_z", "1 1 1")),
    }.get(ncomp, ("unknown", "1"))
    lines = ["# OOMMF OVF 2.0", "# Segment count: 1", "# Begin: Segment"]
    lines += ["# Begin: Header", f"# Title: {title}", "# meshtype: rectangular"]
    lines += ["# meshunit: m"] + [f"# {k}: 0" for k in ("xmin", "ymin", "zmin")]
    lines += [f"# {k}: 0" for k in ("xmax", "ymax", "zmax")]
    lines += [f"# valuedim: {ncomp}", f"# valuelabels: {labels}"]
    lines += [f"# valueunits: {units}", "# Desc: Total simulation time:  0  "]
    lines += [f"# Desc: Total simulation time:  {time:.15g}  s"]
    lines += [f"# {k}: 0" for k in ("xbase", "ybase", "zbase")]
    lines += [f"# {k}nodes: {n}" for k, n in zip("xyz", size)]
    lines += [f"# {k}stepsize: {c:.15g}" for k, c in zip("xyz", cellsize)]
    lines += ["# End: Header", "# Begin: Data Binary 4"]
    header = ("\n".join(lines) + "\n").encode() + struct.pack("<f", 1234567.0)
    return header, b"# End: Data Binary 4\n# End: Segment\n"
