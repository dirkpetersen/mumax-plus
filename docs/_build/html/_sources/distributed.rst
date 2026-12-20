:nosearch:

Distributed runs (multi-GPU)
============================

A world can be split over several processes, with one GPU for each process.
This makes larger magnets possible than one GPU can hold, and makes large runs
faster. MPI starts the processes, and NCCL sends the data between the GPUs.
This feature is new and limited: read the list of what is supported below.

MPI and NCCL
------------

A distributed run always needs MPI. NCCL is optional, but on a node with
several GPUs you should install it: without it, a run on 2 GPUs can be slower
than on one GPU (see the table below).

- **MPI** starts the processes (``mpirun``), gives each process its rank and
  its GPU, and lets NCCL connect the processes. It also does the collective
  work on the host: averages and energies, ``eval()``, ``save_ovf`` and
  ``mpi_split``.
- **NCCL** sends the GPU data in each time step, the halo rows and the demag
  data, from GPU to GPU.

If NCCL cannot be used, MPI sends the GPU data too. This is the case when NCCL
is not installed, or when several processes share one GPU. It gives the same
results. It is slow when the data goes through host memory; a CUDA-aware MPI
can avoid that. A run on one GPU exchanges no data, so its speed is the same
with MPI and with NCCL.

Install
-------

The pip wheels (see :doc:`install`) include MPI. pip installs Open MPI from
the ``openmpi`` pip package, with ``mpirun`` in the ``bin`` folder of the venv.
You do not have to compile anything.

To build from source with MPI, install MPI (for example Open MPI) and its C++
compiler wrapper, then build mumax⁺ with MPI on:

.. code-block:: bash

   MUMAXPLUS_MPI=1 pip install -v --no-deps .

``--no-deps`` keeps pip from installing the ``openmpi`` package of the wheels,
which would be loaded in place of your own MPI. Install the other dependencies
of ``pyproject.toml`` first.

The easiest way is the ``mpi`` environment of pixi (see :doc:`install`), which
gives CUDA 13, Open MPI and the compilers:

.. code-block:: bash

   pixi run -e mpi build

``mumaxplus._cpp.MPI`` is ``True`` in the wheels and in such a build. A build
without MPI runs normal scripts as before, and refuses a distributed world
under ``mpirun``.

The MPI of a cluster
~~~~~~~~~~~~~~~~~~~~

The Open MPI of the ``openmpi`` pip package is not CUDA-aware, and it does not
have the settings that a cluster gives its own MPI for its network and batch
system. With the Open MPI 5 of a cluster, you can keep the wheel: load the
library of that MPI into each process and start the run with its ``mpirun``.
Give the full path of ``mpirun``, because the venv puts the ``mpirun`` of the
pip package first in ``PATH``:

.. code-block:: bash

   /opt/openmpi/bin/mpirun -x LD_PRELOAD=/opt/openmpi/lib/libmpi.so.40 -n 4 python script.py

mumax⁺ then uses that library, and finds at run time if it is CUDA-aware.
Other MPI libraries (MPICH, Intel MPI, Cray MPICH, MVAPICH) cannot work with
the wheels: build mumax⁺ from source with them.

GPU to GPU with NCCL (NVLink, NVSwitch)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With NCCL, the GPU data of a distributed run (the halo rows and the demag
all-to-all) goes straight from GPU to GPU: over NVLink and NVSwitch in a node,
and over InfiniBand (GPUDirect RDMA) between nodes. This works with any MPI,
also the Open MPI of the wheels. Runs on more than one node are not tested
with NCCL yet.
Install NCCL in the same environment:

.. code-block:: bash

   pip install "mumaxplus[nccl]==1.2.2+dp4" --extra-index-url https://dirkpetersen.github.io/mumax-plus/simple/
   # or, next to an installed mumax⁺: pip install nvidia-nccl-cu12

The pixi environments ``mpi`` and ``mpi-cuda12`` include NCCL.

mumax⁺ uses NCCL when it finds ``libnccl.so.2`` and every process has its own
GPU. NCCL runs on its own CUDA stream, so the transfers overlap the FFTs of
the demag. ``MUMAXPLUS_COMM=mpi`` turns NCCL off, and ``MUMAXPLUS_COMM=nccl``
stops the run with an error if NCCL cannot be used. ``_cpp.mpi_nccl()`` tells
if a run uses it. ``examples/distributed_scaling.py`` shows the method in its
last column.

Measured on a DGX with H200 GPUs (NVSwitch), single precision, time per step:

.. list-table::
   :header-rows: 1

   * - Grid
     - GPUs
     - NCCL
     - MPI through the host
     - NCCL and ``MUMAXPLUS_DEMAG_EXTRAPOLATION=4``
   * - 2048 × 2048 × 8
     - 1
     - 155.9 ms
     - 156.0 ms
     - 78.1 ms
   * - 2048 × 2048 × 8
     - 2
     - 90.3 ms
     - 1153 ms
     - 42.6 ms
   * - 4096 × 4096 × 16
     - 2
     - 764 ms
     - 9355 ms
     - 344 ms

On the 2048 × 2048 × 8 grid, 2 GPUs with NCCL are 1.73 times as fast as one
GPU, and 1.83 times with the extrapolation. Through the host, 2 GPUs are about 7
times slower than one. Runs on more than 2 of these GPUs are not measured yet.

The 4096 × 4096 × 16 grid (268 million cells) cannot run on one GPU of any
size: the demag doubles the grid along x, y and z, and one process can have
fewer than 2³¹ cells in that padded grid. Split such a grid over 2 or more GPUs.

Options for more speed
~~~~~~~~~~~~~~~~~~~~~~

Two settings make a run faster for a small error. Both are off by default.
Compare a short run with and without them before you use them for results.

- ``MUMAXPLUS_HALF_TRANSFER=1`` sends the demag all-to-all in half the bytes:
  bfloat16 in a single precision build (a relative error of about 2⁻⁹ in each
  transferred value), float32 in a double precision build. It helps only when
  the GPUs are connected by PCIe or a network. With NVSwitch it gave no gain.
- ``MUMAXPLUS_DEMAG_EXTRAPOLATION=4`` computes the demag only at the first
  stage of each Runge-Kutta step. The later stages use a polynomial of this
  degree (1 to 6) through the values of the last steps. This removes most of
  the demag work, on one GPU too. A change of a variable or a parameter
  between steps (by the script, ``relax`` or ``minimize``) starts the history
  again. Steps with a temperature always use the exact demag, because the
  thermal field is random. Each value in the history is a copy of the demag
  field (12 bytes a cell in single precision).

Launch
------

Make the world with ``distributed=True`` and start the script with ``mpirun``:

.. code-block:: python

   world = World(cellsize, distributed=True)

.. code-block:: bash

   mpirun -np 4 python script.py

Every process runs the same script. Each process uses the GPU with the number
(rank on its node) modulo (number of GPUs it can see), so start one process per
GPU. Make the distributed world before any other world. If you set
``CUDA_VISIBLE_DEVICES`` to one GPU per process, each process uses that GPU.
To measure the speed on your node, see
`Speed-up and clusters`_. On one process (no
``mpirun``), ``distributed=True`` gives the normal world, so the same script
runs on one GPU too.

How the work is split
---------------------

The magnet is split along y: each process holds a band of rows, and copies 2
rows from each neighbour after each change of the magnetization. The demag field
uses a distributed FFT. Python always sees the whole magnet: grids, arrays that
you set and arrays that you get have the global shape.

Collective calls
----------------

All processes must make the same mumax⁺ calls in the same order. This includes
the calls that only read: ``eval()``, ``get()``, ``average()``, energies,
``save_ovf()`` and the time solver. If one process skips a call, the others wait
for ever. Guard only plain Python work, such as ``print`` or your own files,
with ``mumaxplus.mpi_rank() == 0``:

.. code-block:: python

   m = magnet.magnetization.average()   # on all processes
   if mpi_rank() == 0:
       print(m)

An error that the script does not catch stops all processes. If the script
catches an error that only some processes raise, the other processes can wait for
ever. An error in ``save_ovf`` always stops all processes.

Output
------

``save_ovf(name)`` writes one OVF 2.0 binary file. All processes write their own
rows into this file at the same time (MPI-IO), so no process needs memory for the
whole magnet. The file is the same, byte for byte, as the file from a run on one
process. Call it on all processes, with the same name:

.. code-block:: python

   magnet.magnetization.save_ovf("m000001.ovf")

``eval()`` and ``get()`` give the whole array on every process. That needs host
memory for the whole array on every process. With ``rank0_only=True`` only
process 0 gets the array, and the others get ``None``:

.. code-block:: python

   m = magnet.magnetization.eval(rank0_only=True)
   if mpi_rank() == 0:
       np.save("m.npy", m)

For large grids, use ``save_ovf``.

Supported and refused
---------------------

Supported: one ``Ferromagnet`` with exchange (also with regions and inter-region
exchange), demag, uniaxial anisotropy, DMI, external fields (also time terms
with a mask), magnetoelastic coupling with rigid strain or with
elastodynamics (also boundary tractions), and periodic boundaries. The results are equal
to a run on one process, or equal up to rounding where sums are added in a
different order (averages, energies, demag).

Refused with an error: other magnet types, a second magnet, a stray field on
another grid, the Poisson solver
(conductivity), MFM, a moving window, ``center_domain_wall``, the demag kernel
array, and a change of the periodic boundaries after a magnet exists. Give the
periodic boundaries when you make the world.

Limits
------

- Each process must own 2 rows (y) of the magnet or more.
- Without NCCL or CUDA-aware MPI, the halo rows and the demag data go through
  host memory. This is the case with the Open MPI of the pip wheels, unless
  NCCL is installed. With a CUDA-aware Open MPI and UCX, set
  ``OMPI_MCA_pml=ucx`` so that they go from GPU to GPU.
- NCCL needs one GPU per process.
- ``save_ovf`` needs a file system that all processes share, and the
  directory of the file must exist.
- ``save_ovf`` writes little-endian data; the processes must run on
  little-endian machines (x86-64 and ARM are).
- Spin-transfer torque, cubic anisotropy and temperature are tested against
  a run on one process (temperature by its statistics). Other features are
  not refused, but are not tested that way yet.
- The OVF file is float32 (Binary 4), also in a double precision build.

Example
-------

:file:`examples/distributed_spinwaves.py` runs spin waves in a thin film with
exchange, demag and anisotropy, a pulse in a strip and absorbing edges. It runs
on one process or on N, and writes OVF snapshots with ``save_ovf``.

Parameter sweeps
----------------

One ``mpirun`` can run several simulations at the same time, for example the
same magnet with different parameters. ``mpi_split(n)`` divides the processes
into ``n`` groups of equal size, and returns the group of this process (0 to
``n - 1``). Each group is one simulation. All processes must call it once, with
the same ``n``, before they make any world:

.. code-block:: python

   from mumaxplus import World, mpi_split

   group = mpi_split(4)
   ku1 = [1e5, 2e5, 4e5, 8e5][group]
   world = World(cellsize, distributed=True)

.. code-block:: bash

   mpirun -np 8 python sweep.py   # 4 simulations on 2 processes each

Rules:

- The number of processes must be a multiple of ``n``. Consecutive ranks form a
  group: ranks 0 and 1 are group 0, ranks 2 and 3 are group 1, and so on.
- After the split, ``mpi_rank()`` and ``mpi_size()`` give the rank and the size
  in the group. The collective calls are collective in the group only. Before
  the split, ``mpi_size()`` is 1, because MPI is not started yet: take the
  number of processes from the launcher (for example ``OMPI_COMM_WORLD_SIZE``)
  if the script needs it to choose ``n``.
- Each process keeps the GPU of its rank on the node, as without groups. Start
  one process per GPU.
- Each group writes its own files: put the group in the file names, for example
  ``save_ovf(f"m_group{group}.ovf")``. If two groups use the same name, they
  write the same file.
- A group of one process gives a normal world on one GPU.
- An error that a script does not catch stops all groups.
- The thermal noise depends on the rank in the group. Groups that set the same
  ``thermal_seed`` get the same noise. Give each group its own seed if needed.

:file:`examples/distributed_sweep.py` is a short example.

Speed-up and clusters
---------------------

:file:`examples/distributed_scaling.py` runs the same grid on 1, 2, 4 and 8
GPUs and prints the time per step, the speed-up and the efficiency::

   pixi run -e mpi python examples/distributed_scaling.py --np 1,2,4,8

The grid must be large: a small grid does not speed up, because the data
exchange then costs more than the computation. The default, 4096 x 4096 x 16,
needs 2 GPUs or more, so the line for one GPU says ``failed`` and the speed-up
is relative to 2 GPUs. For a comparison with one GPU, use
``--grid 2048,2048,8``.
The best layout is one node with all its GPUs, connected by NVLink.

GPU memory: a magnet with exchange, demag, anisotropy, magnetoelastic coupling
with elastodynamics, a geometry, regions and the RK45 solver needs about 750
bytes per cell in single precision and 1500 bytes in double precision, divided
over the processes, plus about 0.4 GB per process. A grid of 4096 x 4096 x 16
cells (268 million) then needs about 190 GB in single and 400 GB in double
precision: for example 3 GPUs with 80 GB in single, or 6 in double. With fewer
terms (only exchange and demag) it is about 540 bytes per cell in single
precision. These values are measured on smaller grids and scaled up.

- Slurm: :file:`examples/distributed_scaling.slurm` (one node, 8 GPUs).
- Run:ai and other Kubernetes clusters: :file:`examples/runai.md`, with a
  build on a shared volume or the container image of the :file:`Dockerfile`.
