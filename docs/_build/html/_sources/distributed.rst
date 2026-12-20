:nosearch:

Distributed runs (multi-GPU)
============================

A world can be split over several processes, with one GPU for each process.
This makes larger magnets possible than one GPU can hold, and makes large runs
faster. MPI starts the processes, and NCCL sends the data between the GPUs.
This feature is new and limited: read the list of what is supported below.

How a run uses several GPUs: MPI and NCCL
-----------------------------------------

This section needs no knowledge of parallel computing.

In short: **MPI organizes the run, and NCCL moves the large data between the
GPUs.** The physics is computed on the GPUs only. There is no mode that computes
on many CPU cores.

Why the GPUs must exchange data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The magnet is cut along y into bands, and each GPU computes one band. A GPU
cannot compute its band alone, because the effective field in a cell depends on
other cells:

- **Short range (exchange, DMI):** a cell at the edge of a band needs its
  neighbours in the next band. Each GPU therefore keeps a copy of the 2 nearest
  rows of each neighbour band, the *halo*. The copy is renewed each time the
  magnetization changes. This is little data.
- **Long range (demag):** each cell feels the stray field of all other cells.
  mumax⁺ computes it with a Fourier transform (FFT) over the whole magnet. For
  this, each GPU must send a part of its data to every other GPU, and get the
  result back, each time the demag field is computed. This is a lot of data.

For 2048 × 2048 × 8 cells on 2 GPUs in single precision, the halo is about
0.4 MB. The demag sends about 0.4 GB from each GPU to the other, two times for
each demag field, and one time step computes several demag fields. So the speed
of a run on several GPUs depends mostly on how fast the demag data moves.

Who does what
~~~~~~~~~~~~~

Think of a laboratory with several instruments. MPI is the coordinator: it
assigns the work, keeps the group together and collects the results. NCCL is the
fast conveyor between the instruments, which carries the heavy material without
a detour through the office.

.. list-table::
   :header-rows: 1

   * - Step of a run
     - Done by
   * - Start one copy of the script (a *process*) for each GPU
     - MPI (``mpirun``)
   * - Give each process its number, its GPU and its band of the magnet
     - mumax⁺, with the numbers from MPI
   * - Connect the GPUs to each other
     - NCCL, after MPI passes on the contact data
   * - Compute the fields and the torque in each band
     - Each GPU
   * - Exchange the halo rows
     - NCCL (or MPI)
   * - Exchange the demag data
     - NCCL (or MPI)
   * - Agree on one time step: the largest error of all bands
     - MPI (one number)
   * - Averages and energies: add the sums of all bands
     - MPI (a few numbers)
   * - Collect the whole magnet for Python (``eval()``, ``get()``)
     - MPI
   * - Write one OVF file together (``save_ovf``)
     - MPI
   * - Divide the processes into several simulations (``mpi_split``)
     - MPI

"NCCL (or MPI)" means: mumax⁺ uses NCCL if it is installed and each process has
its own GPU. If not, MPI also carries the GPU data. The results are the same up
to rounding, but the standard MPI of the wheels first copies the data from the
GPU to the main memory of the computer, then to the other process, and then to
the other GPU. This detour is slow. A CUDA-aware MPI can avoid it.

Is MPI needed on one computer?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **One GPU: no.** A normal script does not start MPI.
- **Several GPUs in one computer: not for the fast data, but this version needs
  it to organize the run.** NCCL moves all the halo and demag data. In
  principle, another program could start the processes and do the small tasks in
  the table, and then MPI would not be needed. mumax⁺ uses MPI for them because
  MPI does all of them already, and the cost is small. The wheels include MPI,
  so there is nothing more to install.
- **Several computers (nodes): yes, in the same role.** MPI starts the processes
  on all nodes and coordinates them. NCCL is made to move the GPU data between
  nodes too, over a fast network such as InfiniBand. So MPI does not have to
  carry the large data there either; it does so only where NCCL cannot be used.
  mumax⁺ is not tested on several nodes with NCCL yet.

Because MPI already has this role, the same script can run on one GPU, on
several GPUs of one computer, and on several computers.

Benchmark: NCCL compared with MPI
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Measured on a DGX with H200 GPUs (connected by NVSwitch), in single precision,
with ``examples/distributed_scaling.py``. The times are for one time step, so
less is better. "MPI" is the Open MPI without CUDA support, as in the wheels.

.. list-table::
   :header-rows: 1

   * - Grid
     - Data moved by
     - 1 GPU
     - 2 GPUs
     - 2 GPUs compared with 1
   * - 2048 × 2048 × 8
     - NCCL
     - 155.9 ms
     - 90.3 ms
     - 1.73 times as fast
   * - 2048 × 2048 × 8
     - NCCL, with ``MUMAXPLUS_DEMAG_EXTRAPOLATION=4``
     - 78.1 ms
     - 42.6 ms
     - 1.83 times as fast
   * - 2048 × 2048 × 8
     - MPI
     - 156.0 ms
     - 1153 ms
     - 7.4 times slower
   * - 4096 × 4096 × 16
     - NCCL
     - not possible
     - 764 ms
     -
   * - 4096 × 4096 × 16
     - NCCL, with ``MUMAXPLUS_DEMAG_EXTRAPOLATION=4``
     - not possible
     - 344 ms
     -
   * - 4096 × 4096 × 16
     - MPI
     - not possible
     - 9355 ms
     -

How to read the table:

- On 1 GPU, MPI and NCCL give the same time, because there is nothing to
  exchange.
- On 2 GPUs, a step with MPI takes 12 to 13 times as long as with NCCL. With MPI, the GPUs wait for
  data most of the time, and the second GPU makes the run slower.
- 2 GPUs are not fully 2 times as fast, because the exchange costs some time
  also with NCCL.
- The demag extrapolation computes the demag field less often. This is faster,
  but it is an approximation: see `Options for more speed`_.
- The 4096 × 4096 × 16 grid (268 million cells) cannot run on one GPU of any
  size: the demag doubles the grid along x, y and z, and one process can have
  fewer than 2³¹ cells in that padded grid. Split such a grid over 2 or more
  GPUs.

Runs on more than 2 of these GPUs are not measured yet.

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

For timings, see `Benchmark: NCCL compared with MPI`_.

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
