About this fork
===============

.. warning::

   This fork is a test bed for new infrastructure: multi-GPU runs (MPI and
   NCCL), release wheels and the documentation pipeline. It is not the official
   mumax⁺, it has no support, and it is not for production use. For real
   work, use the original mumax⁺.

This site documents `dirkpetersen/mumax-plus
<https://github.com/dirkpetersen/mumax-plus>`_, a fork of `mumax⁺
<https://github.com/mumax/plus>`_. mumax⁺ is made by the `DyNaMat group, Ghent
University, Belgium <https://www.ugent.be/we/solidstatesciences/dynamat/en>`_.
Almost all of the code and of this documentation comes from the original
project. For the original documentation, go to
`mumax.github.io/plus <https://mumax.github.io/plus/>`_.

If you use mumax⁺ or this fork, please cite the original paper. The
:doc:`start page <index>` gives the citation and BibTeX.

Licence
-------

The fork uses the same licence as mumax⁺: the GNU General Public License,
version 3 (the ``LICENSE`` file in the repository).

What the fork adds
------------------

Multi-GPU runs with MPI and NCCL (branch ``multi-gpu``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The goal of this work is to run mumax⁺ on many GPUs, for larger and faster
simulations.

The code is on the branch ``multi-gpu`` and is not in ``master`` yet. It adds:

- one ferromagnet that is split along y over MPI processes, with one GPU for
  each process
- halo exchange of the rows at the edges of each part
- the demag field with a distributed FFT
- elastodynamics and magnetoelastic coupling in distributed runs
- collective OVF output: all processes write into one OVF file at the same time
  (MPI-IO)
- data from GPU to GPU with NCCL over NVLink and NVSwitch (tested on 2 H200
  GPUs)
- two optional settings for more speed: demag transfers in half the bytes, and
  extrapolation of the demag field between the stages of a time step
- a CUDA-aware MPI path for the halo rows and the FFT (used when Open MPI
  reports CUDA support at run time, or set with ``MUMAXPLUS_CUDA_AWARE=0`` or
  ``1``; tested equal to the host path, not yet tested on a node with several
  GPUs)
- MPI in the pip wheels: they link to Open MPI from the ``openmpi`` pip
  package, so ``pip install`` gives multi-GPU runs with no compile step
- the choice of one GPU for each process on a node, and a benchmark script
  (``test/mpi/bench_distributed.py``)

How to build and run it, and what is supported and refused, is in
:doc:`distributed`.

Fixes on master
~~~~~~~~~~~~~~~

At this time, the ``master`` branch of the fork is the same as the ``master``
branch of mumax⁺ (commit ``20d8980``, "Rebuild website"), with only this
documentation and one README line added. Fixes of the fork are on other branches until they are
merged.

Release wheels (test releases)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fork publishes test wheels for Linux (Python 3.11 to 3.15, built with
CUDA 12.9) as GitHub releases, and a pip index on this site. The
:doc:`start page <index>` gives the install commands.

Where to report problems
------------------------

- A problem in the original mumax⁺ code (also when you see it in the fork):
  report it to the original project, at
  `github.com/mumax/plus/issues <https://github.com/mumax/plus/issues>`_, or ask
  in the `mumax⁺ GitHub Discussions <https://github.com/mumax/plus/discussions>`_.
- The fork has no issue tracker, because it is a test fork with no support.
