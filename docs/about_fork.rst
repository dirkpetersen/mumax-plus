About this fork
===============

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

Multi-GPU runs with MPI (branch ``multi-gpu``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This work is for the project "Scaling Open Source Micromagnetic Solver, MuMax
Plus, for Multi-GPU Operation" of Albrecht Jander (Oregon State University),
funded by the Huang Complex Supercomputing Seed Fund (2025-26). The goal is
to run mumax⁺ on many GPUs, for larger and faster simulations.

The code is on the branch ``multi-gpu`` and is not in ``master`` yet. It adds:

- one ferromagnet that is split along y over MPI processes, with one GPU for
  each process
- halo exchange of the rows at the edges of each part
- the demag field with a distributed FFT
- elastodynamics and magnetoelastic coupling in distributed runs
- collective OVF output: all processes write into one OVF file at the same time
  (MPI-IO)
- a CUDA-aware MPI option is in work; today the halo rows go through host
  memory

How to build and run it, and what is supported and refused, is in
`docs/distributed.rst on the multi-gpu branch
<https://github.com/dirkpetersen/mumax-plus/blob/multi-gpu/docs/distributed.rst>`_.

Fixes on master
~~~~~~~~~~~~~~~

At this time, the ``master`` branch of the fork is the same as the ``master``
branch of mumax⁺ (commit ``20d8980``, "Rebuild website"), with only this
documentation added. Fixes of the fork are on other branches until they are
merged.

Release wheels (planned, not yet published)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fork plans to publish its own wheels. When they are published, this
command will install them:

.. code-block:: bash

   pip install mumaxplus --extra-index-url https://dirkpetersen.github.io/mumax-plus/simple/

This index does not exist yet. Until then, use the :doc:`installation
instructions <install>` of mumax⁺.

Where to report problems
------------------------

- A problem in the original mumax⁺ code (also when you see it in the fork):
  report it to the original project, at
  `github.com/mumax/plus/issues <https://github.com/mumax/plus/issues>`_, or ask
  in the `mumax⁺ GitHub Discussions <https://github.com/mumax/plus/discussions>`_.
- A problem that only occurs in the fork, for example in multi-GPU runs:
  report it at
  `github.com/dirkpetersen/mumax-plus/issues <https://github.com/dirkpetersen/mumax-plus/issues>`_.
