:nosearch:

mumax\ :sup:`+`
=========================

.. raw:: html

   <p class="badges">
   <a href="https://github.com/dirkpetersen/mumax-plus/actions/workflows/wheels.yml"><img alt="Release wheels" src="https://github.com/dirkpetersen/mumax-plus/actions/workflows/wheels.yml/badge.svg"></a>
   <a href="https://dirkpetersen.github.io/mumax-plus/"><img alt="Docs" src="https://github.com/dirkpetersen/mumax-plus/actions/workflows/deploy-docs-fork.yml/badge.svg?branch=multi-gpu"></a>
   <a href="https://github.com/dirkpetersen/mumax-plus/releases"><img alt="Release" src="https://img.shields.io/github/v/release/dirkpetersen/mumax-plus?include_prereleases&amp;label=release"></a>
   <a href="https://github.com/dirkpetersen/mumax-plus/releases"><img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-3776AB?logo=python&amp;logoColor=white"></a>
   <a href="https://dirkpetersen.github.io/mumax-plus/install.html"><img alt="CUDA" src="https://img.shields.io/badge/CUDA-12.9%20wheels%20%7C%2013%20source-76B900?logo=nvidia&amp;logoColor=white"></a>
   <a href="https://github.com/dirkpetersen/mumax-plus/releases"><img alt="Platform" src="https://img.shields.io/badge/platform-linux%20x86__64-lightgrey?logo=linux&amp;logoColor=white"></a>
   <a href="https://dirkpetersen.github.io/mumax-plus/distributed.html"><img alt="Multi-GPU" src="https://img.shields.io/badge/multi--GPU-MPI-orange"></a>
   <a href="https://github.com/dirkpetersen/mumax-plus/blob/multi-gpu/LICENSE"><img alt="License" src="https://img.shields.io/github/license/dirkpetersen/mumax-plus"></a>
   <a href="https://github.com/dirkpetersen/mumax-plus/commits/multi-gpu"><img alt="Last commit" src="https://img.shields.io/github/last-commit/dirkpetersen/mumax-plus/multi-gpu"></a>
   <a href="https://doi.org/10.1038/s41524-025-01893-y"><img alt="Paper DOI" src="https://img.shields.io/badge/DOI-10.1038%2Fs41524--025--01893--y-blue"></a>
   <a href="https://github.com/mumax/plus"><img alt="Fork of mumax/plus" src="https://img.shields.io/badge/fork%20of-mumax%2Fplus-informational?logo=github"></a>
   </p>

.. rubric:: Quick install (Linux, NVIDIA GPU)

.. code-block:: bash

   python3 -m venv mumaxplus && source mumaxplus/bin/activate
   pip install "mumaxplus==1.2.2+dp1" --extra-index-url https://dirkpetersen.github.io/mumax-plus/simple/
   python -c "import mumaxplus; print(mumaxplus.__version__)"

You need Linux on x86_64, Python 3.11 to 3.15, an NVIDIA GPU of the Pascal
generation (sm_60) or newer, and NVIDIA driver 525.60.13 or newer. pip also
installs the CUDA libraries, so you do not need a CUDA toolkit. Keep the
version pin: without it, pip can take a newer mumax⁺ release from PyPI in
place of this fork. For the original mumax⁺, see its
`installation instructions <https://mumax.github.io/plus/install.html>`_.

.. rubric:: Quick test: standard problem 4

Save this as ``sp4.py`` and run ``python sp4.py`` in the same venv:

.. code-block:: python

   from mumaxplus import Ferromagnet, Grid, World

   # Standard problem 4: a thin permalloy film of 500 nm x 125 nm x 3 nm
   world = World(cellsize=(500e-9 / 128, 125e-9 / 32, 3e-9))
   magnet = Ferromagnet(world, Grid((128, 32, 1)))
   magnet.msat = 800e3
   magnet.aex = 13e-12
   magnet.alpha = 0.02

   magnet.magnetization = (1, 0.1, 0)
   magnet.minimize()  # relax to the s-state

   world.bias_magnetic_field = (-24.6e-3, 4.3e-3, 0)  # field 1 of the problem
   world.timesolver.run(1e-9)  # 1 ns of dynamics
   print("<m> after 1 ns:", magnet.magnetization.average())

It runs in some seconds and prints an average magnetization of about
``[-0.98, 0.13, 0.04]``.

.. note::

   This runs on **one GPU**. mumax⁺ does not spread a run over more GPUs by
   itself. For more GPUs, build mumax⁺ with MPI (``pixi run -e mpi build``, see
   :doc:`install`; the pip wheels have no MPI), make the world with
   ``World(..., distributed=True)``, and start one process per GPU, for example
   ``mpirun -n 2 python sp4.py``. The grid is then split along y over the
   processes. A problem as small as this one does not run faster on more GPUs:
   see :doc:`distributed`.

The `examples
<https://github.com/dirkpetersen/mumax-plus/tree/multi-gpu/examples>`_ folder
and the :doc:`tutorials <tutorial>` show more.

.. warning::

   **This is a test fork.** It exists only to test new infrastructure for
   mumax⁺: multi-GPU runs with MPI, release wheels and this documentation
   pipeline. It is not the official mumax⁺, it is not supported, and it is not
   for production use. Its branches can change or go away at any time. For
   real work, use the original mumax⁺ at
   `github.com/mumax/plus <https://github.com/mumax/plus>`_.

.. important::

   **This is a fork of mumax⁺.** The original mumax⁺ is made by the
   `DyNaMat group, Ghent University, Belgium
   <https://www.ugent.be/we/solidstatesciences/dynamat/en>`_. All credit for
   mumax⁺ goes to its authors.

   - Original project: `github.com/mumax/plus <https://github.com/mumax/plus>`_
   - Original documentation: `mumax.github.io/plus <https://mumax.github.io/plus/>`_
   - This fork: `github.com/dirkpetersen/mumax-plus <https://github.com/dirkpetersen/mumax-plus>`_.
     Read :doc:`about_fork` for what the fork adds.

   **Please cite the original paper** if you use mumax⁺, also when you use
   this fork:

       Lars Moreels, Ian Lateur, Diego De Gusem, Jeroen Mulkers, Jonathan Maes,
       Milorad V. Milošević, Jonathan Leliaert and Bartel Van Waeyenberge,
       "mumax+: extensible GPU-accelerated micromagnetics and beyond",
       *npj Computational Materials* **12**, 71 (2026).
       `doi:10.1038/s41524-025-01893-y <https://doi.org/10.1038/s41524-025-01893-y>`_

How to cite
-----------

BibTeX for the paper above (made from the ``CITATION.cff`` file of the
original project and the journal record):

.. code-block:: bibtex

   @article{moreels2026mumaxplus,
     author  = {Moreels, Lars and Lateur, Ian and De Gusem, Diego and
                Mulkers, Jeroen and Maes, Jonathan and Milo{\v{s}}evi{\'c}, Milorad V. and
                Leliaert, Jonathan and Van Waeyenberge, Bartel},
     title   = {mumax+: extensible GPU-accelerated micromagnetics and beyond},
     journal = {npj Computational Materials},
     volume  = {12},
     pages   = {71},
     year    = {2026},
     doi     = {10.1038/s41524-025-01893-y},
     url     = {https://www.nature.com/articles/s41524-025-01893-y}
   }

The software itself is cited as "mumax⁺" by Jeroen Mulkers, Lars Moreels, Ian
Lateur and Diego De Gusem (``CITATION.cff``, version 1.2.2), at
https://github.com/mumax/plus.

Licence
-------

mumax⁺ is free software under the
`GNU General Public License, version 3 <https://github.com/mumax/plus/blob/master/LICENSE>`_.
This fork uses the same licence, without change.

Welcome to the documentation!
-----------------------------

`mumax⁺ <https://github.com/mumax/plus>`_ is a versatile and extensible
GPU-accelerated micromagnetic simulator written in C++ and CUDA with a Python
interface. This project is in development alongside
`mumax³ <https://github.com/mumax/3>`_. If you have any questions, feel free to 
use the `mumax⁺ GitHub Discussions <https://github.com/mumax/plus/discussions>`_.

Citations
---------

mumax\ :sup:`+` is described in the following paper:

    mumax+: extensible GPU-accelerated micromagnetics and beyond

    https://www.nature.com/articles/s41524-025-01893-y

Please cite this paper if you would like to cite mumax\ :sup:`+`.
All demonstrations in the paper were simulated using version `v1.1.0 <https://github.com/mumax/plus/tree/v1.1.0>`_ of the code. The scripts used to generate the data can be found in the `paper2025 directory <https://github.com/mumax/plus/tree/paper2025/paper2025>`_ under the `paper2025 tag <https://github.com/mumax/plus/tree/paper2025>`_.

GPU Performance
---------------

mumax\ :sup:`+` is cross-platform and runs on Linux and Windows platforms. All installation
instructions can be found on the :doc:`installation page <install>`. You will
need an NVIDIA GPU and the benchmark below may guide your GPU choice.

  .. raw:: html
     :file: _static/bench.html

If you would like to contribute your GPU benchmark to this figure, run
:file:`examples/bench.py` and share the contents of the resulting
:file:`bench.txt` file `here <https://github.com/mumax/plus/discussions/categories/benchmarks>`_.
If you have multiple different GPUs in your system, you can use the optional flag ``--all``
to benchmark them all. Even if your GPU is already included in the list, we appreciate additional
benchmarks, as they allow us to estimate and display error bars in the figure.

Contents
--------

.. toctree::
    :maxdepth: 1

    about_fork
    install
    distributed

.. toctree::
    :maxdepth: 3
    :titlesonly:

    api

.. toctree::
    :maxdepth: 3
    :titlesonly:

    tutorial

.. toctree::
    :maxdepth: 2

    examples

.. toctree::
    :maxdepth: 2

    class_diagrams