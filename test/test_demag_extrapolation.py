"""The demag at the later Runge-Kutta stages from a polynomial through the last
steps (MUMAXPLUS_DEMAG_EXTRAPOLATION): close to the exact run, also after the
script changes the magnetization between two runs."""

import os
import subprocess
import sys

import numpy as np

SCRIPT = """
import sys
import numpy as np
from mumaxplus import Ferromagnet, Grid, World

world = World((5e-9, 5e-9, 3e-9))
magnet = Ferromagnet(world, Grid((64, 16, 1)))
magnet.msat = 800e3
magnet.aex = 13e-12
magnet.alpha = 0.02
magnet.magnetization = (1, 0.1, 0)
world.timesolver.run(2e-11)
magnet.magnetization = (0.2, 1, 0.1)  # outside a step: the history must go
world.timesolver.run(2e-11)
np.save(sys.argv[1], magnet.magnetization.eval())
"""


def run(degree, tmp_path):
    out = tmp_path / f"m{degree}.npy"
    env = os.environ | {"MUMAXPLUS_DEMAG_EXTRAPOLATION": str(degree)}
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return np.load(out)


def test_extrapolation_close_to_exact(tmp_path):
    exact = run(0, tmp_path)
    extrapolated = run(4, tmp_path)
    error = np.max(np.abs(extrapolated - exact))
    assert 0 < error < 1e-3, error  # 0 would mean that it was not used
