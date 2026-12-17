import numpy as np

from mumaxplus import Ferromagnet, Grid, World


class TestAverage:
    def test_average_magnetization(self):
        world = World((1, 1, 1))
        magnet = Ferromagnet(world, Grid((32, 32, 5), (-10, 3, 0)))
        m = magnet.magnetization.get()
        wanted = np.average(m, axis=(1, 2, 3))
        result = magnet.magnetization.average()
        # m is random, so its average is near 0: a relative error is not stable
        assert np.allclose(result, wanted, rtol=0, atol=1e-6)

    def test_average_zeeman_energy_geometry(self):
        gridsize = (4, 5, 6)
        geo = np.zeros(gridsize[::-1])
        geo[:3, :, :] = 1  # geometry spans half of grid

        w = World((1, 1, 1))
        m1 = Ferromagnet(w, Grid(gridsize))
        m2 = Ferromagnet(w, Grid(gridsize, origin=(0, 0, gridsize[2])), geometry=geo)
        m1.magnetization, m2.magnetization = (1, 0, 1), (1, 0, 1)

        w.bias_magnetic_field = (0, 0, 1)

        assert np.isclose(
            0.5 * m1.zeeman_energy(), m2.zeeman_energy(), rtol=1e-12, atol=1e-12
        )


def test_reductions_masked_odd_grid():
    """average and max_torque on a grid with a geometry and a cell count
    that is not a multiple of the block size, compared with numpy."""
    nx, ny, nz = 37, 23, 3
    z, y, x = np.mgrid[0:nz, 0:ny, 0:nx]
    geo = (x - 18) ** 2 + (y - 11) ** 2 < 100
    world = World((1e-9, 1e-9, 1e-9))
    magnet = Ferromagnet(world, Grid((nx, ny, nz)), geometry=geo)
    magnet.msat = 800e3  # keeps |torque|^2 far below the FP32 limit
    magnet.aex = 13e-12
    rng = np.random.default_rng(1)
    magnet.magnetization = rng.normal(size=(3, nz, ny, nx))

    m = magnet.magnetization.get()
    wanted = [np.mean(m[c][geo]) for c in range(3)]
    assert np.allclose(magnet.magnetization.average(), wanted, rtol=1e-5, atol=1e-6)

    torque = magnet.torque.eval()
    wanted_max = np.max(np.linalg.norm(torque, axis=0)[geo])
    assert np.isclose(magnet.max_torque.eval(), wanted_max, rtol=1e-5)

    # A NaN in one cell is ignored by the max, as in the old kernels.
    bias = np.zeros((3, nz, ny, nx))
    bias[:, 1, 11, 18] = np.nan
    magnet.bias_magnetic_field = bias
    norms = np.linalg.norm(magnet.torque.eval(), axis=0)[geo]
    assert np.isnan(norms).sum() == 1
    assert np.isclose(magnet.max_torque.eval(), np.nanmax(norms), rtol=1e-5)
