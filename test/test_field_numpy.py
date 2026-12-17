import numpy as np

from mumaxplus import Ferromagnet, Grid, World


def make_magnet():
    return Ferromagnet(World((1e-9, 1e-9, 1e-9)), Grid((4, 3, 2)))


def test_set_variable_from_strided_array():
    magnet = make_magnet()
    dtype = magnet.magnetization.get().dtype  # same precision: no implicit copy
    data = np.random.rand(3, 2, 3, 8).astype(dtype)[..., ::2]  # strided view
    magnet.magnetization = data
    wanted = data / np.linalg.norm(data, axis=0)
    assert np.allclose(magnet.magnetization.get(), wanted, rtol=1e-6)


def test_set_parameter_from_transposed_array():
    magnet = make_magnet()
    dtype = magnet.msat.eval().dtype
    data = np.random.rand(4, 3, 2, 1).astype(dtype).T  # (1, nz, ny, nx), F-ordered
    magnet.msat = data
    assert np.allclose(magnet.msat.eval(), data, rtol=1e-6)


def test_geometry_and_regions_from_transposed_array():
    world = World((1e-9, 1e-9, 1e-9))
    mask_xyz = np.random.rand(4, 3, 2) > 0.5  # (x, y, z) index order
    mask_xyz[0, 0, 0] = True
    regions_xyz = np.random.randint(0, 5, (4, 3, 2))
    magnet = Ferromagnet(
        world, Grid((4, 3, 2)), geometry=mask_xyz.T, regions=regions_xyz.T
    )
    assert np.array_equal(magnet.geometry, mask_xyz.T)
    assert np.array_equal(magnet.regions, regions_xyz.T)


def test_set_variable_from_transposed_float64_array():
    magnet = make_magnet()
    data = np.random.rand(4, 3, 2, 3).T  # float64 and F-ordered
    magnet.magnetization = data
    wanted = data / np.linalg.norm(data, axis=0)
    assert np.allclose(magnet.magnetization.get(), wanted, rtol=1e-6)
