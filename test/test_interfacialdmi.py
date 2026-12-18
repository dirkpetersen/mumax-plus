import numpy as np

from mumaxplus import Ferromagnet, Grid, World

X, Y, Z = 0, 1, 2


def compute_interfacialdmi_numpy(magnet):
    m = magnet.magnetization.get()
    cs = magnet.cellsize
    h = np.zeros(m.shape)

    Dxxz = magnet.dmi_tensor.xxz.average()
    Dyyz = magnet.dmi_tensor.yyz.average()

    # -x neighbor
    m_ = np.roll(m, 1, axis=3)
    h[X][:, :, 1:] -= Dxxz * m_[Z][:, :, 1:] / cs[0]
    h[Z][:, :, 1:] += Dxxz * m_[X][:, :, 1:] / cs[0]

    # +x neighbor
    m_ = np.roll(m, -1, axis=3)
    h[X][:, :, 0:-1] += Dxxz * m_[Z][:, :, 0:-1] / cs[0]
    h[Z][:, :, 0:-1] -= Dxxz * m_[X][:, :, 0:-1] / cs[0]

    # -y neighbor
    m_ = np.roll(m, 1, axis=2)
    h[Y][:, 1:, :] -= Dyyz * m_[Z][:, 1:, :] / cs[1]
    h[Z][:, 1:, :] += Dyyz * m_[Y][:, 1:, :] / cs[1]

    # +y neighbor
    m_ = np.roll(m, -1, axis=2)
    h[Y][:, 0:-1, :] += Dyyz * m_[Z][:, 0:-1, :] / cs[1]
    h[Z][:, 0:-1, :] -= Dyyz * m_[Y][:, 0:-1, :] / cs[1]

    h /= magnet.msat.average()[0]
    return h


class TestInterfacialDmi:
    def test_interfacialdmi(self):
        cellsize = (1.1, 2.0, 3.2)
        world = World(cellsize)
        magnet = Ferromagnet(world, Grid((4, 5, 3)))
        magnet.enable_openbc = True  # open boundary conditions in this test
        magnet.msat = 3.1
        magnet.dmi_tensor.xxz = 7.1
        magnet.dmi_tensor.yyz = -7.1

        result = magnet.dmi_field.eval()
        wanted = compute_interfacialdmi_numpy(magnet)

        # Divide by the largest value: a component can be almost 0 in some cells.
        max_relative_error = np.max(np.abs(result - wanted)) / np.max(np.abs(wanted))

        assert max_relative_error < 1e-5
