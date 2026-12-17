import numpy as np

from mumaxplus import Grid, NcAfm, World


def max_absolute_error(result, wanted):
    """Maximum error for vector quantities."""
    return np.max(np.linalg.norm(result - wanted, axis=0))


def max_semirelative_error(result, wanted):
    """Like relative error, but divides by the maximum of wanted.
    Useful when removing units but the results go through zero.
    """
    return max_absolute_error(result, wanted) / np.max(abs(wanted))


def compute_octupole_vector(m1, m2, m3, ms1, ms2, ms3):
    m1, m2, m3 = (np.asarray(m, dtype=np.float64) for m in (m1, m2, m3))

    def rotate_120(m, ref):
        k = np.cross(ref, m, axis=0)
        k /= np.linalg.norm(k, axis=0)
        s = np.sign(np.sum(ref * m, axis=0))
        s[s == 0] = 1  # perpendicular vectors
        return -0.5 * m + np.cross(k, m, axis=0) * (np.sqrt(3) / 2) * s

    m2r = rotate_120(m2, m1)
    m3r = rotate_120(m3, m1)

    return (m1 * ms1 + m2r * ms2 + m3r * ms3) / (ms1 + ms2 + ms3)


class TestOctupoleVector:
    def test_octupole_vector(self):
        world = World((1, 1, 1))
        magnet = NcAfm(world, Grid((32, 32, 32)))
        ms1, ms2, ms3 = 123, 456, 789
        magnet.sub1.msat = ms1
        magnet.sub2.msat = ms2
        magnet.sub3.msat = ms3
        m1 = magnet.sub1.magnetization()
        m2 = magnet.sub2.magnetization()
        m3 = magnet.sub3.magnetization()

        result = magnet.octupole_vector()
        wanted = compute_octupole_vector(m1, m2, m3, ms1, ms2, ms3)
        # The rotation axis cross(m1, m) is ill-conditioned when m is almost
        # parallel to m1 (error about eps / angle in single precision), and the
        # rotation sign flips when m is perpendicular to m1. The random (clock
        # seeded) magnetization hits such cells, so leave them out; the
        # exactly parallel and perpendicular cases have their own tests.
        well_conditioned = np.ones(m1.shape[1:], dtype=bool)
        for m in (m2, m3):
            well_conditioned &= np.linalg.norm(np.cross(m1, m, axis=0), axis=0) > 1e-2
            well_conditioned &= np.abs(np.sum(m1 * m, axis=0)) > 1e-3
        assert np.mean(well_conditioned) > 0.99
        error = np.linalg.norm(result - wanted, axis=0)[well_conditioned]
        assert np.max(error) / np.max(abs(wanted)) < 5e-6

    def test_octupole_vector_uniform(self):
        world = World((1, 1, 1))
        magnet = NcAfm(world, Grid((1, 1, 1)))
        magnet.msat = 10
        magnet.magnetization = (1, 0, 0)

        result = magnet.octupole_vector()
        assert np.all(result == 0)

    def test_octupole_vector_120(self):
        world = World((1, 1, 1))
        magnet = NcAfm(world, Grid((1, 1, 1)))
        magnet.msat = 10
        for i, sub in enumerate(magnet.sublattices):
            theta = i * 120 * np.pi / 180
            sub.magnetization = (np.cos(theta), np.sin(theta), 0)

        result = magnet.octupole_vector()
        assert np.allclose(result.squeeze(), [1, 0, 0])

    def test_octupole_vector_perpendicular(self):
        # dot(m1, m) == 0 exactly: the kernel rotates as for a positive dot
        world = World((1, 1, 1))
        magnet = NcAfm(world, Grid((1, 1, 1)))
        magnet.msat = 10
        ms = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        for sub, m in zip(magnet.sublattices, ms):
            sub.magnetization = m
        m1, m2, m3 = (np.array(m, dtype=float).reshape(3, 1, 1, 1) for m in ms)
        wanted = compute_octupole_vector(m1, m2, m3, 10, 10, 10)
        assert np.allclose(magnet.octupole_vector(), wanted, atol=1e-6)
