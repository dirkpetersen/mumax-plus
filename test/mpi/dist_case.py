"""Cases for test_distributed.py.

Run as ``mpirun -np N python dist_case.py <case> <out.npz>``: the case runs on a
world split over the N processes, and rank 0 saves the results. ``run(case,
False)`` gives the same case on one process, for the comparison.
"""

import os
import pathlib
import sys

import numpy as np

from mumaxplus import (
    Ferromagnet,
    FieldQuantity,
    Grid,
    StrayField,
    World,
    _cpp,
    mpi_split,
)

WORKDIR = "."  # where cases write files


def random_m(shape, seed=1):
    return np.random.default_rng(seed).normal(size=(3, *shape))


def magnet(world, size, **kwargs):
    m = Ferromagnet(world, Grid(size), **kwargs)
    m.enable_demag = False
    return m


def case_roundtrip(distributed):
    world = World((1e-9, 1e-9, 1e-9), distributed=distributed)
    m = magnet(world, (16, 13, 3))
    m.magnetization = random_m((3, 13, 16))
    return {"m": m.magnetization(), "grid": np.array(m.grid.size)}


def case_exchange(distributed):
    nx, ny, nz = 20, 17, 2
    x, y = np.meshgrid(np.arange(nx), np.arange(ny))
    disk = (x - nx / 2) ** 2 + (y - ny / 2) ** 2 < (ny / 2) ** 2
    geometry = np.broadcast_to(disk, (nz, ny, nx))
    regions = np.broadcast_to((y > ny // 2).astype(int), (nz, ny, nx))
    world = World((1e-9, 1.2e-9, 2e-9), distributed=distributed)
    m = magnet(world, (nx, ny, nz), geometry=geometry, regions=regions)
    m.msat = 800e3
    m.aex = np.random.default_rng(2).uniform(5e-12, 15e-12, (1, nz, ny, nx))
    m.inter_exchange.set_between(0, 1, 7e-12)
    m.magnetization = random_m((nz, ny, nx))
    return {
        "h": m.exchange_field(),
        "geometry": m.geometry,
        "regions": m.regions,
        "average": np.array(m.magnetization.average()),
        "energy": np.array(m.exchange_energy()),
    }


def case_evolve(distributed, pbc=False):
    n = (24, 19, 2)
    kwargs = {}
    if pbc:
        kwargs = dict(mastergrid=Grid((0, n[1], 0)), pbc_repetitions=(0, 1, 0))
    world = World((2e-9, 2e-9, 2e-9), distributed=distributed, **kwargs)
    m = magnet(world, n)
    m.msat = 800e3
    m.aex = 13e-12
    m.alpha = 0.1
    m.ku1 = 4e5
    m.anisU = (0, 0.3, 1)
    world.bias_magnetic_field = (0.01, 0.02, 0.1)
    m.magnetization = random_m((n[2], n[1], n[0]))
    world.timesolver.adaptive_timestep = True
    world.timesolver.steps(50)
    return {
        "m": m.magnetization(),
        "time": np.array(world.timesolver.time),
        "timestep": np.array(world.timesolver.timestep),
        "energy": np.array(m.total_energy()),
        "average": np.array(m.magnetization.average()),
    }


def case_more_terms(distributed):
    # cubic anisotropy and Zhang-Li spin-transfer torque (a stencil of m), then
    # a run with both
    n = (22, 17, 3)
    world = World((2e-9, 2.5e-9, 3e-9), distributed=distributed)
    m = magnet(world, n)
    m.msat = 800e3
    m.aex = 13e-12
    m.alpha = 0.05
    m.kc1 = -3e4
    m.kc2 = 1e4
    m.anisC1 = (1, 0, 0)
    m.anisC2 = (0, 1, 0)
    m.xi = 0.1
    m.pol = 0.5
    m.jcur = (1e11, 3e10, 0)
    m.magnetization = random_m((n[2], n[1], n[0]), seed=3)
    result = {
        "h_anis": m.anisotropy_field(),
        "stt": m.spin_transfer_torque(),
        "torque": m.torque(),
    }
    world.timesolver.adaptive_timestep = False
    world.timesolver.timestep = 2e-14
    world.timesolver.steps(30)
    result["m"] = m.magnetization()
    return result


def case_thermal(distributed):
    # the noise differs per process: compare its statistics, not its values
    n = (64, 48, 2)
    world = World((2e-9, 2e-9, 2e-9), distributed=distributed)
    m = magnet(world, n)
    m.msat = 800e3
    m.alpha = 0.1
    m.temperature = 300
    world.timesolver.timestep = 1e-13
    noise = m.thermal_noise()
    return {"std": noise.std(axis=(1, 2, 3)), "mean": noise.mean(axis=(1, 2, 3))}


def case_demag(distributed, size=(20, 13, 3), pbc=False):
    kwargs = {}
    if pbc:
        kwargs = dict(mastergrid=Grid((0, size[1], 0)), pbc_repetitions=(0, 2, 0))
    world = World((2e-9, 2.5e-9, 1.5e-9), distributed=distributed, **kwargs)
    nx, ny, nz = size
    x, y = np.meshgrid(np.arange(nx), np.arange(ny))
    geometry = np.broadcast_to((x - nx / 2) ** 2 + (y - ny / 2) ** 2 < (ny / 2) ** 2,
                               (nz, ny, nx))
    m = Ferromagnet(world, Grid(size), geometry=geometry)
    m.msat = np.random.default_rng(3).uniform(5e5, 9e5, (1, nz, ny, nx))
    m.magnetization = random_m((nz, ny, nx))
    return {"h": m.demag_field(), "energy": np.array(m.demag_energy())}


def case_evolve_demag(distributed):
    world = World((3e-9, 3e-9, 3e-9), distributed=distributed)
    n = (24, 17, 2)
    m = Ferromagnet(world, Grid(n))  # demag on
    m.msat = 800e3
    m.aex = 13e-12
    m.alpha = 0.1
    m.magnetization = random_m((n[2], n[1], n[0]))
    world.timesolver.timestep = 1e-13  # fixed: the demag is not bitwise equal
    world.timesolver.adaptive_timestep = False
    world.timesolver.steps(20)
    return {"m": m.magnetization(), "energy": np.array(m.total_energy())}


def case_dmi_callable(distributed):
    world = World((1e-9, 1e-9, 1e-9), distributed=distributed)
    m = magnet(world, (16, 15, 2))
    m.msat = lambda x, y, z: 8e5 + 1e5 * np.sin(y * 3e8)
    m.aex = 13e-12
    m.dmi_tensor.set_interfacial_dmi(3e-3)
    m.magnetization = lambda x, y, z: (np.cos(y * 4e8), np.sin(y * 4e8), 0.3 + x * 1e7)
    return {
        "msat": m.msat.eval(),
        "m": m.magnetization(),
        "dmi": m.dmi_field(),
        "exchange": m.exchange_field(),
    }


def case_ovf(distributed):
    world = World((1e-9, 2e-9, 3e-9), distributed=distributed)
    m = magnet(world, (16, 13, 3), name="film")  # the name is in the file
    m.msat = np.random.default_rng(4).uniform(5e5, 9e5, (1, 3, 13, 16))
    m.aex = 13e-12
    m.magnetization = random_m((3, 13, 16))
    world.timesolver.steps(3)  # a time in the header that is not 0
    result = {}
    for key, q in [("ovf_m", m.magnetization), ("ovf_msat", m.msat)]:
        path = os.path.join(WORKDIR, f"{key}-{_cpp.mpi_size()}.ovf")
        if _cpp.mpi_rank() == 0:
            with open(path, "wb") as f:
                f.write(b"x" * 10**6)  # a longer old file: no tail must remain
        m.magnetization.average()  # an MPI_Allreduce: rank 0 has written the file
        q.save_ovf(pathlib.Path(path))
        with open(path, "rb") as f:
            result[key] = np.frombuffer(f.read(), dtype=np.uint8)
    # the default name, in the directory of the run
    count = FieldQuantity._ovf_counts.get(m.magnetization.name, 0)
    cwd = os.getcwd()
    os.chdir(WORKDIR)
    try:
        m.magnetization.save_ovf()
    finally:
        os.chdir(cwd)
    name = f"film_magnetization_{count:06d}.ovf"
    with open(os.path.join(WORKDIR, name), "rb") as f:
        assert f.read() == result["ovf_m"].tobytes()
    h = m.exchange_field.eval(rank0_only=True)
    m0 = m.magnetization.get(rank0_only=True)
    if _cpp.mpi_rank() > 0:
        assert h is None and m0 is None
    else:
        result["h"], result["m"] = h, m0
    return result


def case_sweep(distributed, groups=2, group=None):
    # one mpirun, several simulations: the group selects the parameters
    if distributed:
        group = mpi_split(groups)
    world = World((3e-9, 3e-9, 3e-9), distributed=distributed)
    n = (24, 17, 2)
    m = Ferromagnet(world, Grid(n), name="sweep")  # demag on
    m.msat = 800e3
    m.aex = 13e-12
    m.alpha = 0.1
    m.ku1 = 2e5 * (1 + group)
    m.anisU = (0, 0.3, 1)
    m.magnetization = random_m((n[2], n[1], n[0]), seed=1 + group)
    path = os.path.join(WORKDIR, f"sweep-{group}.ovf")  # the group in the file name
    m.magnetization.save_ovf(path)
    with open(path, "rb") as f:
        ovf = np.frombuffer(f.read(), dtype=np.uint8)
    world.timesolver.timestep = 1e-13  # fixed: the demag is not bitwise equal
    world.timesolver.adaptive_timestep = False
    world.timesolver.steps(20)
    return {
        "group": np.array(group),
        "size": np.array(_cpp.mpi_size()),
        "ovf_m": ovf,
        "m": m.magnetization(),
        "energy": np.array(m.total_energy()),
    }


def case_split_refusals(distributed):
    whats = {}
    try:
        mpi_split(2)  # 3 processes
    except ValueError as e:
        whats["not_multiple"] = str(e)
    World((1e-9, 1e-9, 1e-9), distributed=distributed)
    try:
        mpi_split(3)
    except RuntimeError as e:
        whats["too_late"] = str(e)
    return {k: np.array(v) for k, v in whats.items()}


def case_minimize(distributed):
    world = World((2e-9, 2e-9, 2e-9), distributed=distributed)
    m = magnet(world, (24, 19, 2))
    m.msat = 800e3
    m.aex = 13e-12
    m.ku1 = 4e5
    m.anisU = (0, 0.3, 1)
    world.bias_magnetic_field = (0.01, 0.02, 0.1)
    m.magnetization = lambda x, y, z: (np.cos(y * 1e8), np.sin(y * 1e8), 0.2)
    m.minimize()
    return {"m": m.magnetization(), "energy": np.array(m.total_energy())}


def elastic_magnet(world, n, geometry=None):
    m = magnet(world, n, geometry=geometry)
    m.msat = 800e3
    m.aex = 13e-12
    m.alpha = 0.1
    m.B1 = -8.8e6
    m.B2 = -4.4e6
    return m


def case_magnetoelastic_rigid(distributed):
    n = (16, 15, 2)
    world = World((2e-9, 2e-9, 2e-9), distributed=distributed)
    m = elastic_magnet(world, n)
    m.rigid_norm_strain = np.random.default_rng(4).uniform(-1e-3, 1e-3, (3, 2, 15, 16))
    m.rigid_shear_strain = (2e-4, -1e-4, 3e-4)
    m.magnetization = random_m((n[2], n[1], n[0]))
    return {
        "h_mel": m.magnetoelastic_field(),
        "energy": np.array(m.magnetoelastic_energy()),
    }


def case_elastic_evolve(distributed, pbc=False):
    nx, ny, nz = 20, 17, 2
    kwargs, geometry = {}, None
    if pbc:
        kwargs = dict(mastergrid=Grid((0, ny, 0)), pbc_repetitions=(0, 1, 0))
    else:
        x, y = np.meshgrid(np.arange(nx), np.arange(ny))
        disk = (x - nx / 2) ** 2 + (y - ny / 2) ** 2 < (ny / 2) ** 2
        geometry = np.broadcast_to(disk, (nz, ny, nx))
    world = World((2e-9, 2e-9, 2e-9), distributed=distributed, **kwargs)
    m = elastic_magnet(world, (nx, ny, nz), geometry)
    m.enable_elastodynamics = True
    m.C11, m.C12, m.C44 = 283e9, 58e9, 166e9
    if not pbc:  # a stiffness that is not uniform
        m.C11 = np.random.default_rng(7).uniform(250e9, 300e9, (1, nz, ny, nx))
    m.rho = np.random.default_rng(5).uniform(7e3, 9e3, (1, nz, ny, nx))
    m.eta = 1e10
    m.stiffness_damping = 1e-14
    m.boundary_traction.pos_y_side = (1e8, 0, 0)
    m.boundary_traction.neg_x_side = (0, 2e8, 0)
    m.magnetization = random_m((nz, ny, nx))
    rng = np.random.default_rng(6)
    m.elastic_displacement = rng.uniform(-1e-11, 1e-11, (3, nz, ny, nx))
    m.elastic_velocity = rng.uniform(-1, 1, (3, nz, ny, nx))
    stencils = {
        "force0": m.internal_body_force(),
        "stress0": m.stress_tensor(),
        "poynting0": m.poynting_vector(),
    }
    world.timesolver.adaptive_timestep = True
    # enable_elastodynamics set the time step from the clock-seeded default m
    world.timesolver.timestep = world.timesolver.sensible_timestep
    world.timesolver.steps(30)
    return stencils | {
        "m": m.magnetization(),
        "u": m.elastic_displacement(),
        "v": m.elastic_velocity(),
        "time": np.array(world.timesolver.time),
        "timestep": np.array(world.timesolver.timestep),
        "kinetic_energy": np.array(m.kinetic_energy()),
        "elastic_energy": np.array(m.elastic_energy()),
        "magnetoelastic_energy": np.array(m.magnetoelastic_energy()),
    }


def refusal(what):
    """Do one thing that a distributed world refuses; return the error message."""
    world = World((1e-9, 1e-9, 1e-9), distributed=True)
    try:
        if what == "few_rows":
            magnet(world, (8, 2 * _cpp.mpi_size() - 1, 1))
        elif what == "stray_field_on_grid":
            StrayField(magnet(world, (8, 8, 1)), Grid((8, 8, 1), origin=(20, 0, 0)))
        elif what == "two_magnets":
            magnet(world, (8, 8, 1), name="a")
            Ferromagnet(world, Grid((8, 8, 1), origin=(20, 0, 0)), name="b")
        elif what == "set_pbc":
            magnet(world, (8, 8, 1))
            world.set_pbc((1, 0, 0))
    except Exception as e:
        return str(e)
    return ""


def case_refusals(distributed):
    whats = ["few_rows", "stray_field_on_grid", "two_magnets", "set_pbc"]
    return {w: np.array(refusal(w) if distributed else "") for w in whats}


def case_cuda_aware(distributed):
    World((1e-9, 1e-9, 1e-9), distributed=distributed)  # starts MPI
    return {"aware": np.array(_cpp.mpi_cuda_aware())}


CASES = {
    "cuda_aware": case_cuda_aware,
    "roundtrip": case_roundtrip,
    "exchange": case_exchange,
    "evolve": case_evolve,
    "evolve_pbc": lambda d: case_evolve(d, pbc=True),
    "refusals": case_refusals,
    "demag": case_demag,
    "demag_pbc": lambda d: case_demag(d, size=(16, 12, 1), pbc=True),
    "demag_thin": lambda d: case_demag(d, size=(64, 48, 1)),
    "dmi_callable": case_dmi_callable,
    "evolve_demag": case_evolve_demag,
    "demag_narrow": lambda d: case_demag(d, size=(2, 12, 1)),
    "ovf": case_ovf,
    "more_terms": case_more_terms,
    "thermal": case_thermal,
    "minimize": case_minimize,
    "sweep": case_sweep,
    # groups of one process; mpi_size() is 1 before MPI starts: ask the launcher
    "sweep_one": lambda d: case_sweep(
        d, groups=int(os.environ["OMPI_COMM_WORLD_SIZE"]) if d else 1
    ),
    "split_refusals": case_split_refusals,
    "magnetoelastic_rigid": case_magnetoelastic_rigid,
    "elastic_evolve": case_elastic_evolve,
    "elastic_evolve_pbc": lambda d: case_elastic_evolve(d, pbc=True),
}


def run(case, distributed):
    return CASES[case](distributed)


if __name__ == "__main__":
    WORKDIR = os.path.dirname(sys.argv[2])
    result = run(sys.argv[1], True)
    if _cpp.mpi_rank() == 0:  # rank 0 of each group with mpi_split
        out = sys.argv[2]
        if "group" in result:
            out = out.replace(".npz", f"-g{result['group']}.npz")
        np.savez(out, **result)
