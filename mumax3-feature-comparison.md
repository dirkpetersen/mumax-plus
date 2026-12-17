# mumax3 features in mumax-plus

Status on 2026-12-16. Compared versions:

- mumax3: `mumax/3` master at `6d9d4a07`
- mumax-plus: `mumax/plus` master at `20d8980` (v1.2.2)

## Method

We listed the 253 script names that mumax3 declares in `engine/` (`DeclFunc`, `DeclVar`, `NewScalarParam` and similar) and the command-line flags of `mumax3`. Then we searched the Python API and the C++/CUDA source of mumax-plus for each one.

"Present" means that the feature exists in the code. We did not run the two programs, and we did not compare results. Small differences in behavior (for example at boundaries) are not visible in a search by name.

## Missing in mumax-plus

| mumax3 feature | Note |
|---|---|
| Topological charge and its density (`ext_topologicalcharge*`, lattice variants) | Not found. Important for skyrmion work. |
| Hopf index and emergent magnetic field (`ext_hopfindex*`, `ext_emergentmagneticfield*`) | Not found. |
| Bubble and skyrmion tracking (`ext_bubblepos`, `ext_bubblespeed`, `ext_bubbledist`, `ext_centerBubble`) | Not found. |
| Vortex core position (`ext_corepos`) | Not found. |
| Domain wall position, speed and tilt as outputs (`ext_dwpos`, `ext_dwspeed`, `ext_dwtilt`) | Not found. mumax-plus can keep a wall centered (`World.center_domain_wall`, `Window`), but does not output these values. |
| Custom field and energy terms (`AddFieldTerm`, `AddEdensTerm`, `B_custom`, `E_custom`) | Not found. A new term needs C++ code. |
| Demag off for each region (`NoDemagSpins`) | Not found. Demag can only be switched off for a whole magnet. |
| Remove left and right surface charges (`ext_rmSurfaceCharge`) | Not found. Often used for domain walls in long strips. |
| Edge smoothing for demag (`EdgeSmooth`) | Not found. |
| Euler, RK4 and backward Euler solvers | mumax-plus has Heun, Bogacki-Shampine, Cash-Karp, Fehlberg and Dormand-Prince. |
| Grain roughness and grain boundary tools (`GrainRoughness`, `ext_grainboundaries`, `ext_grainCutShape`) | Voronoi grains (also 3D) exist, these extras do not. |
| `Crop` of output data | Not found. Slicing the NumPy arrays does the same. |
| Demag kernel disk cache (`-cache`) | Not found. The kernel is calculated again in each run. |
| Web GUI (`-http`, `-i`) | Not found. Upstream has an unmerged `gui` branch. |
| Queue that spreads many input files over all GPUs (`mumax3 a.mx3 b.mx3 ...`), and the `-gpu` flag | Not found. Use `CUDA_VISIBLE_DEVICES` and one process per GPU. |
| Tools `mumax3-convert`, `mumax3-plot`, `mumax3-server` | No equivalent. OVF files are read and written with `pyovf`, plots are made with matplotlib. |
| Input check before a run (`-vet`), cuFFT self-test (`-paranoid`) | Not applicable or not found. |

## Present in a different form

| mumax3 | mumax-plus |
|---|---|
| `.mx3` script language | Python |
| `Msat`, `Aex`, `alpha`, `Ku1/2`, `Kc1/2/3`, `anisU/C1/C2` | Properties of each magnet |
| `Dind`, `Dbulk`, `DindCoupling`, `ext_InterDind`, `ext_ScaleDind` | General DMI tensor (`set_interfacial_dmi`, `set_bulk_dmi`), DMI between regions |
| `ext_InterExchange`, `ext_ScaleExchange` | `inter_exchange`, `scale_exchange` |
| Zhang-Li and Slonczewski torque, `FixedLayer`, `Lambda`, `EpsilonPrime`, `Pol`, `FreeLayerThickness` | Present |
| `Temp`, `ThermSeed`, `B_therm` | `temperature`, `thermal_seed`, `thermal_noise` |
| `Relax`, `Minimize`, `RelaxTorqueThreshold` | Present |
| `Run`, `RunWhile`, `Steps`, `FixDt`, `MinDt`, `MaxDt`, `MaxErr`, `Headroom` | `TimeSolver` |
| Time-dependent and masked excitations (`B_ext.Add(mask, f)`) | `Parameter.add_time_term(func, mask)` |
| Regions (`DefRegion`, `RedefRegion`) | `regions` array and `set_in_region` |
| Shapes and initial magnetization states | `util.shape` (more shapes than mumax3) and `util.config`. Conical, helical, Hopfion and random states need a few lines of NumPy. |
| Periodic boundary conditions, `OpenBC`, `frozenspins` | Present |
| Magnetoelastic field and force from a set strain (`B1`, `B2`, `exx` to `ezz`, `F_mel`) | Present (`rigid_norm_strain`, `rigid_shear_strain`), and full elastodynamics |
| `MFM` | `util.MFM` |
| Moving frame (`Shift`, `ext_centerWall`) | `Window`, `center_domain_wall` |
| Table output, `Save`, `AutoSave`, `Snapshot` | `TimeSolver` output table, `save_ovf`, matplotlib. No built-in autosave timer. |
| `CustomQuantity`, `FunctionFromDatafile`, `RunningAverage` | Write them in Python |
| 256 regions at most | Limit not checked in mumax-plus |

## Only in mumax-plus

- Antiferromagnets, non-collinear antiferromagnets (NcAfm) and altermagnets
- More than one magnet in one simulation, with stray fields between them
- Elastodynamics: stiffness and Rayleigh damping, boundary traction, Poynting vector
- Double precision
- Electrical potential (Poisson solver), conductivity tensor, AMR ratio
- Octupole vector and Néel vector

## Multi-GPU

Neither program can split one simulation over more than one GPU. mumax-plus has no MPI, NCCL, `cudaSetDevice` or cuFFTMp code. The two upstream commits about "multiple gpus" (b15f33e and feb0510, October 2026) only change `examples/bench.py`, so that the benchmark can be run on each GPU separately.
