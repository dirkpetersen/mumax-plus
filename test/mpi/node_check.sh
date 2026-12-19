#!/bin/bash
# Build mumax+ with MPI on one node with several GPUs (such as a DGX), run the
# distributed tests, then time a large run with NCCL, CUDA-aware MPI and MPI
# through the host, and with the options for more speed. One GPU works too. Run it from a clone of the repository, in a container or a
# job with pixi on the PATH (curl -fsSL https://pixi.sh/install.sh | bash):
#
#   bash test/mpi/node_check.sh [pixi environment, default mpi-cuda12]
set -u
ENV=${1:-mpi-cuda12}
cd "$(dirname "$0")/../.."
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1  # containers run as root
export MUMAXPLUS_FP_PRECISION=single
nvidia-smi
nvidia-smi topo -m
NGPU=$(nvidia-smi -L | wc -l)
pixi run -e "$ENV" build >build.log 2>&1 || { tail -40 build.log; exit 1; }
RUN="pixi run --manifest-path $PWD/pixi.toml -e $ENV"

echo "=== tests, auto (NCCL where each rank has its own GPU) then MPI"
cd test
for comm in auto mpi; do
  MUMAXPLUS_COMM=$comm $RUN python -m pytest -p no:cacheprovider -q -rfs test_distributed.py 2>&1 | tail -4
done
$RUN python -m pytest -p no:cacheprovider -q -rfs test_demag_extrapolation.py 2>&1 | tail -2
cd ..

NP=1; for n in 2 4 8; do [ "$n" -lt "$NGPU" ] && NP="$NP,$n"; done
[ "$NGPU" -gt 1 ] && NP="$NP,$NGPU"  # also all GPUs, such as 3
for grid in 4096,4096,16 2048,2048,8; do
  echo "=== speed, grid $grid"
  for mode in "MUMAXPLUS_COMM=nccl" "MUMAXPLUS_COMM=nccl MUMAXPLUS_HALF_TRANSFER=1" \
              "MUMAXPLUS_COMM=nccl MUMAXPLUS_DEMAG_EXTRAPOLATION=4" \
              "MUMAXPLUS_COMM=mpi" "MUMAXPLUS_COMM=mpi MUMAXPLUS_CUDA_AWARE=0"; do
    echo "--- $mode"
    env $mode $RUN python examples/distributed_scaling.py --np "$NP" --grid "$grid" --steps 20
  done
done
