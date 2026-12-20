#!/bin/bash
# Scaling run on one node with 8 GPUs under Slurm. Adapt the partition,
# account and time to your cluster, then:  sbatch distributed_scaling.slurm
# For more nodes, raise --nodes and add the GPU counts to --np (16, 32, ...).
#SBATCH --job-name=mumaxplus-scaling
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Each process selects a GPU of its node by its rank on the node, so do not
# hide GPUs per task (no --gpus-per-task, no CUDA_VISIBLE_DEVICES per rank).
# The pixi environment has NCCL, which sends the data GPU to GPU. Without NCCL,
# CUDA-aware MPI (UCX) does that where the MPI library has it.
export OMPI_MCA_pml=${OMPI_MCA_pml:-ucx}

# From a pixi checkout: "pixi run -e mpi" gives the MPI build and its mpirun,
# which starts the processes in the Slurm allocation.
pixi run -e mpi python examples/distributed_scaling.py \
    --np 1,2,4,8 --grid 4096,4096,16 --steps 20
