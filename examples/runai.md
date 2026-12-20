# Multi-GPU runs on Run:ai

The commands use the Run:ai CLI v2 (`runai training standard submit`,
`runai training mpi submit`). The older v1 CLI (`runai submit`,
`runai submit-dist mpi`) is deprecated. Replace `PROJECT`, `CLAIM` and `IMAGE`.

For all runs:

- MPI starts the processes: one process per GPU. Request whole GPUs (`-g 8`), not GPU fractions.
- `--large-shm`: MPI between processes in one pod uses `/dev/shm`. The
  default of 64 MB is too small.
- NCCL sends the data GPU to GPU (NVLink and NVSwitch in one pod). The pixi
  environments include it; with pip, install `nvidia-nccl-cu12` too. Without
  NCCL, `OMPI_MCA_pml=ucx` uses CUDA-aware MPI (UCX). The scaling example shows
  the method in its last column.
- `OMPI_ALLOW_RUN_AS_ROOT=1` and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`: most
  containers run as root, and `mpirun` refuses root without them.

The best layout is one pod with all 8 GPUs of a node: the GPUs exchange data
over NVLink. Use more nodes only for a grid that does not fit on 8 GPUs.

## 1. Quickest: the pip wheel

The release wheels include Open MPI and `mpirun`, so any CUDA image with Python
works and nothing is compiled. The extra `[nccl]` installs NCCL, which sends
the data GPU to GPU over NVLink and NVSwitch. Without it, the data between the
GPUs goes through host memory, more than 10 times slower on a DGX.

```bash
runai training standard submit mumaxplus-run -p PROJECT -g 8 --large-shm \
  -i nvidia/cuda:12.9.1-runtime-ubuntu24.04 \
  --existing-pvc claimname=CLAIM,path=/work --working-dir /work \
  -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  --command -- bash -c 'apt-get update && apt-get install -y python3-venv &&
    python3 -m venv /tmp/v && /tmp/v/bin/pip install "mumaxplus[nccl]==1.2.2+dp4" \
      --extra-index-url https://dirkpetersen.github.io/mumax-plus/simple/ &&
    /tmp/v/bin/mpirun -n 8 /tmp/v/bin/python myscript.py'
```

## 2. No root, no volume: build in the job

The pixi image needs nothing else, and the job does not need root. It clones
the repository, builds with NCCL, runs the distributed tests and times the
runs (`test/mpi/node_check.sh`). The build takes about 15 minutes.

```bash
runai training standard submit mumaxplus-check -p PROJECT -g 4 --large-shm \
  --cpu-memory-request 128G -i ghcr.io/prefix-dev/pixi:latest \
  --command -- bash -c 'export HOME=/tmp/home PIXI_CACHE_DIR=/tmp/pixicache &&
    mkdir -p $HOME && cd /tmp &&
    pixi exec git clone -q --depth 1 -b multi-gpu https://github.com/dirkpetersen/mumax-plus w &&
    cd w && pixi exec git submodule update --init -q --depth 1 &&
    bash test/mpi/node_check.sh'
runai training standard logs mumaxplus-check -p PROJECT --follow
```

To run your own script after the build, replace the last line of the command
with `pixi run -e mpi-cuda12 mpirun -n 4 python myscript.py`.

## 3. No custom image: pixi on a shared volume

Any image with `curl` and `git` works, for example `buildpack-deps:noble-scm`.
The GPU driver comes from the node. pixi installs CUDA, the compiler and MPI.

Build once, from a pod with the GPU type you will run on. To build for more
GPU types, add `-e CUDAARCHS="80;90"` (no GPU is then needed for the build).

```bash
runai training standard submit mumaxplus-build -p PROJECT -g 1 \
  -i buildpack-deps:noble-scm --existing-pvc claimname=CLAIM,path=/work \
  --command -- bash -c 'cd /work &&
    curl -fsSL https://pixi.sh/install.sh | PIXI_HOME=/work/pixi PIXI_NO_PATH_UPDATE=1 bash &&
    git clone --recurse-submodules -b multi-gpu https://github.com/dirkpetersen/mumax-plus mumaxplus && cd mumaxplus &&
    /work/pixi/bin/pixi run -e mpi build'
```

Then each run mounts the volume and starts at once. Mount it at the same
path (`/work`) every time: the pixi environment cannot move.

```bash
runai training standard submit mumaxplus-scaling -p PROJECT -g 8 --large-shm \
  -i buildpack-deps:noble-scm --existing-pvc claimname=CLAIM,path=/work \
  --working-dir /work/mumaxplus \
  -e OMPI_MCA_pml=ucx -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  --command -- /work/pixi/bin/pixi run -e mpi python examples/distributed_scaling.py --np 1,2,4,8
```

## 4. Prebuilt image

The `Dockerfile` at the top of the repository gives an image with the MPI
build in `/opt/mumaxplus`. Use it for a fast start with the same software in
every pod, and for runs on more than one node.

One pod, 8 GPUs:

```bash
runai training standard submit mumaxplus-scaling -p PROJECT -g 8 --large-shm -i IMAGE \
  -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  --command -- pixi run -e mpi python examples/distributed_scaling.py --np 1,2,4,8
```

More nodes (MPI Operator): the launcher pod starts the processes on the worker
pods over SSH, so the workers must run an SSH server. The image does this by
default (`sshd`). Each worker has 8 GPUs; this example uses 2 workers (16 GPUs).
`--prefix` lets the workers find the MPI programs of the pixi environment.

```bash
runai training mpi submit mumaxplus-scaling -p PROJECT -i IMAGE \
  --workers 2 -g 8 --slots-per-worker 8 --large-shm --ssh-auth-mount-path /root/.ssh \
  -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  --master-command "pixi run -e mpi python examples/distributed_scaling.py --np 8,16 \
    --launcher 'mpirun --hostfile /etc/mpi/hostfile --prefix /opt/mumaxplus/.pixi/envs/mpi --mca pml ucx -n {n}'"
```

Between nodes the data goes over the network. To scale, the pods need RDMA
(InfiniBand or RoCE, usually through an extended resource such as
`--extended-resource rdma/ib=1`; ask the cluster administrators for its name).
Over plain TCP, 16 GPUs on two nodes can be slower than 8 GPUs on one.
