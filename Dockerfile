# mumax+ with MPI, for multi-GPU runs in containers (Kubernetes, Run:ai).
# See examples/runai.md. Build and test:
#
#   podman build -t mumaxplus-mpi .
#   podman run --rm --gpus all --shm-size=8g mumaxplus-mpi \
#       pixi run -e mpi mpirun -n 2 python examples/distributed_spinwaves.py
#
# There is no GPU at build time, so CUDAARCHS gives the GPUs to compile for:
# T4, A100, A10/L40/RTX 40, H100, B200, RTX 50. CUDA 13 cannot build for V100.
FROM ghcr.io/prefix-dev/pixi:0.87.0-noble

# SSH server: the MPI Operator launcher starts the processes on the worker
# pods over SSH, with keys that it mounts into ~/.ssh.
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-server openssh-client \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /var/run/sshd \
 && printf 'StrictHostKeyChecking no\nUserKnownHostsFile /dev/null\n' >> /etc/ssh/ssh_config \
 && sed -i 's/^#\?StrictModes .*/StrictModes no/' /etc/ssh/sshd_config

WORKDIR /opt/mumaxplus
COPY . .

ENV CUDAARCHS="75;80;89;90;100;120" \
    PIP_NO_CACHE_DIR=1 \
    PIXI_FROZEN=true \
    OMPI_MCA_pml=ucx

RUN pixi install -e mpi \
 && pixi run -e mpi build \
 && rm -rf build /root/.cache /tmp/pixi-cache-*

# What an MPI Operator worker runs. Give a command for other uses.
CMD ["/usr/sbin/sshd", "-De"]
