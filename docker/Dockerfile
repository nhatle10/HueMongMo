# Build & run on the remote Linux box with the RTX 3090 (not on the Windows dev machine).
#   docker build -t gs-pipeline -f docker/Dockerfile .
#   docker run --gpus all -v $(pwd)/data:/workspace/data -v $(pwd)/outputs:/workspace/outputs gs-pipeline <cmd>
#
# Requires nvidia-container-toolkit on the host and a driver new enough for CUDA 11.6
# (check first: `ssh <remote> nvidia-smi`, driver >= 510.39). If the driver is older,
# bump CUDA_IMAGE below to 11.8.0-devel-ubuntu22.04 and TORCH_VERSION accordingly.

FROM nvidia/cuda:11.6.2-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget build-essential ffmpeg libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh
ENV PATH=/opt/conda/bin:$PATH

WORKDIR /workspace

# Pin this to a commit SHA you've verified once you have real data (reproducibility
# requirement in the competition rules). Left as a build arg so it's easy to bump.
ARG GS_REPO=https://github.com/graphdeco-inria/gaussian-splatting.git
ARG GS_COMMIT=main
RUN git clone --recursive ${GS_REPO} gaussian-splatting \
    && cd gaussian-splatting \
    && git checkout ${GS_COMMIT} \
    && git submodule update --init --recursive

RUN conda env create -f /workspace/gaussian-splatting/environment.yml
SHELL ["conda", "run", "-n", "gaussian_splatting", "/bin/bash", "-c"]

# No GPU is attached at `docker build` time, so let setup.py's auto-detection of
# torch.cuda.get_device_capability() fail silently and instead pin the arch explicitly.
# RTX 3090 = compute capability 8.6.
ENV TORCH_CUDA_ARCH_LIST="8.6"
RUN pip install /workspace/gaussian-splatting/submodules/diff-gaussian-rasterization \
    && pip install /workspace/gaussian-splatting/submodules/simple-knn \
    && (pip install /workspace/gaussian-splatting/submodules/fused-ssim || true)

# extra deps for our own wrapper scripts, not part of the baseline's environment.yml
RUN pip install lpips scikit-image pandas pyyaml

ENV GS_ROOT=/workspace/gaussian-splatting
COPY configs /workspace/configs
COPY scripts /workspace/scripts

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "gaussian_splatting"]
CMD ["python", "--version"]
