# syntax=docker/dockerfile:1
# Kindi runtime image for NVIDIA cards and the CPU engine. CUDA 10.2 supports the Quadro K420 (sm_30) and the GTX 1080 (sm_61); later cards run Kindi's PTX through the
# driver. CUDA 10.2 is the last toolkit with Kepler sm_30 support, and CuPy 9.6 the last CuPy built for it; the host
# needs the NVIDIA driver (470 for Kepler) and the NVIDIA Container Toolkit. See docs/DOCKER.md.
#
#   docker build -t kindi:1.3.1 -f docker/Dockerfile --build-arg KINDI_VERSION=1.3.1 --build-arg KINDI_REVISION=$(git rev-parse HEAD) .
#   docker run -d --name kindi --gpus all -p 127.0.0.1:8093:8093 -v kindi-data:/data -e KINDI_MODEL=bonsai-4b kindi:1.3.1
#
# The base image is pinned by digest, and the CUDA installer by sha256, so a rebuild gives the same toolchain.
FROM ubuntu:18.04@sha256:152dc042452c496007f07ca9127571cb9c29697f42acbfad72324b2bb2e43c98

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends wget ca-certificates libxml2 python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# CUDA 10.2 toolkit (runtime libraries, cuBLAS, NVRTC - Kindi compiles its kernels at first start). The static
# libraries, NPP and nvJPEG are not used at run time and are removed in the same layer.
ARG CUDA_RUN=cuda_10.2.89_440.33.01_linux.run
ARG CUDA_SHA256=560d07fdcf4a46717f2242948cd4f92c5f9b6fc7eae10dd996614da913d5ca11
RUN wget -q --tries=5 --timeout=30 https://developer.download.nvidia.com/compute/cuda/10.2/Prod/local_installers/${CUDA_RUN} \
    && echo "${CUDA_SHA256}  ${CUDA_RUN}" | sha256sum -c - \
    && sh ${CUDA_RUN} --silent --toolkit --no-opengl-libs --override \
    && rm -f ${CUDA_RUN} \
    && rm -rf /usr/local/cuda-10.2/doc /usr/local/cuda-10.2/samples /usr/local/cuda-10.2/nsight* \
              /usr/local/cuda-10.2/libnsight /usr/local/cuda-10.2/libnvvp /usr/local/cuda-10.2/extras \
    && rm -f /usr/local/cuda-10.2/lib64/*.a /usr/local/cuda-10.2/lib64/libnpp* /usr/local/cuda-10.2/lib64/libnvjpeg*
ENV PATH=/usr/local/cuda-10.2/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64 \
    LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1

# gcc stays: the CPU engine builds kcpu.c with gcc -fopenmp on first use. (CuPy's fastrlock dependency builds from
# source on Python 3.6 and needs python3-dev for this step only.)
RUN apt-get update && apt-get install -y --no-install-recommends gcc python3-dev \
    && python3 -m pip install --no-cache-dir --upgrade "pip<21.4" "setuptools<60" \
    && python3 -m pip install --no-cache-dir "numpy==1.19.5" "fastrlock==0.8.3" "cupy-cuda102==9.6.0" \
       "fastapi==0.79.1" "uvicorn==0.16.0" "pydantic==1.9.2" "Jinja2==3.0.3" "MarkupSafe==2.0.1" \
    && apt-get purge -y python3-dev && apt-get autoremove -y \
    && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# The second path: the qwen engines (Flash-Next, Qwen3.6-35B-A3B, Ornith-1.5, Qwen3.8-27B) need PyTorch and NVRTC 12,
# which do not run on Python 3.6 or CUDA 10.2. uv (pinned by sha256) installs a standalone CPython 3.11 and a venv
# with PyTorch 2.6.0 for CUDA 12.4 (its pip nvidia packages bring NVRTC 12.4 and its builtins), as
# tools/install_flashnext.sh does on a host. kindi.container starts this Python for a qwen model on a Pascal or newer
# card with a driver for CUDA 12 (525 or newer), and Python 3.6 for everything else.
# TORCH_CUDA / CUPY_PKG / NEW_CUDA: cu124 (the default image, drivers 525 and newer) or, for the image variant for the
# 470 driver (Pascal and Maxwell cards on CUDA 11.4 drivers): TORCH_CUDA=cu118 CUPY_PKG=cupy-cuda11x==13.6.0 NEW_CUDA=11.8
# (CUDA 11.8 runs on any 11.x driver through minor-version compatibility; CuPy compiles cubins for the card, so no PTX
# newer than the driver is loaded). CuPy is in this venv because the dense engines (kindi_dense, kindi_kq) use it.
ARG TORCH_CUDA=cu124
ARG CUPY_PKG=cupy-cuda12x==13.6.0
ARG NEW_CUDA=12.4
ARG UV_VERSION=0.8.22
ARG UV_SHA256=741ff1f5742c5a4a25d2f829e8395355e43f7a5ae2ebc6368e9ae2df0efb69cf
ARG PY_NEW=3.11.13
RUN wget -q --tries=5 --timeout=30 -O /tmp/uv.tar.gz \
       https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz \
    && echo "${UV_SHA256}  /tmp/uv.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tar.gz -C /tmp && mv /tmp/uv-x86_64-unknown-linux-gnu/uv /tmp/uv \
    && export UV_PYTHON_INSTALL_DIR=/opt/kindi-python UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 \
    && /tmp/uv python install ${PY_NEW} \
    && /tmp/uv venv --python ${PY_NEW} /opt/kindi-cu12 \
    && for i in 1 2 3; do /tmp/uv pip install --python /opt/kindi-cu12/bin/python "torch==2.6.0" --index-url https://download.pytorch.org/whl/${TORCH_CUDA} \
         && break; [ "$i" = 3 ] && exit 1; echo "torch download failed (try $i of 3), retrying in 20 s"; sleep 20; done \
    && /tmp/uv pip install --python /opt/kindi-cu12/bin/python "numpy<3" "Jinja2>=3.1" "fastapi>=0.100" "uvicorn>=0.23" "fastrlock>=0.8.3" "${CUPY_PKG}" "Pillow==12.2.0" \
    && /opt/kindi-cu12/bin/python -c "import torch, numpy, fastapi, uvicorn, jinja2, cupy, PIL; print('torch', torch.__version__, torch.version.cuda, 'cupy', cupy.__version__, 'Pillow', PIL.__version__)" \
    && rm -rf /tmp/uv /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu /root/.cache

# a fixed non-root user (1000:1000) owns /data; the installer passes its own -u, rootless Docker/Podman use -u 0:0
RUN groupadd -g 1000 kindi && useradd -u 1000 -g 1000 -m -d /home/kindi -s /usr/sbin/nologin kindi \
    && mkdir -p /data && chown 1000:1000 /data

COPY kindi /opt/kindi/kindi
WORKDIR /opt/kindi
# /data holds the models (models/), the packs (packs/ or pack/) and the cache (state/); see docs/DOCKER.md
ENV KINDI_PACK=/data/pack KINDI_STATE_DIR=/data/state KINDI_HOST=0.0.0.0 HOME=/home/kindi KINDI_NEW_CUDA=${NEW_CUDA}
VOLUME ["/data"]
EXPOSE 8093
USER 1000:1000

ARG KINDI_VERSION=dev
ARG KINDI_REVISION=unknown
LABEL org.opencontainers.image.title="Kindi (NVIDIA CUDA)" \
      org.opencontainers.image.description="Kindi: local LLM inference on low-cost GPUs. NVIDIA cards from Kepler on (CUDA 10.2); the qwen engines on Pascal and newer with a CUDA 12 driver (PyTorch, CUDA 12.4); and the CPU engine." \
      org.opencontainers.image.source="https://github.com/ahtx/kindi" \
      org.opencontainers.image.url="https://amirhusain.com/kindi" \
      org.opencontainers.image.documentation="https://github.com/ahtx/kindi/blob/main/docs/DOCKER.md" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      org.opencontainers.image.vendor="Amir Husain" \
      org.opencontainers.image.version="${KINDI_VERSION}" \
      org.opencontainers.image.revision="${KINDI_REVISION}" \
      org.opencontainers.image.base.name="docker.io/library/ubuntu:18.04"
ENTRYPOINT ["python3", "-m", "kindi.container"]
CMD ["serve"]
