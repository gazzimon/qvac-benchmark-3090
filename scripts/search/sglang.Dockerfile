# SGLang at the measured commit:  docker build -t bench-sglang -f scripts/search/sglang.Dockerfile .
# We measured it on top of the build image of QVAC Grid (torch 2.14.1+cu130, flashinfer 0.7.4,
# transformers 5.19.0, triton 3.8.0). This file pins the same versions on the plain CUDA image; we have not
# built or measured it in this form.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git python3.12-venv python3.12-dev && rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/venv/bin:$PATH SGLANG_BUILD_RUST_EXTS=none
RUN python3.12 -m venv /opt/venv \
 && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 flashinfer-python==0.7.4 transformers==5.19.0 triton==3.8.0 \
 && pip install --no-cache-dir "sglang @ git+https://github.com/sgl-project/sglang.git@999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d#subdirectory=python"
