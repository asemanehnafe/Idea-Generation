# CUDA-enabled PyTorch runtime (works well on most hosts with R535+ drivers)
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf-cache \
    VLLM_USE_TRITON=0

# Basic tooling
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl vim ca-certificates build-essential python3-dev jq \
 && rm -rf /var/lib/apt/lists/*

# Python deps (versions chosen to avoid the vLLM/NVML headaches)
RUN pip install --upgrade pip wheel setuptools && \
    pip install \
      papermill==2.6.0 ipykernel==6.29.5 \
      transformers==4.43.3 datasets==2.20.0 \
      trl==0.9.6 bitsandbytes==0.43.1 peft==0.12.0 \
      unsloth==2024.7.12 unsloth_zoo==2024.7.12

# Pre-create a kernelspec name for papermill
RUN python -m ipykernel install --user --name idea-venv --display-name "idea-venv"

WORKDIR /workspace

