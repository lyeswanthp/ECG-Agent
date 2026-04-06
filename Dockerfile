###############################################################################
# ECG-Agent — base image for encoder, RAG, and UI services.
# vLLM uses its own official image (vllm/vllm-openai).
###############################################################################

FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /workspace

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY ecg_agent/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# The full repo is bind-mounted at runtime (/workspace).
# This layer just pre-installs Python dependencies so the container starts fast.

EXPOSE 8001 8002 7860
