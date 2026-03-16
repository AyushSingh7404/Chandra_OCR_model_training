FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV CUDA_LAUNCH_BLOCKING=1
ENV HF_HOME=/workspace/.cache
ENV HF_DATASETS_CACHE=/workspace/.cache/datasets
ENV HUGGINGFACE_HUB_CACHE=/workspace/.cache/hub
ENV TRANSFORMERS_CACHE=/workspace/.cache/hub

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set python3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --upgrade pip

# Install PyTorch with CUDA 12.1 support
RUN pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install transformers from source
RUN pip install git+https://github.com/huggingface/transformers.git

# Install core dependencies
RUN pip install accelerate bitsandbytes peft
RUN pip install datasets huggingface_hub sentencepiece protobuf pyyaml

# Install DeepSpeed
RUN pip install deepspeed

# Install additional dependencies
RUN pip install einops timm pillow qwen-vl-utils

# Install utility packages
RUN pip install ipython matplotlib

# Set working directory
WORKDIR /workspace

# Copy training scripts and config
COPY train.py /workspace/train.py
COPY deepspeed_config.json /workspace/deepspeed_config.json
COPY accelerate_config.yaml /workspace/accelerate_config.yaml
# COPY env.list /workspace/env.list

# Create directories
RUN mkdir -p /workspace/outputs /workspace/lora_model /workspace/.cache

# Default command with Accelerate + DeepSpeed
CMD ["accelerate", "launch", "--config_file", "accelerate_config.yaml", "train.py"]

# Build and run instructions:
# docker build -t chandra-deepspeed-training .
# docker run --gpus all \
#     --shm-size=32g \
#     --env-file env.list \
#     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
#     -e CUDA_LAUNCH_BLOCKING=1 \
#     -e HF_TOKEN=hf_YOUR_TOKEN_HERE \
#     -v $(pwd)/lora_model:/workspace/lora_model \
#     -v $(pwd)/outputs:/workspace/outputs \
#     -v $HOME/.cache/huggingface:/workspace/.cache \
#     chandra-deepspeed-training
