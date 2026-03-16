FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV CUDA_LAUNCH_BLOCKING=1
ENV HF_HOME=/workspace/.cache

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set python3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --upgrade pip

# Install PyTorch with CUDA 12.1 support
RUN pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install transformers from source to get latest Qwen3-VL support
RUN pip install git+https://github.com/huggingface/transformers.git

# Install core dependencies
RUN pip install accelerate bitsandbytes peft
RUN pip install datasets huggingface_hub sentencepiece protobuf
RUN pip install trl==0.22.2

# Install additional required dependencies
RUN pip install einops timm pillow qwen-vl-utils

# Install utility packages
RUN pip install ipython matplotlib

# Set working directory
WORKDIR /workspace

# Copy training script
COPY train_chandra.py /workspace/train_chandra.py

# Create output directory and model cache directory
RUN mkdir -p /workspace/outputs /workspace/lora_model /workspace/.cache

# Default command
CMD ["python", "train_chandra.py"]


# Build and run instructions:

# docker build -t chandra-lora-training .
# docker run --gpus '"device=0"' \
#     --shm-size=24g \
#     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
#     -e CUDA_LAUNCH_BLOCKING=1 \
#     -e HF_TOKEN= \
#     -v $(pwd)/lora_model:/workspace/lora_model \
#     -v $(pwd)/outputs:/workspace/outputs \
#     -v $HOME/.cache/huggingface:/workspace/.cache \
#     chandra-lora-training
