# DDP Training

Distributed Data Parallel (DDP) training implementation for fine-tuning the Qwen3VL model on OCR datasets using PyTorch's native distributed training.

## Overview

This training setup uses PyTorch's **Distributed Data Parallel (DDP)** for efficient multi-GPU/multi-node training. DDP replicates the model across all devices and averages gradients during backpropagation, making it ideal for scaling across multiple GPUs on a single machine or multiple machines.

## Features

- **Distributed Data Parallel (DDP)**: Native PyTorch distributed training across multiple GPUs
- **LoRA Fine-tuning**: Parameter-efficient fine-tuning using Low-Rank Adaptation
- **Quantization Support**: 4-bit quantization for memory-efficient training
- **YAML Configuration**: Centralized training configuration management
- **Memory Optimization**: Gradient accumulation and memory management

## Requirements

```bash
pip install torch torchvision torchaudio
pip install transformers datasets peft trl
pip install accelerate bitsandbytes
pip install Pillow pyyaml
```

## Configuration

Edit `config.yaml` to customize training parameters:

```yaml
model:
  name: "datalab-to/chandra"
  trust_remote_code: true

training:
  num_train_epochs: 1
  max_steps: 60
  per_device_train_batch_size: 1          # Batch size per GPU
  gradient_accumulation_steps: 32         # Effective batch = 1 * 32 = 32
  learning_rate: 2e-5
  weight_decay: 0.01
  warmup_steps: 10

lora:
  r: 32                                   # LoRA rank
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
```

## Running Training

### Single Machine, Multiple GPUs

```bash
# Using torchrun (recommended)
torchrun --nproc_per_node=4 train.py

# Or using torch.distributed.launch
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    train.py
```

### Multi-Machine Training

```bash
# On master node
torchrun --nproc_per_node=4 \
    --nnodes=2 \
    --node_rank=0 \
    --master_addr=MASTER_IP \
    --master_port=29500 \
    train.py

# On worker node
torchrun --nproc_per_node=4 \
    --nnodes=2 \
    --node_rank=1 \
    --master_addr=MASTER_IP \
    --master_port=29500 \
    train.py
```

## Key Components

### DDP Initialization
- Automatically initializes NCCL backend for GPU communication
- Sets appropriate CUDA device for each process
- Tracks global rank, local rank, and world size

### LoRA Configuration
- 32 LoRA rank for efficient parameter updates
- Target modules: Q, K, V, and output projections
- 5% dropout for regularization

### Training Features
- Cosine learning rate scheduler with warmup
- Gradient clipping for stability
- Model checkpointing and evaluation
- Distributed sampling for data loading

## Output

Training artifacts are saved to:
- Model checkpoints: `./outputs/checkpoint-*`
- Final model: `./outputs/final_model`
- Training logs: Console and TensorBoard compatible

## Troubleshooting

| Issue | Solution |
|-------|----------|
| CUDA out of memory | Reduce `per_device_train_batch_size` or increase `gradient_accumulation_steps` |
| DDP initialization timeout | Check network connectivity and firewall settings |
| Slow data loading | Use faster storage or reduce number of workers |
| Uneven GPU memory usage | Ensure balanced batch sizes across all GPUs |

## Notes

- **Gradient Accumulation**: With batch_size=1 and 32 accumulation steps, the effective batch size is 32
- **NCCL Backend**: Recommended for GPU training; automatically selected for CUDA devices
- **Synchronization**: All processes synchronize at each backward pass for gradient averaging
- **Scalability**: Scales well with number of GPUs; linear speedup is typical

## References

- [PyTorch DDP Documentation](https://pytorch.org/docs/stable/distributed.html)
- [DDP Tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
