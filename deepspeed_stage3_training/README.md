# DeepSpeed Stage 3 Training

DeepSpeed ZeRO Stage 3 implementation for fine-tuning the Qwen3VL model on OCR datasets with full model sharding and maximum memory efficiency.

## Overview

This training setup uses **DeepSpeed ZeRO Stage 3**, which partitions model parameters, gradients, and optimizer states across GPUs and CPUs. This provides **up to 10x+ memory reduction** compared to standard distributed training, enabling training of extremely large models that would otherwise require massive GPU memory.

## Features

- **DeepSpeed ZeRO Stage 3**: Full model sharding with parameter partitioning
- **Parameter Offloading**: CPU offload of parameters, gradients, and optimizer states
- **Accelerate Integration**: Simplified distributed training orchestration
- **LoRA Fine-tuning**: Efficient parameter adaptation
- **4-bit Quantization**: Multi-level memory optimization
- **Flexible Offloading**: CPU, GPU, or NVMe storage

## Requirements

```bash
pip install torch torchvision torchaudio
pip install transformers datasets peft trl
pip install accelerate deepspeed
pip install bitsandbytes Pillow
```

## Configuration

### DeepSpeed Config (`deepspeed_config.json`)

```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": false
    },
    "offload_param": {
      "device": "cpu"
    }
  },
  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": "auto",
      "weight_decay": 0.01
    }
  }
}
```

### Accelerate Config (`accelerate_config.yaml`)

Configuration for multi-GPU/multi-node distributed training:
- Device mapping and GPU allocation
- Precision settings (fp32, fp16, mixed)
- Communication backends

### Environment Variables (`env.list`)

Critical environment variables:
- `CUDA_VISIBLE_DEVICES`: GPU selection
- `MASTER_ADDR`: Master node IP
- `MASTER_PORT`: Communication port
- `NCCL_TIMEOUT`: Increase for large models

## Running Training

### Single Machine, Multiple GPUs

```bash
# Basic launch
accelerate launch train.py

# Or with torchrun
torchrun --nproc_per_node=4 train.py
```

### Multi-Node Training

```bash
# Configure accelerate for multi-node
accelerate config

# Launch on all nodes
accelerate launch --config_file accelerate_config.yaml train.py
```

### With Custom Environment

```bash
# Load environment
export $(cat env.list | xargs)

# Set longer timeout for Stage 3
export NCCL_TIMEOUT=900

# Launch training
accelerate launch train.py
```

## ZeRO Stage 3 Optimization

### What It Does

**Stage 3 partitions:**
- **Model Parameters**: Split across ALL GPUs (1/N per GPU)
- **Gradients**: Partitioned across GPUs (1/N per GPU)
- **Optimizer States**: Partitioned across GPUs (1/N per GPU)

**Memory Reduction:**
- Stage 1: ~4x (optimizer states partitioned)
- Stage 2: ~8x (gradients + optimizer states partitioned)
- **Stage 3: 10-100x+ (parameters + gradients + optimizer states partitioned)**

### Memory Architecture

```
Standard DDP per GPU (M params, N GPUs):
┌─────────────────────────┐
│ Model Params: M × 4B    │
│ Gradients: M × 4B       │  Total: M × 16B
│ Optimizer: M × 8B       │
└─────────────────────────┘

ZeRO Stage 3 per GPU:
┌──────────────────────────────┐
│ Model Params: M/N × 4B       │
│ Gradients: M/N × 4B          │  Total: M × 16B / N
│ Optimizer: M/N × 8B (CPU)    │
└──────────────────────────────┘
```

### Parameter Partitioning

Each GPU stores:
- 1/N of model parameters
- 1/N of gradients (computed during backward)
- 1/N of optimizer states (on CPU with pin_memory)

This enables:
- Training of multi-hundred billion parameter models on modest GPU clusters
- Scaling to very large batch sizes
- Efficient utilization of CPU RAM and NVMe storage

### Parameter Gathering & Releasing

```
Forward Pass:
  1. Gather required parameters from all GPUs
  2. Partial forward computation
  3. Release unneeded parameters
  
Backward Pass:
  1. Gather parameters for backward
  2. Compute gradients
  3. Reduce-scatter gradients
  4. Optimizer update on CPU
```

## Training Pipeline

1. **Initialization**
   - Load model with sharding prepared
   - Initialize parameter distributions across GPUs
   - Setup optimizer on CPU memory

2. **Forward Pass**
   - Gather parameters needed for each layer
   - Compute activations
   - Release parameters after use (memory efficient!)

3. **Backward Pass**
   - Gather parameters for gradient computation
   - Compute gradients (partitioned)
   - Reduce-scatter to partition gradients
   - Optimizer step on CPU (background)

4. **Synchronization**
   - All-broadcast updated parameters for next batch
   - Ensure all GPUs have consistent state

## Configuration Options

### CPU Offloading

```json
{
  "offload_optimizer": {
    "device": "cpu",
    "pin_memory": true
  },
  "offload_param": {
    "device": "cpu",
    "pin_memory": true
  }
}
```

**Benefits**: Massive memory reduction, enables very large models
**Cost**: CPU-GPU bandwidth becomes bottleneck; slower training

### NVMe Offloading (Optional)

```json
{
  "offload_optimizer": {
    "device": "nvme",
    "nvme_path": "/nvme/deepspeed_offload"
  }
}
```

**Benefits**: Unlimited offload space
**Cost**: NVMe latency (much slower than CPU)

### Reduce Scatter + All Gather

```json
{
  "reduce_bucket_size": 50000000,      # 50MB buckets
  "allgather_bucket_size": 50000000
}
```

Smaller buckets = more frequent synchronization = potentially slower but more stable

## Performance & Scaling

| Metric | Value |
|--------|-------|
| Memory Reduction vs DDP | 10-100x |
| Compute Overhead | 10-30% |
| Communication Overhead | Medium-High |
| Suitable Model Size | 10B - 100B+ parameters |
| Batch Size Scaling | Excellent (10-100x larger) |
| GPU Utilization | 20-50% (due to parameter gathering) |

## Practical Example

Training a 70B parameter model on 8 GPUs:

```
Standard DDP:
  Per GPU: 70B × 16 bytes = 1.1TB
  Not feasible on 80GB GPUs!

ZeRO Stage 3 with CPU offload:
  Per GPU: 70B × 16 bytes / 8 + optimizer on CPU
  Model: 8.75GB per GPU (feasible!)
  Optimizer: CPU RAM (cheap to add)
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "CUDA out of memory" in all-gather | Reduce micro batch size or enable gradient checkpointing |
| Very slow training | Reduce offload, enable pinned memory, check CPU-GPU bandwidth |
| "Connection timeout" | Increase `NCCL_TIMEOUT` to 1800+ seconds |
| Loss exploding | Reduce learning rate or enable gradient norm clipping |
| Uneven GPU memory | Check parameter distribution; rebuild if needed |
| High CPU usage | Reduce batch size or enable async offload |

## Advanced Tuning

### Contiguous Memory Optimization

```json
{
  "zero_optimization": {
    "stage": 3,
    "contiguous_gradients": true,
    "overlap_comm": true
  }
}
```

### Gradient Accumulation with Stage 3

```python
# Recommended: Use larger accumulation steps
# Effective batch = micro_batch × accumulation × num_gpus
# Example: 1 × 16 × 8 = 128
```

### CPU Pinned Memory

```json
{
  "offload_optimizer": {
    "pin_memory": true  # Faster CPU-GPU transfers
  },
  "offload_param": {
    "pin_memory": true
  }
}
```

## Comparison Table

| Feature | Stage 1 | Stage 2 | Stage 3 |
|---------|---------|---------|---------|
| Optimizer Partitioning | ✓ | ✓ | ✓ |
| Gradient Partitioning | ✗ | ✓ | ✓ |
| Parameter Partitioning | ✗ | ✗ | ✓ |
| CPU Offload Support | ✗ | Limited | Full |
| Memory Reduction | 4x | 8x | 10-100x |
| Training Speed | Fast | Medium | Medium-Slow |
| Model Size Support | 10B | 20B | 100B+ |
| Setup Complexity | Low | Medium | High |
| Recommended Use | Small clusters | Medium clusters | Large models |

## References

- [DeepSpeed ZeRO-3 Paper](https://arxiv.org/abs/2104.07857)
- [DeepSpeed Official Docs](https://www.deepspeed.ai/)
- [Training Massive Models Paper](https://arxiv.org/abs/2104.07857)
- [Accelerate Documentation](https://huggingface.co/docs/accelerate/)
- [NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/operations.html)
