# DeepSpeed Stage 2 Training

DeepSpeed ZeRO Stage 2 implementation for fine-tuning the Qwen3VL model on OCR datasets with advanced memory optimization.

## Overview

This training setup uses **DeepSpeed ZeRO Stage 2**, which partitions both gradient and optimizer states across GPUs. This provides **8x memory reduction** compared to standard distributed training, making it suitable for larger models that don't fit on a single GPU with standard approaches.

## Features

- **DeepSpeed ZeRO Stage 2**: Gradient and optimizer state partitioning
- **Accelerate Integration**: Seamless distributed training orchestration
- **LoRA Fine-tuning**: Parameter-efficient model updates
- **4-bit Quantization**: Aggressive memory optimization
- **Flexible Configuration**: Environment-driven settings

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
    "stage": 2,
    "offload_optimizer": {
      "device": "none",
      "pin_memory": false
    },
    "offload_param": {
      "device": "none"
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

Configuration file for distributed setup:
- GPU allocation and device mapping
- Precision settings (fp32, fp16, bf16)
- Distributed training parameters

### Environment Variables (`env.list`)

Key environment variables:
- `CUDA_VISIBLE_DEVICES`: GPU indices to use
- `MASTER_ADDR`: Master node address (distributed training)
- `MASTER_PORT`: Communication port
- `RANK`, `LOCAL_RANK`, `WORLD_SIZE`: Automatically set by launcher

## Running Training

### Single Machine, Multiple GPUs

```bash
# Basic launch
accelerate launch train.py

# Or with torchrun
torchrun --nproc_per_node=4 train.py
```

### Load Environment Configuration

```bash
# Load pre-configured environment
export $(cat env.list | xargs)

# Launch training
accelerate launch train.py
```

### Multi-Node Training

```bash
# Update accelerate_config.yaml for multi-node, then:
accelerate launch --config_file accelerate_config.yaml train.py
```

## ZeRO Stage 2 Optimization

### What It Does

**Stage 2 partitions:**
- Gradients: Split across all GPUs during backward pass
- Optimizer States: Split across all GPUs after backward pass
- Model Parameters: Kept in full on each GPU (for now)

**Memory Reduction:**
- Standard DDP: Full gradients + optimizer states on each GPU
- Stage 2: ~4x reduction from gradient partitioning + ~1x more from optimizer states = **~8x total**

### Memory Breakdown

For a model with M parameters on N GPUs with batch size B:

```
Standard DDP per GPU:
  Model: M * 4 bytes
  Gradients: M * 4 bytes
  Optimizer States: M * 8 bytes (Adam has 2 states)
  Total: M * 16 bytes

Stage 2 per GPU:
  Model: M * 4 bytes
  Gradients: M * 4 / N bytes (partitioned)
  Optimizer States: M * 8 / N bytes (partitioned)
  Total: M * (4 + 12/N) bytes
```

### Communication Pattern

- **Reduce-scatter** during backprop: Each GPU computes full gradients, then communicates
- **All-gather** during optimizer step: Gather partitions to update parameters
- Efficient bucket-based communication to overlap computation and communication

## Training Pipeline

1. **Model & Data Preparation**
   - Load Qwen3VL with 4-bit quantization
   - Apply LoRA adapters
   - Distribute data with DistributedSampler

2. **Forward Pass**
   - Forward on replica model
   - Compute loss

3. **Backward Pass**
   - Compute gradients (full on each GPU initially)
   - Reduce-scatter: partition gradients across GPUs
   - Each GPU optimizes its partition

4. **All-gather**
   - Gather parameter updates before next forward pass
   - Minimal overhead with efficient bucketing

## Output

Training artifacts:
- Checkpoints: `./outputs/checkpoint-*`
- Final model: `./outputs/final_model`
- Optimizer states: Distributed across GPUs
- Training logs: TensorBoard compatible

## Performance Characteristics

| Aspect | Detail |
|--------|--------|
| Memory Reduction | 8x (vs. Standard DDP) |
| Compute Overhead | ~5-10% |
| Communication Complexity | Reduce-scatter + All-gather per step |
| Batch Size Scaling | Linear to super-linear |
| Model Size Support | Up to 10-20x larger models |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Communication timeout" | Increase timeout or check network bandwidth |
| Memory still insufficient | Enable offloading or use Stage 3 |
| Slow inter-GPU communication | Verify NVLink connection or reduce bucket size |
| Gradient explosion | Reduce learning rate or enable gradient clipping |
| Loss instability | Check gradient scale and enable gradient norm clipping |

## Advanced Tuning

### Optimizer Offloading

```json
{
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    }
  }
}
```

This further reduces memory but trades GPU-CPU bandwidth.

### Parameter Offloading (Requires Stage 2.5)

```json
{
  "zero_optimization": {
    "stage": 2,
    "offload_param": {
      "device": "cpu",
      "pin_memory": true
    }
  }
}
```

### Gradient Accumulation

```python
# Effective batch size = micro_batch * accumulation_steps * num_gpus
# Example: 1 * 4 * 4 = 16
```

## Comparison with Other Stages

| Feature | Stage 1 | Stage 2 | Stage 3 |
|---------|---------|---------|---------|
| Optimizer Partitioning | ✓ | ✓ | ✓ |
| Gradient Partitioning | ✗ | ✓ | ✓ |
| Parameter Partitioning | ✗ | ✗ | ✓ |
| Memory Reduction | 4x | 8x | 10x+ |
| Communication Overhead | Low | Medium | High |
| Ease of Use | High | High | Medium |

## References

- [DeepSpeed ZeRO Paper](https://arxiv.org/abs/1910.02054)
- [DeepSpeed Documentation](https://www.deepspeed.ai/)
- [Accelerate Docs](https://huggingface.co/docs/accelerate/)
- [NCCL Optimization Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/operations.html)
