# DeepSpeed Stage 1 Training

DeepSpeed ZeRO Stage 1 implementation for fine-tuning the Qwen3VL model on OCR datasets with memory-efficient distributed training.

## Overview

This training setup uses **DeepSpeed ZeRO Stage 1**, which partitions optimizer states across GPUs to reduce memory consumption. It's ideal for training large models where memory is a bottleneck. DeepSpeed Stage 1 reduces memory usage by **4x** compared to standard distributed training.

## Features

- **DeepSpeed ZeRO Stage 1**: Optimizer state partitioning across GPUs
- **Accelerate Integration**: Seamless distributed training with HuggingFace Accelerate
- **LoRA Fine-tuning**: Parameter-efficient model adaptation
- **4-bit Quantization**: Aggressive memory optimization
- **Environment Configuration**: Flexible setup via environment variables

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
    "stage": 1,
    "reduce_bucket_size": 500000000,
    "allgather_bucket_size": 500000000
  },
  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": "auto",
      "betas": [0.9, 0.999],
      "eps": 1e-8,
      "weight_decay": 0.01
    }
  }
}
```

### Accelerate Config (`accelerate_config.yaml`)

- Distributed machine-specific configuration
- GPU device mapping
- Training precision settings (fp16/bf16)

### Environment Variables (`env.list`)

Set key environment variables for training:
- `CUDA_VISIBLE_DEVICES`: GPU device indices
- `MASTER_ADDR`: Master node IP for multi-node training
- `MASTER_PORT`: Port for distributed communication

## Running Training

### Single Machine, Multiple GPUs

```bash
# Using accelerate
accelerate launch train.py

# Or using torchrun
torchrun --nproc_per_node=4 train.py
```

### With Environment Variables

```bash
# Load environment from env.list
export $(cat env.list | xargs)

# Launch training
accelerate launch train.py
```

### Multi-Node Training

```bash
# Edit accelerate_config.yaml for multi-node setup, then:
accelerate launch --config_file accelerate_config.yaml train.py
```

## Key Components

### ZeRO Stage 1 Optimization

**What it does:**
- Partitions optimizer states across data parallel GPUs
- Each GPU stores 1/N optimizer states (N = number of GPUs)
- Reduces memory by ~4x compared to standard DDP

**Memory Benefits:**
- Standard DDP: Full optimizer state on each GPU
- Stage 1: Optimizer states split across all GPUs
- Allows larger models or batch sizes on same hardware

### Training Pipeline

1. **Model Loading**: Loads Qwen3VL with 4-bit quantization
2. **LoRA Adaptation**: Applies low-rank adapters to model \[Linear layers
3. **Data Preparation**: Loads OCR dataset with DistributedSampler
4. **Training**: Uses HuggingFace Trainer with DeepSpeed
5. **Checkpointing**: Saves model and optimizer states

### Memory Optimization

- 4-bit quantization: Base model memory reduced to ~1/4
- LoRA: Only ~0.1-0.5% additional parameters
- Gradient checkpointing: Trade compute for memory
- Optimizer state partitioning: 4x reduction via ZeRO Stage 1

## Output

Training artifacts stored in default HuggingFace output directory:
- Model checkpoints: `./outputs/checkpoint-*`
- Final trained model: `./outputs/final_model`
- Training metrics: `events.out.tfevents.*` (TensorBoard compatible)

## Performance Characteristics

| Metric | Cost |
|--------|------|
| Memory Reduction | 4x (vs. DDP) |
| Compute Overhead | ~2-5% |
| All-reduce Efficiency | ~90% |
| Batch Size Scaling | Linear |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "NCCL Timeout" | Increase `NCCL_TIMEOUT` or check network |
| Out of memory | Reduce batch size or enable gradient checkpointing |
| Slow training | Check all-reduce efficiency with `NCCL_DEBUG=INFO` |
| Loss not decreasing | Verify learning rate and warmup steps in trainer config |

## Advanced Configuration

### Enabling Gradient Checkpointing

```python
model.gradient_checkpointing_enable()
```

### Custom Communication Buckets

```json
{
  "zero_optimization": {
    "stage": 1,
    "reduce_bucket_size": 500000000,      # 500MB buckets
    "allgather_bucket_size": 500000000    # 500MB buckets
  }
}
```

## References

- [DeepSpeed Documentation](https://www.deepspeed.ai/)
- [ZeRO Paper](https://arxiv.org/abs/1910.02054)
- [Accelerate Documentation](https://huggingface.co/docs/accelerate/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
