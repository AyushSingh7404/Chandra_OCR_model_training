# Normal Training

Simple single-GPU training implementation for fine-tuning the Qwen3VL model (Chandra) on OCR datasets.

## Overview

This is a straightforward, single-GPU training setup ideal for:
- **Experimentation and prototyping** on a single GPU
- **Learning and development** without distributed training complexity
- **Small to medium models** that fit on a single GPU
- **Quick iteration cycles** without multi-GPU overhead

This implementation uses standard PyTorch with HuggingFace Transformers, LoRA, and 4-bit quantization for memory efficiency.

## Features

- **Single GPU Training**: No distributed training overhead
- **4-bit Quantization**: Memory-efficient model loading using BitsAndBytes
- **LoRA Fine-tuning**: Parameter-efficient model adaptation (~0.1-0.5% additional parameters)
- **Memory Optimization**: Aggressive memory management and cleanup
- **Simple Configuration**: Straightforward hyperparameters and setup

## Requirements

```bash
pip install torch torchvision torchaudio
pip install transformers datasets peft trl
pip install bitsandbytes Pillow
```

## Installation

1. Clone or download the training code
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   # Or install manually:
   pip install torch transformers datasets peft trl bitsandbytes Pillow
   ```
3. Verify CUDA is available:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## Quick Start

### Basic Training

```bash
python train_chandra.py
```

### With Custom Dataset Path

Modify the dataset loading path in `train_chandra.py`:
```python
# Line ~60
dataset = load_dataset("your_dataset_path")
```

### With Different GPU

```bash
# Use specific GPU
CUDA_VISIBLE_DEVICES=0 python train_chandra.py

# List available GPUs
python -c "import torch; print(f'Available GPUs: {torch.cuda.device_count()}')"
```

## Configuration

### Model Configuration

```python
model_path = "datalab-to/chandra"

# 4-bit Quantization Config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
```

**Why 4-bit Quantization?**
- Reduces model memory by ~4x
- Minimal loss in model quality
- Necessary for large models on single GPU

### LoRA Configuration

```python
lora_config = LoraConfig(
    r=32,                          # LoRA rank
    lora_alpha=32,                 # Scaling factor
    lora_dropout=0.05,             # Dropout for regularization
    target_modules=[...],          # Which layers to adapt
    task_type="CAUSAL_LM"
)
```

**LoRA Benefits:**
- Reduces trainable parameters to ~0.1-0.5%
- Enables fine-tuning on limited GPU memory
- No performance degradation
- Trained adapters are portable (add to base model)

### Training Hyperparameters

Edit `train_chandra.py` to modify:

```python
# Batch size (reduce if OOM)
per_device_train_batch_size = 1

# Gradient accumulation (increases effective batch size)
gradient_accumulation_steps = 4

# Learning rate
learning_rate = 2e-5

# Training epochs
num_train_epochs = 1

# Maximum steps (optional, overrides epochs)
max_steps = 100
```

## Understanding Memory Management

### Memory Breakdown

```
Model Weights:         ~70% (4-bit quantization)
Gradients:            ~15%
Optimizer States:     ~10%
Activations:           ~5%
```

### OOM Solutions (in order)

1. **Reduce batch size**: `per_device_train_batch_size = 1`
2. **Enable gradient accumulation**: `gradient_accumulation_steps = 8`
3. **Enable gradient checkpointing**: `gradient_checkpointing=True`
4. **Reduce LoRA rank**: `r=16` (instead of 32)
5. **Use Stage 1 or Stage 2 training**: See other folders

### Memory Optimization Code

```python
# Clear cache before training
torch.cuda.empty_cache()
gc.collect()

# During training
torch.cuda.empty_cache()  # Periodic cleanup
```

## Training Pipeline

1. **Model Loading** (~2 min)
   - Load base Qwen3VL model with 4-bit quantization
   - Model becomes read-only for efficiency

2. **LoRA Integration** (~30 sec)
   - Prepare model for training with LoRA
   - Add trainable adapter modules
   - Total trainable params: ~0.5% of model

3. **Dataset Loading** (~1 min)
   - Load OCR dataset from HuggingFace or local path
   - Apply image preprocessing
   - Create data loaders

4. **Training** (varies with data size)
   - Forward pass through model
   - Compute loss on OCR task
   - Backward pass to compute gradients
   - Update LoRA adapter weights
   - Log metrics and progress

5. **Model Saving**
   - Save LoRA adapters to disk
   - Optional: Save full model with merged weights

## Outputs

Training produces:

```
outputs/
├── adapter_config.json        # LoRA configuration
├── adapter_model.bin          # Trained LoRA weights (~100-500MB)
├── training_args.bin          # Training configuration
├── optimizer.pt               # Optimizer state (optional)
└── events.out.tfevents.*      # Training logs
```

### Using Trained Model

```python
from peft import AutoPeftModelForCausalLM

# Load base model + LoRA adapters
model = AutoPeftModelForCausalLM.from_pretrained(
    "outputs",
    device_map="auto"
)

# Optional: Merge LoRA into base model
merged_model = model.merge_and_unload()
```

## Monitoring Training

### Key Metrics

- **Loss**: Should decrease over time
- **Learning rate**: Adjusts per schedule
- **GPU memory**: Should stabilize early
- **Training speed**: items/sec or tokens/sec

### View Logs

```bash
# Console output
# Watch GPU usage
watch -n 1 nvidia-smi

# TensorBoard
tensorboard --logdir outputs/
```

## Troubleshooting

| Issue | Symptom | Solution |
|-------|---------|----------|
| **CUDA Out of Memory** | RuntimeError: CUDA out of memory | Reduce batch size to 1, increase accumulation steps |
| **Model Loading Fails** | RuntimeError: CUDA out of memory (at loading) | Insufficient GPU memory even for quantized model; use Stage 3 training |
| **Slow Training** | 1-2 items/sec | Normal for single GPU; consider multi-GPU training |
| **Loss not decreasing** | Flat loss curve | Increase learning rate or check data quality |
| **Model not found** | ImportError: cannot import model | Ensure `transformers` is updated: `pip install --upgrade transformers` |
| **Dataset loading fails** | FileNotFoundError | Verify dataset path or download manually |

## Performance Tips

1. **Pin CPU Memory**: Faster data transfers
   ```python
   DataLoader(..., pin_memory=True)
   ```

2. **Increase Workers**: Parallel data loading
   ```python
   DataLoader(..., num_workers=4)
   ```

3. **Gradient Accumulation**: Effective larger batches
   ```python
   gradient_accumulation_steps = 8  # Effective batch: 1 * 8 = 8
   ```

4. **Compile Model** (PyTorch 2.0+): Faster execution
   ```python
   model = torch.compile(model)
   ```

5. **Mixed Precision**: Faster & less memory (bf16 on A100, fp16 on RTX)
   ```python
   bf16=True,  # In trainer args
   ```

## Comparing Training Approaches

| Aspect | Normal | DDP | DeepSpeed 1 | DeepSpeed 2 | DeepSpeed 3 |
|--------|--------|-----|-------------|-------------|-------------|
| GPUs Required | 1 | 2+ | 2+ | 2+ | 2+ |
| Complexity | Low | Medium | Medium | High | Very High |
| Memory Efficiency | Low | Medium | 4x | 8x | 10-100x |
| Setup Time | 5 min | 30 min | 30 min | 1 hour | 2+ hours |
| Learning Curve | Beginner | Intermediate | Advanced | Advanced | Expert |
| Recommended Use | Dev/test | Small cluster | Medium cluster | Large models | Extra large models |

## Next Steps

After completing training with this setup:

1. **Evaluate Performance**: Test on validation/test set
2. **Merge Weights**: Combine LoRA with base model for deployment
3. **Quantize Further**: 8-bit or 4-bit for inference
4. **Scale Up**: Use DDP or DeepSpeed for larger datasets/models
5. **Push to Hub**: Share trained model on HuggingFace Hub

## References

- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes)
- [PEFT Documentation](https://huggingface.co/docs/peft/)
- [PyTorch Documentation](https://pytorch.org/docs/)
