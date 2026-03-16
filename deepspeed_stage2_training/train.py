#!/usr/bin/env python3
"""
DeepSpeed Training Script with Accelerate
Trains Qwen3VL model with LoRA on OCR dataset using DeepSpeed Stage 2
Configuration via environment variables
"""

import os
import torch
import warnings
import psutil
import gc
warnings.filterwarnings("ignore")

from transformers import AutoProcessor, BitsAndBytesConfig, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from accelerate.logging import get_logger
from PIL import Image

try:
    from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration
except Exception:
    Qwen3VLForConditionalGeneration = None

logger = get_logger(__name__)


def _dist_info():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def _rank0_print(*args, **kwargs):
    rank, _, _ = _dist_info()
    if rank == 0:
        print(*args, **kwargs)


def _set_cuda_device():
    if not torch.cuda.is_available():
        return None
    _, local_rank, _ = _dist_info()
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def print_memory_stats(prefix="", device: torch.device | None = None):
    """Print current memory usage statistics"""
    try:
        rank, local_rank, world_size = _dist_info()
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        proc_mem_percent = process.memory_percent()
        
        # System memory
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        
        print(f"\n{'='*60}")
        if prefix:
            print(f"📊 Memory Stats - {prefix} (rank={rank}, local_rank={local_rank}, world_size={world_size})")
        else:
            print(f"📊 Memory Stats (rank={rank}, local_rank={local_rank}, world_size={world_size})")
        print(f"{'='*60}")
        print(f"Process Memory:")
        print(f"  RSS: {mem_info.rss / 1024**3:.2f} GB")
        print(f"  VMS: {mem_info.vms / 1024**3:.2f} GB")
        print(f"  Percent: {proc_mem_percent:.1f}%")
        print(f"System Memory:")
        print(f"  Available: {vm.available / 1024**3:.2f} GB / {vm.total / 1024**3:.2f} GB")
        print(f"  Used: {vm.used / 1024**3:.2f} GB ({vm.percent:.1f}%)")
        print(f"  Swap: {swap.used / 1024**3:.2f} GB / {swap.total / 1024**3:.2f} GB")
        
        if torch.cuda.is_available():
            if device is None:
                device = torch.device("cuda", torch.cuda.current_device())
            print(f"GPU Memory (device={device}):")
            print(f"  Allocated: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
            print(f"  Reserved: {torch.cuda.memory_reserved(device) / 1024**3:.2f} GB")
            if hasattr(torch.cuda, "max_memory_allocated"):
                print(f"  Max Allocated: {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB")
        print(f"{'='*60}\n")
    except Exception as e:
        logger.warning(f"Could not get memory stats: {e}")


def check_dataset_availability(dataset_name="unsloth/LaTeX_OCR", num_samples=300):
    """Check if dataset is available and verify it can be loaded"""
    _rank0_print(f"\n🔍 Checking dataset availability: {dataset_name}")
    _rank0_print(f"   Requesting {num_samples} samples...")
    
    try:
        # Try to load a small sample first to verify dataset works
        test_dataset = load_dataset(
            dataset_name,
            split=f"train[:5]",  # Load just 5 samples to test
        )
        
        _rank0_print("✓ Dataset is available and accessible")
        _rank0_print(f"  Sample columns: {test_dataset.column_names}")

        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            _rank0_print(f"  HF_HOME: {hf_home}")
            datasets_cache = os.environ.get("HF_DATASETS_CACHE", os.path.join(hf_home, "datasets"))
            _rank0_print(f"  Datasets cache: {datasets_cache}")
        
        return True
    except Exception as e:
        _rank0_print(f"✗ Dataset check failed: {e}")
        _rank0_print("  Make sure you have internet connection to download from Hugging Face")
        return False


def get_config():
    """Get configuration from environment variables"""
    config = {
        "model_path": os.environ.get("MODEL_PATH", "datalab-to/chandra"),
        "num_samples": int(os.environ.get("NUM_SAMPLES", "300")),
        "max_image_size": int(os.environ.get("MAX_IMAGE_SIZE", "512")),
        "max_seq_length": int(os.environ.get("MAX_SEQ_LENGTH", "1024")),
        "learning_rate": float(os.environ.get("LEARNING_RATE", "2e-5")),
        "num_epochs": int(os.environ.get("NUM_EPOCHS", "1")),
        "max_steps": int(os.environ.get("MAX_STEPS", "60")),
        "batch_size": int(os.environ.get("BATCH_SIZE", "1")),
        "gradient_accumulation": int(os.environ.get("GRADIENT_ACCUMULATION", "16")),
        "lora_rank": int(os.environ.get("LORA_RANK", "32")),
        "lora_alpha": int(os.environ.get("LORA_ALPHA", "32")),
    }
    return config


def main():
    rank, local_rank, world_size = _dist_info()
    device = _set_cuda_device()

    # Load configuration from environment variables
    config = get_config()
    
    # Extract config values
    model_path = config["model_path"]
    num_samples = config["num_samples"]
    max_image_size = config["max_image_size"]
    max_seq_length = config["max_seq_length"]
    
    learning_rate = config["learning_rate"]
    num_epochs = config["num_epochs"]
    max_steps = config["max_steps"]
    batch_size = config["batch_size"]
    gradient_accumulation = config["gradient_accumulation"]
    
    # LoRA config
    lora_rank = config["lora_rank"]
    lora_alpha = config["lora_alpha"]
    lora_target = ["q_proj", "k_proj", "v_proj", "o_proj"]
    
    print("=" * 80)
    print("🚀 DeepSpeed Training with Accelerate")
    print("=" * 80)
    print(f"📦 Model: {model_path}")
    print(f"📊 Dataset samples: {num_samples}")
    print(f"🎯 Learning rate: {learning_rate}")
    print(f"📈 Batch size: {batch_size}, Gradient accumulation: {gradient_accumulation}")
    print(f"🔧 LoRA: rank={lora_rank}, alpha={lora_alpha}")
    print("=" * 80)
    
    # Check initial memory status
    print_memory_stats("Initial State", device=device)
    
    # Verify dataset availability before proceeding
    if rank == 0:
        if not check_dataset_availability("unsloth/LaTeX_OCR", num_samples):
            print("\n⚠️  Dataset availability check failed!")
            print("The dataset 'unsloth/LaTeX_OCR' could not be accessed.")
            print("Possible solutions:")
            print("  1. Check your internet connection")
            print("  2. Ensure Hugging Face Hub is accessible")
            print("  3. Try downloading the dataset separately first")
            return
    
    # Setup quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    _rank0_print("\n📥 Loading model...")
    if world_size > 1:
        _rank0_print(f"  Distributed training: rank {rank}/{world_size}, local_rank {local_rank}")

    if Qwen3VLForConditionalGeneration is None:
        raise RuntimeError(
            "Qwen3VLForConditionalGeneration import failed. "
            "Your Transformers build likely doesn't include Qwen3-VL. "
            "Ensure you are using a recent Transformers version."
        )

    # NOTE: `torch.cuda.set_device(local_rank)` above is critical: without it, both ranks can load onto GPU 0.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=None,  # do NOT use device_map in distributed
        low_cpu_mem_usage=True,
    )
    
    _rank0_print("✓ Model loaded")
    _rank0_print("\n🔧 Setting up LoRA...")
    
    _rank0_print("  Preparing model for kbit training...")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    model.config.use_cache = False
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()

    _rank0_print("  ✓ Gradient checkpointing enabled")
    
    # Setup LoRA
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=lora_target,
        lora_dropout=0.05,
        bias="none",
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    _rank0_print("✓ LoRA configured")
    _rank0_print(f"  Trainable params: {trainable_params:,}")
    _rank0_print(f"  Total params: {total_params:,}")
    _rank0_print(f"  Trainable %: {100 * trainable_params / total_params:.4f}")
    
    # Clear cache to free up memory after model setup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    print_memory_stats("After Model & LoRA Setup", device=device)
    
    # Load processor (store as global for collate function)
    _rank0_print("\n📥 Loading processor...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    
    # Set tokenizer padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    
    _rank0_print("✓ Processor loaded")
    
    # Load and prepare dataset
    _rank0_print("\n📂 Loading dataset...")
    print_memory_stats("Before Dataset Load", device=device)
    
    try:
        dataset = load_dataset(
            "unsloth/LaTeX_OCR",
            split=f"train[:{num_samples}]",
        )
        _rank0_print("✓ Dataset loaded successfully")
        _rank0_print(f"  Columns: {dataset.column_names}")
        _rank0_print(f"  Size: {len(dataset)} samples")
    except Exception as e:
        _rank0_print(f"✗ Failed to load dataset: {e}")
        raise
    
    print_memory_stats("After Dataset Load", device=device)
    
    # Convert to Qwen3VL format with proper preprocessing
    def convert_to_qwen_format(sample):
        """Convert to Qwen3VL chat format with text"""
        try:
            image = sample.get("image")
            text_content = (sample.get("text") or "").strip()
            if image is None or not isinstance(image, Image.Image) or not text_content:
                return {"text": None, "image": None}

            # Resize image to reduce memory usage
            max_size = max_image_size
            if max(image.size) > max_size:
                image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Create conversation in Qwen3VL format
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Extract the text/formula from this image."},
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": text_content}
                    ],
                },
            ]
            
            # Apply chat template
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            
            return {
                "text": text,
                "image": image,
            }
        except Exception as e:
            logger.warning(f"Error converting example: {e}")
            return {"text": None, "image": None}
    
    _rank0_print("\n🔄 Converting dataset to Qwen3VL format...")
    dataset = dataset.map(
        convert_to_qwen_format,
        remove_columns=dataset.column_names,
        desc="Converting to Qwen3VL format"
    )
    
    # Strictly filter - keep only rows with both image + text
    original_len = len(dataset)
    dataset = dataset.filter(lambda x: x.get("text") is not None and x.get("image") is not None)
    _rank0_print(f"✓ Dataset converted: {len(dataset)} samples (removed {original_len - len(dataset)} bad samples)")
    
    if len(dataset) == 0:
        raise ValueError("No valid samples in dataset after filtering!")
    
    print_memory_stats("After Dataset Filtering", device=device)
    
    # Collate function that processes images with processor
    def collate_fn(batch):
        """Collate function for vision-language model"""
        # Filter out None items
        batch = [item for item in batch if item is not None and isinstance(item, dict)]
        
        if len(batch) == 0:
            logger.warning("Warning: Empty batch received!")
            return {
                'input_ids': torch.ones((1, 1), dtype=torch.long),
                'labels': torch.ones((1, 1), dtype=torch.long),
                'attention_mask': torch.ones((1, 1), dtype=torch.long),
            }
        
        texts = []
        images = []
        
        for example in batch:
            text = example.get("text")
            image = example.get("image")
            if text is None or image is None:
                continue
            texts.append(text)
            images.append(image)
        
        if len(texts) == 0 or len(images) == 0:
            logger.warning(f"No valid images/text in batch of size {len(batch)}")
            # Return minimal valid batch
            return {
                'input_ids': torch.ones((1, 1), dtype=torch.long),
                'labels': torch.ones((1, 1), dtype=torch.long),
                'attention_mask': torch.ones((1, 1), dtype=torch.long),
            }
        
        try:
            # Process with processor - using text and images directly
            processed = processor(
                text=texts,
                images=images,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="pt"
            )
            
            input_ids = processed["input_ids"]
            labels = input_ids.clone()
            if tokenizer.pad_token_id is not None:
                labels[labels == tokenizer.pad_token_id] = -100
            processed["labels"] = labels
            
            return processed
        except Exception as e:
            logger.warning(f"Error processing batch: {e}")
            return {
                'input_ids': torch.ones((1, 1), dtype=torch.long),
                'labels': torch.ones((1, 1), dtype=torch.long),
                'attention_mask': torch.ones((1, 1), dtype=torch.long),
            }
    
    # Setup training configuration with DeepSpeed
    training_args = TrainingArguments(
        output_dir="/workspace/outputs",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        weight_decay=0.01,
        max_steps=max_steps,
        warmup_steps=10,
        logging_steps=1,
        save_strategy="no",  # avoid huge DeepSpeed checkpoints (can trigger OOM-killer)
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=42,
        deepspeed="deepspeed_config.json",
        fp16=False,
        bf16=False,
        remove_unused_columns=False,
        report_to=[],
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    
    _rank0_print("\n🏋️ Initializing trainer with processed dataset...")
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate_fn,
    )
    
    _rank0_print("✓ Trainer initialized")
    print_memory_stats("Before Training", device=device)

    # Sanity-check one batch before training to avoid silent hangs in distributed mode.
    if rank == 0:
        try:
            dl = trainer.get_train_dataloader()
            first_batch = next(iter(dl))
            _rank0_print("✓ First batch ready")
            _rank0_print({k: (tuple(v.shape) if hasattr(v, "shape") else type(v)) for k, v in first_batch.items()})
        except Exception as e:
            _rank0_print(f"✗ Failed to fetch first batch: {e}")
            raise
    
    _rank0_print("\n🚀 Starting training...")
    _rank0_print("=" * 80)
    
    # Train
    try:
        trainer.train()
        _rank0_print("\n" + "=" * 80)
        _rank0_print("✅ Training completed successfully!")

        # Memory stats before model save
        print_memory_stats("After Training Complete", device=device)

        # Save LoRA adapter + processor only on rank 0 (avoid full model consolidation)
        if world_size > 1:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.barrier()

        if rank == 0:
            try:
                unwrapped = trainer.accelerator.unwrap_model(trainer.model)
            except Exception:
                unwrapped = model
            save_dir = "/workspace/lora_model"
            os.makedirs(save_dir, exist_ok=True)
            unwrapped.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            _rank0_print(f"📁 LoRA adapter saved to: {save_dir}")
        if world_size > 1:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.barrier()

        _rank0_print("=" * 80)

        # Cleanup
        _rank0_print("\n🧹 Cleaning up resources...")
        del trainer
        del model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        _rank0_print("✓ Cleanup completed")
        
    except KeyboardInterrupt:
        _rank0_print("\n⚠️  Training interrupted by user")
        raise
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            _rank0_print("\n❌ Out of Memory Error during training!")
            _rank0_print(f"   Error: {e}")
            print_memory_stats("After OOM", device=device)
            _rank0_print("\n💡 Suggestions to fix:")
            _rank0_print(f"   1. Reduce batch_size (currently: {batch_size})")
            _rank0_print(f"   2. Reduce max_steps (currently: {max_steps})")
            _rank0_print(f"   3. Increase gradient_accumulation_steps (currently: {gradient_accumulation})")
            _rank0_print(f"   4. Reduce num_samples (currently: {num_samples})")
            _rank0_print("   5. Use a smaller model or enable more aggressive quantization")
        else:
            _rank0_print(f"\n❌ Training failed with error: {e}")
            print_memory_stats("After Error", device=device)
        raise
    except Exception as e:
        _rank0_print(f"\n❌ Training failed with unexpected error: {e}")
        print_memory_stats("After Error", device=device)
        raise


if __name__ == "__main__":
    main()
