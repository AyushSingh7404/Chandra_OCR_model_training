import os
import sys
import torch
import gc
import yaml
import argparse
from typing import Optional, Dict, Any
from pathlib import Path

# DDP imports
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

from transformers import (
    AutoProcessor,
    BitsAndBytesConfig
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from PIL import Image

# Try to import Qwen3VL specific class
try:
    from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration
except ImportError:
    Qwen3VLForConditionalGeneration = None


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_ddp():
    """Initialize DDP environment."""
    if not dist.is_available():
        raise RuntimeError("Requires distributed package to be available")
    
    dist.init_process_group("nccl")
    torch.cuda.set_device(dist.get_rank())
    return {
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "local_rank": int(os.environ.get("LOCAL_RANK", 0))
    }


def is_main_process():
    """Check if current process is main process."""
    return not dist.is_available() or dist.is_initialized() and dist.get_rank() == 0


def print_rank0(*args, **kwargs):
    """Print only from rank 0."""
    if is_main_process():
        print(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description="DDP Training for Chandra OCR")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--local-rank", type=int, default=-1, dest="local_rank", help="Local rank for DDP (set by torch.distributed.launch)")
    args = parser.parse_args()
    
    # Initialize DDP
    ddp_info = setup_ddp()
    
    print_rank0("="*60)
    print_rank0("DDP Training: Chandra OCR Fine-tuning")
    print_rank0("="*60)
    print_rank0(f"Rank: {ddp_info['rank']}/{ddp_info['world_size']}")
    
    # Load config
    config = load_config(args.config)
    model_path = config["model"]["name"]
    
    # Clear cache
    torch.cuda.empty_cache()
    gc.collect()
    
    # Quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config["quantization"]["load_in_4bit"],
        bnb_4bit_use_double_quant=config["quantization"]["bnb_4bit_use_double_quant"],
        bnb_4bit_quant_type=config["quantization"]["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    print_rank0(f"\n[1/7] Loading model from {model_path}...")
    print_rank0("Loading with aggressive memory optimization...")
    
    # Only rank 0 loads first to avoid concurrent GPU allocation
    if ddp_info['rank'] == 0:
        print_rank0("🔄 Rank 0 loading model...")
        if Qwen3VLForConditionalGeneration is not None:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                trust_remote_code=True,
                dtype=torch.float16,
                device_map=None,  # No device_map - let accelerate handle it
                low_cpu_mem_usage=True,
            )
        else:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                trust_remote_code=True,
                dtype=torch.float16,
                device_map=None,
                low_cpu_mem_usage=True,
            )
        print_rank0("✓ Rank 0 model loaded")
        
        # Move model to correct GPU for this rank
        model.to(f"cuda:{ddp_info['local_rank']}")
        print_rank0(f"✓ Rank 0 model moved to cuda:{ddp_info['local_rank']}")
    else:
        # Other ranks wait a bit for rank 0, then load
        import time
        print_rank0(f"⏳ Rank {ddp_info['rank']} waiting for rank 0...")
        time.sleep(30)  # Give rank 0 time to load
        print_rank0(f"🔄 Rank {ddp_info['rank']} loading model...")
        
        if Qwen3VLForConditionalGeneration is not None:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                trust_remote_code=True,
                dtype=torch.float16,
                device_map=None,
                low_cpu_mem_usage=True,
            )
        else:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                trust_remote_code=True,
                dtype=torch.float16,
                device_map=None,
                low_cpu_mem_usage=True,
            )
        print_rank0(f"✓ Rank {ddp_info['rank']} model loaded")
        
        # Move model to correct GPU for this rank
        model.to(f"cuda:{ddp_info['local_rank']}")
        print_rank0(f"✓ Rank {ddp_info['rank']} model moved to cuda:{ddp_info['local_rank']}")
    
    print_rank0("\n[2/7] Loading processor...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    
    # Set tokenizer padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    
    print_rank0("\n[3/7] Preparing model for training...")
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    
    # LoRA config
    lora_config = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        bias="none",
        target_modules=config["lora"]["target_modules"]
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    torch.cuda.empty_cache()
    gc.collect()
    
    print_rank0("\n[4/7] Loading dataset...")
    dataset = load_dataset(
        config["dataset"]["name"],
        split=config["dataset"]["split"]
    )
    dataset = dataset.select(range(min(config["dataset"]["num_samples"], len(dataset))))
    print_rank0(f"Dataset size: {len(dataset)} samples")
    
    # Convert dataset format
    def convert_to_qwen_format(sample):
        """Convert to Qwen3VL chat format."""
        image = sample["image"] if isinstance(sample["image"], Image.Image) else Image.open(sample["image"])
        
        max_size = config["dataset"]["max_image_size"]
        if max(image.size) > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Extract the text from this image."},
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": sample["text"]}
                ],
            },
        ]
        
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        
        return {
            "text": text,
            "image": image,
            "messages": messages
        }
    
    print_rank0("\n[5/7] Converting dataset format...")
    converted_dataset = dataset.map(
        convert_to_qwen_format,
        remove_columns=dataset.column_names,
        desc="Converting to Qwen3-VL format"
    )
    
    # Data collator
    def collate_fn(examples):
        texts = []
        images_batch = []
        
        for example in examples:
            text = example["text"]
            texts.append(text)
            
            if "image" in example and example["image"] is not None:
                images_batch.append(example["image"])
            else:
                images_batch.append(None)
        
        batch = processor(
            text=texts,
            images=images_batch,
            padding=True,
            truncation=True,
            max_length=config["dataset"]["max_seq_length"],
            return_tensors="pt"
        )
        
        batch["labels"] = batch["input_ids"].clone()
        
        return batch
    
    print_rank0("\n[6/7] Setting up trainer...")
    
    # DDP-aware training config
    training_args = SFTConfig(
        output_dir=config["output"]["output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        max_steps=config["training"]["max_steps"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        learning_rate=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        warmup_steps=config["training"]["warmup_steps"],
        logging_steps=config["output"]["logging_steps"],
        save_strategy=config["output"]["save_strategy"],
        save_steps=config["output"]["save_steps"],
        save_total_limit=config["output"]["save_total_limit"],
        fp16=False,
        bf16=False,
        max_grad_norm=float(config["training"]["max_grad_norm"]),
        seed=config["training"]["seed"],
        report_to="none",
        dataset_text_field="text",
        remove_unused_columns=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        ddp_timeout=1800,  # 30 minutes
    )
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=converted_dataset,
        processing_class=tokenizer,
        data_collator=collate_fn,
    )
    
    print_rank0("\n[7/7] Starting DDP training...")
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    
    print_rank0(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print_rank0(f"{start_gpu_memory} GB of memory reserved.")
    
    trainer_stats = trainer.train()
    
    # Post-training stats
    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_training = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3)
    
    print_rank0("\n" + "="*60)
    print_rank0("DDP Training Complete!")
    print_rank0("="*60)
    print_rank0(f"Training time: {round(trainer_stats.metrics['train_runtime']/60, 2)} minutes")
    print_rank0(f"Peak reserved memory: {used_memory} GB")
    print_rank0(f"Peak memory for training: {used_memory_for_training} GB")
    print_rank0(f"Peak memory % of max: {used_percentage}%")
    
    # Save model only on rank 0
    if is_main_process():
        print_rank0("\nSaving LoRA adapter...")
        model.save_pretrained(f"{config['output']['output_dir']}/lora_model")
        tokenizer.save_pretrained(f"{config['output']['output_dir']}/lora_model")
        processor.save_pretrained(f"{config['output']['output_dir']}/lora_model")
        print_rank0("✓ Model saved successfully!")
    
    print_rank0("="*60)
    
    # Cleanup DDP
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
