import os
import torch
import gc
from transformers import (
    AutoModel,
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

def main():
    print("="*50)
    print("Starting Chandra OCR Fine-tuning")
    print("="*50)
    
    # Clear any cached memory
    torch.cuda.empty_cache()
    gc.collect()
    
    # Model configuration
    model_path = "datalab-to/chandra"
    
    # More aggressive 4-bit quantization config for memory efficiency
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,  # Changed from bfloat16 to float16 for less memory
        llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False,
    )
    
    print(f"\n[1/7] Loading model from {model_path}...")
    print("Loading with aggressive memory optimization...")
    
    # Try to load with Qwen3VLForConditionalGeneration if available
    if Qwen3VLForConditionalGeneration is not None:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            trust_remote_code=True,
            dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
            max_memory={0: "14GiB"},
        )
    else:
        # Fallback to AutoModel
        model = AutoModel.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            trust_remote_code=True,
            dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
            max_memory={0: "14GiB"},
        )
    
    print("\n[2/7] Loading processor...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    
    # Set tokenizer padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    
    print("\n[3/7] Preparing model for training...")
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True  # Enable gradient checkpointing
    )
    model.config.use_cache = False
    
    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()
    
    # LoRA configuration - remove task_type for vision-language models
    lora_config = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
        ]
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Clear cache after model loading
    torch.cuda.empty_cache()
    gc.collect()
    
    print("\n[4/7] Loading dataset...")
    # Use a smaller subset for memory efficiency
    dataset = load_dataset("unsloth/LaTeX_OCR", split="train")
    dataset = dataset.select(range(min(1000, len(dataset))))  # Use only 1000 samples
    print(f"Dataset size: {len(dataset)} samples")
    
    # Convert dataset to Qwen2-VL format
    def convert_to_qwen_format(sample):
        """
        Convert to Qwen2-VL chat format
        Keep image separate from messages to preserve PIL Image format
        """
        # Ensure image is PIL Image
        image = sample["image"] if isinstance(sample["image"], Image.Image) else Image.open(sample["image"])
        
        # Resize image to reduce memory usage
        max_size = 512
        if max(image.size) > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        # Create conversation in Qwen2-VL format (WITHOUT embedding image in messages)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},  # Image will be added separately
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
        
        # Apply chat template
        text = processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=False
        )
        
        return {
            "text": text,
            "image": image,  # Store image separately at top level
            "messages": messages
        }
    
    print("\n[5/7] Converting dataset format...")
    converted_dataset = dataset.map(
        convert_to_qwen_format,
        remove_columns=dataset.column_names,
        desc="Converting to Qwen2-VL format"
    )
    
    # Custom data collator for Qwen2-VL
    def collate_fn(examples):
        # Extract text and images from examples
        texts = []
        images_batch = []
        
        for example in examples:
            # Get text
            text = example["text"]
            texts.append(text)
            
            # Get image from top-level key (not from messages)
            if "image" in example and example["image"] is not None:
                images_batch.append(example["image"])
            else:
                images_batch.append(None)
        
        # Process using the processor directly (handles PIL images)
        batch = processor(
            text=texts,
            images=images_batch,
            padding=True,
            truncation=True,
            max_length=1024,  # Reduced from 2048
            return_tensors="pt"
        )
        
        # Create labels
        batch["labels"] = batch["input_ids"].clone()
        
        return batch
    
    print("\n[6/7] Setting up trainer...")
    
    # Training arguments - optimized for 16GB GPU
    training_args = SFTConfig(
        output_dir="/workspace/outputs",
        num_train_epochs=1,
        max_steps=60,
        per_device_train_batch_size=1,  # Keep at 1
        gradient_accumulation_steps=16,  # Increased to maintain effective batch size
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        learning_rate=2e-5,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        logging_steps=1,
        save_strategy="steps",
        save_steps=30,
        save_total_limit=1,  # Keep only 1 checkpoint to save memory
        fp16=False,  # Disable mixed precision to avoid gradient scaler issues
        bf16=False,
        max_grad_norm=0.3,  # Lower to prevent gradient explosion
        seed=3407,
        report_to="none",
        dataset_text_field="text",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,  # Disable pin memory to save RAM
    )
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=converted_dataset,
        processing_class=tokenizer,
        data_collator=collate_fn,
    )
    
    # Training
    print("\n[7/7] Starting training...")
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved.")
    
    trainer_stats = trainer.train()
    
    # Post-training stats
    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3)
    lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    print(f"Training time: {round(trainer_stats.metrics['train_runtime']/60, 2)} minutes")
    print(f"Peak reserved memory: {used_memory} GB")
    print(f"Peak reserved memory for training: {used_memory_for_lora} GB")
    print(f"Peak reserved memory % of max memory: {used_percentage}%")
    print(f"Peak reserved memory for training % of max memory: {lora_percentage}%")
    
    # Save model
    print("\nSaving LoRA adapter to /workspace/lora_model...")
    model.save_pretrained("/workspace/lora_model")
    tokenizer.save_pretrained("/workspace/lora_model")
    processor.save_pretrained("/workspace/lora_model")
    
    print("\n✓ Model saved successfully!")
    print("="*50)

if __name__ == "__main__":
    main()