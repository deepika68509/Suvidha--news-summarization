#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LoRA Fine-Tuning Script for Decoder-Only LLMs

This script fine-tunes large language models (LLaMA, Mistral, Gemma, Qwen, etc.)
for multi-document news summarization using LoRA (Low-Rank Adaptation).

Key Features:
- 4-bit / 8-bit quantization for memory efficiency
- LoRA adapters using PEFT library
- Supervised fine-tuning with prompt masking
- ROUGE evaluation after each epoch
- Saves only LoRA adapters (not full model weights)
- Gradient checkpointing for reduced VRAM usage
- Flash Attention 2 support (if available)

Example Usage:
    # Basic training
    python train_llm_lora.py \
        --base_model mistralai/Mistral-7B-v0.1 \
        --train_file data/raw/newssumm/train.json \
        --val_file data/raw/newssumm/validation.json \
        --output_dir results/mistral-lora \
        --num_epochs 3

    # Full configuration
    python train_llm_lora.py \
        --base_model meta-llama/Llama-2-7b-hf \
        --train_file data/raw/newssumm/train.json \
        --val_file data/raw/newssumm/validation.json \
        --output_dir results/llama2-lora \
        --lora_rank 16 \
        --lora_alpha 32 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --learning_rate 2e-4 \
        --num_epochs 3 \
        --quantization 4bit \
        --max_length 2048 \
        --prompt_style concise

Requirements:
    pip install transformers>=4.36.0 peft>=0.7.0 bitsandbytes>=0.41.0 \
                accelerate>=0.25.0 trl>=0.7.0 evaluate rouge_score
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union

import torch
import numpy as np
from torch.utils.data import DataLoader

# HuggingFace imports
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    TrainerState,
    TrainerControl,
    DataCollatorForSeq2Seq,
    set_seed,
)

# PEFT for LoRA
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

# Evaluation
import evaluate

# Local imports
from src.llm_dataset import NewsSummLLMDataset, LLMDataCollator, CHAT_TEMPLATES
from src.evaluation import compute_rouge

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


# =============================================================================
# Model Configuration
# =============================================================================

# Default LoRA target modules for different model families
LORA_TARGET_MODULES = {
    'llama': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    'mistral': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    'gemma': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    'qwen': ['c_attn', 'c_proj', 'w1', 'w2'],
    'qwen2': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    'phi': ['q_proj', 'k_proj', 'v_proj', 'dense', 'fc1', 'fc2'],
    'falcon': ['query_key_value', 'dense', 'dense_h_to_4h', 'dense_4h_to_h'],
    'default': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
}

# Chat templates for different models
MODEL_CHAT_TEMPLATES = {
    'llama': 'llama',
    'mistral': 'mistral',
    'gemma': 'plain',
    'qwen': 'chatml',
    'phi': 'plain',
    'falcon': 'plain',
}


def detect_model_family(model_name: str) -> str:
    """Detect model family from model name."""
    model_lower = model_name.lower()
    
    if 'llama' in model_lower:
        return 'llama'
    elif 'mistral' in model_lower or 'mixtral' in model_lower:
        return 'mistral'
    elif 'gemma' in model_lower:
        return 'gemma'
    elif 'qwen2' in model_lower:
        return 'qwen2'
    elif 'qwen' in model_lower:
        return 'qwen'
    elif 'phi' in model_lower:
        return 'phi'
    elif 'falcon' in model_lower:
        return 'falcon'
    else:
        return 'default'


# =============================================================================
# ROUGE Evaluation Callback
# =============================================================================

class RougeEvaluationCallback(TrainerCallback):
    """
    Callback to compute ROUGE scores after each epoch.
    
    Generates summaries on validation set and computes ROUGE metrics.
    """
    
    def __init__(
        self,
        eval_dataset: NewsSummLLMDataset,
        tokenizer: AutoTokenizer,
        max_new_tokens: int = 256,
        num_samples: Optional[int] = None,
        output_dir: Optional[str] = None,
    ):
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.num_samples = num_samples or len(eval_dataset)
        self.output_dir = Path(output_dir) if output_dir else None
        self.rouge = evaluate.load('rouge')
        self.best_rouge_l = 0.0
        self.results_history = []
    
    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: torch.nn.Module,
        **kwargs,
    ):
        """Evaluate ROUGE at end of each epoch."""
        logger.info(f"\n{'='*60}")
        logger.info(f"ROUGE Evaluation - Epoch {state.epoch:.0f}")
        logger.info(f"{'='*60}")
        
        model.eval()
        predictions = []
        references = []
        
        # Sample indices
        indices = list(range(min(self.num_samples, len(self.eval_dataset))))
        
        with torch.no_grad():
            for i, idx in enumerate(indices):
                raw_sample = self.eval_dataset.get_raw_sample(idx)
                prompt = raw_sample['prompt']
                reference = raw_sample['response']
                
                # Tokenize prompt
                inputs = self.tokenizer(
                    prompt,
                    return_tensors='pt',
                    truncation=True,
                    max_length=args.max_seq_length - self.max_new_tokens if hasattr(args, 'max_seq_length') else 1800,
                ).to(model.device)
                
                # Generate
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                
                # Decode (only the generated part)
                generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
                prediction = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                
                predictions.append(prediction.strip())
                references.append(reference.strip())
                
                if (i + 1) % 10 == 0:
                    logger.info(f"  Generated {i+1}/{len(indices)} samples...")
        
        # Compute ROUGE
        rouge_scores = self.rouge.compute(
            predictions=predictions,
            references=references,
            use_stemmer=True,
        )
        
        # Log results
        rouge1 = rouge_scores['rouge1'] * 100
        rouge2 = rouge_scores['rouge2'] * 100
        rougeL = rouge_scores['rougeL'] * 100
        
        logger.info(f"\n  ROUGE-1: {rouge1:.2f}")
        logger.info(f"  ROUGE-2: {rouge2:.2f}")
        logger.info(f"  ROUGE-L: {rougeL:.2f}")
        
        # Track best
        if rougeL > self.best_rouge_l:
            self.best_rouge_l = rougeL
            logger.info(f"  *** New best ROUGE-L: {rougeL:.2f} ***")
        
        # Save results
        epoch_results = {
            'epoch': state.epoch,
            'rouge1': rouge1,
            'rouge2': rouge2,
            'rougeL': rougeL,
            'num_samples': len(indices),
        }
        self.results_history.append(epoch_results)
        
        # Save to file
        if self.output_dir:
            results_file = self.output_dir / 'rouge_history.json'
            with open(results_file, 'w') as f:
                json.dump(self.results_history, f, indent=2)
            
            # Save sample predictions
            samples_file = self.output_dir / f'predictions_epoch_{int(state.epoch)}.json'
            samples = [
                {'reference': ref, 'prediction': pred}
                for ref, pred in zip(references[:10], predictions[:10])
            ]
            with open(samples_file, 'w', encoding='utf-8') as f:
                json.dump(samples, f, indent=2, ensure_ascii=False)
        
        model.train()
        logger.info(f"{'='*60}\n")


# =============================================================================
# Training Functions
# =============================================================================

def load_model_and_tokenizer(
    model_name: str,
    quantization: str = '4bit',
    use_flash_attention: bool = False,
    trust_remote_code: bool = True,
    device_map: str = 'auto',
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load model with quantization and tokenizer.
    
    Args:
        model_name: HuggingFace model name or path
        quantization: '4bit', '8bit', or 'none'
        use_flash_attention: Whether to use Flash Attention 2
        trust_remote_code: Trust remote code for custom models
        device_map: Device mapping strategy
        
    Returns:
        Tuple of (model, tokenizer)
    """
    logger.info(f"Loading model: {model_name}")
    logger.info(f"Quantization: {quantization}")
    
    # Configure quantization
    bnb_config = None
    if quantization == '4bit':
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == '8bit':
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    
    # Model loading kwargs
    model_kwargs = {
        'quantization_config': bnb_config,
        'device_map': device_map,
        'trust_remote_code': trust_remote_code,
        'torch_dtype': torch.bfloat16 if quantization == 'none' else None,
    }
    
    # Add flash attention if requested
    if use_flash_attention:
        model_kwargs['attn_implementation'] = 'flash_attention_2'
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **model_kwargs,
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    
    # Configure tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Set padding side (left for generation, but right for training)
    tokenizer.padding_side = 'right'
    
    logger.info(f"Model loaded. Parameters: {model.num_parameters():,}")
    
    return model, tokenizer


def setup_lora(
    model: AutoModelForCausalLM,
    model_family: str,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
    use_gradient_checkpointing: bool = True,
) -> PeftModel:
    """
    Configure and apply LoRA to the model.
    
    Args:
        model: Base model
        model_family: Model family for default target modules
        lora_rank: LoRA rank (r)
        lora_alpha: LoRA alpha (scaling factor)
        lora_dropout: Dropout probability
        target_modules: Specific modules to apply LoRA (auto-detected if None)
        use_gradient_checkpointing: Enable gradient checkpointing
        
    Returns:
        PEFT model with LoRA adapters
    """
    logger.info("Setting up LoRA...")
    
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    
    # Get target modules
    if target_modules is None:
        target_modules = LORA_TARGET_MODULES.get(
            model_family, 
            LORA_TARGET_MODULES['default']
        )
    
    logger.info(f"  LoRA rank: {lora_rank}")
    logger.info(f"  LoRA alpha: {lora_alpha}")
    logger.info(f"  Target modules: {target_modules}")
    
    # Create LoRA config
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias='none',
        task_type=TaskType.CAUSAL_LM,
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100 * trainable_params / total_params
    
    logger.info(f"  Trainable parameters: {trainable_params:,} ({trainable_pct:.2f}%)")
    
    return model


def create_datasets(
    train_file: str,
    val_file: str,
    tokenizer: AutoTokenizer,
    max_length: int,
    prompt_style: str,
    chat_template: str,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
) -> Tuple[NewsSummLLMDataset, NewsSummLLMDataset]:
    """Create training and validation datasets."""
    
    logger.info("Creating datasets...")
    
    # Training dataset
    train_dataset = NewsSummLLMDataset(
        data_path=train_file,
        tokenizer=tokenizer,
        max_length=max_length,
        prompt_style=prompt_style,
        chat_template=chat_template,
        mask_prompt=True,
        padding='max_length',
    )
    
    # Validation dataset
    val_dataset = NewsSummLLMDataset(
        data_path=val_file,
        tokenizer=tokenizer,
        max_length=max_length,
        prompt_style=prompt_style,
        chat_template=chat_template,
        mask_prompt=True,
        padding='max_length',
    )
    
    # Limit samples if specified
    if max_train_samples and max_train_samples < len(train_dataset):
        train_dataset.data = train_dataset.data[:max_train_samples]
    if max_val_samples and max_val_samples < len(val_dataset):
        val_dataset.data = val_dataset.data[:max_val_samples]
    
    logger.info(f"  Training samples: {len(train_dataset)}")
    logger.info(f"  Validation samples: {len(val_dataset)}")
    
    return train_dataset, val_dataset


class CausalLMDataCollator:
    """
    Data collator for causal language modeling.
    
    Handles batching and ensures labels are properly set.
    """
    
    def __init__(self, tokenizer: AutoTokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate features into a batch."""
        batch = {
            'input_ids': torch.stack([f['input_ids'] for f in features]),
            'attention_mask': torch.stack([f['attention_mask'] for f in features]),
            'labels': torch.stack([f['labels'] for f in features]),
        }
        return batch


def train(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    train_dataset: NewsSummLLMDataset,
    val_dataset: NewsSummLLMDataset,
    output_dir: str,
    num_epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.03,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    logging_steps: int = 10,
    save_strategy: str = 'epoch',
    eval_strategy: str = 'epoch',
    max_length: int = 2048,
    rouge_eval_samples: Optional[int] = 50,
    seed: int = 42,
) -> Trainer:
    """
    Train the model using HuggingFace Trainer.
    
    Returns:
        Trained Trainer instance
    """
    logger.info("Starting training...")
    
    # Set seed
    set_seed(seed)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        logging_steps=logging_steps,
        logging_dir=str(output_path / 'logs'),
        save_strategy=save_strategy,
        eval_strategy=eval_strategy,
        save_total_limit=2,
        load_best_model_at_end=False,  # We save LoRA adapters separately
        report_to='tensorboard',
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=seed,
        optim='adamw_torch',
        lr_scheduler_type='cosine',
    )
    
    # Data collator
    data_collator = CausalLMDataCollator(tokenizer, max_length)
    
    # Callbacks
    callbacks = []
    if rouge_eval_samples and rouge_eval_samples > 0:
        rouge_callback = RougeEvaluationCallback(
            eval_dataset=val_dataset,
            tokenizer=tokenizer,
            max_new_tokens=256,
            num_samples=rouge_eval_samples,
            output_dir=output_dir,
        )
        callbacks.append(rouge_callback)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )
    
    # Train
    logger.info(f"\n{'='*60}")
    logger.info("Training Configuration:")
    logger.info(f"  Epochs: {num_epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Gradient accumulation: {gradient_accumulation_steps}")
    logger.info(f"  Effective batch size: {batch_size * gradient_accumulation_steps}")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Output directory: {output_dir}")
    logger.info(f"{'='*60}\n")
    
    train_result = trainer.train()
    
    # Log final metrics
    logger.info(f"\n{'='*60}")
    logger.info("Training Complete!")
    logger.info(f"  Final train loss: {train_result.training_loss:.4f}")
    logger.info(f"{'='*60}\n")
    
    return trainer


def save_lora_adapters(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    output_dir: str,
    save_tokenizer: bool = True,
):
    """Save LoRA adapters and optionally tokenizer."""
    output_path = Path(output_dir)
    adapter_path = output_path / 'lora_adapter'
    adapter_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Saving LoRA adapters to: {adapter_path}")
    
    # Save LoRA adapters only
    model.save_pretrained(str(adapter_path))
    
    # Save tokenizer
    if save_tokenizer:
        tokenizer.save_pretrained(str(adapter_path))
    
    logger.info("LoRA adapters saved successfully!")


# =============================================================================
# Main Entry Point
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='LoRA Fine-Tuning for Multi-Document Summarization',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Model arguments
    parser.add_argument(
        '--base_model',
        type=str,
        required=True,
        help='HuggingFace model name or path (e.g., mistralai/Mistral-7B-v0.1)',
    )
    parser.add_argument(
        '--quantization',
        type=str,
        default='4bit',
        choices=['4bit', '8bit', 'none'],
        help='Quantization mode for memory efficiency',
    )
    parser.add_argument(
        '--use_flash_attention',
        action='store_true',
        help='Use Flash Attention 2 (requires compatible GPU)',
    )
    
    # Data arguments
    parser.add_argument(
        '--train_file',
        type=str,
        required=True,
        help='Path to training JSON file',
    )
    parser.add_argument(
        '--val_file',
        type=str,
        required=True,
        help='Path to validation JSON file',
    )
    parser.add_argument(
        '--max_train_samples',
        type=int,
        default=None,
        help='Maximum training samples (for debugging)',
    )
    parser.add_argument(
        '--max_val_samples',
        type=int,
        default=None,
        help='Maximum validation samples',
    )
    parser.add_argument(
        '--max_length',
        type=int,
        default=2048,
        help='Maximum sequence length',
    )
    parser.add_argument(
        '--prompt_style',
        type=str,
        default='default',
        choices=['default', 'concise', 'detailed', 'bullet_points', 'headline'],
        help='Instruction prompt style',
    )
    parser.add_argument(
        '--chat_template',
        type=str,
        default='auto',
        choices=['auto', 'plain', 'llama', 'mistral', 'chatml', 'alpaca'],
        help='Chat template format (auto = detect from model)',
    )
    
    # LoRA arguments
    parser.add_argument(
        '--lora_rank',
        type=int,
        default=16,
        help='LoRA rank (r)',
    )
    parser.add_argument(
        '--lora_alpha',
        type=int,
        default=32,
        help='LoRA alpha (scaling factor)',
    )
    parser.add_argument(
        '--lora_dropout',
        type=float,
        default=0.05,
        help='LoRA dropout probability',
    )
    parser.add_argument(
        '--target_modules',
        type=str,
        nargs='+',
        default=None,
        help='Specific modules to apply LoRA (auto-detected if not specified)',
    )
    
    # Training arguments
    parser.add_argument(
        '--output_dir',
        type=str,
        default='results/lora_output',
        help='Output directory for model and logs',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=2,
        help='Per-device batch size',
    )
    parser.add_argument(
        '--gradient_accumulation_steps',
        type=int,
        default=8,
        help='Gradient accumulation steps',
    )
    parser.add_argument(
        '--num_epochs',
        type=int,
        default=3,
        help='Number of training epochs',
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=2e-4,
        help='Learning rate',
    )
    parser.add_argument(
        '--warmup_ratio',
        type=float,
        default=0.03,
        help='Warmup ratio',
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=0.01,
        help='Weight decay',
    )
    parser.add_argument(
        '--max_grad_norm',
        type=float,
        default=1.0,
        help='Maximum gradient norm for clipping',
    )
    parser.add_argument(
        '--logging_steps',
        type=int,
        default=10,
        help='Logging frequency (steps)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed',
    )
    
    # Evaluation arguments
    parser.add_argument(
        '--rouge_eval_samples',
        type=int,
        default=50,
        help='Number of samples for ROUGE evaluation (0 to disable)',
    )
    
    # Gradient checkpointing
    parser.add_argument(
        '--no_gradient_checkpointing',
        action='store_true',
        help='Disable gradient checkpointing (uses more VRAM)',
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Print configuration
    logger.info("=" * 60)
    logger.info("LoRA Fine-Tuning for Multi-Document Summarization")
    logger.info("=" * 60)
    logger.info(f"Base model: {args.base_model}")
    logger.info(f"Quantization: {args.quantization}")
    logger.info(f"LoRA rank: {args.lora_rank}, alpha: {args.lora_alpha}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("=" * 60)
    
    # Detect model family
    model_family = detect_model_family(args.base_model)
    logger.info(f"Detected model family: {model_family}")
    
    # Determine chat template
    if args.chat_template == 'auto':
        chat_template = MODEL_CHAT_TEMPLATES.get(model_family, 'plain')
    else:
        chat_template = args.chat_template
    logger.info(f"Using chat template: {chat_template}")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        logger.warning("CUDA not available! Training will be very slow on CPU.")
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(
        model_name=args.base_model,
        quantization=args.quantization,
        use_flash_attention=args.use_flash_attention,
    )
    
    # Setup LoRA
    model = setup_lora(
        model=model,
        model_family=model_family,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        use_gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    
    # Create datasets
    train_dataset, val_dataset = create_datasets(
        train_file=args.train_file,
        val_file=args.val_file,
        tokenizer=tokenizer,
        max_length=args.max_length,
        prompt_style=args.prompt_style,
        chat_template=chat_template,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    
    # Train
    trainer = train(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        max_length=args.max_length,
        rouge_eval_samples=args.rouge_eval_samples,
        seed=args.seed,
    )
    
    # Save LoRA adapters
    save_lora_adapters(
        model=model,
        tokenizer=tokenizer,
        output_dir=args.output_dir,
    )
    
    # Save training config
    config_path = Path(args.output_dir) / 'training_config.json'
    config = vars(args)
    config['model_family'] = model_family
    config['chat_template_used'] = chat_template
    config['timestamp'] = datetime.now().isoformat()
    
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"\nTraining configuration saved to: {config_path}")
    logger.info("\n" + "=" * 60)
    logger.info("Training Complete!")
    logger.info(f"LoRA adapters saved to: {args.output_dir}/lora_adapter")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
