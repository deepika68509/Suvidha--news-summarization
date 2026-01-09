#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generic Long-Context Training Script for Multi-Document Summarization

This script trains seq2seq models (LED, PRIMERA, LongT5, BART, etc.) on the
NewsSumm dataset for multi-document summarization.

Features:
- CLI arguments for all training parameters
- Support for long-context models (LED, PRIMERA) with global attention
- HuggingFace Trainer with custom ROUGE evaluation
- Best model saving based on ROUGE-L
- Gradient checkpointing for memory efficiency
- Mixed precision training support

Usage:
    python train_long_context.py \
        --model_name allenai/led-base-16384 \
        --train_file data/raw/newssumm/train.json \
        --val_file data/raw/newssumm/validation.json \
        --output_dir results/led-base \
        --max_input_length 4096 \
        --max_target_length 512 \
        --batch_size 2 \
        --learning_rate 3e-5 \
        --num_epochs 5

Example with PRIMERA:
    python train_long_context.py \
        --model_name allenai/PRIMERA \
        --train_file data/raw/newssumm/train.json \
        --val_file data/raw/newssumm/validation.json \
        --output_dir results/primera \
        --max_input_length 4096 \
        --batch_size 1 \
        --gradient_accumulation_steps 8
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

# HuggingFace imports
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoConfig,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    set_seed,
)

# Add parent directory to path for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

# Import our modules
from src.long_context_dataset import (
    NewsSummLongContextDataset,
    load_newssumm_long_context,
)
from src.evaluation import compute_rouge, format_metrics

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train long-context seq2seq models for multi-document summarization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="allenai/led-base-16384",
        help="HuggingFace model name or path",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Tokenizer name (defaults to model_name)",
    )
    
    # Data arguments
    parser.add_argument(
        "--train_file",
        type=str,
        required=True,
        help="Path to training JSON file",
    )
    parser.add_argument(
        "--val_file",
        type=str,
        required=True,
        help="Path to validation JSON file",
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default=None,
        help="Path to test JSON file (optional)",
    )
    parser.add_argument(
        "--max_input_length",
        type=int,
        default=4096,
        help="Maximum input sequence length",
    )
    parser.add_argument(
        "--max_target_length",
        type=int,
        default=512,
        help="Maximum target sequence length",
    )
    
    # Training arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save model and outputs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Training batch size per device",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Evaluation batch size (defaults to batch_size)",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Number of gradient accumulation steps",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight decay",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=5,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=500,
        help="Number of warmup steps",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=None,
        help="Warmup ratio (overrides warmup_steps if set)",
    )
    
    # Generation arguments
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="Number of beams for generation",
    )
    parser.add_argument(
        "--length_penalty",
        type=float,
        default=2.0,
        help="Length penalty for generation",
    )
    parser.add_argument(
        "--no_repeat_ngram_size",
        type=int,
        default=3,
        help="No repeat ngram size",
    )
    
    # Optimization arguments
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use mixed precision training",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use bfloat16 mixed precision",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to save memory",
    )
    
    # Logging and saving
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=100,
        help="Log every N steps",
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=None,
        help="Evaluate every N steps (defaults to once per epoch)",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=None,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=3,
        help="Maximum number of checkpoints to keep",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=3,
        help="Early stopping patience (0 to disable)",
    )
    
    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Maximum number of training samples (for debugging)",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Maximum number of evaluation samples",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="auto",
        choices=["auto", "led", "primera", "longt5", "bart", "t5", "flan-t5"],
        help="Model type for formatter configuration",
    )
    
    # Instruction mode arguments
    parser.add_argument(
        "--instruction_mode",
        action="store_true",
        help="Use instruction-style prompts (for models like Flan-T5, Mistral, etc.)",
    )
    parser.add_argument(
        "--prompt_style",
        type=str,
        default="default",
        choices=["default", "concise", "detailed", "bullet_points", "headline"],
        help="Instruction prompt style (only used with --instruction_mode)",
    )
    parser.add_argument(
        "--instruction_template",
        type=str,
        default=None,
        help="Custom instruction template. Use {multi_doc_text} as placeholder.",
    )
    
    args = parser.parse_args()
    
    # Set defaults
    if args.tokenizer_name is None:
        args.tokenizer_name = args.model_name
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    
    return args


def detect_model_type(model_name: str) -> str:
    """Detect model type from model name."""
    model_name_lower = model_name.lower()
    
    if "primera" in model_name_lower:
        return "primera"
    elif "led" in model_name_lower:
        return "led"
    elif "longt5" in model_name_lower or "long-t5" in model_name_lower:
        return "longt5"
    elif "flan-t5" in model_name_lower or "flan_t5" in model_name_lower:
        return "flan-t5"
    elif "bart" in model_name_lower:
        return "bart"
    elif "t5" in model_name_lower:
        return "t5"
    else:
        return "default"


def setup_model_for_long_context(
    model: AutoModelForSeq2SeqLM,
    model_type: str,
    max_input_length: int,
) -> AutoModelForSeq2SeqLM:
    """
    Configure model for long-context processing.
    
    Handles LED/PRIMERA global attention and other model-specific settings.
    
    Args:
        model: The loaded model
        model_type: Detected model type (led, primera, etc.)
        max_input_length: Maximum input sequence length
        
    Returns:
        Configured model
    """
    config = model.config
    model_name = config._name_or_path.lower()
    is_led_primera = model_type in ["led", "primera"] or "led" in model_name or "primera" in model_name
    
    if is_led_primera:
        logger.info("Configuring LED/PRIMERA model for long-context processing")
        
        # Configure attention window
        if hasattr(config, "attention_window"):
            attention_window = config.attention_window
            if isinstance(attention_window, list):
                window_size = attention_window[0]
            else:
                window_size = attention_window
            logger.info(f"  Attention window size: {window_size}")
            logger.info(f"  Number of encoder layers: {config.encoder_layers}")
            logger.info(f"  Number of decoder layers: {config.decoder_layers}")
        
        # Validate max_input_length against model's max position embeddings
        max_pos = getattr(config, "max_encoder_position_embeddings", 
                         getattr(config, "max_position_embeddings", 16384))
        if max_input_length > max_pos:
            logger.warning(
                f"max_input_length ({max_input_length}) exceeds model's "
                f"max_position_embeddings ({max_pos}). Truncating to {max_pos}."
            )
        logger.info(f"  Max position embeddings: {max_pos}")
        
        # Log decoder max positions
        max_decoder_pos = getattr(config, "max_decoder_position_embeddings", 1024)
        logger.info(f"  Max decoder positions: {max_decoder_pos}")
    
    # Log model size
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Total parameters: {num_params:,}")
    logger.info(f"  Trainable parameters: {num_trainable:,}")
    
    # Enable gradient checkpointing capability info
    if hasattr(model, "gradient_checkpointing_enable"):
        logger.info("  Gradient checkpointing: supported")
    
    return model


class RougeComputeMetrics:
    """Compute ROUGE metrics for Trainer evaluation."""
    
    def __init__(self, tokenizer, max_target_length: int = 512):
        self.tokenizer = tokenizer
        self.max_target_length = max_target_length
    
    def __call__(self, eval_preds) -> Dict[str, float]:
        """Compute ROUGE scores from predictions."""
        predictions, labels = eval_preds
        
        # Decode predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        
        # Replace -100 in labels (they are used for masking)
        labels = np.where(labels != -100, labels, self.tokenizer.pad_token_id)
        
        # Also handle any negative values in predictions (shouldn't happen, but safety check)
        predictions = np.where(predictions >= 0, predictions, self.tokenizer.pad_token_id)
        
        # Decode
        decoded_preds = self.tokenizer.batch_decode(
            predictions, skip_special_tokens=True
        )
        decoded_labels = self.tokenizer.batch_decode(
            labels, skip_special_tokens=True
        )
        
        # Clean up whitespace
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]
        
        # Compute ROUGE
        try:
            rouge_scores = compute_rouge(decoded_preds, decoded_labels)
        except Exception as e:
            logger.warning(f"Error computing ROUGE: {e}")
            rouge_scores = {
                'rouge1': 0.0,
                'rouge2': 0.0,
                'rougeL': 0.0,
                'rougeLsum': 0.0,
            }
        
        # Return scores (multiply by 100 for readability)
        return {
            'rouge1': rouge_scores['rouge1'] * 100,
            'rouge2': rouge_scores['rouge2'] * 100,
            'rougeL': rouge_scores['rougeL'] * 100,
            'rougeLsum': rouge_scores['rougeLsum'] * 100,
        }


class LongContextTrainer(Seq2SeqTrainer):
    """
    Custom trainer for long-context models with enhanced logging.
    
    Extends Seq2SeqTrainer to log batch statistics including:
    - Actual input lengths (non-padding tokens)
    - Memory usage
    - Training progress
    """
    
    def __init__(self, *args, log_batch_lengths: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_batch_lengths = log_batch_lengths
        self._step_input_lengths = []
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Override to log input statistics."""
        # Log input lengths
        if self.log_batch_lengths and "attention_mask" in inputs:
            attention_mask = inputs["attention_mask"]
            actual_lengths = attention_mask.sum(dim=1)
            
            # Store for aggregated logging
            self._step_input_lengths.extend(actual_lengths.tolist())
        
        # Call parent
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
    
    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        """Override to add batch length statistics to logs."""
        # Add aggregated input length stats
        if self._step_input_lengths and self.log_batch_lengths:
            lengths = self._step_input_lengths
            logs["input_length_max"] = max(lengths)
            logs["input_length_min"] = min(lengths)
            logs["input_length_mean"] = sum(lengths) / len(lengths)
            self._step_input_lengths = []  # Reset
        
        super().log(logs, start_time)


class LEDDataCollator(DataCollatorForSeq2Seq):
    """
    Custom data collator for LED/PRIMERA that sets global attention.
    
    LED and PRIMERA require global attention on certain tokens (typically
    the first token and document separator tokens) for long-context processing.
    
    Attributes:
        log_batch_stats: Whether to log batch statistics
        _batch_count: Internal counter for logging frequency
    """
    
    def __init__(self, *args, log_batch_stats: bool = True, log_frequency: int = 100, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_batch_stats = log_batch_stats
        self.log_frequency = log_frequency
        self._batch_count = 0
    
    def __call__(self, features, return_tensors=None):
        # Call parent collator
        batch = super().__call__(features, return_tensors=return_tensors)
        
        if "input_ids" in batch:
            input_ids = batch["input_ids"]
            
            # Create global attention mask
            # 1 for: first token (BOS), 0 elsewhere
            # For PRIMERA, we could also set global attention on <doc-sep> tokens
            global_attention_mask = torch.zeros_like(input_ids)
            global_attention_mask[:, 0] = 1  # BOS token gets global attention
            batch["global_attention_mask"] = global_attention_mask
            
            # Log batch statistics periodically
            self._batch_count += 1
            if self.log_batch_stats and self._batch_count % self.log_frequency == 0:
                self._log_batch_stats(batch)
        
        return batch
    
    def _log_batch_stats(self, batch: Dict[str, torch.Tensor]) -> None:
        """Log statistics about the current batch."""
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        labels = batch.get("labels")
        
        # Compute actual sequence lengths (non-padding)
        if attention_mask is not None:
            actual_lengths = attention_mask.sum(dim=1)
            max_actual = actual_lengths.max().item()
            min_actual = actual_lengths.min().item()
            mean_actual = actual_lengths.float().mean().item()
        else:
            max_actual = input_ids.shape[1]
            min_actual = max_actual
            mean_actual = max_actual
        
        # Log target lengths if available
        target_info = ""
        if labels is not None:
            # Count non-padding, non-ignored tokens
            valid_labels = (labels != -100) & (labels != self.tokenizer.pad_token_id)
            target_lengths = valid_labels.sum(dim=1)
            target_info = f", target_len: {target_lengths.float().mean().item():.0f}"
        
        logger.info(
            f"Batch {self._batch_count}: "
            f"batch_size={input_ids.shape[0]}, "
            f"padded_len={input_ids.shape[1]}, "
            f"actual_len: min={min_actual:.0f}, max={max_actual:.0f}, mean={mean_actual:.1f}"
            f"{target_info}"
        )


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save arguments
    args_dict = vars(args)
    with open(os.path.join(args.output_dir, "training_args.json"), "w") as f:
        json.dump(args_dict, f, indent=2)
    
    logger.info("=" * 60)
    logger.info("Long-Context Summarization Training")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Max input length: {args.max_input_length}")
    logger.info(f"Max target length: {args.max_target_length}")
    
    # Detect model type
    model_type = args.model_type
    if model_type == "auto":
        model_type = detect_model_type(args.model_name)
    logger.info(f"Detected model type: {model_type}")
    
    # Load tokenizer
    logger.info(f"\nLoading tokenizer: {args.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    
    # Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token")
    
    # Load model
    logger.info(f"\nLoading model: {args.model_name}")
    config = AutoConfig.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name,
        config=config,
    )
    
    # Configure for long context
    model = setup_model_for_long_context(model, model_type, args.max_input_length)
    
    # Enable gradient checkpointing if requested
    if args.gradient_checkpointing:
        logger.info("Enabling gradient checkpointing")
        model.gradient_checkpointing_enable()
    
    # Load datasets
    logger.info(f"\nLoading training data: {args.train_file}")
    if args.instruction_mode:
        logger.info(f"  Instruction mode: ENABLED (prompt_style={args.prompt_style})")
    
    # Common dataset arguments
    dataset_kwargs = dict(
        tokenizer=tokenizer,
        max_input_length=args.max_input_length,
        max_target_length=args.max_target_length,
        padding='max_length',
        instruction_mode=args.instruction_mode,
        instruction_template=args.instruction_template,
        prompt_style=args.prompt_style,
    )
    
    train_dataset = NewsSummLongContextDataset(
        data_path=args.train_file,
        **dataset_kwargs,
    )
    
    logger.info(f"Loading validation data: {args.val_file}")
    val_dataset = NewsSummLongContextDataset(
        data_path=args.val_file,
        **dataset_kwargs,
    )
    
    # Limit samples if requested (for debugging)
    if args.max_train_samples:
        train_dataset.data = train_dataset.data[:args.max_train_samples]
        logger.info(f"Limited training to {args.max_train_samples} samples")
    
    if args.max_eval_samples:
        val_dataset.data = val_dataset.data[:args.max_eval_samples]
        logger.info(f"Limited validation to {args.max_eval_samples} samples")
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Setup data collator with unified configuration
    collator_kwargs = dict(
        tokenizer=tokenizer,
        model=model,
        padding='longest',
        max_length=args.max_input_length,
        label_pad_token_id=-100,
    )
    
    if model_type in ["led", "primera"]:
        data_collator = LEDDataCollator(
            **collator_kwargs,
            log_batch_stats=True,
            log_frequency=args.logging_steps,
        )
        logger.info("Using LEDDataCollator with global attention mask")
    else:
        data_collator = DataCollatorForSeq2Seq(**collator_kwargs)
        logger.info("Using standard DataCollatorForSeq2Seq")
    
    # Setup compute metrics
    compute_metrics = RougeComputeMetrics(tokenizer, args.max_target_length)
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        
        # Training parameters
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        
        # Optimization
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps if args.warmup_ratio is None else 0,
        warmup_ratio=args.warmup_ratio or 0.0,
        lr_scheduler_type="linear",
        
        # Mixed precision
        fp16=args.fp16 and torch.cuda.is_available(),
        bf16=args.bf16 and torch.cuda.is_available(),
        
        # Evaluation
        eval_strategy="epoch" if args.eval_steps is None else "steps",
        eval_steps=args.eval_steps,
        predict_with_generate=True,
        generation_max_length=args.max_target_length,
        generation_num_beams=args.num_beams,
        
        # Logging
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to=["tensorboard"],
        
        # Saving
        save_strategy="epoch" if args.save_steps is None else "steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        
        # Other
        seed=args.seed,
        dataloader_num_workers=0,  # Avoid multiprocessing issues on Windows
        remove_unused_columns=False,  # Keep our extra columns
        label_names=["labels"],
    )
    
    # Setup callbacks
    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        )
    
    # Create trainer (use custom LongContextTrainer for enhanced logging)
    trainer = LongContextTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        log_batch_lengths=True,
    )
    
    # Train
    logger.info("\n" + "=" * 60)
    logger.info("Starting training...")
    logger.info("=" * 60)
    
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    # Save final model
    logger.info("\nSaving final model...")
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    
    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    
    # Final evaluation
    logger.info("\n" + "=" * 60)
    logger.info("Final Evaluation")
    logger.info("=" * 60)
    
    eval_results = trainer.evaluate()
    trainer.log_metrics("eval", eval_results)
    trainer.save_metrics("eval", eval_results)
    
    logger.info("\nFinal validation scores:")
    logger.info(f"  ROUGE-1: {eval_results.get('eval_rouge1', 0):.2f}")
    logger.info(f"  ROUGE-2: {eval_results.get('eval_rouge2', 0):.2f}")
    logger.info(f"  ROUGE-L: {eval_results.get('eval_rougeL', 0):.2f}")
    
    # Test evaluation if test file provided
    if args.test_file:
        logger.info(f"\nEvaluating on test set: {args.test_file}")
        test_dataset = NewsSummLongContextDataset(
            data_path=args.test_file,
            **dataset_kwargs,
        )
        
        test_results = trainer.evaluate(test_dataset, metric_key_prefix="test")
        trainer.log_metrics("test", test_results)
        trainer.save_metrics("test", test_results)
        
        logger.info("\nTest scores:")
        logger.info(f"  ROUGE-1: {test_results.get('test_rouge1', 0):.2f}")
        logger.info(f"  ROUGE-2: {test_results.get('test_rouge2', 0):.2f}")
        logger.info(f"  ROUGE-L: {test_results.get('test_rougeL', 0):.2f}")
    
    logger.info("\n" + "=" * 60)
    logger.info("Training complete!")
    logger.info(f"Model saved to: {args.output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
