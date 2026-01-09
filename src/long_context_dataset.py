#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Long-Context Dataset for Multi-Document News Summarization

This module provides a PyTorch Dataset class that:
- Loads train/val/test JSON files from Phase 1
- Builds multi-document inputs using the MultiDocFormatter
- Tokenizes inputs and reference summaries using HuggingFace tokenizers
- Returns input_ids, attention_mask, and labels for training

Designed for long-context transformer models like PRIMERA, LED, LongT5, etc.

Example Usage:
    >>> from transformers import AutoTokenizer
    >>> from src.long_context_dataset import NewsSummLongContextDataset
    >>> 
    >>> tokenizer = AutoTokenizer.from_pretrained('allenai/led-base-16384')
    >>> dataset = NewsSummLongContextDataset(
    ...     data_path='data/raw/newssumm/train.json',
    ...     tokenizer=tokenizer,
    ...     max_input_length=4096,
    ...     max_target_length=512
    ... )
    >>> 
    >>> sample = dataset[0]
    >>> print(sample['input_ids'].shape)  # torch.Size([4096])
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Callable

import torch
from torch.utils.data import Dataset, DataLoader

# HuggingFace imports
try:
    from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    raise ImportError("transformers package required. Install with: pip install transformers")

# Import our multi-document formatter (handle both package and standalone usage)
try:
    from .multidoc_formatter import (
        build_multidoc_input,
        build_instruction_prompt,
        MultiDocFormatter,
        FormatterConfig,
        get_primera_formatter,
        get_led_formatter,
        get_llm_formatter,
        SUMMARIZATION_PROMPTS,
    )
except ImportError:
    from multidoc_formatter import (
        build_multidoc_input,
        build_instruction_prompt,
        MultiDocFormatter,
        FormatterConfig,
        get_primera_formatter,
        get_led_formatter,
        get_llm_formatter,
        SUMMARIZATION_PROMPTS,
    )


class NewsSummLongContextDataset(Dataset):
    """
    PyTorch Dataset for long-context multi-document summarization.
    
    This dataset class loads preprocessed NewsSumm data and prepares it
    for training transformer models by:
    1. Building multi-document inputs with configurable formatting
    2. Tokenizing inputs and targets with proper padding/truncation
    3. Returning tensors ready for model training
    
    Attributes:
        data: List of cluster dictionaries
        tokenizer: HuggingFace tokenizer
        max_input_length: Maximum input sequence length
        max_target_length: Maximum target sequence length
        formatter: MultiDocFormatter instance
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, str],
        max_input_length: int = 4096,
        max_target_length: int = 512,
        doc_delimiter_template: str = "[DOC_{i}]",
        include_titles: bool = True,
        truncation_strategy: str = 'drop_last',
        padding: str = 'max_length',
        return_tensors: bool = True,
        formatter: Optional[MultiDocFormatter] = None,
        preprocessing_fn: Optional[Callable[[Dict], Dict]] = None,
        instruction_mode: bool = False,
        instruction_template: Optional[str] = None,
        prompt_style: str = 'default',
    ):
        """
        Initialize the NewsSummLongContextDataset.
        
        Args:
            data_path: Path to JSON or pickle file containing the dataset.
            tokenizer: HuggingFace tokenizer instance or model name string.
            max_input_length: Maximum number of tokens for input (default: 4096).
            max_target_length: Maximum number of tokens for target (default: 512).
            doc_delimiter_template: Template for document delimiters.
            include_titles: Whether to include titles in formatted input.
            truncation_strategy: How to handle long inputs ('drop_last', 
                               'truncate_last', 'proportional').
            padding: Padding strategy ('max_length', 'longest', 'do_not_pad').
            return_tensors: Whether to return PyTorch tensors (default: True).
            formatter: Optional pre-configured MultiDocFormatter. If provided,
                      overrides doc_delimiter_template, include_titles, etc.
            preprocessing_fn: Optional function to preprocess each sample
                            before formatting. Receives and returns a dict.
            instruction_mode: If True, wrap inputs with instruction prompt
                            (for instruction-tuned models like Flan-T5).
            instruction_template: Custom instruction template (uses {multi_doc_text}).
                                If None, uses the default or prompt_style template.
            prompt_style: Preset prompt style ('default', 'concise', 'detailed', 
                         'bullet_points', 'headline'). Only used if instruction_template is None.
        """
        self.data_path = Path(data_path)
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.padding = padding
        self.return_tensors = return_tensors
        self.preprocessing_fn = preprocessing_fn
        self.instruction_mode = instruction_mode
        self.instruction_template = instruction_template
        self.prompt_style = prompt_style
        self.doc_delimiter_template = doc_delimiter_template
        self.include_titles = include_titles
        self.truncation_strategy = truncation_strategy
        
        # Load tokenizer if string provided
        if isinstance(tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        else:
            self.tokenizer = tokenizer
        
        # Setup formatter (used for non-instruction mode)
        if formatter is not None:
            self.formatter = formatter
        else:
            config = FormatterConfig(
                doc_delimiter_template=doc_delimiter_template,
                include_titles=include_titles,
                truncation_strategy=truncation_strategy,
            )
            self.formatter = MultiDocFormatter(
                tokenizer=self.tokenizer,
                max_tokens=max_input_length,
                config=config,
            )
        
        # Get instruction template if using instruction mode
        if self.instruction_mode and self.instruction_template is None:
            if prompt_style in SUMMARIZATION_PROMPTS:
                self.instruction_template = SUMMARIZATION_PROMPTS[prompt_style]
            else:
                self.instruction_template = SUMMARIZATION_PROMPTS['default']
        
        # Load data
        self.data = self._load_data()
        
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load data from JSON or pickle file."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        suffix = self.data_path.suffix.lower()
        
        if suffix == '.json':
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif suffix == '.pkl':
            with open(self.data_path, 'rb') as f:
                data = pickle.load(f)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
        
        return data
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing:
            - input_ids: Tokenized input tensor
            - attention_mask: Attention mask tensor
            - labels: Tokenized target tensor (with padding tokens set to -100)
            - cluster_id: Original cluster identifier
            - num_documents: Number of documents in the cluster
        """
        sample = self.data[idx]
        
        # Apply preprocessing if provided
        if self.preprocessing_fn is not None:
            sample = self.preprocessing_fn(sample)
        
        # Extract data
        documents = sample['documents']
        titles = sample.get('titles', None)
        reference_summary = sample['reference_summary']
        cluster_id = sample['cluster_id']
        
        # Build input text (instruction mode or standard)
        if self.instruction_mode:
            # Use instruction prompt wrapper
            input_text = build_instruction_prompt(
                documents=documents,
                titles=titles,
                tokenizer=None,  # Don't truncate here, let tokenizer handle it
                max_tokens=None,
                instruction_template=self.instruction_template,
                doc_delimiter_template=self.doc_delimiter_template,
                include_titles=self.include_titles,
                truncation_strategy=self.truncation_strategy,
            )
        else:
            # Standard multi-document formatting
            input_text = self.formatter.format(documents, titles)
        
        # Tokenize input
        input_encoding = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            padding=self.padding,
            truncation=True,
            return_tensors='pt' if self.return_tensors else None,
        )
        
        # Tokenize target
        target_encoding = self.tokenizer(
            reference_summary,
            max_length=self.max_target_length,
            padding=self.padding,
            truncation=True,
            return_tensors='pt' if self.return_tensors else None,
        )
        
        # Prepare labels (replace padding token id with -100 for loss masking)
        if self.return_tensors:
            labels = target_encoding['input_ids'].clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
            
            result = {
                'input_ids': input_encoding['input_ids'].squeeze(0),
                'attention_mask': input_encoding['attention_mask'].squeeze(0),
                'labels': labels.squeeze(0),
            }
        else:
            labels = [
                token_id if token_id != self.tokenizer.pad_token_id else -100
                for token_id in target_encoding['input_ids']
            ]
            
            result = {
                'input_ids': input_encoding['input_ids'],
                'attention_mask': input_encoding['attention_mask'],
                'labels': labels,
            }
        
        return result
    
    def get_raw_sample(self, idx: int) -> Dict[str, Any]:
        """
        Get a raw sample without tokenization.
        
        Useful for inspection and debugging.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary with raw text data
        """
        sample = self.data[idx]
        documents = sample['documents']
        titles = sample.get('titles', None)
        
        input_text = self.formatter.format(documents, titles)
        
        return {
            'cluster_id': sample['cluster_id'],
            'input_text': input_text,
            'reference_summary': sample['reference_summary'],
            'num_documents': len(documents),
            'documents': documents,
            'titles': titles,
            'metadata': sample.get('metadata', {}),
        }


class NewsSummLongContextCollator:
    """
    Custom collator for batching NewsSummLongContextDataset samples.
    
    Handles dynamic padding and creates proper batch tensors.
    """
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        padding: str = 'longest',
        max_input_length: Optional[int] = None,
        max_target_length: Optional[int] = None,
    ):
        """
        Initialize the collator.
        
        Args:
            tokenizer: HuggingFace tokenizer
            padding: Padding strategy ('longest', 'max_length')
            max_input_length: Maximum input length for padding
            max_target_length: Maximum target length for padding
        """
        self.tokenizer = tokenizer
        self.padding = padding
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of samples.
        
        Args:
            batch: List of samples from the dataset
            
        Returns:
            Batched tensors with proper padding
        """
        # Extract tensors
        input_ids = [sample['input_ids'] for sample in batch]
        attention_masks = [sample['attention_mask'] for sample in batch]
        labels = [sample['labels'] for sample in batch]
        
        # Pad sequences
        if self.padding == 'longest':
            # Pad to longest in batch
            max_input_len = max(ids.size(0) for ids in input_ids)
            max_target_len = max(lbl.size(0) for lbl in labels)
        else:
            # Pad to max length
            max_input_len = self.max_input_length or max(ids.size(0) for ids in input_ids)
            max_target_len = self.max_target_length or max(lbl.size(0) for lbl in labels)
        
        # Pad input_ids and attention_mask
        padded_input_ids = []
        padded_attention_masks = []
        for ids, mask in zip(input_ids, attention_masks):
            pad_len = max_input_len - ids.size(0)
            if pad_len > 0:
                ids = torch.cat([ids, torch.full((pad_len,), self.tokenizer.pad_token_id)])
                mask = torch.cat([mask, torch.zeros(pad_len, dtype=mask.dtype)])
            padded_input_ids.append(ids)
            padded_attention_masks.append(mask)
        
        # Pad labels
        padded_labels = []
        for lbl in labels:
            pad_len = max_target_len - lbl.size(0)
            if pad_len > 0:
                lbl = torch.cat([lbl, torch.full((pad_len,), -100)])
            padded_labels.append(lbl)
        
        return {
            'input_ids': torch.stack(padded_input_ids),
            'attention_mask': torch.stack(padded_attention_masks),
            'labels': torch.stack(padded_labels),
            'cluster_ids': [sample['cluster_id'] for sample in batch],
            'num_documents': [sample['num_documents'] for sample in batch],
        }


def load_newssumm_long_context(
    data_dir: Union[str, Path],
    split: str,
    tokenizer: Union[PreTrainedTokenizer, str],
    max_input_length: int = 4096,
    max_target_length: int = 512,
    model_type: str = 'default',
    use_pickle: bool = False,
    **kwargs
) -> NewsSummLongContextDataset:
    """
    Convenience function to load a NewsSumm dataset split with long-context support.
    
    Args:
        data_dir: Base data directory
        split: Dataset split ('train', 'validation', 'test')
        tokenizer: HuggingFace tokenizer or model name
        max_input_length: Maximum input tokens
        max_target_length: Maximum target tokens
        model_type: Model type for formatter presets 
                   ('default', 'primera', 'led', 'llm')
        use_pickle: Whether to use pickle files
        **kwargs: Additional arguments for NewsSummLongContextDataset
        
    Returns:
        Configured NewsSummLongContextDataset
    """
    data_dir = Path(data_dir)
    
    # Determine file path
    if use_pickle:
        file_path = data_dir / 'processed' / f'{split}.pkl'
    else:
        file_path = data_dir / 'raw' / 'newssumm' / f'{split}.json'
    
    # Load tokenizer if string
    if isinstance(tokenizer, str):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    
    # Get formatter based on model type
    formatter = None
    if model_type == 'primera':
        formatter = get_primera_formatter(tokenizer, max_input_length)
    elif model_type == 'led':
        formatter = get_led_formatter(tokenizer, max_input_length)
    elif model_type == 'llm':
        formatter = get_llm_formatter(tokenizer, max_input_length)
    
    return NewsSummLongContextDataset(
        data_path=file_path,
        tokenizer=tokenizer,
        max_input_length=max_input_length,
        max_target_length=max_target_length,
        formatter=formatter,
        **kwargs
    )


def create_long_context_dataloader(
    dataset: NewsSummLongContextDataset,
    batch_size: int = 2,
    shuffle: bool = True,
    num_workers: int = 0,
    padding: str = 'longest',
    **kwargs
) -> DataLoader:
    """
    Create a DataLoader for the long-context dataset.
    
    Args:
        dataset: NewsSummLongContextDataset instance
        batch_size: Batch size (default: 2 for long sequences)
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        padding: Padding strategy for collator
        **kwargs: Additional DataLoader arguments
        
    Returns:
        Configured DataLoader
    """
    collator = NewsSummLongContextCollator(
        tokenizer=dataset.tokenizer,
        padding=padding,
        max_input_length=dataset.max_input_length,
        max_target_length=dataset.max_target_length,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        **kwargs
    )


# =============================================================================
# Model-Specific Dataset Classes
# =============================================================================

class PRIMERADataset(NewsSummLongContextDataset):
    """Dataset configured for PRIMERA model."""
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: Union[PreTrainedTokenizer, str] = 'allenai/PRIMERA',
        max_input_length: int = 4096,
        max_target_length: int = 512,
        **kwargs
    ):
        if isinstance(tokenizer, str):
            tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        
        formatter = get_primera_formatter(tokenizer, max_input_length)
        
        super().__init__(
            data_path=data_path,
            tokenizer=tokenizer,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
            formatter=formatter,
            **kwargs
        )


class LEDDataset(NewsSummLongContextDataset):
    """Dataset configured for LED (Longformer Encoder-Decoder) model."""
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: Union[PreTrainedTokenizer, str] = 'allenai/led-base-16384',
        max_input_length: int = 16384,
        max_target_length: int = 512,
        **kwargs
    ):
        if isinstance(tokenizer, str):
            tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        
        formatter = get_led_formatter(tokenizer, max_input_length)
        
        super().__init__(
            data_path=data_path,
            tokenizer=tokenizer,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
            formatter=formatter,
            **kwargs
        )


class LLMSummarizationDataset(NewsSummLongContextDataset):
    """Dataset configured for LLM-based summarization with instruction format."""
    
    INSTRUCTION_TEMPLATE = (
        "Below are multiple news articles about the same topic. "
        "Please write a comprehensive summary that captures the key information "
        "from all articles.\n\n{documents}\n\nSummary:"
    )
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: Union[PreTrainedTokenizer, str],
        max_input_length: int = 4096,
        max_target_length: int = 512,
        instruction_template: Optional[str] = None,
        **kwargs
    ):
        if isinstance(tokenizer, str):
            tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        
        self.instruction_template = instruction_template or self.INSTRUCTION_TEMPLATE
        
        formatter = get_llm_formatter(tokenizer, max_input_length)
        
        super().__init__(
            data_path=data_path,
            tokenizer=tokenizer,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
            formatter=formatter,
            **kwargs
        )
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get sample with instruction formatting."""
        sample = self.data[idx]
        
        # Apply preprocessing if provided
        if self.preprocessing_fn is not None:
            sample = self.preprocessing_fn(sample)
        
        documents = sample['documents']
        titles = sample.get('titles', None)
        reference_summary = sample['reference_summary']
        cluster_id = sample['cluster_id']
        
        # Build multi-document input
        formatted_docs = self.formatter.format(documents, titles)
        
        # Wrap in instruction template
        input_text = self.instruction_template.format(documents=formatted_docs)
        
        # Tokenize
        input_encoding = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            padding=self.padding,
            truncation=True,
            return_tensors='pt' if self.return_tensors else None,
        )
        
        target_encoding = self.tokenizer(
            reference_summary,
            max_length=self.max_target_length,
            padding=self.padding,
            truncation=True,
            return_tensors='pt' if self.return_tensors else None,
        )
        
        if self.return_tensors:
            labels = target_encoding['input_ids'].clone()
            labels[labels == self.tokenizer.pad_token_id] = -100
            
            return {
                'input_ids': input_encoding['input_ids'].squeeze(0),
                'attention_mask': input_encoding['attention_mask'].squeeze(0),
                'labels': labels.squeeze(0),
                'cluster_id': cluster_id,
                'num_documents': len(documents),
            }
        else:
            labels = [
                token_id if token_id != self.tokenizer.pad_token_id else -100
                for token_id in target_encoding['input_ids']
            ]
            
            return {
                'input_ids': input_encoding['input_ids'],
                'attention_mask': input_encoding['attention_mask'],
                'labels': labels,
                'cluster_id': cluster_id,
                'num_documents': len(documents),
            }


# =============================================================================
# Example Usage and Testing
# =============================================================================

if __name__ == '__main__':
    import os
    
    print("=" * 60)
    print("Long-Context Dataset Demo")
    print("=" * 60)
    
    # Define paths
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / 'data'
    train_json = data_dir / 'raw' / 'newssumm' / 'train.json'
    
    if train_json.exists():
        print(f"\nLoading dataset from: {train_json}")
        
        # Load tokenizer
        print("\nLoading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('facebook/bart-base')
        
        # Create dataset
        print("\nCreating dataset...")
        dataset = NewsSummLongContextDataset(
            data_path=train_json,
            tokenizer=tokenizer,
            max_input_length=1024,
            max_target_length=256,
            padding='max_length',
        )
        
        print(f"Dataset size: {len(dataset)} samples")
        
        # Get a sample
        print("\n--- Sample 0 ---")
        sample = dataset[0]
        print(f"  input_ids shape: {sample['input_ids'].shape}")
        print(f"  attention_mask shape: {sample['attention_mask'].shape}")
        print(f"  labels shape: {sample['labels'].shape}")
        print(f"  cluster_id: {sample['cluster_id']}")
        print(f"  num_documents: {sample['num_documents']}")
        
        # Get raw sample for inspection
        print("\n--- Raw Sample 0 ---")
        raw = dataset.get_raw_sample(0)
        print(f"  Input text (first 200 chars): {raw['input_text'][:200]}...")
        print(f"  Reference summary (first 100 chars): {raw['reference_summary'][:100]}...")
        
        # Create DataLoader
        print("\n--- DataLoader Test ---")
        dataloader = create_long_context_dataloader(
            dataset,
            batch_size=2,
            shuffle=False,
            padding='longest',
        )
        
        batch = next(iter(dataloader))
        print(f"  Batch input_ids shape: {batch['input_ids'].shape}")
        print(f"  Batch attention_mask shape: {batch['attention_mask'].shape}")
        print(f"  Batch labels shape: {batch['labels'].shape}")
        
        # Test convenience function
        print("\n--- Convenience Function Test ---")
        dataset2 = load_newssumm_long_context(
            data_dir=data_dir,
            split='train',
            tokenizer=tokenizer,
            max_input_length=1024,
            max_target_length=256,
            model_type='default',
        )
        print(f"  Loaded {len(dataset2)} samples via convenience function")
        
    else:
        print(f"\nDataset not found at: {train_json}")
        print("Please run preprocess_newssumm.py first to create the dataset.")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
