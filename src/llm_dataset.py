#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Decoder-Only LLM Dataset for Multi-Document News Summarization

This module provides a PyTorch Dataset class designed for causal language models
(decoder-only transformers) like LLaMA, Mistral, Qwen, Falcon, etc.

Key Features:
- Builds instruction prompts with multi-document input
- Appends reference summary as generation target
- Masks prompt tokens so loss is computed only on summary tokens
- Follows HuggingFace SFT (Supervised Fine-Tuning) conventions
- Compatible with TRL's SFTTrainer

Format:
    <bos> <instruction prompt with documents> <summary> <eos>
    
    Labels:
    [-100, -100, ..., -100, summary_token_1, summary_token_2, ..., eos]
    (prompt tokens masked, only summary tokens contribute to loss)

Example Usage:
    >>> from transformers import AutoTokenizer
    >>> from src.llm_dataset import NewsSummLLMDataset
    >>> 
    >>> tokenizer = AutoTokenizer.from_pretrained('mistralai/Mistral-7B-v0.1')
    >>> dataset = NewsSummLLMDataset(
    ...     data_path='data/raw/newssumm/train.json',
    ...     tokenizer=tokenizer,
    ...     max_length=2048,
    ... )
    >>> 
    >>> sample = dataset[0]
    >>> print(sample['input_ids'].shape)  # torch.Size([2048])
    >>> print(sample['labels'].shape)     # torch.Size([2048])
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Callable, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

# HuggingFace imports
try:
    from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    raise ImportError("transformers package required. Install with: pip install transformers")

# Import our multi-document formatter
try:
    from .multidoc_formatter import (
        build_instruction_prompt,
        build_multidoc_input,
        SUMMARIZATION_PROMPTS,
    )
except ImportError:
    from multidoc_formatter import (
        build_instruction_prompt,
        build_multidoc_input,
        SUMMARIZATION_PROMPTS,
    )


# Default chat templates for different model families
CHAT_TEMPLATES = {
    'llama': {
        'system': "<s>[INST] <<SYS>>\n{system_message}\n<</SYS>>\n\n",
        'user': "{user_message} [/INST]",
        'assistant': " {assistant_message}</s>",
    },
    'mistral': {
        'system': "",
        'user': "<s>[INST] {user_message} [/INST]",
        'assistant': " {assistant_message}</s>",
    },
    'chatml': {  # Used by Qwen, Yi, etc.
        'system': "<|im_start|>system\n{system_message}<|im_end|>\n",
        'user': "<|im_start|>user\n{user_message}<|im_end|>\n",
        'assistant': "<|im_start|>assistant\n{assistant_message}<|im_end|>",
    },
    'alpaca': {
        'system': "",
        'user': "### Instruction:\n{user_message}\n\n### Response:\n",
        'assistant': "{assistant_message}",
    },
    'plain': {  # No special formatting
        'system': "",
        'user': "{user_message}\n\n",
        'assistant': "{assistant_message}",
    },
}


class NewsSummLLMDataset(Dataset):
    """
    PyTorch Dataset for decoder-only LLM fine-tuning on summarization.
    
    This dataset prepares data for causal language modeling where:
    - The full sequence is: prompt + summary
    - Labels mask the prompt portion (-100) so loss is only on summary tokens
    - Compatible with HuggingFace Trainer and TRL's SFTTrainer
    
    Attributes:
        data: List of cluster dictionaries
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
        prompt_style: Style of instruction prompt
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast, str],
        max_length: int = 2048,
        max_prompt_length: Optional[int] = None,
        doc_delimiter_template: str = "[DOC_{i}]",
        include_titles: bool = True,
        prompt_style: str = 'default',
        instruction_template: Optional[str] = None,
        chat_template: str = 'plain',
        system_message: Optional[str] = None,
        padding: str = 'max_length',
        truncation_side: str = 'left',
        return_tensors: bool = True,
        preprocessing_fn: Optional[Callable[[Dict], Dict]] = None,
        add_eos_token: bool = True,
        mask_prompt: bool = True,
    ):
        """
        Initialize the NewsSummLLMDataset.
        
        Args:
            data_path: Path to JSON or pickle file containing the dataset.
            tokenizer: HuggingFace tokenizer instance or model name string.
            max_length: Maximum total sequence length (prompt + summary).
            max_prompt_length: Maximum length for prompt portion. If None,
                              dynamically allocated based on max_length.
            doc_delimiter_template: Template for document delimiters.
            include_titles: Whether to include titles in formatted input.
            prompt_style: Preset prompt style ('default', 'concise', etc.).
            instruction_template: Custom instruction template (overrides prompt_style).
            chat_template: Chat format ('llama', 'mistral', 'chatml', 'alpaca', 'plain').
            system_message: Optional system message for chat templates.
            padding: Padding strategy ('max_length', 'longest', 'do_not_pad').
            truncation_side: Which side to truncate ('left' or 'right').
            return_tensors: Whether to return PyTorch tensors.
            preprocessing_fn: Optional function to preprocess each sample.
            add_eos_token: Whether to add EOS token at the end.
            mask_prompt: If True, mask prompt tokens in labels (-100).
                        If False, compute loss on entire sequence.
        """
        self.data_path = Path(data_path)
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length or int(max_length * 0.8)
        self.padding = padding
        self.truncation_side = truncation_side
        self.return_tensors = return_tensors
        self.preprocessing_fn = preprocessing_fn
        self.add_eos_token = add_eos_token
        self.mask_prompt = mask_prompt
        
        # Prompt configuration
        self.doc_delimiter_template = doc_delimiter_template
        self.include_titles = include_titles
        self.prompt_style = prompt_style
        self.chat_template = chat_template
        self.system_message = system_message
        
        # Get instruction template
        if instruction_template is not None:
            self.instruction_template = instruction_template
        elif prompt_style in SUMMARIZATION_PROMPTS:
            self.instruction_template = SUMMARIZATION_PROMPTS[prompt_style]
        else:
            self.instruction_template = SUMMARIZATION_PROMPTS['default']
        
        # Load tokenizer
        if isinstance(tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        else:
            self.tokenizer = tokenizer
        
        # Ensure tokenizer has necessary tokens
        self._setup_tokenizer()
        
        # Load data
        self.data = self._load_data()
    
    def _setup_tokenizer(self) -> None:
        """Configure tokenizer for LLM training."""
        # Set padding side (usually left for decoder-only models during inference)
        # But for training, right padding is more common
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Store original truncation side
        self._original_truncation_side = getattr(
            self.tokenizer, 'truncation_side', 'right'
        )
    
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
    
    def _build_prompt(self, documents: List[str], titles: Optional[List[str]]) -> str:
        """Build the instruction prompt for the documents."""
        # Build multi-document text with instruction
        prompt = build_instruction_prompt(
            documents=documents,
            titles=titles,
            tokenizer=None,  # Don't truncate here
            max_tokens=None,
            instruction_template=self.instruction_template,
            doc_delimiter_template=self.doc_delimiter_template,
            include_titles=self.include_titles,
        )
        return prompt
    
    def _apply_chat_template(
        self,
        prompt: str,
        summary: str,
    ) -> Tuple[str, str]:
        """
        Apply chat template formatting.
        
        Returns:
            Tuple of (formatted_prompt, formatted_response)
        """
        template = CHAT_TEMPLATES.get(self.chat_template, CHAT_TEMPLATES['plain'])
        
        # Build formatted prompt
        formatted_prompt = ""
        
        # Add system message if provided
        if self.system_message and template['system']:
            formatted_prompt += template['system'].format(
                system_message=self.system_message
            )
        
        # Add user message (the instruction + documents)
        formatted_prompt += template['user'].format(user_message=prompt)
        
        # Format response (the summary)
        formatted_response = template['assistant'].format(assistant_message=summary)
        
        return formatted_prompt, formatted_response
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single sample prepared for causal LM training.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing:
            - input_ids: Full sequence (prompt + summary)
            - attention_mask: Attention mask
            - labels: Same as input_ids but prompt tokens masked to -100
        """
        sample = self.data[idx]
        
        # Apply preprocessing if provided
        if self.preprocessing_fn is not None:
            sample = self.preprocessing_fn(sample)
        
        # Extract data
        documents = sample['documents']
        titles = sample.get('titles', None)
        reference_summary = sample['reference_summary']
        
        # Build instruction prompt
        prompt = self._build_prompt(documents, titles)
        
        # Apply chat template if specified
        if self.chat_template != 'plain':
            prompt, response = self._apply_chat_template(prompt, reference_summary)
        else:
            response = reference_summary
        
        # Tokenize prompt (to get prompt length for masking)
        prompt_encoding = self.tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_prompt_length,
        )
        prompt_length = len(prompt_encoding['input_ids'])
        
        # Tokenize full sequence (prompt + response)
        full_text = prompt + response
        if self.add_eos_token and not full_text.endswith(self.tokenizer.eos_token):
            full_text += self.tokenizer.eos_token
        
        # Tokenize with proper padding
        encoding = self.tokenizer(
            full_text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding=self.padding if self.padding != 'do_not_pad' else False,
            truncation=True,
            return_tensors='pt' if self.return_tensors else None,
        )
        
        # Create labels
        if self.return_tensors:
            input_ids = encoding['input_ids'].squeeze(0)
            attention_mask = encoding['attention_mask'].squeeze(0)
            
            # Create labels (copy of input_ids)
            labels = input_ids.clone()
            
            if self.mask_prompt:
                # Mask prompt tokens (set to -100)
                # Account for potential truncation
                actual_prompt_length = min(prompt_length, len(labels))
                labels[:actual_prompt_length] = -100
            
            # Also mask padding tokens
            labels[attention_mask == 0] = -100
            
            result = {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels,
            }
        else:
            input_ids = encoding['input_ids']
            attention_mask = encoding['attention_mask']
            
            # Create labels
            labels = input_ids.copy()
            
            if self.mask_prompt:
                actual_prompt_length = min(prompt_length, len(labels))
                labels[:actual_prompt_length] = [-100] * actual_prompt_length
            
            # Mask padding
            labels = [
                label if mask == 1 else -100
                for label, mask in zip(labels, attention_mask)
            ]
            
            result = {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels,
            }
        
        return result
    
    def get_raw_sample(self, idx: int) -> Dict[str, Any]:
        """
        Get a raw sample with prompt and response text.
        
        Useful for inspection and debugging.
        """
        sample = self.data[idx]
        documents = sample['documents']
        titles = sample.get('titles', None)
        reference_summary = sample['reference_summary']
        
        prompt = self._build_prompt(documents, titles)
        
        if self.chat_template != 'plain':
            prompt, response = self._apply_chat_template(prompt, reference_summary)
        else:
            response = reference_summary
        
        return {
            'prompt': prompt,
            'response': response,
            'full_text': prompt + response,
            'num_documents': len(documents),
            'cluster_id': sample.get('cluster_id', None),
        }
    
    def get_tokenized_lengths(self, idx: int) -> Dict[str, int]:
        """Get tokenized lengths for a sample (for analysis)."""
        raw = self.get_raw_sample(idx)
        
        prompt_tokens = len(self.tokenizer.encode(raw['prompt']))
        response_tokens = len(self.tokenizer.encode(raw['response']))
        full_tokens = len(self.tokenizer.encode(raw['full_text']))
        
        return {
            'prompt_tokens': prompt_tokens,
            'response_tokens': response_tokens,
            'full_tokens': full_tokens,
        }


class LLMDataCollator:
    """
    Data collator for LLM fine-tuning.
    
    Handles dynamic padding and ensures proper label masking.
    """
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        padding: str = 'longest',
        max_length: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.padding = padding
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate a batch of features."""
        # Separate labels from features (they need special handling)
        labels = [f.pop('labels') for f in features]
        
        # Pad input_ids and attention_mask
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors='pt',
        )
        
        # Handle labels padding
        max_label_length = max(len(l) for l in labels)
        if self.pad_to_multiple_of:
            max_label_length = (
                (max_label_length + self.pad_to_multiple_of - 1)
                // self.pad_to_multiple_of * self.pad_to_multiple_of
            )
        
        padded_labels = []
        for label in labels:
            if isinstance(label, torch.Tensor):
                label = label.tolist()
            # Pad with -100 (ignored in loss)
            padding_length = max_label_length - len(label)
            padded_label = label + [-100] * padding_length
            padded_labels.append(padded_label)
        
        batch['labels'] = torch.tensor(padded_labels, dtype=torch.long)
        
        # Restore labels in features for next iteration
        for f, l in zip(features, labels):
            f['labels'] = l
        
        return batch


def create_llm_dataloader(
    data_path: Union[str, Path],
    tokenizer: Union[PreTrainedTokenizer, str],
    batch_size: int = 4,
    max_length: int = 2048,
    shuffle: bool = True,
    num_workers: int = 0,
    **dataset_kwargs,
) -> DataLoader:
    """
    Create a DataLoader for LLM fine-tuning.
    
    Args:
        data_path: Path to data file
        tokenizer: Tokenizer instance or model name
        batch_size: Batch size
        max_length: Maximum sequence length
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        **dataset_kwargs: Additional arguments for NewsSummLLMDataset
        
    Returns:
        DataLoader instance
    """
    dataset = NewsSummLLMDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_length=max_length,
        **dataset_kwargs,
    )
    
    collator = LLMDataCollator(
        tokenizer=dataset.tokenizer,
        padding='longest',
        max_length=max_length,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
    )


# =============================================================================
# TRL-Compatible Dataset Format
# =============================================================================

def prepare_sft_dataset(
    data_path: Union[str, Path],
    prompt_style: str = 'default',
    include_titles: bool = True,
) -> List[Dict[str, str]]:
    """
    Prepare dataset in TRL SFTTrainer format.
    
    Returns a list of dictionaries with 'prompt' and 'completion' keys,
    compatible with TRL's SFTTrainer.
    
    Args:
        data_path: Path to JSON data file
        prompt_style: Instruction prompt style
        include_titles: Whether to include document titles
        
    Returns:
        List of {'prompt': ..., 'completion': ...} dictionaries
    """
    data_path = Path(data_path)
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Get instruction template
    template = SUMMARIZATION_PROMPTS.get(prompt_style, SUMMARIZATION_PROMPTS['default'])
    
    sft_data = []
    for sample in data:
        documents = sample['documents']
        titles = sample.get('titles', None)
        reference_summary = sample['reference_summary']
        
        # Build prompt
        prompt = build_instruction_prompt(
            documents=documents,
            titles=titles if include_titles else None,
            instruction_template=template,
        )
        
        sft_data.append({
            'prompt': prompt,
            'completion': reference_summary,
        })
    
    return sft_data


def save_sft_dataset(
    data_path: Union[str, Path],
    output_path: Union[str, Path],
    prompt_style: str = 'default',
    include_titles: bool = True,
) -> None:
    """
    Convert NewsSumm data to TRL SFTTrainer format and save.
    
    Args:
        data_path: Input JSON file path
        output_path: Output JSON file path
        prompt_style: Instruction prompt style
        include_titles: Whether to include titles
    """
    sft_data = prepare_sft_dataset(data_path, prompt_style, include_titles)
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(sft_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(sft_data)} samples to {output_path}")


# =============================================================================
# Example Usage and Testing
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("LLM Dataset Demo")
    print("=" * 60)
    
    # Test with a mock tokenizer if available
    if HAS_TRANSFORMERS:
        try:
            # Try loading a small tokenizer for testing
            print("\nLoading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained('gpt2')
            tokenizer.pad_token = tokenizer.eos_token
            
            # Check if data exists
            data_path = Path(__file__).parent.parent / 'data' / 'raw' / 'newssumm' / 'train.json'
            
            if data_path.exists():
                print(f"\nLoading dataset from: {data_path}")
                
                dataset = NewsSummLLMDataset(
                    data_path=data_path,
                    tokenizer=tokenizer,
                    max_length=512,
                    prompt_style='default',
                    chat_template='plain',
                )
                
                print(f"Dataset size: {len(dataset)} samples")
                
                # Get a sample
                sample = dataset[0]
                print(f"\nSample 0:")
                print(f"  input_ids shape: {sample['input_ids'].shape}")
                print(f"  attention_mask shape: {sample['attention_mask'].shape}")
                print(f"  labels shape: {sample['labels'].shape}")
                
                # Count masked vs unmasked labels
                labels = sample['labels']
                masked = (labels == -100).sum().item()
                unmasked = (labels != -100).sum().item()
                print(f"  Masked tokens (prompt): {masked}")
                print(f"  Unmasked tokens (summary): {unmasked}")
                
                # Get raw sample
                raw = dataset.get_raw_sample(0)
                print(f"\nRaw sample 0:")
                print(f"  Prompt length: {len(raw['prompt'])} chars")
                print(f"  Response length: {len(raw['response'])} chars")
                print(f"  Num documents: {raw['num_documents']}")
                
                # Test DataLoader
                print("\n--- Testing DataLoader ---")
                dataloader = create_llm_dataloader(
                    data_path=data_path,
                    tokenizer=tokenizer,
                    batch_size=2,
                    max_length=512,
                    shuffle=False,
                )
                
                batch = next(iter(dataloader))
                print(f"Batch input_ids shape: {batch['input_ids'].shape}")
                print(f"Batch labels shape: {batch['labels'].shape}")
                
            else:
                print(f"\nData file not found: {data_path}")
                print("Run preprocessing first to create the data files.")
                
        except Exception as e:
            print(f"Error during testing: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\n[transformers not installed - skipping demo]")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
