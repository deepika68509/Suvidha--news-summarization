#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NewsSumm Dataset Loader Module

This module provides a PyTorch Dataset class for loading and processing
the NewsSumm dataset for multi-document summarization.

Features:
- Load JSON split files (train, validation, test)
- Return one cluster per sample
- Support batching for transformer models
- Customizable document separator
- Optional document truncation
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Callable

import torch
from torch.utils.data import Dataset, DataLoader

# Try to import transformers
try:
    from transformers import PreTrainedTokenizer, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class NewsSummDataset(Dataset):
    """
    PyTorch Dataset for NewsSumm multi-document summarization.
    
    Each sample returns:
    - cluster_id: Unique identifier for the cluster
    - documents: List of document texts
    - titles: List of document titles
    - metadata: Dictionary with source, date, author info
    - reference_summary: Human-written summary
    - input_text: Concatenated documents (for seq2seq models)
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: Optional['PreTrainedTokenizer'] = None,
        max_input_length: Optional[int] = None,
        max_output_length: Optional[int] = None,
        document_separator: str = " <doc-sep> ",
        include_titles: bool = True,
        title_prefix: str = "Title: ",
        return_tensors: bool = False,
    ):
        """
        Initialize the NewsSumm Dataset.
        
        Args:
            data_path: Path to JSON or pickle file containing the dataset
            tokenizer: HuggingFace tokenizer for encoding text
            max_input_length: Maximum input sequence length (tokens)
            max_output_length: Maximum output sequence length (tokens)
            document_separator: Separator between concatenated documents
            include_titles: Whether to include titles in input text
            title_prefix: Prefix to add before titles
            return_tensors: Whether to return PyTorch tensors
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.document_separator = document_separator
        self.include_titles = include_titles
        self.title_prefix = title_prefix
        self.return_tensors = return_tensors
        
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
        """Return the number of clusters in the dataset."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single cluster sample.
        
        Args:
            idx: Index of the cluster
            
        Returns:
            Dictionary containing cluster data and processed inputs
        """
        cluster = self.data[idx]
        
        # Build input text from documents
        input_text = self._build_input_text(
            documents=cluster['documents'],
            titles=cluster.get('titles', [])
        )
        
        # Prepare output
        sample = {
            'cluster_id': cluster['cluster_id'],
            'documents': cluster['documents'],
            'titles': cluster.get('titles', []),
            'metadata': cluster.get('metadata', {}),
            'reference_summary': cluster['reference_summary'],
            'input_text': input_text,
            'num_documents': len(cluster['documents']),
        }
        
        # Tokenize if tokenizer is provided
        if self.tokenizer is not None:
            sample.update(self._tokenize(input_text, cluster['reference_summary']))
        
        return sample
    
    def _build_input_text(
        self,
        documents: List[str],
        titles: List[str]
    ) -> str:
        """
        Build input text by concatenating documents.
        
        Args:
            documents: List of document texts
            titles: List of document titles
            
        Returns:
            Concatenated input text
        """
        parts = []
        
        for i, doc in enumerate(documents):
            doc_text = ""
            
            # Add title if available and enabled
            if self.include_titles and titles and i < len(titles) and titles[i]:
                doc_text = f"{self.title_prefix}{titles[i]}\n"
            
            doc_text += doc
            parts.append(doc_text)
        
        return self.document_separator.join(parts)
    
    def _tokenize(
        self,
        input_text: str,
        target_text: str
    ) -> Dict[str, Any]:
        """
        Tokenize input and target texts.
        
        Args:
            input_text: Input text to tokenize
            target_text: Target summary to tokenize
            
        Returns:
            Dictionary with tokenized inputs
        """
        # Tokenize input
        input_encoding = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            truncation=self.max_input_length is not None,
            padding=False,
            return_tensors='pt' if self.return_tensors else None,
        )
        
        # Tokenize target
        target_encoding = self.tokenizer(
            target_text,
            max_length=self.max_output_length,
            truncation=self.max_output_length is not None,
            padding=False,
            return_tensors='pt' if self.return_tensors else None,
        )
        
        result = {
            'input_ids': input_encoding['input_ids'],
            'attention_mask': input_encoding['attention_mask'],
            'labels': target_encoding['input_ids'],
        }
        
        # Flatten if returning tensors (remove batch dimension)
        if self.return_tensors:
            result = {k: v.squeeze(0) for k, v in result.items()}
        
        return result
    
    def get_cluster_by_id(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a cluster by its ID.
        
        Args:
            cluster_id: The cluster ID to search for
            
        Returns:
            Cluster data or None if not found
        """
        for cluster in self.data:
            if cluster['cluster_id'] == cluster_id:
                return cluster
        return None


class NewsSummCollator:
    """
    Custom collator for batching NewsSumm samples.
    
    This collator handles padding and creates proper batch tensors
    for transformer models.
    """
    
    def __init__(
        self,
        tokenizer: 'PreTrainedTokenizer',
        max_input_length: Optional[int] = None,
        max_output_length: Optional[int] = None,
        padding: str = 'longest',
        return_tensors: str = 'pt',
    ):
        """
        Initialize the collator.
        
        Args:
            tokenizer: HuggingFace tokenizer
            max_input_length: Maximum input sequence length
            max_output_length: Maximum output sequence length
            padding: Padding strategy ('longest', 'max_length')
            return_tensors: Return format ('pt' for PyTorch)
        """
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.padding = padding
        self.return_tensors = return_tensors
        
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate a batch of samples.
        
        Args:
            batch: List of samples from the dataset
            
        Returns:
            Batched and padded tensors
        """
        # Extract texts
        input_texts = [sample['input_text'] for sample in batch]
        target_texts = [sample['reference_summary'] for sample in batch]
        
        # Tokenize inputs
        input_encoding = self.tokenizer(
            input_texts,
            max_length=self.max_input_length,
            truncation=self.max_input_length is not None,
            padding=self.padding,
            return_tensors=self.return_tensors,
        )
        
        # Tokenize targets
        target_encoding = self.tokenizer(
            target_texts,
            max_length=self.max_output_length,
            truncation=self.max_output_length is not None,
            padding=self.padding,
            return_tensors=self.return_tensors,
        )
        
        # Replace padding token id with -100 for loss computation
        labels = target_encoding['input_ids'].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            'input_ids': input_encoding['input_ids'],
            'attention_mask': input_encoding['attention_mask'],
            'labels': labels,
            'cluster_ids': [sample['cluster_id'] for sample in batch],
            'reference_summaries': target_texts,
        }


def load_newssumm_dataset(
    data_dir: Union[str, Path],
    split: str = 'train',
    use_pickle: bool = False,
    **kwargs
) -> NewsSummDataset:
    """
    Convenience function to load a NewsSumm dataset split.
    
    Args:
        data_dir: Base data directory containing raw/newssumm or processed
        split: Dataset split ('train', 'validation', 'test')
        use_pickle: Whether to use pickle files (faster loading)
        **kwargs: Additional arguments for NewsSummDataset
        
    Returns:
        NewsSummDataset instance
    """
    data_dir = Path(data_dir)
    
    if use_pickle:
        file_path = data_dir / 'processed' / f'{split}.pkl'
    else:
        file_path = data_dir / 'raw' / 'newssumm' / f'{split}.json'
    
    return NewsSummDataset(file_path, **kwargs)


def create_dataloader(
    dataset: NewsSummDataset,
    tokenizer: 'PreTrainedTokenizer',
    batch_size: int = 8,
    shuffle: bool = True,
    max_input_length: Optional[int] = None,
    max_output_length: Optional[int] = None,
    num_workers: int = 0,
    **kwargs
) -> DataLoader:
    """
    Create a DataLoader for the NewsSumm dataset.
    
    Args:
        dataset: NewsSummDataset instance
        tokenizer: HuggingFace tokenizer
        batch_size: Batch size
        shuffle: Whether to shuffle the data
        max_input_length: Maximum input length for padding
        max_output_length: Maximum output length for padding
        num_workers: Number of worker processes
        **kwargs: Additional DataLoader arguments
        
    Returns:
        PyTorch DataLoader
    """
    collator = NewsSummCollator(
        tokenizer=tokenizer,
        max_input_length=max_input_length,
        max_output_length=max_output_length,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=num_workers,
        **kwargs
    )


# Example usage
if __name__ == '__main__':
    import os
    
    # Example: Load dataset without tokenizer
    print("=" * 60)
    print("NewsSumm Dataset Loader Demo")
    print("=" * 60)
    
    # Define paths
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / 'data'
    
    # Check if data exists
    train_json = data_dir / 'raw' / 'newssumm' / 'train.json'
    
    if train_json.exists():
        print(f"\nLoading dataset from: {train_json}")
        
        # Load without tokenizer
        dataset = NewsSummDataset(train_json)
        
        print(f"Dataset size: {len(dataset)} clusters")
        
        # Get first sample
        sample = dataset[0]
        print(f"\nFirst sample:")
        print(f"  Cluster ID: {sample['cluster_id']}")
        print(f"  Number of documents: {sample['num_documents']}")
        print(f"  Input text length: {len(sample['input_text'])} chars")
        print(f"  Summary length: {len(sample['reference_summary'])} chars")
        
        # Example with tokenizer (if transformers is available)
        if HAS_TRANSFORMERS:
            print("\n--- With Tokenizer ---")
            tokenizer = AutoTokenizer.from_pretrained('facebook/bart-base')
            
            dataset_with_tok = NewsSummDataset(
                train_json,
                tokenizer=tokenizer,
                max_input_length=1024,
                max_output_length=256,
            )
            
            sample = dataset_with_tok[0]
            print(f"  Input tokens: {len(sample['input_ids'])}")
            print(f"  Label tokens: {len(sample['labels'])}")
            
            # Create DataLoader
            print("\n--- DataLoader Example ---")
            dataloader = create_dataloader(
                dataset_with_tok,
                tokenizer=tokenizer,
                batch_size=4,
                max_input_length=1024,
                max_output_length=256,
            )
            
            batch = next(iter(dataloader))
            print(f"  Batch input_ids shape: {batch['input_ids'].shape}")
            print(f"  Batch attention_mask shape: {batch['attention_mask'].shape}")
            print(f"  Batch labels shape: {batch['labels'].shape}")
    else:
        print(f"\nDataset not found at: {train_json}")
        print("Please run preprocess_newssumm.py first to create the dataset.")
