#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NewsSumm Dataset Preprocessing Script (Phase 1)

This script handles:
- Step 1: Load Excel file and detect columns automatically
- Step 2: Group articles by cluster ID
- Step 3: Create train/val/test splits at cluster level
- Step 4: Extract metadata (source, date, author)
- Step 5: Text cleaning (HTML removal, whitespace normalization, unicode)
- Step 6: Compute tokenization statistics and generate plots
"""

import os
import re
import json
import pickle
import unicodedata
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Try to import transformers for tokenization stats
try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("Warning: transformers not installed. Using simple word tokenization for stats.")


# =============================================================================
# Configuration
# =============================================================================

RANDOM_SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Column name mappings (will try to auto-detect)
POSSIBLE_CLUSTER_COLS = ['cluster_id', 'cluster', 'story_id', 'story', 'group_id', 'group', 'topic_id', 'topic', 'news_category', 'category', 'section']
POSSIBLE_TEXT_COLS = ['text', 'article', 'article_text', 'content', 'body', 'document']
POSSIBLE_TITLE_COLS = ['title', 'headline', 'heading', 'article_title']
POSSIBLE_SUMMARY_COLS = ['summary', 'reference_summary', 'reference', 'abstract', 'gold_summary', 'human_summary', 'reference_text']
POSSIBLE_SOURCE_COLS = ['source', 'publisher', 'outlet', 'news_source', 'media', 'newspaper_name', 'publication']
POSSIBLE_DATE_COLS = ['date', 'publication_date', 'pub_date', 'published_date', 'datetime', 'timestamp']
POSSIBLE_AUTHOR_COLS = ['author', 'authors', 'writer', 'byline']


# =============================================================================
# Text Cleaning Utilities (Step 5)
# =============================================================================

class TextCleaner:
    """Text cleaning utilities for preprocessing news articles."""
    
    @staticmethod
    def remove_html_tags(text: str) -> str:
        """Remove HTML tags from text."""
        if not isinstance(text, str):
            return ""
        # Remove HTML tags
        clean_text = re.sub(r'<[^>]+>', '', text)
        # Remove HTML entities
        clean_text = re.sub(r'&[a-zA-Z]+;', ' ', clean_text)
        clean_text = re.sub(r'&#\d+;', ' ', clean_text)
        return clean_text
    
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Normalize whitespace without aggressive truncation."""
        if not isinstance(text, str):
            return ""
        # Replace multiple spaces/tabs with single space
        text = re.sub(r'[ \t]+', ' ', text)
        # Replace multiple newlines with double newline (preserve paragraph structure)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        # Strip leading/trailing whitespace
        text = text.strip()
        return text
    
    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Normalize unicode characters."""
        if not isinstance(text, str):
            return ""
        # Normalize to NFC form (composed characters)
        text = unicodedata.normalize('NFC', text)
        # Replace common problematic characters
        replacements = {
            '\u2018': "'",  # Left single quote
            '\u2019': "'",  # Right single quote
            '\u201c': '"',  # Left double quote
            '\u201d': '"',  # Right double quote
            '\u2013': '-',  # En dash
            '\u2014': '-',  # Em dash
            '\u2026': '...',  # Ellipsis
            '\xa0': ' ',  # Non-breaking space
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text
    
    @classmethod
    def clean_text(cls, text: str) -> str:
        """Apply all cleaning steps to text."""
        text = cls.remove_html_tags(text)
        text = cls.normalize_unicode(text)
        text = cls.normalize_whitespace(text)
        return text


# =============================================================================
# Column Detection
# =============================================================================

def find_column(df: pd.DataFrame, possible_names: List[str], required: bool = True) -> Optional[str]:
    """Find a column in dataframe from list of possible names."""
    columns_lower = {col.lower(): col for col in df.columns}
    
    for name in possible_names:
        if name.lower() in columns_lower:
            return columns_lower[name.lower()]
    
    if required:
        print(f"Warning: Could not find column from candidates: {possible_names}")
        print(f"Available columns: {list(df.columns)}")
    return None


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Auto-detect column mappings from dataframe."""
    mappings = {
        'cluster_id': find_column(df, POSSIBLE_CLUSTER_COLS, required=True),
        'text': find_column(df, POSSIBLE_TEXT_COLS, required=True),
        'title': find_column(df, POSSIBLE_TITLE_COLS, required=False),
        'summary': find_column(df, POSSIBLE_SUMMARY_COLS, required=True),
        'source': find_column(df, POSSIBLE_SOURCE_COLS, required=False),
        'date': find_column(df, POSSIBLE_DATE_COLS, required=False),
        'author': find_column(df, POSSIBLE_AUTHOR_COLS, required=False),
    }
    
    print("\n=== Detected Column Mappings ===")
    for key, value in mappings.items():
        status = "✓" if value else "✗"
        print(f"  {status} {key}: {value}")
    
    return mappings


# =============================================================================
# Step 1: Load Excel File
# =============================================================================

def load_excel_file(file_path: str) -> pd.DataFrame:
    """Load Excel file and display basic information."""
    print(f"\n{'='*60}")
    print("STEP 1: Loading Excel File")
    print(f"{'='*60}")
    
    # Load the Excel file
    print(f"\nLoading: {file_path}")
    df = pd.read_excel(file_path)
    
    # Print column names
    print(f"\n=== Column Names ({len(df.columns)} columns) ===")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. {col} (dtype: {df[col].dtype})")
    
    # Display basic stats
    print(f"\n=== Basic Statistics ===")
    print(f"  Total number of rows: {len(df):,}")
    
    return df


# =============================================================================
# Step 2: Group Articles by Cluster ID
# =============================================================================

def group_by_cluster(
    df: pd.DataFrame,
    col_mappings: Dict[str, Optional[str]],
    cleaner: TextCleaner
) -> Dict[str, Dict[str, Any]]:
    """Group articles by cluster ID and validate data."""
    print(f"\n{'='*60}")
    print("STEP 2: Grouping Articles by Cluster ID")
    print(f"{'='*60}")
    
    cluster_col = col_mappings['cluster_id']
    text_col = col_mappings['text']
    title_col = col_mappings['title']
    summary_col = col_mappings['summary']
    source_col = col_mappings['source']
    date_col = col_mappings['date']
    author_col = col_mappings['author']
    
    # Get unique cluster IDs
    unique_clusters = df[cluster_col].unique()
    print(f"\n  Total unique cluster IDs: {len(unique_clusters):,}")
    
    clusters = {}
    dropped_missing_summary = 0
    dropped_empty_articles = 0
    dropped_inconsistent_summary = 0
    
    for cluster_id in tqdm(unique_clusters, desc="Processing clusters"):
        cluster_df = df[df[cluster_col] == cluster_id]
        
        # Get all summaries in this cluster
        summaries = cluster_df[summary_col].dropna().unique()
        
        # Skip if no summary
        if len(summaries) == 0:
            dropped_missing_summary += 1
            continue
        
        # Validate that all rows share the same summary
        if len(summaries) > 1:
            dropped_inconsistent_summary += 1
            # Use the first non-empty summary
            reference_summary = str(summaries[0])
        else:
            reference_summary = str(summaries[0])
        
        # Clean the reference summary
        reference_summary = cleaner.clean_text(reference_summary)
        
        if not reference_summary.strip():
            dropped_missing_summary += 1
            continue
        
        # Extract and clean article texts
        documents = []
        titles = []
        sources = []
        dates = []
        authors = []
        
        for _, row in cluster_df.iterrows():
            # Get and clean text
            text = row[text_col] if pd.notna(row[text_col]) else ""
            text = cleaner.clean_text(str(text))
            
            if text.strip():
                documents.append(text)
                
                # Get title if available
                if title_col and pd.notna(row.get(title_col)):
                    titles.append(cleaner.clean_text(str(row[title_col])))
                else:
                    titles.append("")
                
                # Get metadata
                if source_col and pd.notna(row.get(source_col)):
                    sources.append(str(row[source_col]))
                else:
                    sources.append(None)
                
                if date_col and pd.notna(row.get(date_col)):
                    dates.append(str(row[date_col]))
                else:
                    dates.append(None)
                
                if author_col and pd.notna(row.get(author_col)):
                    authors.append(str(row[author_col]))
                else:
                    authors.append(None)
        
        # Skip if no valid documents
        if len(documents) == 0:
            dropped_empty_articles += 1
            continue
        
        # Store cluster data
        clusters[str(cluster_id)] = {
            'cluster_id': str(cluster_id),
            'documents': documents,
            'titles': titles,
            'metadata': {
                'source': sources,
                'date': dates,
                'author': authors
            },
            'reference_summary': reference_summary
        }
    
    print(f"\n=== Grouping Results ===")
    print(f"  Valid clusters: {len(clusters):,}")
    print(f"  Dropped (missing summary): {dropped_missing_summary:,}")
    print(f"  Dropped (empty articles): {dropped_empty_articles:,}")
    print(f"  Dropped (inconsistent summary): {dropped_inconsistent_summary:,}")
    
    return clusters


# =============================================================================
# Step 3: Create Train / Validation / Test Splits
# =============================================================================

def create_splits(
    clusters: Dict[str, Dict[str, Any]],
    output_dir: str,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split clusters into train/val/test sets."""
    print(f"\n{'='*60}")
    print("STEP 3: Creating Train/Validation/Test Splits")
    print(f"{'='*60}")
    
    # Get all cluster IDs and shuffle
    cluster_ids = list(clusters.keys())
    random.seed(seed)
    random.shuffle(cluster_ids)
    
    total = len(cluster_ids)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_ids = cluster_ids[:train_end]
    val_ids = cluster_ids[train_end:val_end]
    test_ids = cluster_ids[val_end:]
    
    # Create split datasets
    train_data = [clusters[cid] for cid in train_ids]
    val_data = [clusters[cid] for cid in val_ids]
    test_data = [clusters[cid] for cid in test_ids]
    
    print(f"\n=== Split Statistics ===")
    print(f"  Random seed: {seed}")
    print(f"  Train: {len(train_data):,} clusters ({len(train_data)/total*100:.1f}%)")
    print(f"  Validation: {len(val_data):,} clusters ({len(val_data)/total*100:.1f}%)")
    print(f"  Test: {len(test_data):,} clusters ({len(test_data)/total*100:.1f}%)")
    
    # Save JSON files
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, 'train.json')
    val_path = os.path.join(output_dir, 'validation.json')
    test_path = os.path.join(output_dir, 'test.json')
    
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved: {train_path}")
    
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {val_path}")
    
    with open(test_path, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {test_path}")
    
    # Save metadata
    metadata = {
        'total_clusters': total,
        'train_clusters': len(train_data),
        'val_clusters': len(val_data),
        'test_clusters': len(test_data),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'random_seed': seed,
        'train_ids': train_ids,
        'val_ids': val_ids,
        'test_ids': test_ids
    }
    
    metadata_path = os.path.join(output_dir, 'metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {metadata_path}")
    
    return train_data, val_data, test_data


# =============================================================================
# Step 6: Tokenization & Dataset Statistics
# =============================================================================

def compute_statistics(
    train_data: List[Dict],
    val_data: List[Dict],
    test_data: List[Dict],
    stats_dir: str,
    tokenizer_name: str = "bert-base-uncased"
) -> Dict[str, Any]:
    """Compute dataset statistics and generate plots."""
    print(f"\n{'='*60}")
    print("STEP 6: Computing Statistics")
    print(f"{'='*60}")
    
    all_data = train_data + val_data + test_data
    
    # Initialize tokenizer
    if HAS_TRANSFORMERS:
        print(f"\n  Using tokenizer: {tokenizer_name}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))
    else:
        print("\n  Using simple word tokenization (space-based)")
        
        def count_tokens(text: str) -> int:
            return len(text.split())
    
    # Compute statistics
    docs_per_cluster = []
    tokens_per_document = []
    tokens_per_cluster = []
    summary_tokens = []
    
    print("\n  Computing token statistics...")
    for cluster in tqdm(all_data, desc="Processing"):
        # Documents per cluster
        num_docs = len(cluster['documents'])
        docs_per_cluster.append(num_docs)
        
        # Tokens per document and per cluster
        cluster_tokens = 0
        for doc in cluster['documents']:
            doc_tokens = count_tokens(doc)
            tokens_per_document.append(doc_tokens)
            cluster_tokens += doc_tokens
        tokens_per_cluster.append(cluster_tokens)
        
        # Summary tokens
        summary_tokens.append(count_tokens(cluster['reference_summary']))
    
    # Compute aggregate statistics
    stats = {
        'total_clusters': len(all_data),
        'total_documents': sum(docs_per_cluster),
        'docs_per_cluster': {
            'mean': np.mean(docs_per_cluster),
            'std': np.std(docs_per_cluster),
            'min': np.min(docs_per_cluster),
            'max': np.max(docs_per_cluster),
            'median': np.median(docs_per_cluster)
        },
        'tokens_per_document': {
            'mean': np.mean(tokens_per_document),
            'std': np.std(tokens_per_document),
            'min': np.min(tokens_per_document),
            'max': np.max(tokens_per_document),
            'median': np.median(tokens_per_document)
        },
        'tokens_per_cluster': {
            'mean': np.mean(tokens_per_cluster),
            'std': np.std(tokens_per_cluster),
            'min': np.min(tokens_per_cluster),
            'max': np.max(tokens_per_cluster),
            'median': np.median(tokens_per_cluster)
        },
        'summary_tokens': {
            'mean': np.mean(summary_tokens),
            'std': np.std(summary_tokens),
            'min': np.min(summary_tokens),
            'max': np.max(summary_tokens),
            'median': np.median(summary_tokens)
        }
    }
    
    # Print statistics
    print(f"\n=== Dataset Statistics ===")
    print(f"\n  Total clusters: {stats['total_clusters']:,}")
    print(f"  Total documents: {stats['total_documents']:,}")
    
    print(f"\n  Documents per cluster:")
    print(f"    Mean: {stats['docs_per_cluster']['mean']:.2f}")
    print(f"    Std:  {stats['docs_per_cluster']['std']:.2f}")
    print(f"    Min:  {stats['docs_per_cluster']['min']}")
    print(f"    Max:  {stats['docs_per_cluster']['max']}")
    
    print(f"\n  Tokens per document:")
    print(f"    Mean: {stats['tokens_per_document']['mean']:.2f}")
    print(f"    Std:  {stats['tokens_per_document']['std']:.2f}")
    print(f"    Min:  {stats['tokens_per_document']['min']}")
    print(f"    Max:  {stats['tokens_per_document']['max']}")
    
    print(f"\n  Tokens per cluster:")
    print(f"    Mean: {stats['tokens_per_cluster']['mean']:.2f}")
    print(f"    Std:  {stats['tokens_per_cluster']['std']:.2f}")
    print(f"    Min:  {stats['tokens_per_cluster']['min']}")
    print(f"    Max:  {stats['tokens_per_cluster']['max']}")
    
    print(f"\n  Summary tokens:")
    print(f"    Mean: {stats['summary_tokens']['mean']:.2f}")
    print(f"    Std:  {stats['summary_tokens']['std']:.2f}")
    print(f"    Min:  {stats['summary_tokens']['min']}")
    print(f"    Max:  {stats['summary_tokens']['max']}")
    
    # Generate plots
    os.makedirs(stats_dir, exist_ok=True)
    
    # Plot 1: Token distribution per document
    plt.figure(figsize=(10, 6))
    plt.hist(tokens_per_document, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Number of Tokens')
    plt.ylabel('Frequency')
    plt.title('Token Distribution per Document')
    plt.axvline(np.mean(tokens_per_document), color='red', linestyle='dashed', 
                label=f'Mean: {np.mean(tokens_per_document):.0f}')
    plt.legend()
    plt.tight_layout()
    token_dist_path = os.path.join(stats_dir, 'token_distribution.png')
    plt.savefig(token_dist_path, dpi=150)
    plt.close()
    print(f"\n  Saved: {token_dist_path}")
    
    # Plot 2: Documents per cluster distribution
    plt.figure(figsize=(10, 6))
    plt.hist(docs_per_cluster, bins=30, edgecolor='black', alpha=0.7, color='green')
    plt.xlabel('Number of Documents')
    plt.ylabel('Frequency')
    plt.title('Documents per Cluster Distribution')
    plt.axvline(np.mean(docs_per_cluster), color='red', linestyle='dashed',
                label=f'Mean: {np.mean(docs_per_cluster):.1f}')
    plt.legend()
    plt.tight_layout()
    docs_per_cluster_path = os.path.join(stats_dir, 'docs_per_cluster.png')
    plt.savefig(docs_per_cluster_path, dpi=150)
    plt.close()
    print(f"  Saved: {docs_per_cluster_path}")
    
    # Plot 3: Tokens per cluster distribution
    plt.figure(figsize=(10, 6))
    plt.hist(tokens_per_cluster, bins=50, edgecolor='black', alpha=0.7, color='orange')
    plt.xlabel('Total Tokens in Cluster')
    plt.ylabel('Frequency')
    plt.title('Token Distribution per Cluster')
    plt.axvline(np.mean(tokens_per_cluster), color='red', linestyle='dashed',
                label=f'Mean: {np.mean(tokens_per_cluster):.0f}')
    plt.legend()
    plt.tight_layout()
    cluster_tokens_path = os.path.join(stats_dir, 'tokens_per_cluster.png')
    plt.savefig(cluster_tokens_path, dpi=150)
    plt.close()
    print(f"  Saved: {cluster_tokens_path}")
    
    # Plot 4: Summary length distribution
    plt.figure(figsize=(10, 6))
    plt.hist(summary_tokens, bins=30, edgecolor='black', alpha=0.7, color='purple')
    plt.xlabel('Number of Tokens')
    plt.ylabel('Frequency')
    plt.title('Summary Length Distribution')
    plt.axvline(np.mean(summary_tokens), color='red', linestyle='dashed',
                label=f'Mean: {np.mean(summary_tokens):.0f}')
    plt.legend()
    plt.tight_layout()
    summary_dist_path = os.path.join(stats_dir, 'summary_distribution.png')
    plt.savefig(summary_dist_path, dpi=150)
    plt.close()
    print(f"  Saved: {summary_dist_path}")
    
    # Save statistics to JSON (convert numpy types to Python native types)
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_native(v) for v in obj]
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    stats_path = os.path.join(stats_dir, 'dataset_statistics.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(convert_to_native(stats), f, indent=2)
    print(f"  Saved: {stats_path}")
    
    return stats


# =============================================================================
# Save Processed Data
# =============================================================================

def save_processed_data(
    train_data: List[Dict],
    val_data: List[Dict],
    test_data: List[Dict],
    processed_dir: str
) -> None:
    """Save processed data as pickle files for fast loading."""
    print(f"\n{'='*60}")
    print("Saving Processed Data (Pickle)")
    print(f"{'='*60}")
    
    os.makedirs(processed_dir, exist_ok=True)
    
    train_path = os.path.join(processed_dir, 'train.pkl')
    with open(train_path, 'wb') as f:
        pickle.dump(train_data, f)
    print(f"  Saved: {train_path}")
    
    val_path = os.path.join(processed_dir, 'validation.pkl')
    with open(val_path, 'wb') as f:
        pickle.dump(val_data, f)
    print(f"  Saved: {val_path}")
    
    test_path = os.path.join(processed_dir, 'test.pkl')
    with open(test_path, 'wb') as f:
        pickle.dump(test_data, f)
    print(f"  Saved: {test_path}")


# =============================================================================
# Main Function
# =============================================================================

def find_excel_file(search_dir: str) -> Optional[str]:
    """Find Excel file in the given directory."""
    excel_extensions = ['.xlsx', '.xls', '.xlsm']
    
    for ext in excel_extensions:
        files = list(Path(search_dir).glob(f'*{ext}'))
        if files:
            return str(files[0])
    
    # Also check parent directories
    parent = Path(search_dir).parent
    for ext in excel_extensions:
        files = list(parent.glob(f'*{ext}'))
        if files:
            return str(files[0])
    
    return None


def main(excel_path: Optional[str] = None):
    """Main preprocessing pipeline."""
    print("\n" + "="*60)
    print("NewsSumm Dataset Preprocessing Pipeline")
    print("="*60)
    
    # Setup paths
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / 'data'
    raw_dir = data_dir / 'raw' / 'newssumm'
    processed_dir = data_dir / 'processed'
    stats_dir = data_dir / 'stats'
    
    # Find Excel file if not provided
    if excel_path is None:
        print("\nSearching for Excel file...")
        # Search in various locations
        search_locations = [
            script_dir,
            script_dir.parent,
            data_dir / 'raw',
            data_dir,
        ]
        
        for loc in search_locations:
            if loc.exists():
                excel_path = find_excel_file(str(loc))
                if excel_path:
                    break
        
        if excel_path is None:
            print("\nERROR: No Excel file found!")
            print("Please provide the Excel file path as an argument:")
            print("  python preprocess_newssumm.py <path_to_excel_file>")
            print("\nOr place the Excel file in one of these locations:")
            for loc in search_locations:
                print(f"  - {loc}")
            return
    
    # Initialize text cleaner
    cleaner = TextCleaner()
    
    # Step 1: Load Excel file
    df = load_excel_file(excel_path)
    
    # Detect columns
    col_mappings = detect_columns(df)
    
    # Validate required columns
    required = ['text', 'summary']
    missing = [col for col in required if col_mappings.get(col) is None]
    
    if missing:
        print(f"\nERROR: Missing required columns: {missing}")
        print("Please check your Excel file and ensure it has the required columns.")
        return
    
    # Display unique cluster count or use category/row index if no explicit cluster column
    cluster_col = col_mappings['cluster_id']
    if cluster_col:
        print(f"\n  Total unique cluster IDs: {df[cluster_col].nunique():,}")
    else:
        print(f"\n  No explicit cluster column found. Using news_category or creating individual clusters.")
        # Try to use news_category or create individual clusters
        category_col = find_column(df, ['news_category', 'category', 'section'], required=False)
        if category_col:
            print(f"  Using '{category_col}' for grouping")
            col_mappings['cluster_id'] = category_col
            print(f"  Total unique categories: {df[category_col].nunique():,}")
        else:
            print(f"  Creating individual clusters for each article")
    
    # Step 2: Group by cluster
    clusters = group_by_cluster(df, col_mappings, cleaner)
    
    if len(clusters) == 0:
        print("\nERROR: No valid clusters found after processing!")
        return
    
    # Step 3: Create splits
    train_data, val_data, test_data = create_splits(
        clusters, 
        str(raw_dir)
    )
    
    # Step 6: Compute statistics
    stats = compute_statistics(
        train_data, 
        val_data, 
        test_data, 
        str(stats_dir)
    )
    
    # Save processed data
    save_processed_data(
        train_data, 
        val_data, 
        test_data, 
        str(processed_dir)
    )
    
    print("\n" + "="*60)
    print("Preprocessing Complete!")
    print("="*60)
    print(f"\n  JSON files saved to: {raw_dir}")
    print(f"  Pickle files saved to: {processed_dir}")
    print(f"  Statistics saved to: {stats_dir}")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        excel_file = sys.argv[1]
    else:
        excel_file = None
    
    main(excel_file)
