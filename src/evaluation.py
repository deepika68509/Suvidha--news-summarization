#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROUGE Evaluation Utility for News Summarization

This module provides functions for computing ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L)
using the HuggingFace `evaluate` library.

Features:
- Compute ROUGE-1, ROUGE-2, ROUGE-L scores
- Support for single and batch evaluation
- Compatible with HuggingFace model outputs
- Optional BERTScore computation
- Detailed and aggregated results

Example Usage:
    >>> from src.evaluation import compute_rouge
    >>> 
    >>> predictions = ["The cat sat on the mat.", "A quick brown fox."]
    >>> references = ["The cat is sitting on the mat.", "The quick brown fox jumps."]
    >>> 
    >>> scores = compute_rouge(predictions, references)
    >>> print(scores)
    {'rouge1': 0.75, 'rouge2': 0.50, 'rougeL': 0.70, 'rougeLsum': 0.70}
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np

# Try to import evaluate library
try:
    import evaluate
    HAS_EVALUATE = True
except ImportError:
    HAS_EVALUATE = False
    print("Warning: 'evaluate' library not installed. Install with: pip install evaluate")

# Try to import bert_score
try:
    from bert_score import score as bert_score_compute
    HAS_BERT_SCORE = True
except ImportError:
    HAS_BERT_SCORE = False


def compute_rouge(
    predictions: List[str],
    references: List[str],
    use_stemmer: bool = True,
    rouge_types: Optional[List[str]] = None,
    return_individual: bool = False,
) -> Dict[str, Any]:
    """
    Compute ROUGE scores for predictions against references.
    
    This function uses the HuggingFace `evaluate` library to compute
    ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum scores.
    
    Args:
        predictions: List of predicted summary strings.
        references: List of reference (ground truth) summary strings.
        use_stemmer: Whether to use Porter stemmer for word matching.
                    Default: True (recommended for better recall).
        rouge_types: List of ROUGE types to compute. 
                    Default: ['rouge1', 'rouge2', 'rougeL', 'rougeLsum']
        return_individual: If True, return scores for each sample.
                          If False, return only aggregated scores.
    
    Returns:
        Dictionary containing ROUGE scores:
        - rouge1: ROUGE-1 F1 score (unigram overlap)
        - rouge2: ROUGE-2 F1 score (bigram overlap)
        - rougeL: ROUGE-L F1 score (longest common subsequence)
        - rougeLsum: ROUGE-Lsum F1 score (sentence-level LCS)
        
        If return_individual=True, also includes:
        - individual_scores: List of per-sample score dictionaries
    
    Raises:
        ImportError: If evaluate library is not installed
        ValueError: If predictions and references have different lengths
    
    Example:
        >>> preds = ["The stock market rose today."]
        >>> refs = ["Stock markets saw gains today."]
        >>> scores = compute_rouge(preds, refs)
        >>> print(f"ROUGE-1: {scores['rouge1']:.4f}")
        >>> print(f"ROUGE-2: {scores['rouge2']:.4f}")
        >>> print(f"ROUGE-L: {scores['rougeL']:.4f}")
    """
    if not HAS_EVALUATE:
        raise ImportError(
            "The 'evaluate' library is required. Install with: pip install evaluate"
        )
    
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions length ({len(predictions)}) must match "
            f"references length ({len(references)})"
        )
    
    if len(predictions) == 0:
        return {
            'rouge1': 0.0,
            'rouge2': 0.0,
            'rougeL': 0.0,
            'rougeLsum': 0.0,
        }
    
    # Default ROUGE types
    if rouge_types is None:
        rouge_types = ['rouge1', 'rouge2', 'rougeL', 'rougeLsum']
    
    # Load ROUGE metric
    rouge = evaluate.load('rouge')
    
    # Compute scores
    results = rouge.compute(
        predictions=predictions,
        references=references,
        rouge_types=rouge_types,
        use_stemmer=use_stemmer,
        use_aggregator=not return_individual,
    )
    
    # Format output
    if return_individual:
        # Results contain lists of scores per sample
        aggregated = {}
        for rouge_type in rouge_types:
            scores_list = results[rouge_type]
            aggregated[rouge_type] = float(np.mean(scores_list))
        
        return {
            **aggregated,
            'individual_scores': [
                {rouge_type: results[rouge_type][i] for rouge_type in rouge_types}
                for i in range(len(predictions))
            ]
        }
    else:
        # Results are already aggregated
        return {k: float(v) for k, v in results.items()}


def compute_rouge_detailed(
    predictions: List[str],
    references: List[str],
    use_stemmer: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Compute detailed ROUGE scores including precision, recall, and F1.
    
    Args:
        predictions: List of predicted summaries
        references: List of reference summaries
        use_stemmer: Whether to use Porter stemmer
    
    Returns:
        Dictionary with detailed scores for each ROUGE type:
        {
            'rouge1': {'precision': ..., 'recall': ..., 'f1': ...},
            'rouge2': {'precision': ..., 'recall': ..., 'f1': ...},
            'rougeL': {'precision': ..., 'recall': ..., 'f1': ...},
        }
    
    Example:
        >>> scores = compute_rouge_detailed(preds, refs)
        >>> print(f"ROUGE-1 Precision: {scores['rouge1']['precision']:.4f}")
        >>> print(f"ROUGE-1 Recall: {scores['rouge1']['recall']:.4f}")
        >>> print(f"ROUGE-1 F1: {scores['rouge1']['f1']:.4f}")
    """
    if not HAS_EVALUATE:
        raise ImportError("The 'evaluate' library is required.")
    
    # Use rouge_score library directly for detailed metrics
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        raise ImportError(
            "rouge_score library required for detailed metrics. "
            "Install with: pip install rouge-score"
        )
    
    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=use_stemmer
    )
    
    # Accumulate scores
    all_scores = {
        'rouge1': {'precision': [], 'recall': [], 'f1': []},
        'rouge2': {'precision': [], 'recall': [], 'f1': []},
        'rougeL': {'precision': [], 'recall': [], 'f1': []},
    }
    
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for rouge_type in ['rouge1', 'rouge2', 'rougeL']:
            all_scores[rouge_type]['precision'].append(scores[rouge_type].precision)
            all_scores[rouge_type]['recall'].append(scores[rouge_type].recall)
            all_scores[rouge_type]['f1'].append(scores[rouge_type].fmeasure)
    
    # Compute averages
    detailed = {}
    for rouge_type in ['rouge1', 'rouge2', 'rougeL']:
        detailed[rouge_type] = {
            'precision': float(np.mean(all_scores[rouge_type]['precision'])),
            'recall': float(np.mean(all_scores[rouge_type]['recall'])),
            'f1': float(np.mean(all_scores[rouge_type]['f1'])),
        }
    
    return detailed


def compute_bertscore(
    predictions: List[str],
    references: List[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
    lang: str = "en",
    batch_size: int = 64,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """
    Compute BERTScore for semantic similarity evaluation.
    
    BERTScore uses contextual embeddings to measure semantic similarity
    between predictions and references, complementing lexical ROUGE scores.
    
    Args:
        predictions: List of predicted summaries
        references: List of reference summaries
        model_type: BERT model to use for embeddings
        lang: Language code (default: "en")
        batch_size: Batch size for processing
        device: Device to use ('cuda', 'cpu', or None for auto)
    
    Returns:
        Dictionary with BERTScore metrics:
        - bertscore_precision: Average precision
        - bertscore_recall: Average recall  
        - bertscore_f1: Average F1 score
    
    Example:
        >>> scores = compute_bertscore(preds, refs)
        >>> print(f"BERTScore F1: {scores['bertscore_f1']:.4f}")
    """
    if not HAS_BERT_SCORE:
        raise ImportError(
            "bert_score library required. Install with: pip install bert-score"
        )
    
    P, R, F1 = bert_score_compute(
        predictions,
        references,
        model_type=model_type,
        lang=lang,
        batch_size=batch_size,
        device=device,
        verbose=False,
    )
    
    return {
        'bertscore_precision': float(P.mean()),
        'bertscore_recall': float(R.mean()),
        'bertscore_f1': float(F1.mean()),
    }


def compute_all_metrics(
    predictions: List[str],
    references: List[str],
    include_bertscore: bool = False,
    bertscore_model: str = "microsoft/deberta-xlarge-mnli",
) -> Dict[str, float]:
    """
    Compute all evaluation metrics (ROUGE + optionally BERTScore).
    
    Args:
        predictions: List of predicted summaries
        references: List of reference summaries
        include_bertscore: Whether to include BERTScore (slower)
        bertscore_model: Model to use for BERTScore
    
    Returns:
        Dictionary with all metrics:
        - rouge1, rouge2, rougeL, rougeLsum
        - bertscore_precision, bertscore_recall, bertscore_f1 (if enabled)
    
    Example:
        >>> metrics = compute_all_metrics(preds, refs, include_bertscore=True)
        >>> for name, value in metrics.items():
        ...     print(f"{name}: {value:.4f}")
    """
    # Compute ROUGE
    metrics = compute_rouge(predictions, references)
    
    # Optionally compute BERTScore
    if include_bertscore:
        if HAS_BERT_SCORE:
            bertscore_results = compute_bertscore(
                predictions, references,
                model_type=bertscore_model
            )
            metrics.update(bertscore_results)
        else:
            print("Warning: bert_score not installed, skipping BERTScore")
    
    return metrics


def evaluate_from_files(
    predictions_file: str,
    references_file: str,
    output_file: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate predictions from files (one summary per line).
    
    Args:
        predictions_file: Path to file with predicted summaries
        references_file: Path to file with reference summaries
        output_file: Optional path to save results as JSON
    
    Returns:
        Dictionary with evaluation metrics
    
    Example:
        >>> scores = evaluate_from_files(
        ...     'results/generations/model_predictions.txt',
        ...     'data/raw/newssumm/test_references.txt',
        ...     'results/scores/model_scores.json'
        ... )
    """
    import json
    
    # Read files
    with open(predictions_file, 'r', encoding='utf-8') as f:
        predictions = [line.strip() for line in f if line.strip()]
    
    with open(references_file, 'r', encoding='utf-8') as f:
        references = [line.strip() for line in f if line.strip()]
    
    # Compute metrics
    metrics = compute_all_metrics(predictions, references)
    
    # Save if output file specified
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)
        print(f"Results saved to: {output_file}")
    
    return metrics


def format_metrics(metrics: Dict[str, float], multiply_by_100: bool = True) -> str:
    """
    Format metrics dictionary as a readable string.
    
    Args:
        metrics: Dictionary of metric names to values
        multiply_by_100: Whether to display as percentages
    
    Returns:
        Formatted string for display
    
    Example:
        >>> print(format_metrics(scores))
        ROUGE-1:    45.23
        ROUGE-2:    21.45
        ROUGE-L:    38.76
    """
    lines = []
    multiplier = 100 if multiply_by_100 else 1
    
    # Group metrics
    rouge_metrics = {k: v for k, v in metrics.items() if k.startswith('rouge')}
    bert_metrics = {k: v for k, v in metrics.items() if k.startswith('bertscore')}
    
    if rouge_metrics:
        lines.append("=== ROUGE Scores ===")
        for name, value in rouge_metrics.items():
            display_name = name.upper().replace('ROUGE', 'ROUGE-')
            lines.append(f"  {display_name:15s} {value * multiplier:6.2f}")
    
    if bert_metrics:
        lines.append("\n=== BERTScore ===")
        for name, value in bert_metrics.items():
            display_name = name.replace('bertscore_', 'BERTScore ').title()
            lines.append(f"  {display_name:15s} {value * multiplier:6.2f}")
    
    return '\n'.join(lines)


# =============================================================================
# Example Usage and Testing
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("ROUGE Evaluation Demo")
    print("=" * 60)
    
    # Sample predictions and references
    predictions = [
        "The stock market saw significant gains today as tech companies reported strong earnings.",
        "Federal Reserve announced potential interest rate cuts for next year.",
        "Apple and Microsoft stocks reached new all-time highs in trading.",
    ]
    
    references = [
        "Tech companies drove stock market gains with strong quarterly earnings reports.",
        "The Federal Reserve signaled it may cut interest rates in the coming year.",
        "Technology giants Apple and Microsoft hit record stock prices today.",
    ]
    
    print("\n--- Sample Data ---")
    for i, (pred, ref) in enumerate(zip(predictions, references), 1):
        print(f"\nSample {i}:")
        print(f"  Prediction: {pred[:60]}...")
        print(f"  Reference:  {ref[:60]}...")
    
    # Basic ROUGE computation
    if HAS_EVALUATE:
        print("\n--- Basic ROUGE Scores ---")
        scores = compute_rouge(predictions, references)
        print(format_metrics(scores))
        
        # Detailed ROUGE with precision/recall
        print("\n--- Detailed ROUGE Scores ---")
        try:
            detailed = compute_rouge_detailed(predictions, references)
            for rouge_type, values in detailed.items():
                print(f"\n  {rouge_type.upper()}:")
                print(f"    Precision: {values['precision']*100:.2f}")
                print(f"    Recall:    {values['recall']*100:.2f}")
                print(f"    F1:        {values['f1']*100:.2f}")
        except ImportError as e:
            print(f"  (Skipped: {e})")
        
        # Individual scores
        print("\n--- Individual Sample Scores ---")
        scores_individual = compute_rouge(predictions, references, return_individual=True)
        for i, sample_scores in enumerate(scores_individual['individual_scores'], 1):
            print(f"  Sample {i}: R1={sample_scores['rouge1']:.3f}, "
                  f"R2={sample_scores['rouge2']:.3f}, RL={sample_scores['rougeL']:.3f}")
        
        # BERTScore (optional)
        if HAS_BERT_SCORE:
            print("\n--- BERTScore ---")
            bert_scores = compute_bertscore(predictions, references)
            print(f"  Precision: {bert_scores['bertscore_precision']*100:.2f}")
            print(f"  Recall:    {bert_scores['bertscore_recall']*100:.2f}")
            print(f"  F1:        {bert_scores['bertscore_f1']*100:.2f}")
        else:
            print("\n[bert_score not installed - skipping BERTScore demo]")
    else:
        print("\n[evaluate library not installed - cannot run demo]")
        print("Install with: pip install evaluate rouge-score")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
