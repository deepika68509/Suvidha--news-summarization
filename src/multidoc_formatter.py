#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Multi-Document Formatter for News Summarization

This module provides utilities for formatting multiple documents into a single
input string suitable for transformer-based summarization models.

Features:
- Concatenate documents with configurable delimiters ([DOC_1], [DOC_2], ...)
- Optional title inclusion
- Token-aware truncation using HuggingFace tokenizers
- Document order preservation
- Flexible formatting options
"""

from typing import List, Optional, Union, Tuple
from dataclasses import dataclass

# HuggingFace imports
try:
    from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    PreTrainedTokenizer = None
    PreTrainedTokenizerFast = None


@dataclass
class FormatterConfig:
    """Configuration for multi-document formatting."""
    
    # Document delimiter template (use {i} for document index)
    doc_delimiter_template: str = "[DOC_{i}]"
    
    # Separator between delimiter and content
    delimiter_content_sep: str = " "
    
    # Separator between documents
    doc_separator: str = " "
    
    # Title formatting
    include_titles: bool = True
    title_template: str = "Title: {title}\n"
    
    # Whether to add document index (1-based)
    use_one_based_index: bool = True
    
    # Add newline after each document
    add_newline_after_doc: bool = False
    
    # Truncation strategy: 'drop_last', 'truncate_last', 'proportional'
    truncation_strategy: str = 'drop_last'


class MultiDocFormatter:
    """
    Formatter for combining multiple documents into a single input string.
    
    This class provides flexible formatting options for multi-document
    summarization tasks, with support for token-aware truncation.
    
    Example:
        >>> from transformers import AutoTokenizer
        >>> tokenizer = AutoTokenizer.from_pretrained('facebook/bart-base')
        >>> formatter = MultiDocFormatter(tokenizer=tokenizer, max_tokens=1024)
        >>> docs = ["First article text...", "Second article text..."]
        >>> titles = ["Breaking News", "Update"]
        >>> formatted = formatter.format(docs, titles)
        >>> print(formatted)
        [DOC_1] Title: Breaking News
        First article text... [DOC_2] Title: Update
        Second article text...
    """
    
    def __init__(
        self,
        tokenizer: Optional[Union['PreTrainedTokenizer', 'PreTrainedTokenizerFast']] = None,
        max_tokens: Optional[int] = None,
        config: Optional[FormatterConfig] = None,
    ):
        """
        Initialize the MultiDocFormatter.
        
        Args:
            tokenizer: HuggingFace tokenizer for token counting.
                       If None, token-based truncation is disabled.
            max_tokens: Maximum number of tokens in the output.
                       If None, no truncation is applied.
            config: Formatting configuration. If None, uses defaults.
        """
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.config = config or FormatterConfig()
        
        if max_tokens is not None and tokenizer is None:
            raise ValueError("tokenizer must be provided when max_tokens is set")
    
    def _get_doc_delimiter(self, index: int) -> str:
        """Generate document delimiter for given index."""
        idx = index + 1 if self.config.use_one_based_index else index
        return self.config.doc_delimiter_template.format(i=idx)
    
    def _format_single_doc(
        self,
        doc: str,
        index: int,
        title: Optional[str] = None
    ) -> str:
        """
        Format a single document with delimiter and optional title.
        
        Args:
            doc: Document text
            index: Document index (0-based)
            title: Optional document title
            
        Returns:
            Formatted document string
        """
        parts = []
        
        # Add document delimiter
        delimiter = self._get_doc_delimiter(index)
        parts.append(delimiter)
        parts.append(self.config.delimiter_content_sep)
        
        # Add title if provided and enabled
        if self.config.include_titles and title:
            formatted_title = self.config.title_template.format(title=title)
            parts.append(formatted_title)
        
        # Add document content
        parts.append(doc.strip())
        
        # Add newline if configured
        if self.config.add_newline_after_doc:
            parts.append("\n")
        
        return "".join(parts)
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text using the tokenizer."""
        if self.tokenizer is None:
            # Fallback to word count
            return len(text.split())
        return len(self.tokenizer.encode(text, add_special_tokens=False))
    
    def format(
        self,
        documents: List[str],
        titles: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Format multiple documents into a single string.
        
        Args:
            documents: List of document texts to concatenate
            titles: Optional list of document titles (same length as documents)
            max_tokens: Override max_tokens for this call
            
        Returns:
            Formatted string with all documents concatenated
            
        Raises:
            ValueError: If titles length doesn't match documents length
        """
        if not documents:
            return ""
        
        if titles is not None and len(titles) != len(documents):
            raise ValueError(
                f"titles length ({len(titles)}) must match documents length ({len(documents)})"
            )
        
        effective_max_tokens = max_tokens or self.max_tokens
        
        # Format all documents
        formatted_docs = []
        for i, doc in enumerate(documents):
            title = titles[i] if titles else None
            formatted_doc = self._format_single_doc(doc, i, title)
            formatted_docs.append(formatted_doc)
        
        # If no token limit, just concatenate all
        if effective_max_tokens is None or self.tokenizer is None:
            return self.config.doc_separator.join(formatted_docs)
        
        # Token-aware concatenation
        return self._truncate_to_max_tokens(formatted_docs, effective_max_tokens)
    
    def _truncate_to_max_tokens(
        self,
        formatted_docs: List[str],
        max_tokens: int
    ) -> str:
        """
        Concatenate documents respecting token limit.
        
        Args:
            formatted_docs: List of formatted document strings
            max_tokens: Maximum tokens allowed
            
        Returns:
            Truncated concatenated string
        """
        strategy = self.config.truncation_strategy
        
        if strategy == 'drop_last':
            return self._truncate_drop_last(formatted_docs, max_tokens)
        elif strategy == 'truncate_last':
            return self._truncate_last_doc(formatted_docs, max_tokens)
        elif strategy == 'proportional':
            return self._truncate_proportional(formatted_docs, max_tokens)
        else:
            raise ValueError(f"Unknown truncation strategy: {strategy}")
    
    def _truncate_drop_last(
        self,
        formatted_docs: List[str],
        max_tokens: int
    ) -> str:
        """Drop documents that would exceed token limit."""
        result_parts = []
        current_tokens = 0
        sep_tokens = self._count_tokens(self.config.doc_separator)
        
        for i, doc in enumerate(formatted_docs):
            doc_tokens = self._count_tokens(doc)
            
            # Account for separator (except for first doc)
            extra_tokens = sep_tokens if i > 0 else 0
            
            if current_tokens + doc_tokens + extra_tokens <= max_tokens:
                result_parts.append(doc)
                current_tokens += doc_tokens + extra_tokens
            else:
                # Stop adding documents
                break
        
        return self.config.doc_separator.join(result_parts)
    
    def _truncate_last_doc(
        self,
        formatted_docs: List[str],
        max_tokens: int
    ) -> str:
        """Include as many docs as possible, truncating the last one if needed."""
        result_parts = []
        current_tokens = 0
        sep_tokens = self._count_tokens(self.config.doc_separator)
        
        for i, doc in enumerate(formatted_docs):
            doc_tokens = self._count_tokens(doc)
            extra_tokens = sep_tokens if i > 0 else 0
            
            if current_tokens + doc_tokens + extra_tokens <= max_tokens:
                result_parts.append(doc)
                current_tokens += doc_tokens + extra_tokens
            else:
                # Try to fit a truncated version
                remaining_tokens = max_tokens - current_tokens - extra_tokens
                if remaining_tokens > 50:  # Only add if meaningful content
                    truncated = self._truncate_text_to_tokens(doc, remaining_tokens)
                    if truncated:
                        result_parts.append(truncated)
                break
        
        return self.config.doc_separator.join(result_parts)
    
    def _truncate_proportional(
        self,
        formatted_docs: List[str],
        max_tokens: int
    ) -> str:
        """Allocate tokens proportionally to each document."""
        n_docs = len(formatted_docs)
        sep_tokens = self._count_tokens(self.config.doc_separator)
        
        # Calculate available tokens (subtract separators)
        available = max_tokens - (n_docs - 1) * sep_tokens
        tokens_per_doc = available // n_docs
        
        result_parts = []
        for doc in formatted_docs:
            doc_tokens = self._count_tokens(doc)
            if doc_tokens <= tokens_per_doc:
                result_parts.append(doc)
            else:
                truncated = self._truncate_text_to_tokens(doc, tokens_per_doc)
                result_parts.append(truncated)
        
        return self.config.doc_separator.join(result_parts)
    
    def _truncate_text_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to fit within token limit."""
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= max_tokens:
            return text
        
        truncated_tokens = tokens[:max_tokens]
        return self.tokenizer.decode(truncated_tokens, skip_special_tokens=True)
    
    def format_with_info(
        self,
        documents: List[str],
        titles: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, dict]:
        """
        Format documents and return additional information.
        
        Args:
            documents: List of document texts
            titles: Optional list of titles
            max_tokens: Override max_tokens
            
        Returns:
            Tuple of (formatted_string, info_dict) where info_dict contains:
            - num_documents_included: Number of documents in output
            - total_documents: Total documents provided
            - total_tokens: Token count of output
            - was_truncated: Whether truncation occurred
        """
        formatted = self.format(documents, titles, max_tokens)
        
        # Count how many documents were included
        delimiter_count = sum(
            1 for i in range(len(documents))
            if self._get_doc_delimiter(i) in formatted
        )
        
        total_tokens = self._count_tokens(formatted) if self.tokenizer else len(formatted.split())
        
        info = {
            'num_documents_included': delimiter_count,
            'total_documents': len(documents),
            'total_tokens': total_tokens,
            'was_truncated': delimiter_count < len(documents),
        }
        
        return formatted, info


def build_multidoc_input(
    documents: List[str],
    titles: Optional[List[str]] = None,
    max_tokens: Optional[int] = None,
    tokenizer: Optional[Union['PreTrainedTokenizer', 'PreTrainedTokenizerFast', str]] = None,
    doc_delimiter_template: str = "[DOC_{i}]",
    include_titles: bool = True,
    truncation_strategy: str = 'drop_last',
) -> str:
    """
    Build a multi-document input string for summarization models.
    
    This is a convenience function that wraps MultiDocFormatter for simple use cases.
    
    Args:
        documents: List of document texts to concatenate.
        titles: Optional list of document titles (must match documents length).
        max_tokens: Maximum number of tokens. If provided, tokenizer is required.
        tokenizer: HuggingFace tokenizer instance or model name string.
                  Required if max_tokens is set.
        doc_delimiter_template: Template for document delimiters. 
                               Use {i} for document index. Default: "[DOC_{i}]"
        include_titles: Whether to include titles in output. Default: True
        truncation_strategy: How to handle truncation:
                           - 'drop_last': Drop documents that don't fit
                           - 'truncate_last': Truncate the last fitting document
                           - 'proportional': Allocate tokens proportionally
    
    Returns:
        Formatted string with documents concatenated using delimiters.
    
    Example:
        >>> docs = ["Article one content...", "Article two content..."]
        >>> titles = ["Breaking News", "Update Story"]
        >>> 
        >>> # Simple usage without truncation
        >>> result = build_multidoc_input(docs, titles)
        >>> print(result)
        [DOC_1] Title: Breaking News
        Article one content... [DOC_2] Title: Update Story
        Article two content...
        >>> 
        >>> # With token limit using HuggingFace tokenizer
        >>> result = build_multidoc_input(
        ...     docs, titles,
        ...     max_tokens=512,
        ...     tokenizer='facebook/bart-base'
        ... )
    """
    # Handle string tokenizer (load from HuggingFace)
    if isinstance(tokenizer, str):
        if not HAS_TRANSFORMERS:
            raise ImportError(
                "transformers package required. Install with: pip install transformers"
            )
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    
    # Create config
    config = FormatterConfig(
        doc_delimiter_template=doc_delimiter_template,
        include_titles=include_titles,
        truncation_strategy=truncation_strategy,
    )
    
    # Create formatter and format
    formatter = MultiDocFormatter(
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        config=config,
    )
    
    return formatter.format(documents, titles)


# =============================================================================
# Preset Formatters for Common Models
# =============================================================================

def get_primera_formatter(
    tokenizer: Optional[Union['PreTrainedTokenizer', str]] = None,
    max_tokens: int = 4096,
) -> MultiDocFormatter:
    """
    Get a formatter configured for PRIMERA model.
    
    PRIMERA uses <doc-sep> tokens between documents.
    
    Args:
        tokenizer: Tokenizer instance or model name
        max_tokens: Maximum input length (default: 4096)
        
    Returns:
        Configured MultiDocFormatter
    """
    if isinstance(tokenizer, str):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    elif tokenizer is None and HAS_TRANSFORMERS:
        tokenizer = AutoTokenizer.from_pretrained('allenai/PRIMERA')
    
    config = FormatterConfig(
        doc_delimiter_template="<doc-sep>",
        delimiter_content_sep=" ",
        doc_separator=" ",
        include_titles=False,  # PRIMERA doesn't use explicit titles
        truncation_strategy='drop_last',
    )
    
    return MultiDocFormatter(tokenizer=tokenizer, max_tokens=max_tokens, config=config)


def get_led_formatter(
    tokenizer: Optional[Union['PreTrainedTokenizer', str]] = None,
    max_tokens: int = 16384,
) -> MultiDocFormatter:
    """
    Get a formatter configured for LED (Longformer Encoder-Decoder).
    
    Args:
        tokenizer: Tokenizer instance or model name
        max_tokens: Maximum input length (default: 16384)
        
    Returns:
        Configured MultiDocFormatter
    """
    if isinstance(tokenizer, str):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    elif tokenizer is None and HAS_TRANSFORMERS:
        tokenizer = AutoTokenizer.from_pretrained('allenai/led-base-16384')
    
    config = FormatterConfig(
        doc_delimiter_template="[DOC_{i}]",
        delimiter_content_sep=" ",
        doc_separator=" ",
        include_titles=True,
        title_template="Title: {title}\n",
        truncation_strategy='drop_last',
    )
    
    return MultiDocFormatter(tokenizer=tokenizer, max_tokens=max_tokens, config=config)


def get_llm_formatter(
    tokenizer: Optional[Union['PreTrainedTokenizer', str]] = None,
    max_tokens: int = 4096,
    model_type: str = 'llama',
) -> MultiDocFormatter:
    """
    Get a formatter configured for LLM-based summarization.
    
    Uses a more verbose format suitable for instruction-tuned LLMs.
    
    Args:
        tokenizer: Tokenizer instance or model name
        max_tokens: Maximum input length
        model_type: Type of LLM ('llama', 'mistral', 'qwen')
        
    Returns:
        Configured MultiDocFormatter
    """
    if isinstance(tokenizer, str):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    
    config = FormatterConfig(
        doc_delimiter_template="### Document {i}:",
        delimiter_content_sep="\n",
        doc_separator="\n\n",
        include_titles=True,
        title_template="**{title}**\n",
        add_newline_after_doc=True,
        truncation_strategy='drop_last',
    )
    
    return MultiDocFormatter(tokenizer=tokenizer, max_tokens=max_tokens, config=config)


# =============================================================================
# Instruction Prompt Builder for LLM Summarization
# =============================================================================

# Default instruction prompt template
DEFAULT_INSTRUCTION_TEMPLATE = """You are a news editor.
Write a concise, factual summary by synthesizing the following Indian news articles.
Do not add information not present in the articles.

{multi_doc_text}

Summary:"""


def build_instruction_prompt(
    documents: List[str],
    titles: Optional[List[str]] = None,
    tokenizer: Optional[Union['PreTrainedTokenizer', 'PreTrainedTokenizerFast', str]] = None,
    max_tokens: Optional[int] = None,
    instruction_template: Optional[str] = None,
    doc_delimiter_template: str = "[DOC_{i}]",
    include_titles: bool = True,
    truncation_strategy: str = 'drop_last',
) -> str:
    """
    Build an instruction prompt for LLM-based multi-document summarization.
    
    This function wraps the formatted multi-document text with instruction
    context suitable for instruction-tuned LLMs like LLaMA, Mistral, Qwen, etc.
    
    Args:
        documents: List of document texts
        titles: Optional list of document titles
        tokenizer: HuggingFace tokenizer for token counting (or model name string)
        max_tokens: Maximum tokens for the multi-document portion.
                   Note: This does NOT include instruction tokens.
        instruction_template: Custom instruction template. Use {multi_doc_text}
                             as placeholder for the documents.
                             If None, uses the default Indian news summarization prompt.
        doc_delimiter_template: Template for document delimiters (default: "[DOC_{i}]")
        include_titles: Whether to include document titles
        truncation_strategy: How to handle truncation ('drop_last', 'truncate_last', 'proportional')
        
    Returns:
        Complete instruction prompt with documents embedded
        
    Example:
        >>> docs = ["Article one about politics...", "Article two about economy..."]
        >>> titles = ["Political Update", "Economic News"]
        >>> prompt = build_instruction_prompt(docs, titles)
        >>> print(prompt)
        You are a news editor.
        Write a concise, factual summary by synthesizing the following Indian news articles.
        Do not add information not present in the articles.
        
        [DOC_1] Title: Political Update
        Article one about politics... [DOC_2] Title: Economic News
        Article two about economy...
        
        Summary:
        
        >>> # With custom instruction
        >>> custom_template = "Summarize these articles:\\n{multi_doc_text}\\n\\nSummary:"
        >>> prompt = build_instruction_prompt(docs, instruction_template=custom_template)
    """
    # Use default template if not provided
    template = instruction_template or DEFAULT_INSTRUCTION_TEMPLATE
    
    # Build the multi-document text using existing function
    multi_doc_text = build_multidoc_input(
        documents=documents,
        titles=titles,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        doc_delimiter_template=doc_delimiter_template,
        include_titles=include_titles,
        truncation_strategy=truncation_strategy,
    )
    
    # Format the instruction prompt
    prompt = template.format(multi_doc_text=multi_doc_text)
    
    return prompt


def build_instruction_prompt_with_info(
    documents: List[str],
    titles: Optional[List[str]] = None,
    tokenizer: Optional[Union['PreTrainedTokenizer', 'PreTrainedTokenizerFast', str]] = None,
    max_tokens: Optional[int] = None,
    instruction_template: Optional[str] = None,
    doc_delimiter_template: str = "[DOC_{i}]",
    include_titles: bool = True,
) -> Tuple[str, dict]:
    """
    Build instruction prompt with additional information.
    
    Same as build_instruction_prompt but also returns metadata about
    the prompt construction.
    
    Args:
        documents: List of document texts
        titles: Optional list of document titles
        tokenizer: HuggingFace tokenizer for token counting
        max_tokens: Maximum tokens for document portion
        instruction_template: Custom instruction template
        doc_delimiter_template: Template for document delimiters
        include_titles: Whether to include titles
        
    Returns:
        Tuple of (prompt_string, info_dict)
        info_dict contains:
        - num_documents: Number of input documents
        - total_tokens: Total prompt tokens (if tokenizer provided)
        - doc_tokens: Tokens used by documents
        - instruction_tokens: Tokens used by instruction wrapper
    """
    template = instruction_template or DEFAULT_INSTRUCTION_TEMPLATE
    
    # Handle string tokenizer
    actual_tokenizer = None
    if isinstance(tokenizer, str):
        if HAS_TRANSFORMERS:
            actual_tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    elif tokenizer is not None:
        actual_tokenizer = tokenizer
    
    # Build multi-document text
    multi_doc_text = build_multidoc_input(
        documents=documents,
        titles=titles,
        tokenizer=actual_tokenizer,
        max_tokens=max_tokens,
        doc_delimiter_template=doc_delimiter_template,
        include_titles=include_titles,
    )
    
    # Build full prompt
    prompt = template.format(multi_doc_text=multi_doc_text)
    
    # Calculate token info
    info = {
        'num_documents': len(documents),
        'total_tokens': None,
        'doc_tokens': None,
        'instruction_tokens': None,
    }
    
    if actual_tokenizer is not None:
        doc_tokens = len(actual_tokenizer.encode(multi_doc_text, add_special_tokens=False))
        total_tokens = len(actual_tokenizer.encode(prompt, add_special_tokens=False))
        instruction_tokens = total_tokens - doc_tokens
        
        info['total_tokens'] = total_tokens
        info['doc_tokens'] = doc_tokens
        info['instruction_tokens'] = instruction_tokens
    
    return prompt, info


# =============================================================================
# Preset Instruction Prompts for Different Tasks
# =============================================================================

SUMMARIZATION_PROMPTS = {
    'default': DEFAULT_INSTRUCTION_TEMPLATE,
    
    'concise': """Summarize the following news articles in 2-3 sentences.

{multi_doc_text}

Summary:""",
    
    'detailed': """You are a professional news editor. Carefully read the following Indian news articles and write a comprehensive summary that:
1. Captures the main events and key facts
2. Maintains chronological order where relevant
3. Avoids redundancy between overlapping articles
4. Uses neutral, objective language

Articles:
{multi_doc_text}

Comprehensive Summary:""",
    
    'bullet_points': """Read the following news articles and extract the key points as a bullet-point summary.

{multi_doc_text}

Key Points:
•""",
    
    'headline': """Based on the following news articles, write a single headline that captures the main story.

{multi_doc_text}

Headline:""",
}


def get_instruction_prompt(
    documents: List[str],
    titles: Optional[List[str]] = None,
    prompt_style: str = 'default',
    tokenizer: Optional[Union['PreTrainedTokenizer', str]] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """
    Get an instruction prompt using a preset style.
    
    Args:
        documents: List of document texts
        titles: Optional list of document titles
        prompt_style: One of 'default', 'concise', 'detailed', 'bullet_points', 'headline'
        tokenizer: HuggingFace tokenizer for token counting
        max_tokens: Maximum tokens for document portion
        
    Returns:
        Formatted instruction prompt
        
    Example:
        >>> docs = ["News article 1...", "News article 2..."]
        >>> prompt = get_instruction_prompt(docs, prompt_style='concise')
    """
    if prompt_style not in SUMMARIZATION_PROMPTS:
        raise ValueError(
            f"Unknown prompt_style: {prompt_style}. "
            f"Available: {list(SUMMARIZATION_PROMPTS.keys())}"
        )
    
    template = SUMMARIZATION_PROMPTS[prompt_style]
    
    return build_instruction_prompt(
        documents=documents,
        titles=titles,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        instruction_template=template,
    )


# =============================================================================
# Example Usage and Testing
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Multi-Document Formatter Demo")
    print("=" * 60)

    
    # Sample documents
    docs = [
        "The stock market saw significant gains today as tech companies reported strong earnings. "
        "Major indices rose by over 2% in early trading.",
        
        "Technology sector leads the rally with Apple and Microsoft hitting new highs. "
        "Analysts remain optimistic about Q4 performance.",
        
        "Federal Reserve signals potential rate cuts in 2024, boosting investor confidence. "
        "Bond yields fell in response to the announcement."
    ]
    
    titles = [
        "Market Rally Continues",
        "Tech Stocks Surge",
        "Fed Signals Rate Cuts"
    ]
    
    # Basic usage without tokenizer
    print("\n--- Basic Usage (No Tokenizer) ---")
    result = build_multidoc_input(docs, titles)
    print(result)
    print(f"\nCharacter count: {len(result)}")
    
    # Usage with tokenizer (if transformers is available)
    if HAS_TRANSFORMERS:
        print("\n--- With HuggingFace Tokenizer ---")
        
        # Using model name string
        result = build_multidoc_input(
            docs, titles,
            max_tokens=200,
            tokenizer='facebook/bart-base'
        )
        print(result)
        
        # Using formatter class with info
        print("\n--- With Detailed Info ---")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('facebook/bart-base')
        
        formatter = MultiDocFormatter(tokenizer=tokenizer, max_tokens=150)
        formatted, info = formatter.format_with_info(docs, titles)
        
        print(f"Formatted text:\n{formatted}\n")
        print(f"Info: {info}")
        
        # PRIMERA-style formatting
        print("\n--- PRIMERA Style ---")
        primera_formatter = get_primera_formatter(tokenizer, max_tokens=200)
        result = primera_formatter.format(docs)
        print(result)
        
        # LLM-style formatting
        print("\n--- LLM Style ---")
        llm_formatter = get_llm_formatter(tokenizer, max_tokens=300)
        result = llm_formatter.format(docs, titles)
        print(result)
    else:
        print("\n[transformers not installed - skipping tokenizer examples]")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
