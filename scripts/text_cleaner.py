#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Text Cleaning Utilities for NewsSumm Dataset

This module provides text cleaning functions:
- HTML tag removal
- Extra whitespace normalization
- Unicode normalization

Note: This module does NOT:
- Aggressively truncate text
- Remove named entities
"""

import re
import unicodedata
from typing import List, Optional


class TextCleaner:
    """
    Text cleaning utilities for preprocessing news articles.
    
    This class provides methods for cleaning text data without
    losing important information like named entities.
    """
    
    # Common HTML entities mapping
    HTML_ENTITIES = {
        '&nbsp;': ' ',
        '&amp;': '&',
        '&lt;': '<',
        '&gt;': '>',
        '&quot;': '"',
        '&apos;': "'",
        '&copy;': '©',
        '&reg;': '®',
        '&trade;': '™',
        '&mdash;': '—',
        '&ndash;': '–',
        '&ldquo;': '"',
        '&rdquo;': '"',
        '&lsquo;': ''',
        '&rsquo;': ''',
        '&hellip;': '…',
    }
    
    # Unicode replacements for normalization
    UNICODE_REPLACEMENTS = {
        '\u2018': "'",   # Left single quotation mark
        '\u2019': "'",   # Right single quotation mark
        '\u201a': "'",   # Single low-9 quotation mark
        '\u201b': "'",   # Single high-reversed-9 quotation mark
        '\u201c': '"',   # Left double quotation mark
        '\u201d': '"',   # Right double quotation mark
        '\u201e': '"',   # Double low-9 quotation mark
        '\u201f': '"',   # Double high-reversed-9 quotation mark
        '\u2013': '-',   # En dash
        '\u2014': '-',   # Em dash
        '\u2015': '-',   # Horizontal bar
        '\u2026': '...',  # Ellipsis
        '\xa0': ' ',     # Non-breaking space
        '\u00a0': ' ',   # Non-breaking space (alternative)
        '\u2002': ' ',   # En space
        '\u2003': ' ',   # Em space
        '\u2004': ' ',   # Three-per-em space
        '\u2005': ' ',   # Four-per-em space
        '\u2006': ' ',   # Six-per-em space
        '\u2007': ' ',   # Figure space
        '\u2008': ' ',   # Punctuation space
        '\u2009': ' ',   # Thin space
        '\u200a': ' ',   # Hair space
        '\u200b': '',    # Zero-width space
        '\u200c': '',    # Zero-width non-joiner
        '\u200d': '',    # Zero-width joiner
        '\ufeff': '',    # Byte order mark
        '\u2028': '\n',  # Line separator
        '\u2029': '\n\n',  # Paragraph separator
    }
    
    def __init__(self, lowercase: bool = False, remove_urls: bool = False):
        """
        Initialize the TextCleaner.
        
        Args:
            lowercase: If True, convert text to lowercase
            remove_urls: If True, remove URLs from text
        """
        self.lowercase = lowercase
        self.remove_urls = remove_urls
    
    @staticmethod
    def remove_html_tags(text: str) -> str:
        """
        Remove HTML tags from text.
        
        This function removes:
        - All HTML/XML tags (e.g., <p>, <div>, </span>)
        - HTML comments (<!-- ... -->)
        - CDATA sections
        - Script and style content
        
        Args:
            text: Input text containing HTML
            
        Returns:
            Text with HTML tags removed
        """
        if not isinstance(text, str):
            return ""
        
        # Remove script and style elements entirely
        text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)
        
        # Remove HTML comments
        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
        
        # Remove CDATA sections
        text = re.sub(r'<!\[CDATA\[.*?\]\]>', '', text, flags=re.DOTALL)
        
        # Remove all HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        return text
    
    @classmethod
    def decode_html_entities(cls, text: str) -> str:
        """
        Decode HTML entities to their corresponding characters.
        
        Args:
            text: Text containing HTML entities
            
        Returns:
            Text with HTML entities decoded
        """
        if not isinstance(text, str):
            return ""
        
        # Replace named HTML entities
        for entity, char in cls.HTML_ENTITIES.items():
            text = text.replace(entity, char)
        
        # Replace numeric HTML entities (decimal)
        def replace_decimal(match):
            try:
                return chr(int(match.group(1)))
            except (ValueError, OverflowError):
                return match.group(0)
        
        text = re.sub(r'&#(\d+);', replace_decimal, text)
        
        # Replace numeric HTML entities (hexadecimal)
        def replace_hex(match):
            try:
                return chr(int(match.group(1), 16))
            except (ValueError, OverflowError):
                return match.group(0)
        
        text = re.sub(r'&#x([0-9a-fA-F]+);', replace_hex, text)
        
        return text
    
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """
        Normalize whitespace without aggressive truncation.
        
        This function:
        - Replaces multiple spaces/tabs with single space
        - Normalizes multiple newlines to double newline (preserves paragraphs)
        - Strips leading/trailing whitespace
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized whitespace
        """
        if not isinstance(text, str):
            return ""
        
        # Replace tabs with spaces
        text = text.replace('\t', ' ')
        
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Replace multiple newlines with double newline (preserve paragraph structure)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove spaces at the beginning/end of lines
        lines = text.split('\n')
        lines = [line.strip() for line in lines]
        text = '\n'.join(lines)
        
        # Remove empty lines at start/end
        text = text.strip()
        
        return text
    
    @classmethod
    def normalize_unicode(cls, text: str) -> str:
        """
        Normalize unicode characters.
        
        This function:
        - Applies NFC normalization (composed characters)
        - Replaces common problematic unicode characters
        
        Args:
            text: Input text
            
        Returns:
            Unicode-normalized text
        """
        if not isinstance(text, str):
            return ""
        
        # Apply NFC normalization (canonical decomposition + canonical composition)
        text = unicodedata.normalize('NFC', text)
        
        # Replace common problematic characters
        for old, new in cls.UNICODE_REPLACEMENTS.items():
            text = text.replace(old, new)
        
        return text
    
    @staticmethod
    def remove_urls(text: str) -> str:
        """
        Remove URLs from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with URLs removed
        """
        if not isinstance(text, str):
            return ""
        
        # Remove http/https URLs
        text = re.sub(r'https?://\S+', '', text)
        
        # Remove www URLs
        text = re.sub(r'www\.\S+', '', text)
        
        return text
    
    @staticmethod
    def remove_email_addresses(text: str) -> str:
        """
        Remove email addresses from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with email addresses removed
        """
        if not isinstance(text, str):
            return ""
        
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        
        return text
    
    def clean_text(self, text: str) -> str:
        """
        Apply all cleaning steps to text.
        
        The cleaning pipeline:
        1. Remove HTML tags
        2. Decode HTML entities
        3. Normalize unicode
        4. Remove URLs (if enabled)
        5. Normalize whitespace
        6. Convert to lowercase (if enabled)
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Step 1: Remove HTML tags
        text = self.remove_html_tags(text)
        
        # Step 2: Decode HTML entities
        text = self.decode_html_entities(text)
        
        # Step 3: Normalize unicode
        text = self.normalize_unicode(text)
        
        # Step 4: Remove URLs (optional)
        if self.remove_urls:
            text = self.remove_urls(text)
        
        # Step 5: Normalize whitespace
        text = self.normalize_whitespace(text)
        
        # Step 6: Lowercase (optional)
        if self.lowercase:
            text = text.lower()
        
        return text
    
    def clean_batch(self, texts: List[str]) -> List[str]:
        """
        Clean a batch of texts.
        
        Args:
            texts: List of texts to clean
            
        Returns:
            List of cleaned texts
        """
        return [self.clean_text(text) for text in texts]


def clean_text(text: str, lowercase: bool = False, remove_urls: bool = False) -> str:
    """
    Convenience function to clean text.
    
    Args:
        text: Input text
        lowercase: If True, convert to lowercase
        remove_urls: If True, remove URLs
        
    Returns:
        Cleaned text
    """
    cleaner = TextCleaner(lowercase=lowercase, remove_urls=remove_urls)
    return cleaner.clean_text(text)


def clean_batch(texts: List[str], lowercase: bool = False, remove_urls: bool = False) -> List[str]:
    """
    Convenience function to clean a batch of texts.
    
    Args:
        texts: List of texts to clean
        lowercase: If True, convert to lowercase
        remove_urls: If True, remove URLs
        
    Returns:
        List of cleaned texts
    """
    cleaner = TextCleaner(lowercase=lowercase, remove_urls=remove_urls)
    return cleaner.clean_batch(texts)


# Example usage and testing
if __name__ == '__main__':
    # Test cases
    test_texts = [
        # HTML tags
        "<p>This is a <strong>test</strong> paragraph.</p>",
        
        # HTML entities
        "AT&amp;T &mdash; Breaking News &ldquo;quoted&rdquo;",
        
        # Unicode issues
        "Smart quotes: "hello" and 'world'",
        
        # Whitespace issues
        "Multiple    spaces   and\n\n\n\nmany newlines",
        
        # Mixed content
        """
        <div class="article">
            <h1>Breaking News &mdash; Update</h1>
            <p>The company said &ldquo;we are excited&rdquo; about the new product.</p>
            <p>Visit https://example.com for more info.</p>
        </div>
        """,
    ]
    
    cleaner = TextCleaner(remove_urls=True)
    
    print("=" * 60)
    print("Text Cleaning Test Results")
    print("=" * 60)
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n--- Test {i} ---")
        print(f"Original:\n{repr(text)}")
        cleaned = cleaner.clean_text(text)
        print(f"\nCleaned:\n{repr(cleaned)}")
        print()
