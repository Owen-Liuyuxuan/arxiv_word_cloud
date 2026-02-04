"""
N-gram extraction from tokenized text.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from loguru import logger

from .tokenizer import Token


class NgramExtractor:
    """
    Extracts 1-grams and 2-grams with hyphen handling.
    
    Handles special cases like:
    - "self-supervised" → treated as bigram ["self", "supervised"]
    - Minimum frequency filtering
    - Document frequency tracking
    """
    
    def __init__(
        self,
        max_n: int = 2,
        min_frequency: int = 5,
        handle_hyphens: bool = True,
        stopwords: Optional[Set[str]] = None,
        term_normalizer: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize the n-gram extractor.
        
        Args:
            max_n: Maximum n-gram size (1 or 2)
            min_frequency: Minimum frequency to include n-gram
            handle_hyphens: Treat hyphenated terms as bigrams
            stopwords: Additional stopwords to filter
            term_normalizer: Dict mapping variant terms to canonical forms
        """
        self.max_n = max_n
        self.min_frequency = min_frequency
        self.handle_hyphens = handle_hyphens
        self.stopwords = stopwords or set()
        self.term_normalizer = term_normalizer or {}
    
    @classmethod
    def from_config(cls, config) -> "NgramExtractor":
        """
        Create NgramExtractor from configuration.
        
        Args:
            config: Config object
            
        Returns:
            NgramExtractor instance
        """
        ngram_config = config.preprocessing.ngrams
        
        # Load stopwords if specified
        stopwords = set()
        stop_config = config.preprocessing.stopwords
        if stop_config.custom_file:
            stopwords_path = config.get_path(stop_config.custom_file)
            if stopwords_path.exists():
                with open(stopwords_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            stopwords.add(line.lower())
        
        # Load term normalizer from acronym mapping
        term_normalizer = {}
        acronym_config = config.preprocessing.acronym_resolution
        if acronym_config.mapping_file:
            mapping_path = config.get_path(acronym_config.mapping_file)
            if mapping_path.exists():
                term_normalizer = cls._load_term_normalizer(mapping_path)
        
        return cls(
            max_n=ngram_config.max_n,
            min_frequency=ngram_config.min_frequency,
            handle_hyphens=ngram_config.handle_hyphens,
            stopwords=stopwords,
            term_normalizer=term_normalizer,
        )
    
    @staticmethod
    def _load_term_normalizer(path: Path) -> Dict[str, str]:
        """Load term normalizer from acronym mapping JSON."""
        normalizer = {}
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Merge all mapping categories
            for key in ['acronyms_to_full_forms', 'spelling_variants', 'plural_to_singular']:
                if key in data:
                    for variant, canonical in data[key].items():
                        normalizer[variant.lower()] = canonical.lower()
            
            logger.info(f"Loaded {len(normalizer)} term normalizations from {path}")
        except Exception as e:
            logger.warning(f"Failed to load term normalizer: {e}")
        
        return normalizer
    
    def _normalize_term(self, term: str) -> str:
        """Normalize a term using the term normalizer mapping."""
        term_lower = term.lower()
        return self.term_normalizer.get(term_lower, term_lower)
    
    def extract(
        self,
        tokens: List[Token],
        max_n: Optional[int] = None,
    ) -> Dict[str, int]:
        """
        Extract n-grams with frequency counts.
        
        Args:
            tokens: List of Token objects
            max_n: Override default max_n
            
        Returns:
            Dict mapping n-gram string to frequency
        """
        max_n = max_n or self.max_n
        ngrams: Counter = Counter()
        
        # Extract lemmas, filtering stopwords and normalizing
        lemmas = []
        for t in tokens:
            normalized = self._normalize_term(t.lemma)
            if normalized not in self.stopwords:
                lemmas.append(normalized)
        
        # 1-grams
        for lemma in lemmas:
            if lemma not in self.stopwords:
                ngrams[lemma] += 1
        
        # 2-grams
        if max_n >= 2 and len(lemmas) >= 2:
            for i in range(len(lemmas) - 1):
                if (lemmas[i] not in self.stopwords and 
                    lemmas[i+1] not in self.stopwords):
                    if lemmas[i] == lemmas[i + 1]:
                        continue
                    bigram = f"{lemmas[i]} {lemmas[i+1]}"
                    # Normalize the bigram as well
                    bigram = self._normalize_term(bigram)
                    # Also check if the bigram itself is a stopword
                    if bigram not in self.stopwords:
                        ngrams[bigram] += 1
        
        # 3-grams (trigrams)
        if max_n >= 3 and len(lemmas) >= 3:
            for i in range(len(lemmas) - 2):
                # Check all three words are not stopwords
                if (lemmas[i] not in self.stopwords and 
                    lemmas[i+1] not in self.stopwords and
                    lemmas[i+2] not in self.stopwords):
                    # Skip if any adjacent words are the same
                    if lemmas[i] == lemmas[i+1] or lemmas[i+1] == lemmas[i+2]:
                        continue
                    trigram = f"{lemmas[i]} {lemmas[i+1]} {lemmas[i+2]}"
                    # Normalize the trigram as well
                    trigram = self._normalize_term(trigram)
                    # Check if the trigram itself is a stopword
                    if trigram not in self.stopwords:
                        ngrams[trigram] += 1
        
        return dict(ngrams)
    
    def extract_from_text(
        self,
        text: str,
        max_n: Optional[int] = None,
    ) -> Dict[str, int]:
        """
        Extract n-grams directly from text (simple tokenization).
        
        Uses basic whitespace tokenization, suitable for already-cleaned text.
        
        Args:
            text: Input text (should be pre-cleaned and lowercased)
            max_n: Maximum n-gram size
            
        Returns:
            Dict mapping n-gram to frequency
        """
        max_n = max_n or self.max_n
        ngrams: Counter = Counter()
        
        # Simple tokenization
        words = text.split()
        
        # Filter stopwords and short words
        filtered = [
            w for w in words
            if w not in self.stopwords and len(w) >= 2
        ]
        
        # 1-grams
        for word in filtered:
            ngrams[word] += 1
        
        # 2-grams
        if max_n >= 2:
            for i in range(len(filtered) - 1):
                if filtered[i] == filtered[i + 1]:
                    continue
                bigram = f"{filtered[i]} {filtered[i+1]}"
                # Also check if the bigram itself is a stopword
                if bigram not in self.stopwords:
                    ngrams[bigram] += 1
        
        # 3-grams (trigrams)
        if max_n >= 3:
            for i in range(len(filtered) - 2):
                if filtered[i] == filtered[i+1] or filtered[i+1] == filtered[i+2]:
                    continue
                trigram = f"{filtered[i]} {filtered[i+1]} {filtered[i+2]}"
                if trigram not in self.stopwords:
                    ngrams[trigram] += 1
        
        return dict(ngrams)
    
    def extract_from_documents(
        self,
        documents: List[List[Token]],
        min_doc_frequency: int = 2,
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
        """
        Extract n-grams from multiple documents with document frequency.
        
        Args:
            documents: List of token lists (one per document)
            min_doc_frequency: Minimum number of documents an n-gram must appear in
            
        Returns:
            Tuple of (term_frequencies, document_frequencies)
        """
        term_freq: Counter = Counter()
        doc_freq: Counter = Counter()
        
        for doc_tokens in documents:
            # Get n-grams for this document
            doc_ngrams = self.extract(doc_tokens)
            
            # Update term frequencies
            term_freq.update(doc_ngrams)
            
            # Update document frequencies (each ngram counted once per doc)
            doc_freq.update(doc_ngrams.keys())
        
        # Filter by document frequency
        if min_doc_frequency > 1:
            term_freq = Counter({
                ngram: freq
                for ngram, freq in term_freq.items()
                if doc_freq[ngram] >= min_doc_frequency
            })
            doc_freq = Counter({
                ngram: freq
                for ngram, freq in doc_freq.items()
                if freq >= min_doc_frequency
            })
        
        return dict(term_freq), dict(doc_freq)
    
    def filter_by_frequency(
        self,
        ngrams: Dict[str, int],
        min_freq: Optional[int] = None,
    ) -> Dict[str, int]:
        """
        Filter n-grams by minimum frequency.
        
        Args:
            ngrams: Dict of n-gram frequencies
            min_freq: Minimum frequency (default: self.min_frequency)
            
        Returns:
            Filtered n-gram dict
        """
        min_freq = min_freq or self.min_frequency
        return {
            ngram: freq
            for ngram, freq in ngrams.items()
            if freq >= min_freq
        }
    
    def get_top_ngrams(
        self,
        ngrams: Dict[str, int],
        top_n: int = 100,
    ) -> List[Tuple[str, int]]:
        """
        Get top N n-grams by frequency.
        
        Args:
            ngrams: Dict of n-gram frequencies
            top_n: Number of top n-grams to return
            
        Returns:
            List of (ngram, frequency) tuples sorted by frequency
        """
        sorted_ngrams = sorted(
            ngrams.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_ngrams[:top_n]
    
    def merge_ngram_dicts(
        self,
        *ngram_dicts: Dict[str, int],
    ) -> Dict[str, int]:
        """
        Merge multiple n-gram dictionaries.
        
        Args:
            ngram_dicts: Variable number of n-gram dicts to merge
            
        Returns:
            Merged dict with summed frequencies
        """
        merged: Counter = Counter()
        for ngram_dict in ngram_dicts:
            merged.update(ngram_dict)
        return dict(merged)
    
    def is_unigram(self, ngram: str) -> bool:
        """Check if n-gram is a unigram."""
        return ' ' not in ngram
    
    def is_bigram(self, ngram: str) -> bool:
        """Check if n-gram is a bigram."""
        return ' ' in ngram and ngram.count(' ') == 1
    
    def get_ngram_n(self, ngram: str) -> int:
        """Get the N value for an n-gram."""
        return ngram.count(' ') + 1
    
    def split_by_n(
        self,
        ngrams: Dict[str, int],
    ) -> Dict[int, Dict[str, int]]:
        """
        Split n-grams by their N value.
        
        Args:
            ngrams: Dict of n-gram frequencies
            
        Returns:
            Dict mapping N to dict of n-grams of that size
        """
        result: Dict[int, Dict[str, int]] = {}
        
        for ngram, freq in ngrams.items():
            n = self.get_ngram_n(ngram)
            if n not in result:
                result[n] = {}
            result[n][ngram] = freq
        
        return result
