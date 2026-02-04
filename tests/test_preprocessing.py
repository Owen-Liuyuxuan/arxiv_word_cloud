"""Tests for preprocessing module."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.text_cleaner import TextCleaner
from src.preprocessing.ngram_extractor import NgramExtractor


class TestTextCleaner:
    """Tests for TextCleaner."""
    
    @pytest.fixture
    def cleaner(self):
        return TextCleaner()
    
    def test_remove_latex_math(self, cleaner):
        """Test LaTeX math removal."""
        text = "The loss function is $L = \\sum_{i=1}^{n} x_i$ where n is the batch size."
        cleaned = cleaner.clean(text)
        
        assert '$' not in cleaned
        assert 'loss function' in cleaned.lower()
    
    def test_remove_latex_commands(self, cleaner):
        """Test LaTeX command removal."""
        text = r"We use \textbf{bold text} and \cite{author2020} for references."
        cleaned = cleaner.clean(text)
        
        assert '\\textbf' not in cleaned
        assert '\\cite' not in cleaned
        assert 'bold text' in cleaned
    
    def test_normalize_whitespace(self, cleaner):
        """Test whitespace normalization."""
        text = "Multiple    spaces\n\nand   newlines"
        cleaned = cleaner.clean(text)
        
        assert '  ' not in cleaned
        assert '\n' not in cleaned
    
    def test_lowercase(self, cleaner):
        """Test lowercase conversion."""
        text = "UPPERCASE text"
        cleaned = cleaner.clean(text)
        
        assert cleaned == "uppercase text"
    
    def test_remove_urls(self, cleaner):
        """Test URL removal."""
        text = "Visit https://arxiv.org for more info"
        cleaned = cleaner.clean(text)
        
        assert 'https://' not in cleaned
        assert 'arxiv.org' not in cleaned


class TestNgramExtractor:
    """Tests for NgramExtractor."""
    
    @pytest.fixture
    def extractor(self):
        return NgramExtractor(min_frequency=1)
    
    def test_extract_from_text(self, extractor):
        """Test n-gram extraction from text."""
        text = "deep learning neural network deep learning"
        ngrams = extractor.extract_from_text(text)
        
        assert 'deep' in ngrams
        assert 'learning' in ngrams
        assert 'deep learning' in ngrams
        assert ngrams['deep'] == 2
        assert ngrams['deep learning'] == 2
    
    def test_bigram_extraction(self, extractor):
        """Test bigram extraction."""
        text = "transformer attention mechanism"
        ngrams = extractor.extract_from_text(text, max_n=2)
        
        assert 'transformer' in ngrams
        assert 'transformer attention' in ngrams
        assert 'attention mechanism' in ngrams
    
    def test_unigram_only(self, extractor):
        """Test unigram-only extraction."""
        text = "deep learning neural network"
        ngrams = extractor.extract_from_text(text, max_n=1)
        
        assert 'deep' in ngrams
        assert 'deep learning' not in ngrams
    
    def test_is_unigram(self, extractor):
        """Test unigram detection."""
        assert extractor.is_unigram('neural')
        assert not extractor.is_unigram('neural network')
    
    def test_is_bigram(self, extractor):
        """Test bigram detection."""
        assert extractor.is_bigram('neural network')
        assert not extractor.is_bigram('neural')
        assert not extractor.is_bigram('neural network architecture')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
