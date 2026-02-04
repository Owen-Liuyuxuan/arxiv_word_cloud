"""Tests for analysis module."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis.burst_detector import BurstDetector
from src.analysis.entropy_calculator import EntropyCalculator
from src.analysis.term_scorer import CompositeScorer


class TestBurstDetector:
    """Tests for BurstDetector."""
    
    @pytest.fixture
    def detector(self):
        return BurstDetector(threshold=0.5, decline_threshold=-0.3)
    
    def test_detect_bursts(self, detector):
        """Test burst detection."""
        term_frequencies = {
            'transformer': [0, 0, 5, 20, 50, 100],  # Bursty
            'image': [100, 105, 98, 102, 99, 101],  # Stable
        }
        
        growth_rates = detector.detect_bursts(term_frequencies)
        
        # Transformer should have high growth rates
        assert max(growth_rates['transformer']) > 0.5
        
        # Image should have low growth rates
        assert max(abs(r) for r in growth_rates['image']) < 0.2
    
    def test_classify_terms(self, detector):
        """Test term classification."""
        term_frequencies = {
            'emerging': [10, 20, 40, 80],  # Doubling each period
            'declining': [80, 50, 30, 15],  # Declining
            'stable': [50, 52, 48, 51],  # Stable
        }
        
        classifications = detector.classify_terms(term_frequencies, window_idx=2)
        
        assert classifications['emerging'] == 'emerging'
        assert classifications['declining'] == 'declining'
        assert classifications['stable'] == 'stable'
    
    def test_momentum(self, detector):
        """Test momentum calculation."""
        term_frequencies = {
            'rising': [10, 15, 22, 33, 50],
            'falling': [50, 40, 30, 20, 10],
        }
        
        momentum = detector.compute_momentum(term_frequencies, lookback=3)
        
        assert momentum['rising'] > 0
        assert momentum['falling'] < 0


class TestEntropyCalculator:
    """Tests for EntropyCalculator."""
    
    @pytest.fixture
    def calculator(self):
        return EntropyCalculator()
    
    def test_compute_entropy(self, calculator):
        """Test entropy calculation."""
        term_frequencies = {
            'uniform': [10, 10, 10, 10],  # High entropy
            'concentrated': [40, 0, 0, 0],  # Low entropy
        }
        
        entropies = calculator.compute_entropy(term_frequencies)
        
        assert entropies['uniform'] > 0.9  # Close to 1
        assert entropies['concentrated'] < 0.1  # Close to 0
    
    def test_classify_by_entropy(self, calculator):
        """Test entropy classification."""
        term_frequencies = {
            'evergreen': [25, 25, 25, 25],
            'era_specific': [100, 0, 0, 0],
            'mixed': [30, 20, 30, 20],
        }
        
        classifications = calculator.classify_by_entropy(
            term_frequencies,
            high_threshold=0.7,
            low_threshold=0.3,
        )
        
        assert classifications['evergreen'] == 'evergreen'
        assert classifications['era_specific'] == 'era_specific'
    
    def test_gini_coefficient(self, calculator):
        """Test Gini coefficient calculation."""
        even = [25, 25, 25, 25]  # Perfect equality
        uneven = [100, 0, 0, 0]  # Perfect inequality
        
        gini_even = calculator.compute_gini_coefficient(even)
        gini_uneven = calculator.compute_gini_coefficient(uneven)
        
        assert gini_even < 0.1  # Should be close to 0
        assert gini_uneven > 0.7  # Should be high


class TestCompositeScorer:
    """Tests for CompositeScorer."""
    
    @pytest.fixture
    def scorer(self):
        return CompositeScorer(alpha=0.6, beta=0.3, gamma=0.1)
    
    def test_compute_scores(self, scorer):
        """Test composite score computation."""
        tfidf_scores = {'term_a': 0.8, 'term_b': 0.4}
        burst_scores = {'term_a': 0.5, 'term_b': 0.2}
        entropy_scores = {'term_a': 0.3, 'term_b': 0.7}
        
        scores = scorer.compute_scores(tfidf_scores, burst_scores, entropy_scores)
        
        # Term A should have higher score (high TF-IDF, high burst, low entropy)
        assert scores['term_a'] > scores['term_b']
    
    def test_get_top_terms(self, scorer):
        """Test top terms extraction."""
        composite_scores = {
            'top': 0.9,
            'middle': 0.5,
            'bottom': 0.1,
        }
        
        top = scorer.get_top_terms(composite_scores, top_n=2)
        
        assert len(top) == 2
        assert top[0][0] == 'top'
        assert top[1][0] == 'middle'
    
    def test_weights_sum(self, scorer):
        """Test that weights info is accessible."""
        info = scorer.get_weights_info()
        
        assert 'alpha' in info
        assert 'beta' in info
        assert 'gamma' in info
        assert abs(info['total'] - 1.0) < 0.01


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
