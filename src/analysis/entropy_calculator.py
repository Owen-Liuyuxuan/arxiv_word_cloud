"""
Entropy calculation for measuring term temporal dispersion.
"""

from typing import Dict, List, Tuple

import numpy as np
from loguru import logger


class EntropyCalculator:
    """
    Computes Shannon entropy to measure term dispersion across time.
    
    High entropy: Term evenly distributed across periods (evergreen)
    Low entropy: Term concentrated in specific periods (era-specific)
    """
    
    def __init__(self, smoothing: float = 1e-10):
        """
        Initialize the entropy calculator.
        
        Args:
            smoothing: Small value to prevent log(0)
        """
        self.smoothing = smoothing
    
    @classmethod
    def from_config(cls, config) -> "EntropyCalculator":
        """
        Create EntropyCalculator from configuration.
        
        Args:
            config: Config object
            
        Returns:
            EntropyCalculator instance
        """
        return cls()
    
    def compute_entropy(
        self,
        term_frequencies: Dict[str, List[float]],
    ) -> Dict[str, float]:
        """
        Compute normalized entropy for each term.
        
        Entropy = -sum(p_i * log2(p_i)) for all windows
        Normalized to [0, 1] by dividing by max entropy (log2(n_windows))
        
        Args:
            term_frequencies: Dict mapping term to list of frequencies
                             (one per time window)
        
        Returns:
            Dict mapping term to normalized entropy score in [0, 1]
            0 = concentrated in one period
            1 = evenly distributed across all periods
        """
        if not term_frequencies:
            return {}
        
        # Determine number of windows
        n_windows = len(next(iter(term_frequencies.values())))
        if n_windows == 0:
            return {}
        
        max_entropy = np.log2(n_windows)
        
        entropies = {}
        
        for term, freqs in term_frequencies.items():
            # Compute probability distribution
            total = sum(freqs)
            
            if total <= self.smoothing:
                entropies[term] = 0.0
                continue
            
            probs = [f / total for f in freqs]
            
            # Compute Shannon entropy
            entropy = 0.0
            for p in probs:
                if p > self.smoothing:
                    entropy -= p * np.log2(p)
            
            # Normalize to [0, 1]
            normalized = entropy / max_entropy if max_entropy > 0 else 0.0
            entropies[term] = float(normalized)
        
        return entropies
    
    def compute_raw_entropy(
        self,
        frequencies: List[float],
    ) -> float:
        """
        Compute raw (non-normalized) entropy for a single term.
        
        Args:
            frequencies: List of frequencies across windows
            
        Returns:
            Raw Shannon entropy value
        """
        total = sum(frequencies)
        if total <= self.smoothing:
            return 0.0
        
        probs = [f / total for f in frequencies]
        
        entropy = 0.0
        for p in probs:
            if p > self.smoothing:
                entropy -= p * np.log2(p)
        
        return float(entropy)
    
    def classify_by_entropy(
        self,
        term_frequencies: Dict[str, List[float]],
        high_threshold: float = 0.7,
        low_threshold: float = 0.3,
    ) -> Dict[str, str]:
        """
        Classify terms by their entropy into categories.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            high_threshold: Above this = "evergreen"
            low_threshold: Below this = "era_specific"
            
        Returns:
            Dict mapping term to category
        """
        entropies = self.compute_entropy(term_frequencies)
        
        classifications = {}
        for term, entropy in entropies.items():
            if entropy >= high_threshold:
                classifications[term] = "evergreen"
            elif entropy <= low_threshold:
                classifications[term] = "era_specific"
            else:
                classifications[term] = "mixed"
        
        return classifications
    
    def get_most_concentrated(
        self,
        term_frequencies: Dict[str, List[float]],
        top_n: int = 50,
    ) -> List[Tuple[str, float, int]]:
        """
        Get terms most concentrated in specific periods.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            top_n: Number of terms to return
            
        Returns:
            List of (term, entropy, peak_window_idx) tuples
        """
        entropies = self.compute_entropy(term_frequencies)
        
        results = []
        for term, entropy in entropies.items():
            freqs = term_frequencies[term]
            peak_idx = int(np.argmax(freqs))
            results.append((term, entropy, peak_idx))
        
        # Sort by entropy ascending (most concentrated first)
        results.sort(key=lambda x: x[1])
        
        return results[:top_n]
    
    def get_most_distributed(
        self,
        term_frequencies: Dict[str, List[float]],
        top_n: int = 50,
    ) -> List[Tuple[str, float]]:
        """
        Get terms most evenly distributed across time.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            top_n: Number of terms to return
            
        Returns:
            List of (term, entropy) tuples
        """
        entropies = self.compute_entropy(term_frequencies)
        
        # Sort by entropy descending (most distributed first)
        sorted_terms = sorted(
            entropies.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        
        return sorted_terms[:top_n]
    
    def compute_gini_coefficient(
        self,
        frequencies: List[float],
    ) -> float:
        """
        Compute Gini coefficient as alternative dispersion measure.
        
        Gini = 0: Perfect equality (even distribution)
        Gini = 1: Perfect inequality (all in one period)
        
        Args:
            frequencies: List of frequencies across windows
            
        Returns:
            Gini coefficient in [0, 1]
        """
        if not frequencies or sum(frequencies) == 0:
            return 0.0
        
        freqs = np.array(sorted(frequencies))
        n = len(freqs)
        cumsum = np.cumsum(freqs)
        
        gini = (2 * np.sum((np.arange(1, n + 1) * freqs))) / (n * np.sum(freqs)) - (n + 1) / n
        
        return float(max(0.0, min(1.0, gini)))
    
    def compute_concentration_index(
        self,
        frequencies: List[float],
        k: int = 3,
    ) -> float:
        """
        Compute concentration index: fraction of total in top k windows.
        
        Args:
            frequencies: List of frequencies
            k: Number of top windows to consider
            
        Returns:
            Fraction of total frequency in top k windows
        """
        if not frequencies:
            return 0.0
        
        total = sum(frequencies)
        if total == 0:
            return 0.0
        
        sorted_freqs = sorted(frequencies, reverse=True)
        top_k_sum = sum(sorted_freqs[:k])
        
        return float(top_k_sum / total)
    
    def get_entropy_stats(
        self,
        term_frequencies: Dict[str, List[float]],
    ) -> Dict:
        """
        Get summary statistics for entropy distribution.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            
        Returns:
            Dict with entropy statistics
        """
        entropies = self.compute_entropy(term_frequencies)
        
        if not entropies:
            return {}
        
        values = list(entropies.values())
        
        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "n_terms": len(values),
            "n_high_entropy": sum(1 for v in values if v > 0.7),
            "n_low_entropy": sum(1 for v in values if v < 0.3),
        }
