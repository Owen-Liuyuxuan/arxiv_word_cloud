"""
Burst detection for identifying emerging and declining terms.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


class BurstDetector:
    """
    Detects bursty terms using growth rate analysis.
    
    Identifies:
    - Emerging terms: High positive growth rate
    - Declining terms: High negative growth rate
    - Stable terms: Low absolute growth rate
    """
    
    def __init__(
        self,
        threshold: float = 0.5,
        decline_threshold: float = -0.3,
        smoothing: float = 1e-6,
    ):
        """
        Initialize the burst detector.
        
        Args:
            threshold: Minimum growth rate for "emerging" (default: 50%)
            decline_threshold: Maximum growth rate for "declining" (default: -30%)
            smoothing: Epsilon for division stability
        """
        self.threshold = threshold
        self.decline_threshold = decline_threshold
        self.smoothing = smoothing
    
    @classmethod
    def from_config(cls, config) -> "BurstDetector":
        """
        Create BurstDetector from configuration.
        
        Args:
            config: Config object
            
        Returns:
            BurstDetector instance
        """
        burst_config = config.analysis.burst_detection
        return cls(
            threshold=burst_config.threshold,
            decline_threshold=burst_config.decline_threshold,
        )
    
    def detect_bursts(
        self,
        term_frequencies: Dict[str, List[float]],
    ) -> Dict[str, List[float]]:
        """
        Compute growth rates for each term across time.
        
        Growth rate at time t = (freq_t - freq_{t-1}) / freq_{t-1}
        
        Args:
            term_frequencies: Dict mapping term to list of frequencies
                             (one per time window)
        
        Returns:
            Dict mapping term to list of growth rates
            (length = len(frequencies) - 1)
        """
        growth_rates = {}
        
        for term, freqs in term_frequencies.items():
            if len(freqs) < 2:
                growth_rates[term] = []
                continue
            
            rates = []
            for i in range(1, len(freqs)):
                prev = freqs[i - 1]
                curr = freqs[i]
                
                if prev > self.smoothing:
                    rate = (curr - prev) / prev
                elif curr > self.smoothing:
                    # Term appeared for the first time
                    rate = float('inf')
                else:
                    rate = 0.0
                
                # Cap infinite rates for practical use
                if rate == float('inf'):
                    rate = 10.0  # 1000% growth cap
                elif rate == float('-inf'):
                    rate = -1.0  # -100% decline cap
                
                rates.append(rate)
            
            growth_rates[term] = rates
        
        return growth_rates
    
    def get_burst_scores(
        self,
        term_frequencies: Dict[str, List[float]],
        window_idx: int,
    ) -> Dict[str, float]:
        """
        Get burst scores for terms at a specific window.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            window_idx: Index of the target window (1-indexed for growth)
            
        Returns:
            Dict mapping term to burst score at that window
        """
        growth_rates = self.detect_bursts(term_frequencies)
        
        burst_scores = {}
        for term, rates in growth_rates.items():
            # Adjust for growth rates being one shorter than frequencies
            rate_idx = window_idx - 1
            if 0 <= rate_idx < len(rates):
                burst_scores[term] = rates[rate_idx]
            else:
                burst_scores[term] = 0.0
        
        return burst_scores
    
    def get_emerging_terms(
        self,
        term_frequencies: Dict[str, List[float]],
        window_idx: int,
        top_n: int = 50,
    ) -> List[Tuple[str, float]]:
        """
        Get top emerging terms at a specific window.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            window_idx: Target window index
            top_n: Number of top terms to return
            
        Returns:
            List of (term, growth_rate) tuples for emerging terms
        """
        burst_scores = self.get_burst_scores(term_frequencies, window_idx)
        
        # Filter to emerging terms
        emerging = [
            (term, rate) for term, rate in burst_scores.items()
            if rate >= self.threshold
        ]
        
        # Sort by growth rate descending
        emerging.sort(key=lambda x: x[1], reverse=True)
        
        return emerging[:top_n]
    
    def get_declining_terms(
        self,
        term_frequencies: Dict[str, List[float]],
        window_idx: int,
        top_n: int = 50,
    ) -> List[Tuple[str, float]]:
        """
        Get top declining terms at a specific window.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            window_idx: Target window index
            top_n: Number of top terms to return
            
        Returns:
            List of (term, growth_rate) tuples for declining terms
        """
        burst_scores = self.get_burst_scores(term_frequencies, window_idx)
        
        # Filter to declining terms
        declining = [
            (term, rate) for term, rate in burst_scores.items()
            if rate <= self.decline_threshold
        ]
        
        # Sort by growth rate ascending (most negative first)
        declining.sort(key=lambda x: x[1])
        
        return declining[:top_n]
    
    def classify_terms(
        self,
        term_frequencies: Dict[str, List[float]],
        window_idx: int,
    ) -> Dict[str, str]:
        """
        Classify terms as emerging, declining, or stable.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            window_idx: Target window index
            
        Returns:
            Dict mapping term to category ("emerging", "declining", "stable")
        """
        burst_scores = self.get_burst_scores(term_frequencies, window_idx)
        
        classifications = {}
        for term, rate in burst_scores.items():
            if rate >= self.threshold:
                classifications[term] = "emerging"
            elif rate <= self.decline_threshold:
                classifications[term] = "declining"
            else:
                classifications[term] = "stable"
        
        return classifications
    
    def compute_momentum(
        self,
        term_frequencies: Dict[str, List[float]],
        lookback: int = 3,
    ) -> Dict[str, float]:
        """
        Compute momentum score based on recent growth trend.
        
        Averages growth rates over lookback periods.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            lookback: Number of periods to average
            
        Returns:
            Dict mapping term to momentum score
        """
        growth_rates = self.detect_bursts(term_frequencies)
        
        momentum = {}
        for term, rates in growth_rates.items():
            if len(rates) >= lookback:
                # Average of recent growth rates
                recent_rates = rates[-lookback:]
                momentum[term] = np.mean(recent_rates)
            elif len(rates) > 0:
                momentum[term] = np.mean(rates)
            else:
                momentum[term] = 0.0
        
        return momentum
    
    def find_peak_window(
        self,
        frequencies: List[float],
    ) -> int:
        """
        Find the window index where a term peaked.
        
        Args:
            frequencies: List of term frequencies over time
            
        Returns:
            Index of peak window
        """
        if not frequencies:
            return -1
        return int(np.argmax(frequencies))
    
    def get_term_trajectory(
        self,
        term: str,
        term_frequencies: Dict[str, List[float]],
    ) -> Dict:
        """
        Get detailed trajectory information for a term.
        
        Args:
            term: Term to analyze
            term_frequencies: All term frequencies
            
        Returns:
            Dict with trajectory information
        """
        if term not in term_frequencies:
            return {"error": f"Term '{term}' not found"}
        
        freqs = term_frequencies[term]
        growth_rates = self.detect_bursts({term: freqs})[term]
        
        # Find first appearance (non-zero)
        first_appearance = -1
        for i, f in enumerate(freqs):
            if f > self.smoothing:
                first_appearance = i
                break
        
        peak_window = self.find_peak_window(freqs)
        
        return {
            "term": term,
            "frequencies": freqs,
            "growth_rates": growth_rates,
            "first_appearance": first_appearance,
            "peak_window": peak_window,
            "peak_frequency": freqs[peak_window] if peak_window >= 0 else 0,
            "total_growth": (freqs[-1] - freqs[0]) / (freqs[0] + self.smoothing) if freqs else 0,
            "average_growth": np.mean(growth_rates) if growth_rates else 0,
        }
