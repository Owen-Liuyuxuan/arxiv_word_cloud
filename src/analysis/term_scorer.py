"""
Composite term scoring combining multiple metrics.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


class CompositeScorer:
    """
    Combines multiple metrics into final term scores for visualization.
    
    Score = α·TF-IDF + β·Burst + γ·(1 - Entropy)
    
    Where:
    - α = TF-IDF weight (importance in period)
    - β = Burst weight (trending status)
    - γ = Entropy weight (era-specificity)
    """
    
    def __init__(
        self,
        alpha: float = 0.6,
        beta: float = 0.3,
        gamma: float = 0.1,
    ):
        """
        Initialize the composite scorer.
        
        Args:
            alpha: TF-IDF weight
            beta: Burst weight
            gamma: Entropy weight
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Validate weights
        total = alpha + beta + gamma
        if abs(total - 1.0) > 0.01:
            logger.warning(
                f"Weights sum to {total:.2f}, not 1.0. "
                "Consider normalizing for interpretability."
            )
    
    @classmethod
    def from_config(cls, config) -> "CompositeScorer":
        """
        Create CompositeScorer from configuration.
        
        Args:
            config: Config object
            
        Returns:
            CompositeScorer instance
        """
        score_config = config.analysis.composite_score
        return cls(
            alpha=score_config.alpha,
            beta=score_config.beta,
            gamma=score_config.gamma,
        )
    
    def _filter_invalid_terms(
        self,
        composite_scores: Dict[str, float],
        min_length: int = 3,
        acronym_whitelist: Optional[set] = None,
    ) -> Dict[str, float]:
        """
        Filter out invalid terms after scoring.
        
        Args:
            composite_scores: Dict of composite scores
            min_length: Minimum term length (chars)
            acronym_whitelist: Set of valid short terms (e.g., {"ai", "ml", "3d"})
            
        Returns:
            Filtered scores dict
        """
        if acronym_whitelist is None:
            acronym_whitelist = {"ai", "ml", "cv", "2d", "3d", "gan", "cnn", "rnn", 
                                "lstm", "bert", "gpt", "vit", "nlp", "slam", "lidar"}
        
        filtered = {}
        
        for term, score in composite_scores.items():
            # Skip single character terms
            if len(term) == 1:
                continue
            
            # Skip if all digits
            if term.isdigit():
                continue
            
            # Skip very short terms unless in whitelist
            if len(term) < min_length and term.lower() not in acronym_whitelist:
                continue
            
            # Skip terms that are just punctuation or special characters
            if not any(c.isalnum() for c in term):
                continue
            
            filtered[term] = score
        
        return filtered
    
    def compute_scores(
        self,
        tfidf_scores: Dict[str, float],
        burst_scores: Dict[str, float],
        entropy_scores: Dict[str, float],
        normalize: bool = True,
        filter_terms: bool = True,
    ) -> Dict[str, float]:
        """
        Compute composite scores for each term.
        
        Args:
            tfidf_scores: Dict mapping term to TF-IDF score
            burst_scores: Dict mapping term to burst/growth rate
            entropy_scores: Dict mapping term to normalized entropy
            normalize: Whether to normalize component scores to [0, 1]
            filter_terms: Whether to apply post-scoring filters
            
        Returns:
            Dict mapping term to composite score
        """
        # Get all terms
        all_terms = (
            set(tfidf_scores.keys()) |
            set(burst_scores.keys()) |
            set(entropy_scores.keys())
        )
        
        if normalize:
            tfidf_scores = self._normalize_scores(tfidf_scores)
            burst_scores = self._normalize_scores(burst_scores)
            # Entropy is already normalized to [0, 1]
        
        composite_scores = {}
        
        for term in all_terms:
            tfidf = tfidf_scores.get(term, 0.0)
            burst = burst_scores.get(term, 0.0)
            entropy = entropy_scores.get(term, 0.5)  # Default to medium
            
            # Composite formula
            # Note: (1 - entropy) so low entropy (concentrated) gets higher weight
            score = (
                self.alpha * tfidf +
                self.beta * burst +
                self.gamma * (1 - entropy)
            )
            
            composite_scores[term] = score
        
        # Apply post-scoring filters
        if filter_terms:
            composite_scores = self._filter_invalid_terms(composite_scores)
        
        return composite_scores
    
    def _normalize_scores(
        self,
        scores: Dict[str, float],
        method: str = "minmax",
    ) -> Dict[str, float]:
        """
        Normalize scores to [0, 1] range.
        
        Args:
            scores: Dict of raw scores
            method: Normalization method ("minmax" or "zscore")
            
        Returns:
            Normalized scores
        """
        if not scores:
            return {}
        
        values = np.array(list(scores.values()))
        
        if method == "minmax":
            min_val = values.min()
            max_val = values.max()
            range_val = max_val - min_val
            
            if range_val == 0:
                return {term: 0.5 for term in scores}
            
            return {
                term: (score - min_val) / range_val
                for term, score in scores.items()
            }
        
        elif method == "zscore":
            mean = values.mean()
            std = values.std()
            
            if std == 0:
                return {term: 0.5 for term in scores}
            
            # Z-score then sigmoid to [0, 1]
            return {
                term: 1 / (1 + np.exp(-(score - mean) / std))
                for term, score in scores.items()
            }
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def get_top_terms(
        self,
        composite_scores: Dict[str, float],
        top_n: int = 150,
    ) -> List[Tuple[str, float]]:
        """
        Get top terms by composite score.
        
        Args:
            composite_scores: Dict of composite scores
            top_n: Number of terms to return
            
        Returns:
            List of (term, score) tuples sorted descending
        """
        sorted_terms = sorted(
            composite_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_terms[:top_n]
    
    def compute_scores_for_window(
        self,
        tfidf_by_term: Dict[str, float],
        burst_by_term: Dict[str, float],
        entropy_by_term: Dict[str, float],
        top_n: int = 150,
    ) -> List[Dict]:
        """
        Compute and return formatted scores for a time window.
        
        Args:
            tfidf_by_term: TF-IDF scores
            burst_by_term: Burst scores
            entropy_by_term: Entropy scores
            top_n: Number of top terms
            
        Returns:
            List of term info dicts with scores and rank
        """
        composite = self.compute_scores(
            tfidf_by_term,
            burst_by_term,
            entropy_by_term,
        )
        
        top_terms = self.get_top_terms(composite, top_n)
        
        results = []
        for rank, (term, score) in enumerate(top_terms, 1):
            results.append({
                "term": term,
                "composite_score": score,
                "tfidf_score": tfidf_by_term.get(term, 0.0),
                "burst_score": burst_by_term.get(term, 0.0),
                "entropy_score": entropy_by_term.get(term, 0.5),
                "rank": rank,
            })
        
        return results
    
    def compute_all_windows(
        self,
        tfidf_by_window: Dict[str, Dict[str, float]],
        burst_by_window: Dict[str, Dict[str, float]],
        entropy_by_term: Dict[str, float],
        top_n: int = 150,
    ) -> Dict[str, List[Dict]]:
        """
        Compute scores for all time windows.
        
        Args:
            tfidf_by_window: TF-IDF scores by window
            burst_by_window: Burst scores by window
            entropy_by_term: Entropy scores (time-invariant)
            top_n: Number of top terms per window
            
        Returns:
            Dict mapping window_id to list of term info dicts
        """
        results = {}
        
        for window_id in tfidf_by_window:
            tfidf = tfidf_by_window.get(window_id, {})
            burst = burst_by_window.get(window_id, {})
            
            results[window_id] = self.compute_scores_for_window(
                tfidf,
                burst,
                entropy_by_term,
                top_n,
            )
        
        return results
    
    def explain_score(
        self,
        term: str,
        tfidf_score: float,
        burst_score: float,
        entropy_score: float,
    ) -> str:
        """
        Generate human-readable explanation of a term's score.
        
        Args:
            term: The term
            tfidf_score: Normalized TF-IDF
            burst_score: Normalized burst score
            entropy_score: Entropy score
            
        Returns:
            Explanation string
        """
        composite = (
            self.alpha * tfidf_score +
            self.beta * burst_score +
            self.gamma * (1 - entropy_score)
        )
        
        explanations = []
        
        # TF-IDF interpretation
        if tfidf_score > 0.7:
            explanations.append("highly important in this period")
        elif tfidf_score < 0.3:
            explanations.append("relatively uncommon")
        
        # Burst interpretation
        if burst_score > 0.5:
            explanations.append("rapidly emerging")
        elif burst_score < -0.3:
            explanations.append("declining in usage")
        
        # Entropy interpretation
        if entropy_score < 0.3:
            explanations.append("era-specific term")
        elif entropy_score > 0.7:
            explanations.append("evergreen term")
        
        explanation = f"'{term}' (score: {composite:.3f}): "
        if explanations:
            explanation += ", ".join(explanations)
        else:
            explanation += "typical term"
        
        return explanation
    
    def get_weights_info(self) -> Dict:
        """Get information about current weight configuration."""
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "total": self.alpha + self.beta + self.gamma,
            "interpretation": {
                "alpha": "Weight for TF-IDF (period importance)",
                "beta": "Weight for burst (trending status)",
                "gamma": "Weight for (1-entropy) (era-specificity)",
            }
        }
