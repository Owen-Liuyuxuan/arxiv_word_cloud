"""
Word cloud layout generation.
"""

import colorsys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


class WordCloudGenerator:
    """
    Generates word cloud layouts for visualization.
    
    Uses the wordcloud library for layout computation and
    provides score-based color mapping.
    """
    
    def __init__(
        self,
        width: int = 1200,
        height: int = 800,
        max_words: int = 150,
        background_color: str = "white",
        min_font_size: int = 10,
        max_font_size: int = 80,
        relative_scaling: float = 0.5,
        color_low: str = "#3498db",
        color_high: str = "#e74c3c",
    ):
        """
        Initialize the word cloud generator.
        
        Args:
            width: Canvas width in pixels
            height: Canvas height in pixels
            max_words: Maximum number of words to display
            background_color: Background color
            min_font_size: Minimum font size
            max_font_size: Maximum font size
            relative_scaling: Scaling factor for word sizes
            color_low: Color for low-score terms
            color_high: Color for high-score terms
        """
        self.width = width
        self.height = height
        self.max_words = max_words
        self.background_color = background_color
        self.min_font_size = min_font_size
        self.max_font_size = max_font_size
        self.relative_scaling = relative_scaling
        self.color_low = color_low
        self.color_high = color_high
        
        # Parse colors
        self._color_low_rgb = self._hex_to_rgb(color_low)
        self._color_high_rgb = self._hex_to_rgb(color_high)
    
    @classmethod
    def from_config(cls, config) -> "WordCloudGenerator":
        """
        Create WordCloudGenerator from configuration.
        
        Args:
            config: Config object
            
        Returns:
            WordCloudGenerator instance
        """
        wc_config = config.visualization.wordcloud
        colors = config.visualization.colors
        
        return cls(
            width=wc_config.width,
            height=wc_config.height,
            max_words=wc_config.max_words,
            background_color=wc_config.background_color,
            min_font_size=wc_config.min_font_size,
            max_font_size=wc_config.max_font_size,
            relative_scaling=wc_config.relative_scaling,
            color_low=colors.low_score,
            color_high=colors.high_score,
        )
    
    def generate(
        self,
        term_scores: Dict[str, float],
        window_id: str,
        term_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """
        Generate word cloud layout for a time window.
        
        Args:
            term_scores: Dict mapping term to composite score
            window_id: Identifier for time window
            term_metrics: Optional dict of detailed metrics per term
            
        Returns:
            Dict with structure:
            {
                "window_id": "2016_H1",
                "words": [
                    {
                        "text": "transformer",
                        "size": 48,
                        "x": 320,
                        "y": 150,
                        "rotation": 0,
                        "color": "#3498db",
                        "score": 0.85,
                        "metrics": {...}
                    },
                    ...
                ]
            }
        """
        # Sort and limit terms
        sorted_terms = sorted(
            term_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:self.max_words]
        
        if not sorted_terms:
            return {"window_id": window_id, "words": []}
        
        # Normalize scores for color mapping
        scores = [s for _, s in sorted_terms]
        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score if max_score > min_score else 1.0
        
        # Compute sizes only; layout is handled client-side (d3-cloud)
        sizes_by_term = self._compute_sizes(sorted_terms, min_score, max_score)
        
        # Build output with colors and metrics
        words = []
        for i, (term, score) in enumerate(sorted_terms):
            # Normalize score for color
            normalized = (score - min_score) / score_range if score_range > 0 else 0.5
            color = self._score_to_color(normalized)
            size = sizes_by_term.get(term, self.min_font_size)
            
            word_data = {
                "text": term,
                "size": int(size),
                "color": color,
                "score": float(score),
                "rank": i + 1,
            }
            
            # Add detailed metrics if provided
            if term_metrics and term in term_metrics:
                word_data["metrics"] = term_metrics[term]
            
            words.append(word_data)
        
        return {
            "window_id": window_id,
            "words": words,
        }
    
    def _compute_sizes(
        self,
        sorted_terms: List[Tuple[str, float]],
        min_score: float,
        max_score: float,
    ) -> Dict[str, int]:
        """Compute font sizes from scores; layout is handled client-side."""
        score_range = max_score - min_score if max_score > min_score else 1.0
        sizes: Dict[str, int] = {}
        for term, score in sorted_terms:
            normalized = (score - min_score) / score_range if score_range > 0 else 0.5
            size = self.min_font_size + normalized * (self.max_font_size - self.min_font_size)
            sizes[term] = int(size)
        return sizes
    
    def _generate_fallback(
        self,
        sorted_terms: List[Tuple[str, float]],
    ) -> List[Tuple[int, int, int, int]]:
        """Deprecated: layout is handled client-side."""
        return []
    
    def _score_to_color(self, normalized_score: float) -> str:
        """
        Map normalized score [0, 1] to color gradient.
        
        Args:
            normalized_score: Score in [0, 1] range
            
        Returns:
            Hex color string
        """
        # Linear interpolation in RGB space
        r = int(
            self._color_low_rgb[0] + 
            normalized_score * (self._color_high_rgb[0] - self._color_low_rgb[0])
        )
        g = int(
            self._color_low_rgb[1] + 
            normalized_score * (self._color_high_rgb[1] - self._color_low_rgb[1])
        )
        b = int(
            self._color_low_rgb[2] + 
            normalized_score * (self._color_high_rgb[2] - self._color_low_rgb[2])
        )
        
        return f"#{r:02x}{g:02x}{b:02x}"
    
    @staticmethod
    def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple."""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def generate_batch(
        self,
        scores_by_window: Dict[str, Dict[str, float]],
        metrics_by_window: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate word clouds for multiple windows.
        
        Args:
            scores_by_window: Dict mapping window_id to term scores
            metrics_by_window: Optional detailed metrics per window
            
        Returns:
            List of word cloud layouts
        """
        layouts = []
        
        for window_id in sorted(scores_by_window.keys()):
            term_scores = scores_by_window[window_id]
            term_metrics = (
                metrics_by_window.get(window_id) if metrics_by_window else None
            )
            
            layout = self.generate(term_scores, window_id, term_metrics)
            layouts.append(layout)
            
            logger.debug(f"Generated layout for {window_id}: {len(layout['words'])} words")
        
        return layouts
    
    def get_config_info(self) -> Dict:
        """Get configuration information."""
        return {
            "width": self.width,
            "height": self.height,
            "max_words": self.max_words,
            "min_font_size": self.min_font_size,
            "max_font_size": self.max_font_size,
            "color_low": self.color_low,
            "color_high": self.color_high,
            "has_wordcloud_lib": HAS_WORDCLOUD,
        }
