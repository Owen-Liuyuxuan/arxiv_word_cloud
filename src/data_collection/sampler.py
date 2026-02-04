"""
Sampling strategies for paper selection.
"""

import random
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from .database import Paper
from ..utils.time_windows import TimeWindow, TimeWindowManager


class SamplingStrategy(ABC):
    """Abstract base class for sampling strategies."""
    
    @abstractmethod
    def sample(self, papers: List[Paper], n: int) -> List[Paper]:
        """
        Sample n papers from the list.
        
        Args:
            papers: Available papers to sample from
            n: Number of papers to select
            
        Returns:
            List of selected papers
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Get the name of this sampling strategy."""
        pass


class UniformSampler(SamplingStrategy):
    """Random uniform sampling."""
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize uniform sampler.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        if seed is not None:
            random.seed(seed)
    
    def sample(self, papers: List[Paper], n: int) -> List[Paper]:
        """Randomly sample n papers."""
        if len(papers) <= n:
            return papers
        return random.sample(papers, n)
    
    @property
    def name(self) -> str:
        return "uniform"


class CitationWeightedSampler(SamplingStrategy):
    """
    Sample with probability proportional to citation count.
    
    Papers with more citations are more likely to be selected.
    Uses log-scaling to prevent extreme skew.
    """
    
    def __init__(
        self,
        seed: Optional[int] = None,
        min_citations: int = 1,
        log_scale: bool = True,
    ):
        """
        Initialize citation-weighted sampler.
        
        Args:
            seed: Random seed for reproducibility
            min_citations: Minimum citation count (prevents zero weights)
            log_scale: Whether to use log-scaling for weights
        """
        self.seed = seed
        self.min_citations = min_citations
        self.log_scale = log_scale
        
        if seed is not None:
            np.random.seed(seed)
    
    def sample(self, papers: List[Paper], n: int) -> List[Paper]:
        """Sample n papers weighted by citation count."""
        if len(papers) <= n:
            return papers
        
        # Calculate weights
        weights = []
        for paper in papers:
            count = max(paper.citation_count or 0, self.min_citations)
            if self.log_scale:
                weight = np.log1p(count)  # log(1 + count)
            else:
                weight = float(count)
            weights.append(weight)
        
        # Normalize to probabilities
        total = sum(weights)
        if total == 0:
            # Fallback to uniform if all weights are zero
            return random.sample(papers, n)
        
        probs = [w / total for w in weights]
        
        # Sample without replacement
        indices = np.random.choice(
            len(papers),
            size=n,
            replace=False,
            p=probs,
        )
        
        return [papers[i] for i in indices]
    
    @property
    def name(self) -> str:
        return "citation_weighted"


class StratifiedSampler(SamplingStrategy):
    """
    Stratified sampling to ensure subcategory representation.
    
    Groups papers by their ArXiv subcategory (e.g., cs.CV.object-detection)
    and samples proportionally from each group.
    """
    
    def __init__(
        self,
        seed: Optional[int] = None,
        min_per_stratum: int = 5,
    ):
        """
        Initialize stratified sampler.
        
        Args:
            seed: Random seed for reproducibility
            min_per_stratum: Minimum papers to sample per stratum
        """
        self.seed = seed
        self.min_per_stratum = min_per_stratum
        
        if seed is not None:
            random.seed(seed)
    
    def sample(self, papers: List[Paper], n: int) -> List[Paper]:
        """Sample n papers with stratification by category."""
        if len(papers) <= n:
            return papers
        
        # Group by category (could be extended to subcategory)
        strata: Dict[str, List[Paper]] = {}
        for paper in papers:
            category = paper.category
            if category not in strata:
                strata[category] = []
            strata[category].append(paper)
        
        # Calculate samples per stratum (proportional)
        total_papers = len(papers)
        samples_per_stratum = {}
        
        for category, cat_papers in strata.items():
            proportion = len(cat_papers) / total_papers
            samples = max(self.min_per_stratum, int(n * proportion))
            samples_per_stratum[category] = min(samples, len(cat_papers))
        
        # Adjust to hit exactly n (if possible)
        total_allocated = sum(samples_per_stratum.values())
        if total_allocated < n:
            # Add more samples to largest strata
            diff = n - total_allocated
            sorted_strata = sorted(
                strata.keys(),
                key=lambda c: len(strata[c]),
                reverse=True,
            )
            for category in sorted_strata:
                if diff <= 0:
                    break
                available = len(strata[category]) - samples_per_stratum[category]
                add = min(diff, available)
                samples_per_stratum[category] += add
                diff -= add
        
        # Sample from each stratum
        sampled = []
        for category, cat_papers in strata.items():
            n_samples = samples_per_stratum[category]
            if len(cat_papers) <= n_samples:
                sampled.extend(cat_papers)
            else:
                sampled.extend(random.sample(cat_papers, n_samples))
        
        return sampled
    
    @property
    def name(self) -> str:
        return "stratified"


class TemporalSampler:
    """
    Samples papers across time windows with configurable strategies.
    
    Integrates with TimeWindowManager to organize papers into windows
    and applies sampling strategies within each window.
    """
    
    def __init__(
        self,
        strategy: Optional[SamplingStrategy] = None,
        papers_per_window: int = 1000,
    ):
        """
        Initialize the temporal sampler.
        
        Args:
            strategy: Sampling strategy to use (default: CitationWeightedSampler)
            papers_per_window: Target number of papers per time window
        """
        self.strategy = strategy or CitationWeightedSampler()
        self.papers_per_window = papers_per_window
    
    @classmethod
    def from_config(cls, config) -> "TemporalSampler":
        """
        Create TemporalSampler from configuration.
        
        Args:
            config: Config object
            
        Returns:
            TemporalSampler instance
        """
        sampling_config = config.data_collection.sampling
        
        # Select strategy based on config
        strategy_name = sampling_config.strategy
        if strategy_name == "uniform":
            strategy = UniformSampler()
        elif strategy_name == "citation_weighted":
            strategy = CitationWeightedSampler()
        elif strategy_name == "stratified":
            strategy = StratifiedSampler()
        else:
            logger.warning(f"Unknown strategy '{strategy_name}', using citation_weighted")
            strategy = CitationWeightedSampler()
        
        return cls(
            strategy=strategy,
            papers_per_window=sampling_config.papers_per_window,
        )
    
    def assign_windows(
        self,
        papers: List[Paper],
        window_manager: TimeWindowManager,
    ) -> Dict[str, List[Paper]]:
        """
        Assign papers to time windows based on their publication date.
        
        Args:
            papers: List of papers to assign
            window_manager: TimeWindowManager for window definitions
            
        Returns:
            Dict mapping window_id to list of papers in that window
        """
        papers_by_window: Dict[str, List[Paper]] = {
            window.id: [] for window in window_manager.windows
        }
        
        unassigned = 0
        for paper in papers:
            window = window_manager.get_window_for_date(paper.published)
            if window:
                paper.window_id = window.id
                papers_by_window[window.id].append(paper)
            else:
                unassigned += 1
        
        if unassigned > 0:
            logger.warning(f"{unassigned} papers outside configured time range")
        
        return papers_by_window
    
    def sample_by_windows(
        self,
        papers_by_window: Dict[str, List[Paper]],
        n_per_window: Optional[int] = None,
    ) -> Dict[str, List[Paper]]:
        """
        Sample papers from each time window.
        
        Args:
            papers_by_window: Dict mapping window_id to papers
            n_per_window: Papers to sample per window (default: self.papers_per_window)
            
        Returns:
            Dict mapping window_id to sampled papers
        """
        n_per_window = n_per_window or self.papers_per_window
        sampled: Dict[str, List[Paper]] = {}
        
        for window_id, papers in papers_by_window.items():
            if len(papers) == 0:
                sampled[window_id] = []
                logger.warning(f"No papers in window {window_id}")
            elif len(papers) <= n_per_window:
                sampled[window_id] = papers
                logger.info(
                    f"Window {window_id}: all {len(papers)} papers (< {n_per_window})"
                )
            else:
                sampled[window_id] = self.strategy.sample(papers, n_per_window)
                logger.info(
                    f"Window {window_id}: sampled {len(sampled[window_id])} from {len(papers)} papers"
                )
            
            # Mark as sampled
            for paper in sampled[window_id]:
                paper.sampled = True
        
        return sampled
    
    def sample_papers(
        self,
        papers: List[Paper],
        window_manager: TimeWindowManager,
        n_per_window: Optional[int] = None,
    ) -> Tuple[Dict[str, List[Paper]], Dict[str, int]]:
        """
        Full sampling pipeline: assign to windows and sample.
        
        Args:
            papers: All papers to process
            window_manager: TimeWindowManager for window definitions
            n_per_window: Papers to sample per window
            
        Returns:
            Tuple of (sampled papers by window, statistics dict)
        """
        # Assign to windows
        papers_by_window = self.assign_windows(papers, window_manager)
        
        # Sample from each window
        sampled = self.sample_by_windows(papers_by_window, n_per_window)
        
        # Compute statistics
        stats = {
            "total_papers": len(papers),
            "total_sampled": sum(len(p) for p in sampled.values()),
            "strategy": self.strategy.name,
            "papers_per_window": {
                window_id: len(window_papers)
                for window_id, window_papers in sampled.items()
            },
        }
        
        return sampled, stats
    
    def get_sampling_report(
        self,
        papers_by_window: Dict[str, List[Paper]],
        sampled_by_window: Dict[str, List[Paper]],
    ) -> str:
        """
        Generate a human-readable sampling report.
        
        Args:
            papers_by_window: All papers by window
            sampled_by_window: Sampled papers by window
            
        Returns:
            Formatted report string
        """
        lines = [
            "Sampling Report",
            "=" * 50,
            f"Strategy: {self.strategy.name}",
            f"Target per window: {self.papers_per_window}",
            "",
            "Window Statistics:",
            "-" * 50,
        ]
        
        total_all = 0
        total_sampled = 0
        
        for window_id in sorted(papers_by_window.keys()):
            n_all = len(papers_by_window[window_id])
            n_sampled = len(sampled_by_window.get(window_id, []))
            total_all += n_all
            total_sampled += n_sampled
            
            pct = (n_sampled / n_all * 100) if n_all > 0 else 0
            lines.append(f"  {window_id}: {n_sampled:5d} / {n_all:5d} ({pct:5.1f}%)")
        
        lines.extend([
            "-" * 50,
            f"Total: {total_sampled:5d} / {total_all:5d} sampled",
            "=" * 50,
        ])
        
        return "\n".join(lines)
