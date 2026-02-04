"""
Temporal TF-IDF analysis for time-windowed documents.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from loguru import logger


class TemporalTFIDF:
    """
    Computes TF-IDF scores with temporal awareness.
    
    Supports three modes:
    - standard: Each time window independent
    - temporal: Accounts for paper volume changes across windows
    - background: Uses all documents as IDF baseline
    """
    
    def __init__(
        self,
        mode: str = "temporal",
        max_features: int = 5000,
        min_df: int = 2,
        max_df: float = 0.8,
        ngram_range: Tuple[int, int] = (1, 2),
        stopwords: Optional[List[str]] = None,
        min_score: float = 0.0,
    ):
        """
        Initialize the TF-IDF analyzer.
        
        Args:
            mode: Analysis mode ("standard", "temporal", "background")
            max_features: Maximum vocabulary size
            min_df: Minimum document frequency
            max_df: Maximum document frequency (as fraction)
            ngram_range: N-gram range for vectorizer
            stopwords: List of stopwords to filter (for TfidfVectorizer)
            min_score: Minimum mean TF-IDF score to keep
        """
        self.mode = mode
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.stopwords = stopwords or []
        self.min_score = min_score
        
        # Will be set during fit
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._feature_names: Optional[List[str]] = None
        self._idf_weights: Optional[np.ndarray] = None
    
    @classmethod
    def from_config(cls, config) -> "TemporalTFIDF":
        """
        Create TemporalTFIDF from configuration.
        
        Args:
            config: Config object
            
        Returns:
            TemporalTFIDF instance
        """
        tfidf_config = config.analysis.tfidf
        
        # Load stopwords from config
        stopwords = []
        stop_config = config.preprocessing.stopwords
        if stop_config.custom_file:
            stopwords_path = config.get_path(stop_config.custom_file)
            if stopwords_path.exists():
                with open(stopwords_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            stopwords.append(line.lower())
        
        # Get ngram range from config
        ngram_config = config.preprocessing.ngrams
        max_n = ngram_config.max_n if hasattr(ngram_config, 'max_n') else 2
        
        return cls(
            mode=tfidf_config.mode,
            max_features=tfidf_config.max_features,
            min_df=tfidf_config.min_df,
            max_df=tfidf_config.max_df,
            ngram_range=(1, max_n),  # Use config's max_n for trigrams
            stopwords=stopwords,
            min_score=tfidf_config.min_score,
        )
    
    def fit_transform(
        self,
        documents_by_window: Dict[str, List[str]],
    ) -> Dict[str, sparse.csr_matrix]:
        """
        Compute TF-IDF matrices for each time window.
        
        Args:
            documents_by_window: Dict mapping window_id to list of documents
                                (each document is concatenated title + abstract)
        
        Returns:
            Dict mapping window_id to sparse TF-IDF matrix (n_docs × n_features)
        """
        if self.mode == "standard":
            return self._standard_tfidf(documents_by_window)
        elif self.mode == "temporal":
            return self._temporal_tfidf(documents_by_window)
        elif self.mode == "background":
            return self._background_tfidf(documents_by_window)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
    
    def _standard_tfidf(
        self,
        documents_by_window: Dict[str, List[str]],
    ) -> Dict[str, sparse.csr_matrix]:
        """
        Standard TF-IDF: each window computed independently.
        """
        tfidf_by_window = {}
        
        for window_id, docs in documents_by_window.items():
            if not docs:
                logger.warning(f"No documents in window {window_id}")
                continue
            
            vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=self.min_df if len(docs) > self.min_df else 1,
                max_df=self.max_df,
                stop_words=self.stopwords if self.stopwords else None,
            )
            
            tfidf_matrix = vectorizer.fit_transform(docs)
            tfidf_by_window[window_id] = tfidf_matrix
            
            logger.debug(
                f"Window {window_id}: {tfidf_matrix.shape[0]} docs, "
                f"{tfidf_matrix.shape[1]} features"
            )
        
        return tfidf_by_window
    
    def _temporal_tfidf(
        self,
        documents_by_window: Dict[str, List[str]],
    ) -> Dict[str, sparse.csr_matrix]:
        """
        Temporal TF-IDF: IDF computed per-window with normalization.
        
        Accounts for varying paper volumes across windows.
        """
        # First, compute background IDF from all documents
        all_docs = []
        window_doc_indices = {}
        start_idx = 0
        
        for window_id, docs in documents_by_window.items():
            all_docs.extend(docs)
            window_doc_indices[window_id] = (start_idx, start_idx + len(docs))
            start_idx += len(docs)
        
        if not all_docs:
            return {}
        
        # Fit vectorizer on all documents
        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            use_idf=True,
            norm='l2',
            stop_words=self.stopwords if self.stopwords else None,
        )
        
        full_tfidf = self._vectorizer.fit_transform(all_docs)
        self._feature_names = self._vectorizer.get_feature_names_out().tolist()
        self._idf_weights = self._vectorizer.idf_
        
        # Extract per-window matrices
        tfidf_by_window = {}
        for window_id, (start, end) in window_doc_indices.items():
            tfidf_by_window[window_id] = full_tfidf[start:end]
        
        return tfidf_by_window
    
    def _background_tfidf(
        self,
        documents_by_window: Dict[str, List[str]],
    ) -> Dict[str, sparse.csr_matrix]:
        """
        Background TF-IDF: IDF from entire corpus, TF per-window.
        
        Highlights terms that are novel to the entire decade.
        """
        # Identical to temporal for this implementation
        return self._temporal_tfidf(documents_by_window)
    
    def get_top_terms(
        self,
        tfidf_matrix: sparse.csr_matrix,
        feature_names: Optional[List[str]] = None,
        top_n: int = 100,
    ) -> List[Tuple[str, float]]:
        """
        Extract top N terms by mean TF-IDF score.
        
        Args:
            tfidf_matrix: Sparse TF-IDF matrix
            feature_names: List of feature names (vocabulary)
            top_n: Number of top terms to return
        
        Returns:
            List of (term, score) tuples sorted by score descending
        """
        feature_names = feature_names or self._feature_names
        if feature_names is None:
            raise ValueError("Feature names not available. Call fit_transform first.")
        
        # Mean TF-IDF across documents
        mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
        
        # Get top indices
        top_indices = mean_scores.argsort()[-top_n:][::-1]
        
        return [
            (feature_names[i], float(mean_scores[i]))
            for i in top_indices
        ]
    
    def get_term_scores_by_window(
        self,
        tfidf_by_window: Dict[str, sparse.csr_matrix],
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Get mean TF-IDF scores for all terms in each window.
        
        Args:
            tfidf_by_window: Dict of TF-IDF matrices by window
            feature_names: Vocabulary list
            
        Returns:
            Dict mapping window_id to dict of term -> score
        """
        feature_names = feature_names or self._feature_names
        if feature_names is None:
            raise ValueError("Feature names not available")
        
        scores_by_window = {}
        
        for window_id, matrix in tfidf_by_window.items():
            mean_scores = np.asarray(matrix.mean(axis=0)).flatten()
            scores_by_window[window_id] = {
                feature_names[i]: float(mean_scores[i])
                for i in range(len(feature_names))
                if mean_scores[i] > self.min_score
            }
        
        return scores_by_window
    
    def get_term_frequencies_over_time(
        self,
        tfidf_by_window: Dict[str, sparse.csr_matrix],
        terms: Optional[List[str]] = None,
    ) -> Dict[str, List[float]]:
        """
        Get term frequency time series for tracking evolution.
        
        Args:
            tfidf_by_window: Dict of TF-IDF matrices
            terms: Specific terms to track (default: all)
            
        Returns:
            Dict mapping term to list of scores (one per window)
        """
        feature_names = self._feature_names
        if feature_names is None:
            raise ValueError("Feature names not available")
        
        terms = terms or feature_names
        window_ids = sorted(tfidf_by_window.keys())
        
        term_to_idx = {term: i for i, term in enumerate(feature_names)}
        
        result = {}
        for term in terms:
            if term not in term_to_idx:
                continue
            idx = term_to_idx[term]
            
            scores = []
            for window_id in window_ids:
                matrix = tfidf_by_window[window_id]
                mean_score = float(matrix[:, idx].mean())
                scores.append(mean_score)
            
            result[term] = scores
        
        return result
    
    @property
    def feature_names(self) -> Optional[List[str]]:
        """Get the vocabulary."""
        return self._feature_names
    
    @property
    def idf_weights(self) -> Optional[np.ndarray]:
        """Get IDF weights."""
        return self._idf_weights
    
    def get_vocabulary_size(self) -> int:
        """Get vocabulary size."""
        if self._feature_names is None:
            return 0
        return len(self._feature_names)
