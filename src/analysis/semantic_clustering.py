"""
Semantic clustering using embeddings.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    logger.warning("sentence-transformers not installed. Semantic features disabled.")

try:
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class SemanticClusterer:
    """
    Clusters terms by semantic similarity using sentence embeddings.
    
    Uses sentence-transformers to embed terms and clusters
    semantically similar terms together.
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        cache_embeddings: bool = True,
    ):
        """
        Initialize the semantic clusterer.
        
        Args:
            model_name: Sentence transformer model name
            cache_embeddings: Whether to cache computed embeddings
        """
        self.model_name = model_name
        self.cache_embeddings = cache_embeddings
        
        self._model = None
        self._embedding_cache: Dict[str, np.ndarray] = {}
    
    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            if not HAS_SENTENCE_TRANSFORMERS:
                raise ImportError(
                    "sentence-transformers required. "
                    "Install with: pip install sentence-transformers"
                )
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded embedding model: {self.model_name}")
        return self._model
    
    def get_embeddings(
        self,
        terms: List[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Get embeddings for a list of terms.
        
        Args:
            terms: List of terms to embed
            batch_size: Batch size for encoding
        
        Returns:
            Numpy array of embeddings (n_terms x embedding_dim)
        """
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError("sentence-transformers required")
        
        # Check cache
        embeddings = []
        terms_to_encode = []
        indices_to_encode = []
        
        for i, term in enumerate(terms):
            if self.cache_embeddings and term in self._embedding_cache:
                embeddings.append(self._embedding_cache[term])
            else:
                embeddings.append(None)
                terms_to_encode.append(term)
                indices_to_encode.append(i)
        
        # Encode new terms
        if terms_to_encode:
            new_embeddings = self.model.encode(
                terms_to_encode,
                batch_size=batch_size,
                show_progress_bar=False,
            )
            
            for term, emb, idx in zip(terms_to_encode, new_embeddings, indices_to_encode):
                embeddings[idx] = emb
                if self.cache_embeddings:
                    self._embedding_cache[term] = emb
        
        return np.array(embeddings)
    
    def cluster_terms(
        self,
        terms: List[str],
        method: str = "dbscan",
        n_clusters: Optional[int] = None,
        eps: float = 0.5,
        min_samples: int = 2,
    ) -> Dict[str, int]:
        """
        Cluster terms by semantic similarity.
        
        Args:
            terms: List of terms to cluster
            method: Clustering method ("dbscan" or "kmeans")
            n_clusters: Number of clusters (for kmeans)
            eps: DBSCAN epsilon parameter
            min_samples: DBSCAN minimum samples
        
        Returns:
            Dict mapping term to cluster ID (-1 for noise in DBSCAN)
        """
        if not HAS_SKLEARN:
            raise ImportError("scikit-learn required for clustering")
        
        if len(terms) < 2:
            return {term: 0 for term in terms}
        
        # Get embeddings
        embeddings = self.get_embeddings(terms)
        
        # Cluster
        if method == "dbscan":
            # Use cosine distance
            clustering = DBSCAN(
                eps=eps,
                min_samples=min_samples,
                metric='cosine',
            )
            labels = clustering.fit_predict(embeddings)
        elif method == "kmeans":
            n_clusters = n_clusters or min(10, len(terms) // 5)
            clustering = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = clustering.fit_predict(embeddings)
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        
        # Build result dict
        clusters = {}
        for term, label in zip(terms, labels):
            clusters[term] = int(label)
        
        # Log cluster statistics
        unique_labels = set(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(labels).count(-1)
        logger.info(f"Clustering: {n_clusters} clusters, {n_noise} noise points")
        
        return clusters
    
    def get_similar_terms(
        self,
        term: str,
        all_terms: List[str],
        top_n: int = 10,
    ) -> List[Tuple[str, float]]:
        """
        Find terms most similar to a given term.
        
        Args:
            term: Query term
            all_terms: List of all terms to search
            top_n: Number of similar terms to return
        
        Returns:
            List of (term, similarity) tuples
        """
        if term not in all_terms:
            all_terms = [term] + all_terms
        
        embeddings = self.get_embeddings(all_terms)
        term_idx = all_terms.index(term)
        term_emb = embeddings[term_idx:term_idx+1]
        
        # Compute similarities
        similarities = cosine_similarity(term_emb, embeddings)[0]
        
        # Get top similar (excluding self)
        similar = []
        for i, sim in enumerate(similarities):
            if i != term_idx:
                similar.append((all_terms[i], float(sim)))
        
        similar.sort(key=lambda x: x[1], reverse=True)
        return similar[:top_n]
    
    def get_cluster_labels(
        self,
        clusters: Dict[str, int],
    ) -> Dict[int, str]:
        """
        Generate descriptive labels for clusters.
        
        Uses the most central/frequent term as the label.
        
        Args:
            clusters: Dict mapping term to cluster ID
        
        Returns:
            Dict mapping cluster ID to label
        """
        # Group terms by cluster
        cluster_terms: Dict[int, List[str]] = {}
        for term, cluster_id in clusters.items():
            if cluster_id not in cluster_terms:
                cluster_terms[cluster_id] = []
            cluster_terms[cluster_id].append(term)
        
        # Find representative term for each cluster
        labels = {}
        for cluster_id, terms in cluster_terms.items():
            if cluster_id == -1:
                labels[cluster_id] = "Miscellaneous"
            elif len(terms) == 1:
                labels[cluster_id] = terms[0]
            else:
                # Use shortest term as label (often more generic)
                terms.sort(key=len)
                labels[cluster_id] = terms[0]
        
        return labels
    
    def to_json(
        self,
        terms: List[str],
        clusters: Dict[str, int],
        include_embeddings: bool = False,
    ) -> Dict:
        """
        Export clustering results to JSON format.
        
        Args:
            terms: List of terms
            clusters: Cluster assignments
            include_embeddings: Include 2D projection of embeddings
        
        Returns:
            JSON-serializable dict
        """
        result = {
            "terms": [],
            "n_clusters": len(set(clusters.values()) - {-1}),
            "cluster_labels": self.get_cluster_labels(clusters),
        }
        
        # Optionally add 2D embeddings for visualization
        if include_embeddings and HAS_SKLEARN:
            try:
                from sklearn.manifold import TSNE
                embeddings = self.get_embeddings(terms)
                
                # Project to 2D
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(terms)-1))
                coords_2d = tsne.fit_transform(embeddings)
                
                for term, (x, y) in zip(terms, coords_2d):
                    result["terms"].append({
                        "term": term,
                        "cluster": clusters.get(term, -1),
                        "x": float(x),
                        "y": float(y),
                    })
            except Exception as e:
                logger.warning(f"Could not compute 2D projection: {e}")
                for term in terms:
                    result["terms"].append({
                        "term": term,
                        "cluster": clusters.get(term, -1),
                    })
        else:
            for term in terms:
                result["terms"].append({
                    "term": term,
                    "cluster": clusters.get(term, -1),
                })
        
        return result
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._embedding_cache.clear()
        logger.info("Embedding cache cleared")
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        return {
            "cached_terms": len(self._embedding_cache),
            "model_name": self.model_name,
        }
