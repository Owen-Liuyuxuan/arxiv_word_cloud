"""
Citation data fetcher using Semantic Scholar API.
"""

import os
import time
from typing import Dict, List, Optional

import requests
from cachetools import TTLCache
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential


class CitationFetcher:
    """
    Fetches citation counts from Semantic Scholar API.
    
    Note: Rate limit is 100 requests/5 minutes for free tier.
    Consider batching and caching aggressively.
    """
    
    BASE_URL = "https://api.semanticscholar.org/graph/v1"
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_ttl_days: int = 30,
        batch_size: int = 100,
        rate_limit: int = 100,  # Requests per 5 minutes
    ):
        """
        Initialize the citation fetcher.
        
        Args:
            api_key: Semantic Scholar API key (optional, for higher rate limits)
            cache_ttl_days: Cache TTL in days
            batch_size: Number of papers per batch request
            rate_limit: Maximum requests per 5-minute window
        """
        self.api_key = api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        self.cache_ttl_days = cache_ttl_days
        self.batch_size = batch_size
        self.rate_limit = rate_limit
        
        # Cache: maxsize based on typical usage
        cache_ttl_seconds = cache_ttl_days * 24 * 3600
        self._cache: TTLCache = TTLCache(maxsize=50000, ttl=cache_ttl_seconds)
        
        # Rate limiting
        self._request_times: List[float] = []
        self._rate_window = 300  # 5 minutes in seconds
        
        # Session for connection reuse
        self._session = requests.Session()
        if self.api_key:
            self._session.headers["x-api-key"] = self.api_key
    
    @classmethod
    def from_config(cls, config) -> "CitationFetcher":
        """
        Create CitationFetcher from configuration.
        
        Args:
            config: Config object
            
        Returns:
            CitationFetcher instance
        """
        citation_config = config.data_collection.citation_api
        return cls(
            api_key=citation_config.api_key if citation_config.api_key else None,
            cache_ttl_days=citation_config.cache_ttl_days,
            batch_size=citation_config.batch_size,
            rate_limit=citation_config.rate_limit,
        )
    
    def _check_rate_limit(self) -> None:
        """Check and wait if rate limit would be exceeded."""
        current_time = time.time()
        
        # Remove old request times outside the window
        self._request_times = [
            t for t in self._request_times
            if current_time - t < self._rate_window
        ]
        
        # Check if we're at the limit
        if len(self._request_times) >= self.rate_limit:
            # Wait until the oldest request falls outside the window
            oldest = self._request_times[0]
            wait_time = self._rate_window - (current_time - oldest) + 1
            if wait_time > 0:
                logger.warning(f"Rate limit reached, waiting {wait_time:.1f}s")
                time.sleep(wait_time)
        
        self._request_times.append(time.time())
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    def get_citation_count(self, arxiv_id: str) -> Optional[int]:
        """
        Get citation count for a single paper.
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            Citation count or None if not found
        """
        # Check cache first
        if arxiv_id in self._cache:
            return self._cache[arxiv_id]
        
        self._check_rate_limit()
        
        url = f"{self.BASE_URL}/paper/arXiv:{arxiv_id}"
        params = {"fields": "citationCount"}
        
        try:
            response = self._session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                count = data.get("citationCount", 0)
                self._cache[arxiv_id] = count
                return count
            elif response.status_code == 404:
                # Paper not found in Semantic Scholar
                self._cache[arxiv_id] = 0
                return 0
            elif response.status_code == 429:
                # Rate limited
                logger.warning("Semantic Scholar rate limit hit")
                time.sleep(60)  # Wait a minute
                raise Exception("Rate limited")
            else:
                logger.warning(f"Unexpected status {response.status_code} for {arxiv_id}")
                return None
                
        except requests.RequestException as e:
            logger.error(f"Error fetching citations for {arxiv_id}: {e}")
            return None
    
    def batch_get_citations(self, arxiv_ids: List[str]) -> Dict[str, int]:
        """
        Get citation counts for multiple papers.
        
        Uses Semantic Scholar's batch API for efficiency.
        
        Args:
            arxiv_ids: List of ArXiv paper IDs
            
        Returns:
            Dict mapping arxiv_id to citation_count
        """
        results: Dict[str, int] = {}
        
        # Check cache first
        uncached_ids = []
        for arxiv_id in arxiv_ids:
            if arxiv_id in self._cache:
                results[arxiv_id] = self._cache[arxiv_id]
            else:
                uncached_ids.append(arxiv_id)
        
        if not uncached_ids:
            return results
        
        logger.info(f"Fetching citations for {len(uncached_ids)} papers ({len(results)} cached)")
        
        # Batch API endpoint
        url = f"{self.BASE_URL}/paper/batch"
        
        # Process in batches
        for i in range(0, len(uncached_ids), self.batch_size):
            batch = uncached_ids[i:i + self.batch_size]
            batch_results = self._fetch_batch(batch)
            results.update(batch_results)
            
            if i + self.batch_size < len(uncached_ids):
                # Small delay between batches
                time.sleep(1)
        
        return results
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    def _fetch_batch(self, arxiv_ids: List[str]) -> Dict[str, int]:
        """
        Fetch a single batch of citations.
        
        Args:
            arxiv_ids: List of ArXiv IDs (max batch_size)
            
        Returns:
            Dict mapping arxiv_id to citation_count
        """
        self._check_rate_limit()
        
        results: Dict[str, int] = {}
        
        # Prepare paper IDs in Semantic Scholar format
        paper_ids = [f"arXiv:{arxiv_id}" for arxiv_id in arxiv_ids]
        
        url = f"{self.BASE_URL}/paper/batch"
        params = {"fields": "externalIds,citationCount"}
        
        try:
            response = self._session.post(
                url,
                params=params,
                json={"ids": paper_ids},
                timeout=30,
            )
            
            if response.status_code == 200:
                data = response.json()
                
                for i, paper_data in enumerate(data):
                    arxiv_id = arxiv_ids[i]
                    
                    if paper_data is None:
                        # Paper not found
                        count = 0
                    else:
                        count = paper_data.get("citationCount", 0) or 0
                    
                    results[arxiv_id] = count
                    self._cache[arxiv_id] = count
                
            elif response.status_code == 429:
                logger.warning("Semantic Scholar rate limit hit on batch request")
                time.sleep(60)
                raise Exception("Rate limited")
            else:
                logger.warning(f"Batch request failed with status {response.status_code}")
                # Set all to 0 on failure
                for arxiv_id in arxiv_ids:
                    results[arxiv_id] = 0
                    
        except requests.RequestException as e:
            logger.error(f"Error in batch citation request: {e}")
            # Set all to 0 on failure
            for arxiv_id in arxiv_ids:
                results[arxiv_id] = 0
        
        return results
    
    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        return {
            "size": len(self._cache),
            "maxsize": self._cache.maxsize,
            "ttl_days": self.cache_ttl_days,
        }
    
    def clear_cache(self) -> None:
        """Clear the citation cache."""
        self._cache.clear()
        logger.info("Citation cache cleared")
