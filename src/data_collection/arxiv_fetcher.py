"""
ArXiv API fetcher with rate limiting and retry logic.
"""

import time
from datetime import datetime
from typing import Generator, List, Optional

import arxiv
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from .database import Paper


class ArxivFetcher:
    """
    Fetches papers from ArXiv API with rate limiting and retry logic.
    
    Attributes:
        rate_limit: Requests per second (default: 1.0)
        max_retries: Maximum retry attempts (default: 3)
        page_size: Results per page (default: 100)
    """
    
    # Valid ArXiv categories for this project
    VALID_CATEGORIES = {"cs.CV", "cs.RO", "cs.LG", "cs.AI", "cs.CL", "stat.ML"}
    
    def __init__(
        self,
        rate_limit: float = 1.0,
        max_retries: int = 3,
        page_size: int = 100,
    ):
        """
        Initialize the ArXiv fetcher.
        
        Args:
            rate_limit: Requests per second
            max_retries: Maximum retry attempts
            page_size: Results per page
        """
        self.rate_limit = rate_limit
        self.max_retries = max_retries
        self.page_size = page_size
        
        self.client = arxiv.Client(
            page_size=page_size,
            delay_seconds=1.0 / rate_limit,
            num_retries=max_retries,
        )
        
        self._last_request_time: Optional[float] = None
    
    @classmethod
    def from_config(cls, config) -> "ArxivFetcher":
        """
        Create ArxivFetcher from configuration.
        
        Args:
            config: Config object
            
        Returns:
            ArxivFetcher instance
        """
        arxiv_config = config.data_collection.arxiv_api
        return cls(
            rate_limit=arxiv_config.rate_limit,
            max_retries=arxiv_config.max_retries,
            page_size=arxiv_config.page_size,
        )
    
    def _rate_limit_wait(self) -> None:
        """Wait to respect rate limiting."""
        if self._last_request_time is not None:
            elapsed = time.time() - self._last_request_time
            wait_time = (1.0 / self.rate_limit) - elapsed
            if wait_time > 0:
                time.sleep(wait_time)
        self._last_request_time = time.time()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    def fetch_by_category_and_date(
        self,
        category: str,
        start_date: datetime,
        end_date: datetime,
        max_results: int = 10000,
    ) -> List[Paper]:
        """
        Fetch papers within date range for a specific category.
        
        Args:
            category: ArXiv category (e.g., "cs.CV")
            start_date: Start of date range
            end_date: End of date range
            max_results: Maximum number of results to fetch
            
        Returns:
            List of Paper objects
        """
        if category not in self.VALID_CATEGORIES:
            logger.warning(f"Category {category} not in validated list, proceeding anyway")
        
        # Format dates for ArXiv query
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        
        # Build query
        query = f"cat:{category} AND submittedDate:[{start_str} TO {end_str}]"
        
        logger.info(f"Fetching papers: {category} from {start_str} to {end_str}")
        
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Ascending,
        )
        
        papers = []
        try:
            for result in self.client.results(search):
                paper = self._convert_result_to_paper(result, category)
                papers.append(paper)
                
                if len(papers) % 100 == 0:
                    logger.info(f"Fetched {len(papers)} papers...")
        except Exception as e:
            logger.error(f"Error fetching papers: {e}")
            raise
        
        logger.info(f"Fetched {len(papers)} papers for {category}")
        return papers
    
    def fetch_papers_generator(
        self,
        category: str,
        start_date: datetime,
        end_date: datetime,
        max_results: int = 10000,
    ) -> Generator[Paper, None, None]:
        """
        Generator version of fetch for memory efficiency.
        
        Yields papers one at a time instead of loading all into memory.
        
        Args:
            category: ArXiv category
            start_date: Start of date range
            end_date: End of date range
            max_results: Maximum number of results
            
        Yields:
            Paper objects
        """
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        query = f"cat:{category} AND submittedDate:[{start_str} TO {end_str}]"
        
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Ascending,
        )
        
        count = 0
        for result in self.client.results(search):
            yield self._convert_result_to_paper(result, category)
            count += 1
            
            if count % 100 == 0:
                logger.debug(f"Yielded {count} papers...")
    
    def fetch_single_paper(self, arxiv_id: str) -> Optional[Paper]:
        """
        Fetch a single paper by ArXiv ID.
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            Paper or None if not found
        """
        self._rate_limit_wait()
        
        try:
            search = arxiv.Search(id_list=[arxiv_id])
            results = list(self.client.results(search))
            
            if results:
                result = results[0]
                # Determine primary category
                primary_category = result.primary_category
                return self._convert_result_to_paper(result, primary_category)
            
            return None
        except Exception as e:
            logger.error(f"Error fetching paper {arxiv_id}: {e}")
            return None
    
    def _convert_result_to_paper(
        self,
        result: arxiv.Result,
        category: str,
    ) -> Paper:
        """
        Convert arxiv.Result to internal Paper dataclass.
        
        Args:
            result: ArXiv API result
            category: Primary category for this paper
            
        Returns:
            Paper object
        """
        # Extract ArXiv ID from the entry_id URL
        # e.g., "http://arxiv.org/abs/2301.00001v1" -> "2301.00001"
        arxiv_id = result.entry_id.split("/")[-1]
        if "v" in arxiv_id:
            arxiv_id = arxiv_id.rsplit("v", 1)[0]
        
        # Convert timezone-aware datetimes to naive UTC datetimes for consistency
        published = result.published.replace(tzinfo=None) if result.published.tzinfo else result.published
        updated = result.updated.replace(tzinfo=None) if result.updated.tzinfo else result.updated
        
        return Paper(
            arxiv_id=arxiv_id,
            title=result.title.replace("\n", " ").strip(),
            abstract=result.summary.replace("\n", " ").strip(),
            category=category,
            published=published,
            updated=updated,
            authors=[author.name for author in result.authors],
            citation_count=None,  # Will be fetched separately
            window_id=None,  # Will be assigned by sampler
            sampled=False,
        )
    
    def get_category_stats(
        self,
        category: str,
        start_date: datetime,
        end_date: datetime,
    ) -> dict:
        """
        Get statistics about papers in a category/date range.
        
        This is a lighter query that doesn't fetch full paper data.
        
        Args:
            category: ArXiv category
            start_date: Start date
            end_date: End date
            
        Returns:
            Dict with count and date range info
        """
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        query = f"cat:{category} AND submittedDate:[{start_str} TO {end_str}]"
        
        # Fetch minimal results to get count
        search = arxiv.Search(
            query=query,
            max_results=1,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )
        
        # Note: ArXiv API doesn't provide total count directly
        # This is an approximation
        try:
            results = list(self.client.results(search))
            has_results = len(results) > 0
        except Exception:
            has_results = False
        
        return {
            "category": category,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "has_results": has_results,
        }
