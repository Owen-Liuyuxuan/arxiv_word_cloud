"""
SQLite database repository for paper storage.
"""

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass
class Paper:
    """
    Represents an ArXiv paper.
    
    Attributes:
        arxiv_id: ArXiv paper ID (e.g., "2301.00001")
        title: Paper title
        abstract: Paper abstract
        category: Primary category (e.g., "cs.CV")
        published: Publication date
        updated: Last update date
        authors: List of author names
        citation_count: Number of citations (optional)
        window_id: Time window ID (e.g., "2023_H1")
        sampled: Whether this paper was selected for analysis
    """
    
    arxiv_id: str
    title: str
    abstract: str
    category: str
    published: datetime
    updated: Optional[datetime] = None
    authors: List[str] = field(default_factory=list)
    citation_count: Optional[int] = None
    window_id: Optional[str] = None
    sampled: bool = False
    
    @property
    def text(self) -> str:
        """Get combined title and abstract for analysis."""
        return f"{self.title} {self.abstract}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "abstract": self.abstract,
            "category": self.category,
            "published": self.published.isoformat(),
            "updated": self.updated.isoformat() if self.updated else None,
            "authors": self.authors,
            "citation_count": self.citation_count,
            "window_id": self.window_id,
            "sampled": self.sampled,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Paper":
        """Create Paper from dictionary."""
        return cls(
            arxiv_id=data["arxiv_id"],
            title=data["title"],
            abstract=data["abstract"],
            category=data["category"],
            published=datetime.fromisoformat(data["published"]),
            updated=datetime.fromisoformat(data["updated"]) if data.get("updated") else None,
            authors=data.get("authors", []),
            citation_count=data.get("citation_count"),
            window_id=data.get("window_id"),
            sampled=data.get("sampled", False),
        )


class PaperDatabase:
    """
    SQLite database for storing and querying papers.
    
    Provides methods for saving, retrieving, and querying papers
    with efficient indexing for common access patterns.
    """
    
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS papers (
        arxiv_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        abstract TEXT NOT NULL,
        category TEXT NOT NULL,
        published DATE NOT NULL,
        updated DATE,
        authors TEXT,
        citation_count INTEGER DEFAULT 0,
        citation_fetched_at TIMESTAMP,
        window_id TEXT,
        sampled INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    
    CREATE INDEX IF NOT EXISTS idx_papers_category ON papers(category);
    CREATE INDEX IF NOT EXISTS idx_papers_published ON papers(published);
    CREATE INDEX IF NOT EXISTS idx_papers_window ON papers(window_id);
    CREATE INDEX IF NOT EXISTS idx_papers_sampled ON papers(sampled);
    CREATE INDEX IF NOT EXISTS idx_papers_category_window ON papers(category, window_id);
    
    CREATE TABLE IF NOT EXISTS ngrams (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        window_id TEXT NOT NULL,
        category TEXT NOT NULL,
        ngram TEXT NOT NULL,
        frequency INTEGER NOT NULL,
        n INTEGER NOT NULL,
        UNIQUE(window_id, category, ngram)
    );
    
    CREATE INDEX IF NOT EXISTS idx_ngrams_window_category ON ngrams(window_id, category);
    CREATE INDEX IF NOT EXISTS idx_ngrams_ngram ON ngrams(ngram);
    
    CREATE TABLE IF NOT EXISTS term_statistics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        term TEXT NOT NULL,
        category TEXT NOT NULL,
        window_id TEXT NOT NULL,
        tfidf_score REAL,
        burst_score REAL,
        entropy_score REAL,
        composite_score REAL,
        frequency INTEGER,
        rank INTEGER,
        UNIQUE(term, category, window_id)
    );
    
    CREATE INDEX IF NOT EXISTS idx_stats_term_category ON term_statistics(term, category);
    CREATE INDEX IF NOT EXISTS idx_stats_window ON term_statistics(window_id);
    
    CREATE TABLE IF NOT EXISTS metadata (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    
    def __init__(self, db_path: str | Path):
        """
        Initialize the database connection.
        
        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            conn.executescript(self.SCHEMA)
            conn.commit()
        logger.info(f"Database initialized at {self.db_path}")
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def save_paper(self, paper: Paper) -> None:
        """
        Save a single paper to the database.
        
        Args:
            paper: Paper to save
        """
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO papers 
                (arxiv_id, title, abstract, category, published, updated, 
                 authors, citation_count, window_id, sampled)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    paper.arxiv_id,
                    paper.title,
                    paper.abstract,
                    paper.category,
                    paper.published.date().isoformat(),
                    paper.updated.date().isoformat() if paper.updated else None,
                    json.dumps(paper.authors),
                    paper.citation_count,
                    paper.window_id,
                    1 if paper.sampled else 0,
                ),
            )
            conn.commit()
    
    def save_papers(self, papers: List[Paper]) -> int:
        """
        Save multiple papers to the database.
        
        Args:
            papers: List of papers to save
            
        Returns:
            Number of papers saved
        """
        if not papers:
            return 0
        
        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO papers 
                (arxiv_id, title, abstract, category, published, updated, 
                 authors, citation_count, window_id, sampled)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.arxiv_id,
                        p.title,
                        p.abstract,
                        p.category,
                        p.published.date().isoformat(),
                        p.updated.date().isoformat() if p.updated else None,
                        json.dumps(p.authors),
                        p.citation_count,
                        p.window_id,
                        1 if p.sampled else 0,
                    )
                    for p in papers
                ],
            )
            conn.commit()
        
        logger.info(f"Saved {len(papers)} papers to database")
        return len(papers)
    
    def get_paper(self, arxiv_id: str) -> Optional[Paper]:
        """
        Get a paper by ArXiv ID.
        
        Args:
            arxiv_id: ArXiv paper ID
            
        Returns:
            Paper or None if not found
        """
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE arxiv_id = ?",
                (arxiv_id,),
            ).fetchone()
        
        if row:
            return self._row_to_paper(row)
        return None
    
    def get_papers_by_window(
        self,
        window_id: str,
        category: Optional[str] = None,
        sampled_only: bool = False,
    ) -> List[Paper]:
        """
        Get papers for a specific time window.
        
        Args:
            window_id: Time window ID (e.g., "2023_H1")
            category: Optional category filter
            sampled_only: Only return sampled papers
            
        Returns:
            List of papers
        """
        query = "SELECT * FROM papers WHERE window_id = ?"
        params: List[Any] = [window_id]
        
        if category:
            query += " AND category = ?"
            params.append(category)
        
        if sampled_only:
            query += " AND sampled = 1"
        
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        
        return [self._row_to_paper(row) for row in rows]
    
    def get_papers_by_category(
        self,
        category: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> List[Paper]:
        """
        Get papers by category with optional date range.
        
        Args:
            category: Category to filter by
            start_date: Optional start date
            end_date: Optional end date
            
        Returns:
            List of papers
        """
        query = "SELECT * FROM papers WHERE category = ?"
        params: List[Any] = [category]
        
        if start_date:
            query += " AND published >= ?"
            params.append(start_date.date().isoformat())
        
        if end_date:
            query += " AND published < ?"
            params.append(end_date.date().isoformat())
        
        query += " ORDER BY published"
        
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        
        return [self._row_to_paper(row) for row in rows]
    
    def get_paper_count(
        self,
        category: Optional[str] = None,
        window_id: Optional[str] = None,
    ) -> int:
        """
        Get count of papers matching criteria.
        
        Args:
            category: Optional category filter
            window_id: Optional window filter
            
        Returns:
            Number of matching papers
        """
        query = "SELECT COUNT(*) FROM papers WHERE 1=1"
        params: List[Any] = []
        
        if category:
            query += " AND category = ?"
            params.append(category)
        
        if window_id:
            query += " AND window_id = ?"
            params.append(window_id)
        
        with self._get_connection() as conn:
            result = conn.execute(query, params).fetchone()
        
        return result[0]
    
    def update_citation_count(self, arxiv_id: str, citation_count: int) -> None:
        """
        Update citation count for a paper.
        
        Args:
            arxiv_id: ArXiv paper ID
            citation_count: New citation count
        """
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE papers 
                SET citation_count = ?, citation_fetched_at = CURRENT_TIMESTAMP
                WHERE arxiv_id = ?
                """,
                (citation_count, arxiv_id),
            )
            conn.commit()
    
    def update_citations_batch(self, citations: Dict[str, int]) -> int:
        """
        Update citation counts for multiple papers.
        
        Args:
            citations: Dict mapping arxiv_id to citation_count
            
        Returns:
            Number of papers updated
        """
        if not citations:
            return 0
        
        with self._get_connection() as conn:
            conn.executemany(
                """
                UPDATE papers 
                SET citation_count = ?, citation_fetched_at = CURRENT_TIMESTAMP
                WHERE arxiv_id = ?
                """,
                [(count, arxiv_id) for arxiv_id, count in citations.items()],
            )
            conn.commit()
        
        return len(citations)
    
    def mark_papers_sampled(self, arxiv_ids: List[str]) -> None:
        """
        Mark papers as sampled for analysis.
        
        Args:
            arxiv_ids: List of ArXiv IDs to mark
        """
        if not arxiv_ids:
            return
        
        with self._get_connection() as conn:
            conn.executemany(
                "UPDATE papers SET sampled = 1 WHERE arxiv_id = ?",
                [(arxiv_id,) for arxiv_id in arxiv_ids],
            )
            conn.commit()
    
    def get_arxiv_ids_without_citations(self, limit: int = 1000) -> List[str]:
        """
        Get ArXiv IDs that don't have citation data.
        
        Args:
            limit: Maximum number of IDs to return
            
        Returns:
            List of ArXiv IDs
        """
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT arxiv_id FROM papers 
                WHERE citation_fetched_at IS NULL
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        
        return [row["arxiv_id"] for row in rows]
    
    def get_latest_window_id(self) -> Optional[str]:
        """
        Get the most recent window ID in the database.
        
        Returns:
            Window ID or None if no papers
        """
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT window_id FROM papers ORDER BY published DESC LIMIT 1"
            ).fetchone()
        
        return row["window_id"] if row else None
    
    def set_metadata(self, key: str, value: str) -> None:
        """Set a metadata value."""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata (key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                """,
                (key, value),
            )
            conn.commit()
    
    def get_metadata(self, key: str) -> Optional[str]:
        """Get a metadata value."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = ?",
                (key,),
            ).fetchone()
        
        return row["value"] if row else None
    
    def _row_to_paper(self, row: sqlite3.Row) -> Paper:
        """Convert a database row to a Paper object."""
        return Paper(
            arxiv_id=row["arxiv_id"],
            title=row["title"],
            abstract=row["abstract"],
            category=row["category"],
            published=datetime.fromisoformat(row["published"]),
            updated=datetime.fromisoformat(row["updated"]) if row["updated"] else None,
            authors=json.loads(row["authors"]) if row["authors"] else [],
            citation_count=row["citation_count"],
            window_id=row["window_id"],
            sampled=bool(row["sampled"]),
        )
    
    def close(self) -> None:
        """Close database connection (no-op for SQLite with context managers)."""
        pass
