"""
Time window management for temporal analysis.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

from dateutil.relativedelta import relativedelta


@dataclass
class TimeWindow:
    """Represents a time window for analysis."""
    
    id: str
    start_date: datetime
    end_date: datetime
    index: int
    
    @property
    def year(self) -> int:
        """Get the year of the window start."""
        return self.start_date.year
    
    @property
    def half(self) -> str:
        """Get which half of the year (H1 or H2)."""
        return "H1" if self.start_date.month <= 6 else "H2"
    
    @property
    def label(self) -> str:
        """Get human-readable label."""
        return f"{self.year} {self.half}"
    
    def contains(self, date: datetime) -> bool:
        """Check if a date falls within this window."""
        return self.start_date <= date < self.end_date
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "start_date": self.start_date.strftime("%Y-%m-%d"),
            "end_date": self.end_date.strftime("%Y-%m-%d"),
            "index": self.index,
            "label": self.label,
        }


class TimeWindowManager:
    """
    Manages time window generation and lookup.
    
    Supports configurable start/end dates and interval sizes.
    """
    
    def __init__(
        self,
        start_date: datetime,
        end_date: datetime,
        interval_months: int = 6,
    ):
        """
        Initialize the time window manager.
        
        Args:
            start_date: Start of the analysis period
            end_date: End of the analysis period
            interval_months: Size of each window in months (default: 6)
        """
        self.start_date = start_date
        self.end_date = end_date
        self.interval_months = interval_months
        self._windows: Optional[List[TimeWindow]] = None
    
    @classmethod
    def from_config(cls, config) -> "TimeWindowManager":
        """
        Create TimeWindowManager from configuration.
        
        Args:
            config: Config object or data_collection config section
            
        Returns:
            TimeWindowManager instance
        """
        if hasattr(config, 'data_collection'):
            time_range = config.data_collection.time_range
        else:
            time_range = config.time_range
        
        return cls(
            start_date=time_range.start_date,
            end_date=time_range.end_date,
            interval_months=time_range.interval_months,
        )
    
    @property
    def windows(self) -> List[TimeWindow]:
        """Get all time windows (lazily generated)."""
        if self._windows is None:
            self._windows = self._generate_windows()
        return self._windows
    
    def _generate_windows(self) -> List[TimeWindow]:
        """Generate all time windows for the configured period."""
        windows = []
        current = self.start_date
        index = 0
        
        while current < self.end_date:
            # Calculate window end
            next_date = current + relativedelta(months=self.interval_months)
            if next_date > self.end_date:
                next_date = self.end_date
            
            # Generate window ID
            half = "H1" if current.month <= 6 else "H2"
            window_id = f"{current.year}_{half}"
            
            windows.append(TimeWindow(
                id=window_id,
                start_date=current,
                end_date=next_date,
                index=index,
            ))
            
            current = next_date
            index += 1
        
        return windows
    
    def get_window_by_id(self, window_id: str) -> Optional[TimeWindow]:
        """
        Get a time window by its ID.
        
        Args:
            window_id: Window ID (e.g., "2020_H1")
            
        Returns:
            TimeWindow or None if not found
        """
        for window in self.windows:
            if window.id == window_id:
                return window
        return None
    
    def get_window_by_index(self, index: int) -> Optional[TimeWindow]:
        """
        Get a time window by its index.
        
        Args:
            index: Window index (0-based)
            
        Returns:
            TimeWindow or None if out of range
        """
        if 0 <= index < len(self.windows):
            return self.windows[index]
        return None
    
    def get_window_for_date(self, date: datetime) -> Optional[TimeWindow]:
        """
        Get the time window containing a specific date.
        
        Args:
            date: The date to look up
            
        Returns:
            TimeWindow or None if date is outside the analysis period
        """
        for window in self.windows:
            if window.contains(date):
                return window
        return None
    
    def get_latest_window(self) -> TimeWindow:
        """Get the most recent time window."""
        return self.windows[-1]
    
    def get_windows_after(self, window_id: str) -> List[TimeWindow]:
        """
        Get all windows after a specific window (exclusive).
        
        Useful for incremental updates.
        
        Args:
            window_id: Window ID to start from
            
        Returns:
            List of windows after the specified window
        """
        found = False
        result = []
        
        for window in self.windows:
            if found:
                result.append(window)
            if window.id == window_id:
                found = True
        
        return result
    
    def get_window_pairs(self) -> List[Tuple[TimeWindow, TimeWindow]]:
        """
        Get consecutive window pairs for burst detection.
        
        Returns:
            List of (previous_window, current_window) tuples
        """
        pairs = []
        for i in range(1, len(self.windows)):
            pairs.append((self.windows[i - 1], self.windows[i]))
        return pairs
    
    @property
    def n_windows(self) -> int:
        """Get the total number of windows."""
        return len(self.windows)
    
    @property
    def window_ids(self) -> List[str]:
        """Get all window IDs in order."""
        return [w.id for w in self.windows]
    
    def to_dict_list(self) -> List[dict]:
        """Convert all windows to list of dictionaries."""
        return [w.to_dict() for w in self.windows]
    
    def __len__(self) -> int:
        return self.n_windows
    
    def __iter__(self):
        return iter(self.windows)
    
    def __getitem__(self, index: int) -> TimeWindow:
        return self.windows[index]


# Convenience function for generating windows
def generate_windows(
    start_year: int = 2016,
    end_year: int = 2026,
    interval_months: int = 6,
) -> List[TimeWindow]:
    """
    Generate time windows for the specified period.
    
    Args:
        start_year: Start year (default: 2016)
        end_year: End year (default: 2026)
        interval_months: Window size in months (default: 6)
        
    Returns:
        List of TimeWindow objects
    """
    manager = TimeWindowManager(
        start_date=datetime(start_year, 1, 1),
        end_date=datetime(end_year, 12, 31),
        interval_months=interval_months,
    )
    return manager.windows
