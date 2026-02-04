"""
Incremental update system for 6-month refreshes.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger

from ..config import Config
from ..data_collection.database import PaperDatabase
from .time_windows import TimeWindowManager, TimeWindow


class IncrementalUpdater:
    """
    Handles incremental updates for the word cloud system.
    
    Detects new time windows and updates only what's needed.
    """
    
    def __init__(
        self,
        config: Config,
        database: PaperDatabase,
        window_manager: TimeWindowManager,
    ):
        """
        Initialize the incremental updater.
        
        Args:
            config: Application configuration
            database: Paper database
            window_manager: Time window manager
        """
        self.config = config
        self.database = database
        self.window_manager = window_manager
    
    @classmethod
    def from_config(cls, config: Config) -> "IncrementalUpdater":
        """
        Create IncrementalUpdater from configuration.
        
        Args:
            config: Config object
            
        Returns:
            IncrementalUpdater instance
        """
        database = PaperDatabase(config.get_database_path())
        window_manager = TimeWindowManager.from_config(config)
        return cls(config, database, window_manager)
    
    def get_latest_processed_window(self) -> Optional[str]:
        """
        Get the most recent window ID that has been fully processed.
        
        Returns:
            Window ID or None if no data
        """
        # Check metadata table
        last_window = self.database.get_metadata("last_processed_window")
        if last_window:
            return last_window
        
        # Fall back to checking papers table
        return self.database.get_latest_window_id()
    
    def get_windows_to_update(self) -> List[TimeWindow]:
        """
        Determine which windows need to be updated.
        
        Returns:
            List of TimeWindow objects needing update
        """
        last_processed = self.get_latest_processed_window()
        
        if last_processed is None:
            # No data - process all windows
            logger.info("No existing data, all windows need processing")
            return self.window_manager.windows
        
        # Get windows after the last processed
        windows_to_update = self.window_manager.get_windows_after(last_processed)
        
        # Also check if we're in a new window that hasn't been fully processed
        current_date = datetime.now()
        current_window = self.window_manager.get_window_for_date(current_date)
        
        if current_window and current_window.id not in [w.id for w in windows_to_update]:
            # Check if current window has been processed
            if current_window.id != last_processed:
                windows_to_update.append(current_window)
        
        logger.info(f"Found {len(windows_to_update)} windows to update")
        return windows_to_update
    
    def needs_update(self) -> bool:
        """
        Check if an update is needed.
        
        Returns:
            True if new windows need processing
        """
        return len(self.get_windows_to_update()) > 0
    
    def mark_window_processed(self, window_id: str) -> None:
        """
        Mark a window as fully processed.
        
        Args:
            window_id: Window ID to mark
        """
        self.database.set_metadata("last_processed_window", window_id)
        self.database.set_metadata(
            "last_update_time",
            datetime.now().isoformat(),
        )
        logger.info(f"Marked window {window_id} as processed")
    
    def get_update_status(self) -> Dict:
        """
        Get current update status.
        
        Returns:
            Dict with status information
        """
        last_processed = self.get_latest_processed_window()
        last_update_time = self.database.get_metadata("last_update_time")
        windows_to_update = self.get_windows_to_update()
        
        return {
            "last_processed_window": last_processed,
            "last_update_time": last_update_time,
            "needs_update": len(windows_to_update) > 0,
            "windows_to_update": [w.id for w in windows_to_update],
            "total_windows": len(self.window_manager.windows),
        }
    
    def backup_before_update(self) -> Optional[Path]:
        """
        Create a backup of the database before updating.
        
        Returns:
            Path to backup file or None if failed
        """
        db_path = self.config.get_database_path()
        if not db_path.exists():
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = db_path.parent / "backups"
        backup_dir.mkdir(exist_ok=True)
        
        backup_path = backup_dir / f"papers_backup_{timestamp}.db"
        
        import shutil
        shutil.copy2(db_path, backup_path)
        
        logger.info(f"Created backup at {backup_path}")
        return backup_path
    
    def cleanup_old_backups(self, keep_n: int = 5) -> int:
        """
        Remove old backup files, keeping the most recent N.
        
        Args:
            keep_n: Number of backups to keep
            
        Returns:
            Number of backups removed
        """
        db_path = self.config.get_database_path()
        backup_dir = db_path.parent / "backups"
        
        if not backup_dir.exists():
            return 0
        
        # Get all backup files sorted by modification time
        backups = sorted(
            backup_dir.glob("papers_backup_*.db"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        
        # Remove old backups
        removed = 0
        for backup in backups[keep_n:]:
            backup.unlink()
            removed += 1
        
        if removed > 0:
            logger.info(f"Removed {removed} old backups")
        
        return removed
    
    def get_data_version(self) -> Dict:
        """
        Get version information for the current data.
        
        Returns:
            Dict with version info
        """
        return {
            "config_version": self.config.project.version,
            "last_processed_window": self.get_latest_processed_window(),
            "last_update_time": self.database.get_metadata("last_update_time"),
            "total_papers": self.database.get_paper_count(),
            "categories": self.config.data_collection.categories,
        }


class UpdateScheduler:
    """
    Determines when updates should run.
    """
    
    def __init__(
        self,
        window_manager: TimeWindowManager,
        grace_days: int = 7,
    ):
        """
        Initialize the scheduler.
        
        Args:
            window_manager: Time window manager
            grace_days: Days after window end before updating
        """
        self.window_manager = window_manager
        self.grace_days = grace_days
    
    def should_run_update(
        self,
        last_update: Optional[datetime] = None,
    ) -> Tuple[bool, str]:
        """
        Determine if an update should run now.
        
        Args:
            last_update: Datetime of last update
            
        Returns:
            Tuple of (should_update, reason)
        """
        current_date = datetime.now()
        
        # Find the current window
        current_window = self.window_manager.get_window_for_date(current_date)
        
        if current_window is None:
            return False, "Current date outside configured time range"
        
        # Check if we're past the grace period for the current window
        days_into_window = (current_date - current_window.start_date).days
        
        if days_into_window >= self.grace_days:
            # We should have data for the previous window now
            if last_update is None:
                return True, "No previous update recorded"
            
            # Check if we've updated since this window started
            if last_update < current_window.start_date:
                return True, f"New window {current_window.id} available"
        
        return False, f"Waiting for grace period ({self.grace_days - days_into_window} days remaining)"
    
    def get_next_update_date(self) -> Optional[datetime]:
        """
        Get the next recommended update date.
        
        Returns:
            Datetime of next update or None
        """
        from dateutil.relativedelta import relativedelta
        
        current_date = datetime.now()
        current_window = self.window_manager.get_window_for_date(current_date)
        
        if current_window is None:
            return None
        
        # Next update should be grace_days after the next window starts
        next_window_idx = current_window.index + 1
        if next_window_idx < len(self.window_manager.windows):
            next_window = self.window_manager.windows[next_window_idx]
            return next_window.start_date + relativedelta(days=self.grace_days)
        
        return None
