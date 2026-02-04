"""Tests for time window management."""

import pytest
import sys
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.time_windows import TimeWindowManager, TimeWindow, generate_windows


class TestTimeWindowManager:
    """Tests for TimeWindowManager."""
    
    @pytest.fixture
    def manager(self):
        return TimeWindowManager(
            start_date=datetime(2020, 1, 1),
            end_date=datetime(2022, 12, 31),
            interval_months=6,
        )
    
    def test_window_generation(self, manager):
        """Test that windows are generated correctly."""
        windows = manager.windows
        
        # Should have 6 windows (2020 H1, H2, 2021 H1, H2, 2022 H1, H2)
        assert len(windows) == 6
    
    def test_window_ids(self, manager):
        """Test window ID format."""
        window_ids = manager.window_ids
        
        assert '2020_H1' in window_ids
        assert '2020_H2' in window_ids
        assert '2021_H1' in window_ids
    
    def test_get_window_by_id(self, manager):
        """Test window lookup by ID."""
        window = manager.get_window_by_id('2021_H1')
        
        assert window is not None
        assert window.year == 2021
        assert window.half == 'H1'
    
    def test_get_window_for_date(self, manager):
        """Test finding window for a specific date."""
        # July 2021 should be in 2021_H2
        window = manager.get_window_for_date(datetime(2021, 7, 15))
        
        assert window is not None
        assert window.id == '2021_H2'
    
    def test_get_windows_after(self, manager):
        """Test getting windows after a specific one."""
        windows_after = manager.get_windows_after('2021_H1')
        
        # Should have 2021_H2, 2022_H1, 2022_H2
        assert len(windows_after) == 3
        assert windows_after[0].id == '2021_H2'
    
    def test_window_pairs(self, manager):
        """Test consecutive window pairs."""
        pairs = manager.get_window_pairs()
        
        assert len(pairs) == 5  # n-1 pairs
        assert pairs[0][0].id == '2020_H1'
        assert pairs[0][1].id == '2020_H2'


class TestTimeWindow:
    """Tests for TimeWindow dataclass."""
    
    def test_window_properties(self):
        """Test window properties."""
        window = TimeWindow(
            id='2021_H1',
            start_date=datetime(2021, 1, 1),
            end_date=datetime(2021, 6, 30),
            index=0,
        )
        
        assert window.year == 2021
        assert window.half == 'H1'
        assert window.label == '2021 H1'
    
    def test_contains(self):
        """Test date containment check."""
        window = TimeWindow(
            id='2021_H1',
            start_date=datetime(2021, 1, 1),
            end_date=datetime(2021, 7, 1),
            index=0,
        )
        
        assert window.contains(datetime(2021, 3, 15))
        assert not window.contains(datetime(2020, 12, 31))
        assert not window.contains(datetime(2021, 7, 1))  # End date exclusive
    
    def test_to_dict(self):
        """Test serialization."""
        window = TimeWindow(
            id='2021_H1',
            start_date=datetime(2021, 1, 1),
            end_date=datetime(2021, 7, 1),
            index=2,
        )
        
        d = window.to_dict()
        
        assert d['id'] == '2021_H1'
        assert d['start_date'] == '2021-01-01'
        assert d['index'] == 2


class TestGenerateWindows:
    """Tests for generate_windows helper."""
    
    def test_default_generation(self):
        """Test default window generation."""
        windows = generate_windows(
            start_year=2020,
            end_year=2021,
            interval_months=6,
        )
        
        assert len(windows) >= 3
        assert windows[0].id == '2020_H1'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
