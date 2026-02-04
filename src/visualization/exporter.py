"""
JSON export for web visualization.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger


class JSONExporter:
    """
    Exports word cloud data to JSON format for web visualization.
    
    Output structure:
    {
        "metadata": {
            "category": "cs.CV",
            "time_windows": [...],
            "generation_date": "2026-02-03T09:41:00",
            ...
        },
        "layouts": [
            {"window_id": "2016_H1", "words": [...]},
            ...
        ],
        "term_trajectories": {
            "transformer": {"frequencies": [...], ...},
            ...
        }
    }
    """
    
    def __init__(
        self,
        results_dir: str = "data/results",
        web_data_dir: str = "web/assets/data",
        indent: int = 2,
    ):
        """
        Initialize the exporter.
        
        Args:
            results_dir: Directory for result files
            web_data_dir: Directory for web data files
            indent: JSON indentation level
        """
        self.results_dir = Path(results_dir)
        self.web_data_dir = Path(web_data_dir)
        self.indent = indent
        
        # Ensure directories exist
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.web_data_dir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_config(cls, config) -> "JSONExporter":
        """
        Create JSONExporter from configuration.
        
        Args:
            config: Config object
            
        Returns:
            JSONExporter instance
        """
        return cls(
            results_dir=str(config.get_results_dir()),
            web_data_dir=str(config.get_web_data_dir()),
        )
    
    def _get_git_metadata(self) -> Dict[str, Any]:
        """
        Get current git commit hash and branch.
        
        Returns:
            Dictionary with git metadata (hash, branch, dirty flag)
        """
        metadata = {
            "git_hash": "unknown",
            "git_branch": "unknown",
            "git_dirty": False,
        }
        
        try:
            # Get commit hash
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            metadata["git_hash"] = result.stdout.strip()[:8]  # Short hash
            
            # Get branch name
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            metadata["git_branch"] = result.stdout.strip()
            
            # Check if repo is dirty (uncommitted changes)
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            )
            metadata["git_dirty"] = bool(result.stdout.strip())
            
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.warning(f"Could not get git metadata: {e}")
        
        return metadata
    
    def _get_python_version(self) -> str:
        """
        Get Python version.
        
        Returns:
            Python version string (e.g., "3.10.12")
        """
        return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    
    def _get_uv_version(self) -> str:
        """
        Get uv version.
        
        Returns:
            UV version string or "unknown"
        """
        try:
            result = subprocess.run(
                ["uv", "--version"],
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "unknown"
    
    def export(
        self,
        layouts: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        term_trajectories: Optional[Dict[str, Dict]] = None,
        category: str = "cs.CV",
    ) -> Path:
        """
        Export complete word cloud data to JSON.
        
        Args:
            layouts: List of word cloud layouts by window
            metadata: Metadata about the analysis
            term_trajectories: Optional term evolution data
            category: Category identifier for filename
            
        Returns:
            Path to exported JSON file
        """
        # Normalize layouts for client-side positioning
        normalized_layouts = []
        for layout in layouts:
            words = []
            for word in layout.get("words", []):
                cleaned = {
                    "text": word.get("text"),
                    "size": word.get("size"),
                    "color": word.get("color"),
                    "score": word.get("score"),
                    "rank": word.get("rank"),
                }
                if "metrics" in word:
                    cleaned["metrics"] = word["metrics"]
                words.append(cleaned)
            normalized_layouts.append({
                "window_id": layout.get("window_id"),
                "words": words,
            })
        
        # Get git metadata
        git_info = self._get_git_metadata()
        
        # Build output structure
        data = {
            "metadata": {
                **metadata,
                "category": category,
                "generation_date": datetime.now().isoformat(),
                "n_layouts": len(layouts),
                "build_info": {
                    "git_hash": git_info["git_hash"],
                    "git_branch": git_info["git_branch"],
                    "git_dirty": git_info["git_dirty"],
                    "python_version": self._get_python_version(),
                    "uv_version": self._get_uv_version(),
                },
            },
            "layouts": normalized_layouts,
        }
        
        if term_trajectories:
            data["term_trajectories"] = term_trajectories
        
        # Write to results directory
        filename = f"wordcloud_{category.replace('.', '_').lower()}.json"
        results_path = self.results_dir / filename
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=self.indent, ensure_ascii=False)
        
        logger.info(f"Exported word cloud data to {results_path}")
        
        # Also copy to web data directory
        web_path = self.web_data_dir / filename
        with open(web_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=self.indent, ensure_ascii=False)
        
        logger.info(f"Copied to web directory: {web_path}")
        
        return results_path
    
    def export_metadata(
        self,
        time_windows: List[Dict],
        sampling_stats: Dict[str, Any],
        analysis_config: Dict[str, Any],
        category: str,
    ) -> Dict[str, Any]:
        """
        Build metadata dictionary for export.
        
        Args:
            time_windows: List of time window info dicts
            sampling_stats: Sampling statistics
            analysis_config: Analysis configuration
            category: ArXiv category
            
        Returns:
            Metadata dictionary
        """
        return {
            "category": category,
            "description": f"{category} papers from ArXiv",
            "time_windows": time_windows,
            "sampling": sampling_stats,
            "analysis_config": analysis_config,
            "version": "1.0.0",
        }
    
    def export_term_trajectories(
        self,
        term_frequencies: Dict[str, List[float]],
        window_ids: List[str],
        top_n: int = 500,
        include_stats: bool = True,
    ) -> Dict[str, Dict]:
        """
        Build term trajectory data for export.
        
        Args:
            term_frequencies: Dict mapping term to frequency list
            window_ids: Ordered list of window IDs
            top_n: Number of terms to include
            include_stats: Include statistical summaries
            
        Returns:
            Dict mapping term to trajectory info
        """
        # Sort by total frequency
        sorted_terms = sorted(
            term_frequencies.items(),
            key=lambda x: sum(x[1]),
            reverse=True,
        )[:top_n]
        
        trajectories = {}
        
        for term, freqs in sorted_terms:
            trajectory = {
                "frequencies": freqs,
                "window_ids": window_ids,
            }
            
            if include_stats:
                # Find first non-zero appearance
                first_appearance = -1
                for i, f in enumerate(freqs):
                    if f > 0:
                        first_appearance = i
                        break
                
                # Find peak
                peak_idx = int(max(range(len(freqs)), key=lambda i: freqs[i]))
                
                # Calculate growth
                if freqs[0] > 0:
                    total_growth = (freqs[-1] - freqs[0]) / freqs[0]
                elif freqs[-1] > 0:
                    total_growth = float('inf')
                else:
                    total_growth = 0.0
                
                trajectory.update({
                    "first_appearance": window_ids[first_appearance] if first_appearance >= 0 else None,
                    "peak_window": window_ids[peak_idx],
                    "peak_frequency": freqs[peak_idx],
                    "total_growth": total_growth if total_growth != float('inf') else 1000.0,
                    "category": self._categorize_term(freqs),
                })
            
            trajectories[term] = trajectory
        
        return trajectories
    
    def _categorize_term(
        self,
        frequencies: List[float],
        emerging_threshold: float = 2.0,
        declining_threshold: float = -0.5,
    ) -> str:
        """
        Categorize term based on its trajectory.
        
        Args:
            frequencies: Frequency time series
            emerging_threshold: Growth ratio for "emerging"
            declining_threshold: Growth ratio for "declining"
            
        Returns:
            Category string: "emerging", "declining", "stable", "peaked"
        """
        if len(frequencies) < 2:
            return "stable"
        
        # Compare first and last third
        n = len(frequencies)
        third = max(1, n // 3)
        
        early = sum(frequencies[:third]) / third
        late = sum(frequencies[-third:]) / third
        
        if early < 0.01:  # Started near zero
            if late > 0.1:
                return "emerging"
            return "stable"
        
        ratio = late / early
        
        if ratio > emerging_threshold:
            return "emerging"
        elif ratio < (1 + declining_threshold):
            return "declining"
        
        # Check for peaked pattern
        mid = sum(frequencies[third:2*third]) / third
        if mid > early * 1.5 and mid > late * 1.5:
            return "peaked"
        
        return "stable"
    
    def append_layout(
        self,
        new_layout: Dict[str, Any],
        category: str,
    ) -> bool:
        """
        Append a new layout to existing JSON file (for incremental updates).
        
        Args:
            new_layout: New word cloud layout
            category: Category identifier
            
        Returns:
            True if successful
        """
        filename = f"wordcloud_{category.replace('.', '_').lower()}.json"
        filepath = self.results_dir / filename
        
        if not filepath.exists():
            logger.error(f"Cannot append: {filepath} does not exist")
            return False
        
        try:
            # Load existing data
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Append new layout
            data["layouts"].append(new_layout)
            data["metadata"]["n_layouts"] = len(data["layouts"])
            data["metadata"]["generation_date"] = datetime.now().isoformat()
            
            # Write back
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=self.indent, ensure_ascii=False)
            
            # Update web copy
            web_path = self.web_data_dir / filename
            with open(web_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=self.indent, ensure_ascii=False)
            
            logger.info(f"Appended layout for {new_layout['window_id']}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to append layout: {e}")
            return False
    
    def export_csv_summary(
        self,
        layouts: List[Dict[str, Any]],
        category: str,
    ) -> Path:
        """
        Export term rankings to CSV for analysis.
        
        Args:
            layouts: List of word cloud layouts
            category: Category identifier
            
        Returns:
            Path to CSV file
        """
        import csv
        
        filename = f"term_rankings_{category.replace('.', '_').lower()}.csv"
        filepath = self.results_dir / filename
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'window_id', 'rank', 'term', 'score', 'size', 'color'
            ])
            
            for layout in layouts:
                window_id = layout['window_id']
                for word in layout['words']:
                    writer.writerow([
                        window_id,
                        word['rank'],
                        word['text'],
                        word['score'],
                        word['size'],
                        word['color'],
                    ])
        
        logger.info(f"Exported CSV summary to {filepath}")
        return filepath
    
    def get_file_paths(self, category: str) -> Dict[str, Path]:
        """Get paths for all output files for a category."""
        cat_safe = category.replace('.', '_').lower()
        return {
            "json": self.results_dir / f"wordcloud_{cat_safe}.json",
            "csv": self.results_dir / f"term_rankings_{cat_safe}.csv",
            "web": self.web_data_dir / f"wordcloud_{cat_safe}.json",
        }
