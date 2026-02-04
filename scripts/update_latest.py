#!/usr/bin/env -S uv run python
"""
Incremental update script for 6-month refreshes.

Usage:
    uv run scripts/update_latest.py --config config/config.yaml
    uv run scripts/update_latest.py --check  # Only check if update needed
    uv run scripts/update_latest.py --force  # Force update even if not needed
"""

import argparse
import sys
from pathlib import Path

from loguru import logger

from src.config import Config, set_config
from src.utils.incremental import IncrementalUpdater, UpdateScheduler
from src.utils.logger import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Incremental Update for Word Cloud")
    parser.add_argument(
        '--config',
        default='config/config.yaml',
        help='Config file path',
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='Only check if update is needed',
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force update even if not needed',
    )
    parser.add_argument(
        '--backup',
        action='store_true',
        default=True,
        help='Create backup before update (default: True)',
    )
    
    args = parser.parse_args()
    
    # Find config file
    script_dir = Path(__file__).parent.parent
    config_path = script_dir / args.config
    
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    # Load config
    config = Config.load(str(config_path))
    set_config(config)
    
    # Setup logging
    setup_logging(
        log_file=str(config.get_path(config.logging.file)),
        level=config.logging.level,
    )
    
    # Create updater
    updater = IncrementalUpdater.from_config(config)
    
    # Get status
    status = updater.get_update_status()
    logger.info("Current status:")
    logger.info(f"  Last processed window: {status['last_processed_window']}")
    logger.info(f"  Last update time: {status['last_update_time']}")
    logger.info(f"  Windows to update: {status['windows_to_update']}")
    
    if args.check:
        # Just report status
        if status['needs_update']:
            logger.info("Update is needed")
            print(f"NEEDS_UPDATE: {len(status['windows_to_update'])} windows")
            sys.exit(0)
        else:
            logger.info("No update needed")
            print("UP_TO_DATE")
            sys.exit(0)
    
    # Check if update needed
    if not status['needs_update'] and not args.force:
        logger.info("No update needed. Use --force to run anyway.")
        sys.exit(0)
    
    # Create backup
    if args.backup:
        backup_path = updater.backup_before_update()
        if backup_path:
            logger.info(f"Created backup: {backup_path}")
    
    # Run incremental update
    windows_to_update = updater.get_windows_to_update()
    
    if not windows_to_update:
        logger.info("No windows to update")
        sys.exit(0)
    
    logger.info(f"Updating {len(windows_to_update)} windows...")
    
    # Import pipeline components
    from scripts.run_pipeline import Pipeline
    
    pipeline = Pipeline(str(config_path))
    
    # Process only the windows that need updating
    for window in windows_to_update:
        logger.info(f"\nProcessing window: {window.id}")
        
        # Fetch papers for this window
        from src.data_collection.arxiv_fetcher import ArxivFetcher
        from src.data_collection.citation_fetcher import CitationFetcher
        from src.data_collection.sampler import TemporalSampler
        
        fetcher = ArxivFetcher.from_config(config)
        citation_fetcher = CitationFetcher.from_config(config) if config.data_collection.citation_api.enabled else None
        sampler = TemporalSampler.from_config(config)
        
        for category in config.data_collection.categories:
            logger.info(f"  Fetching {category}...")
            
            papers = fetcher.fetch_by_category_and_date(
                category=category,
                start_date=window.start_date,
                end_date=window.end_date,
                max_results=config.data_collection.sampling.papers_per_window * 2,
            )
            
            for paper in papers:
                paper.window_id = window.id
            
            # Fetch citations
            if citation_fetcher and papers:
                arxiv_ids = [p.arxiv_id for p in papers]
                citations = citation_fetcher.batch_get_citations(arxiv_ids)
                for paper in papers:
                    paper.citation_count = citations.get(paper.arxiv_id, 0)
            
            # Sample
            sampled = sampler.strategy.sample(
                papers,
                config.data_collection.sampling.papers_per_window,
            )
            for paper in sampled:
                paper.sampled = True
            
            # Save
            pipeline.database.save_papers(sampled)
            logger.info(f"    Saved {len(sampled)} papers")
        
        # Mark window as processed
        updater.mark_window_processed(window.id)
    
    # Run preprocessing and analysis for updated windows
    logger.info("\nRunning preprocessing...")
    pipeline.step_2_preprocess()
    
    logger.info("\nRunning analysis...")
    pipeline.step_3_analyze()
    
    logger.info("\nGenerating visualization...")
    pipeline.step_4_visualize()
    
    # Cleanup old backups
    updater.cleanup_old_backups(keep_n=5)
    
    logger.info("\nIncremental update completed successfully!")
    
    # Print final status
    final_status = updater.get_update_status()
    logger.info(f"New last processed window: {final_status['last_processed_window']}")


if __name__ == '__main__':
    main()
