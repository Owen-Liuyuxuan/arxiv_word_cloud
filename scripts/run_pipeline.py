#!/usr/bin/env -S uv run python
"""
End-to-end pipeline orchestrator for ArXiv Word Cloud Evolution.

Usage:
    uv run scripts/run_pipeline.py --config config/config.yaml
    uv run scripts/run_pipeline.py --step fetch  # Run specific step
    uv run scripts/run_pipeline.py --test        # Quick test mode
"""

import argparse
import sys
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from src.config import Config, set_config
from src.data_collection.arxiv_fetcher import ArxivFetcher
from src.data_collection.citation_fetcher import CitationFetcher
from src.data_collection.sampler import TemporalSampler
from src.data_collection.database import PaperDatabase
from src.preprocessing.text_cleaner import TextCleaner
from src.preprocessing.tokenizer import SpacyTokenizer
from src.preprocessing.ngram_extractor import NgramExtractor
from src.analysis.tfidf_analyzer import TemporalTFIDF
from src.analysis.burst_detector import BurstDetector
from src.analysis.entropy_calculator import EntropyCalculator
from src.analysis.term_scorer import CompositeScorer
from src.visualization.wordcloud_generator import WordCloudGenerator
from src.visualization.exporter import JSONExporter
from src.utils.time_windows import TimeWindowManager
from src.utils.logger import setup_logging


class Pipeline:
    """Main pipeline orchestrator."""
    
    def __init__(self, config_path: str, test_mode: bool = False):
        """
        Initialize the pipeline.
        
        Args:
            config_path: Path to configuration file
            test_mode: Run in test mode with reduced data
        """
        self.config = Config.load(config_path)
        set_config(self.config)
        
        self.test_mode = test_mode
        if test_mode:
            # Override for testing
            self.config.data_collection.sampling.papers_per_window = 100
        
        # Initialize components
        self.database = PaperDatabase(self.config.get_database_path())
        self.window_manager = TimeWindowManager.from_config(self.config)
        
        # Setup logging
        setup_logging(
            log_file=str(self.config.get_path(self.config.logging.file)),
            level=self.config.logging.level,
        )
        
        logger.info(f"Pipeline initialized with {len(self.window_manager.windows)} time windows")
        if test_mode:
            logger.warning("Running in TEST MODE with reduced data")
    
    def run_all(self):
        """Execute full pipeline."""
        logger.info("Starting ArXiv Word Cloud Evolution Pipeline")
        
        self.step_1_fetch_papers()
        self.step_2_preprocess()
        self.step_3_analyze()
        self.step_4_visualize()
        
        logger.info("Pipeline completed successfully!")
    
    def step_1_fetch_papers(self):
        """Fetch papers from ArXiv and citations."""
        logger.info("=" * 50)
        logger.info("Step 1: Fetching papers from ArXiv")
        logger.info("=" * 50)
        
        fetcher = ArxivFetcher.from_config(self.config)
        citation_fetcher = CitationFetcher.from_config(self.config) if self.config.data_collection.citation_api.enabled else None
        sampler = TemporalSampler.from_config(self.config)
        
        for category in self.config.data_collection.categories:
            logger.info(f"\nProcessing category: {category}")
            
            all_papers = []
            
            for window in tqdm(self.window_manager.windows, desc=f"Fetching {category}"):
                # Check if already fetched
                existing_count = self.database.get_paper_count(category, window.id)
                if existing_count >= self.config.data_collection.sampling.papers_per_window:
                    logger.info(f"  {window.id}: Already have {existing_count} papers, skipping")
                    continue
                
                # Fetch papers for this window
                papers = fetcher.fetch_by_category_and_date(
                    category=category,
                    start_date=window.start_date,
                    end_date=window.end_date,
                    max_results=self.config.data_collection.sampling.papers_per_window * 2,  # Fetch extra for sampling
                )
                
                # Assign window ID
                for paper in papers:
                    paper.window_id = window.id
                
                all_papers.extend(papers)
                logger.info(f"  {window.id}: Fetched {len(papers)} papers")
            
            # Fetch citations if enabled
            if citation_fetcher and all_papers:
                logger.info(f"\nFetching citations for {len(all_papers)} papers...")
                arxiv_ids = [p.arxiv_id for p in all_papers]
                citations = citation_fetcher.batch_get_citations(arxiv_ids)
                
                for paper in all_papers:
                    paper.citation_count = citations.get(paper.arxiv_id, 0)
            
            # Sample papers
            logger.info(f"\nSampling papers for {category}...")
            papers_by_window = sampler.assign_windows(all_papers, self.window_manager)
            sampled, stats = sampler.sample_papers(all_papers, self.window_manager)
            
            # Save to database
            for window_id, papers in sampled.items():
                self.database.save_papers(papers)
            
            logger.info(f"Saved {stats['total_sampled']} sampled papers for {category}")
    
    def step_2_preprocess(self):
        """Preprocess text data."""
        logger.info("=" * 50)
        logger.info("Step 2: Preprocessing text")
        logger.info("=" * 50)
        
        cleaner = TextCleaner.from_config(self.config)
        tokenizer = SpacyTokenizer.from_config(self.config)
        ngram_extractor = NgramExtractor.from_config(self.config)
        
        for category in self.config.data_collection.categories:
            logger.info(f"\nProcessing category: {category}")
            
            processed_dir = self.config.get_processed_dir() / category.replace(".", "_")
            processed_dir.mkdir(parents=True, exist_ok=True)
            
            for window in tqdm(self.window_manager.windows, desc=f"Preprocessing {category}"):
                papers = self.database.get_papers_by_window(window.id, category, sampled_only=True)
                
                if not papers:
                    logger.warning(f"  {window.id}: No papers to process")
                    continue
                
                # Process each paper
                documents = []
                for paper in papers:
                    # Clean text
                    clean_text = cleaner.clean_paper(paper.title, paper.abstract)
                    documents.append(clean_text)
                
                # Tokenize (batch)
                tokenized = tokenizer.tokenize_batch(documents)
                
                # Extract n-grams
                term_freq, doc_freq = ngram_extractor.extract_from_documents(tokenized)
                
                # Save to processed directory (as parquet would be ideal, but simple pickle for now)
                import json
                output_file = processed_dir / f"{window.id}_ngrams.json"
                with open(output_file, 'w') as f:
                    json.dump({
                        "term_frequencies": term_freq,
                        "document_frequencies": doc_freq,
                        "n_documents": len(documents),
                    }, f)
                
                logger.debug(f"  {window.id}: {len(term_freq)} unique terms from {len(papers)} papers")
    
    def step_3_analyze(self):
        """Compute metrics."""
        logger.info("=" * 50)
        logger.info("Step 3: Analyzing term metrics")
        logger.info("=" * 50)
        
        tfidf = TemporalTFIDF.from_config(self.config)
        burst_detector = BurstDetector.from_config(self.config)
        entropy_calc = EntropyCalculator.from_config(self.config)
        scorer = CompositeScorer.from_config(self.config)
        
        for category in self.config.data_collection.categories:
            logger.info(f"\nAnalyzing category: {category}")
            
            processed_dir = self.config.get_processed_dir() / category.replace(".", "_")
            features_dir = self.config.get_features_dir()
            features_dir.mkdir(parents=True, exist_ok=True)
            
            # Load all n-gram data
            import json
            documents_by_window = {}
            term_freq_by_window = {}
            
            for window in self.window_manager.windows:
                ngram_file = processed_dir / f"{window.id}_ngrams.json"
                if ngram_file.exists():
                    with open(ngram_file) as f:
                        data = json.load(f)
                    term_freq_by_window[window.id] = data["term_frequencies"]
                    
                    # For TF-IDF, we need document texts
                    papers = self.database.get_papers_by_window(window.id, category, sampled_only=True)
                    cleaner = TextCleaner.from_config(self.config)
                    documents_by_window[window.id] = [
                        cleaner.clean_paper(p.title, p.abstract) for p in papers
                    ]
            
            # Compute TF-IDF
            logger.info("  Computing TF-IDF...")
            tfidf_matrices = tfidf.fit_transform(documents_by_window)
            tfidf_scores = tfidf.get_term_scores_by_window(tfidf_matrices)
            
            # Get term frequencies over time for burst/entropy
            all_terms = set()
            for scores in tfidf_scores.values():
                all_terms.update(scores.keys())
            
            term_frequencies = {}
            window_ids = sorted(term_freq_by_window.keys())
            for term in all_terms:
                freqs = []
                for window_id in window_ids:
                    freq = term_freq_by_window.get(window_id, {}).get(term, 0)
                    freqs.append(freq)
                term_frequencies[term] = freqs
            
            # Compute burst scores
            logger.info("  Computing burst scores...")
            burst_by_window = {}
            for i, window_id in enumerate(window_ids):
                burst_scores = burst_detector.get_burst_scores(term_frequencies, i)
                burst_by_window[window_id] = burst_scores
            
            # Compute entropy
            logger.info("  Computing entropy...")
            entropy_scores = entropy_calc.compute_entropy(term_frequencies)
            
            # Compute composite scores
            logger.info("  Computing composite scores...")
            scores_by_window = scorer.compute_all_windows(
                tfidf_scores,
                burst_by_window,
                entropy_scores,
                top_n=self.config.visualization.wordcloud.max_words,
            )
            
            # Save features
            output_file = features_dir / f"{category.replace('.', '_')}_scores.json"
            with open(output_file, 'w') as f:
                json.dump({
                    "scores_by_window": scores_by_window,
                    "entropy_scores": entropy_scores,
                    "term_frequencies": term_frequencies,
                    "window_ids": window_ids,
                }, f)
            
            logger.info(f"  Saved analysis results to {output_file}")
    
    def step_4_visualize(self):
        """Generate word clouds and export."""
        logger.info("=" * 50)
        logger.info("Step 4: Generating visualizations")
        logger.info("=" * 50)
        
        generator = WordCloudGenerator.from_config(self.config)
        exporter = JSONExporter.from_config(self.config)
        
        for category in self.config.data_collection.categories:
            logger.info(f"\nGenerating visualization for {category}")
            
            # Load analysis results
            import json
            features_dir = self.config.get_features_dir()
            scores_file = features_dir / f"{category.replace('.', '_')}_scores.json"
            
            if not scores_file.exists():
                logger.error(f"  Analysis results not found: {scores_file}")
                continue
            
            with open(scores_file) as f:
                analysis = json.load(f)
            
            scores_by_window = analysis["scores_by_window"]
            term_frequencies = analysis["term_frequencies"]
            window_ids = analysis["window_ids"]
            
            # Generate word cloud layouts
            layouts = []
            for window_id in tqdm(window_ids, desc="Generating layouts"):
                scores = scores_by_window.get(window_id, [])
                
                # Convert list of dicts to score dict
                term_scores = {item["term"]: item["composite_score"] for item in scores}
                term_metrics = {
                    item["term"]: {
                        "tfidf": item["tfidf_score"],
                        "burst": item["burst_score"],
                        "entropy": item["entropy_score"],
                    }
                    for item in scores
                }
                
                layout = generator.generate(term_scores, window_id, term_metrics)
                layouts.append(layout)
            
            # Build metadata
            metadata = {
                "time_windows": [
                    {
                        "id": w.id,
                        "label": w.label,
                        "start_date": w.start_date.strftime("%Y-%m-%d"),
                        "end_date": w.end_date.strftime("%Y-%m-%d"),
                        "n_papers": self.database.get_paper_count(category, w.id),
                    }
                    for w in self.window_manager.windows
                ],
                "analysis_config": {
                    "tfidf_mode": self.config.analysis.tfidf.mode,
                    "composite_weights": {
                        "alpha": self.config.analysis.composite_score.alpha,
                        "beta": self.config.analysis.composite_score.beta,
                        "gamma": self.config.analysis.composite_score.gamma,
                    }
                }
            }
            
            # Build term trajectories
            trajectories = exporter.export_term_trajectories(
                term_frequencies,
                window_ids,
                top_n=500,
            )
            
            # Export
            exporter.export(
                layouts=layouts,
                metadata=metadata,
                term_trajectories=trajectories,
                category=category,
            )
            
            # Also export CSV
            exporter.export_csv_summary(layouts, category)
            
            logger.info(f"  Exported visualization for {category}")


def main():
    parser = argparse.ArgumentParser(description="ArXiv Word Cloud Pipeline")
    parser.add_argument(
        '--config',
        default='config/config.yaml',
        help='Config file path',
    )
    parser.add_argument(
        '--step',
        choices=['fetch', 'preprocess', 'analyze', 'visualize', 'all'],
        default='all',
        help='Pipeline step to run',
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Run in test mode with reduced data',
    )
    
    args = parser.parse_args()
    
    # Find config file relative to script
    script_dir = Path(__file__).parent.parent
    config_path = script_dir / args.config
    
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    pipeline = Pipeline(str(config_path), test_mode=args.test)
    
    if args.step == 'all':
        pipeline.run_all()
    elif args.step == 'fetch':
        pipeline.step_1_fetch_papers()
    elif args.step == 'preprocess':
        pipeline.step_2_preprocess()
    elif args.step == 'analyze':
        pipeline.step_3_analyze()
    elif args.step == 'visualize':
        pipeline.step_4_visualize()


if __name__ == '__main__':
    main()
