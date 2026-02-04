"""
Configuration loader with validation and environment variable support.
"""

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class TimeRangeConfig:
    """Time range configuration."""
    start: str
    end: str
    interval_months: int = 6
    
    @property
    def start_date(self) -> datetime:
        return datetime.strptime(self.start, "%Y-%m-%d")
    
    @property
    def end_date(self) -> datetime:
        return datetime.strptime(self.end, "%Y-%m-%d")


@dataclass
class SamplingConfig:
    """Sampling strategy configuration."""
    papers_per_window: int = 1000
    strategy: str = "citation_weighted"
    include_withdrawn: bool = False


@dataclass
class ArxivAPIConfig:
    """ArXiv API configuration."""
    rate_limit: float = 1.0
    max_retries: int = 3
    page_size: int = 100


@dataclass
class CitationAPIConfig:
    """Citation API configuration."""
    enabled: bool = True
    provider: str = "semantic_scholar"
    api_key: Optional[str] = None
    cache_ttl_days: int = 30
    batch_size: int = 100
    rate_limit: int = 100


@dataclass
class DataCollectionConfig:
    """Data collection configuration."""
    categories: List[str] = field(default_factory=lambda: ["cs.CV", "cs.RO"])
    time_range: TimeRangeConfig = field(default_factory=lambda: TimeRangeConfig("2020-01-01", "2026-01-01"))
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    arxiv_api: ArxivAPIConfig = field(default_factory=ArxivAPIConfig)
    citation_api: CitationAPIConfig = field(default_factory=CitationAPIConfig)


@dataclass
class TextCleaningConfig:
    """Text cleaning configuration."""
    remove_latex: bool = True
    remove_html: bool = True
    normalize_unicode: bool = True
    lowercase: bool = True


@dataclass
class TokenizationConfig:
    """Tokenization configuration."""
    model: str = "en_core_web_sm"
    allowed_pos: List[str] = field(default_factory=lambda: ["NOUN", "PROPN", "ADJ", "VERB"])
    min_token_length: int = 2


@dataclass
class NgramConfig:
    """N-gram extraction configuration."""
    max_n: int = 2
    min_frequency: int = 5
    handle_hyphens: bool = True


@dataclass
class StopwordsConfig:
    """Stopwords configuration."""
    use_default: bool = True
    custom_file: str = "config/stopwords_custom.txt"


@dataclass
class AcronymConfig:
    """Acronym resolution configuration."""
    enabled: bool = False
    mapping_file: str = "config/acronym_mapping.json"


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration."""
    text_cleaning: TextCleaningConfig = field(default_factory=TextCleaningConfig)
    tokenization: TokenizationConfig = field(default_factory=TokenizationConfig)
    ngrams: NgramConfig = field(default_factory=NgramConfig)
    stopwords: StopwordsConfig = field(default_factory=StopwordsConfig)
    acronym_resolution: AcronymConfig = field(default_factory=AcronymConfig)


@dataclass
class TFIDFConfig:
    """TF-IDF configuration."""
    mode: str = "temporal"
    max_features: int = 5000
    min_df: int = 2
    max_df: float = 0.8
    min_score: float = 0.0


@dataclass
class BurstConfig:
    """Burst detection configuration."""
    enabled: bool = True
    threshold: float = 0.5
    decline_threshold: float = -0.3


@dataclass
class EntropyConfig:
    """Entropy configuration."""
    enabled: bool = True


@dataclass
class CompositeScoreConfig:
    """Composite score weights."""
    alpha: float = 0.6  # TF-IDF weight
    beta: float = 0.3   # Burst weight
    gamma: float = 0.1  # Entropy weight


@dataclass
class AnalysisConfig:
    """Analysis configuration."""
    tfidf: TFIDFConfig = field(default_factory=TFIDFConfig)
    burst_detection: BurstConfig = field(default_factory=BurstConfig)
    entropy: EntropyConfig = field(default_factory=EntropyConfig)
    composite_score: CompositeScoreConfig = field(default_factory=CompositeScoreConfig)


@dataclass
class WordCloudConfig:
    """Word cloud configuration."""
    width: int = 1200
    height: int = 800
    max_words: int = 150
    background_color: str = "white"
    min_font_size: int = 10
    max_font_size: int = 80
    relative_scaling: float = 0.5


@dataclass
class ColorsConfig:
    """Color configuration."""
    low_score: str = "#3498db"
    high_score: str = "#e74c3c"


@dataclass
class AnimationConfig:
    """Animation configuration."""
    transition_duration_ms: int = 1000
    easing: str = "cubic-in-out"


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    wordcloud: WordCloudConfig = field(default_factory=WordCloudConfig)
    colors: ColorsConfig = field(default_factory=ColorsConfig)
    animation: AnimationConfig = field(default_factory=AnimationConfig)


@dataclass
class OutputConfig:
    """Output paths configuration."""
    database_path: str = "data/raw/papers.db"
    processed_dir: str = "data/processed"
    features_dir: str = "data/features"
    results_dir: str = "data/results"
    web_data_dir: str = "web/assets/data"
    formats: List[str] = field(default_factory=lambda: ["json", "csv"])


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    file: str = "logs/pipeline.log"
    format: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"


@dataclass
class ProjectConfig:
    """Project metadata."""
    name: str = "arxiv-wordcloud-evolution"
    version: str = "1.0.0"
    author: str = "Owen"


@dataclass
class Config:
    """Main configuration class."""
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data_collection: DataCollectionConfig = field(default_factory=DataCollectionConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    _base_path: Path = field(default_factory=lambda: Path("."))
    
    @classmethod
    def load(cls, config_path: str) -> "Config":
        """
        Load configuration from YAML file with environment variable substitution.
        
        Args:
            config_path: Path to the YAML configuration file
            
        Returns:
            Loaded Config object
        """
        config_path = Path(config_path)
        base_path = config_path.parent.parent  # Go up from config/ to project root
        
        with open(config_path, "r", encoding="utf-8") as f:
            raw_config = yaml.safe_load(f)
        
        # Substitute environment variables
        raw_config = cls._substitute_env_vars(raw_config)
        
        # Build config object
        config = cls._build_config(raw_config)
        config._base_path = base_path
        
        return config
    
    @classmethod
    def _substitute_env_vars(cls, config: Any) -> Any:
        """Recursively substitute environment variables in config values."""
        if isinstance(config, dict):
            return {k: cls._substitute_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [cls._substitute_env_vars(item) for item in config]
        elif isinstance(config, str):
            # Match ${VAR_NAME} pattern
            pattern = r'\$\{([^}]+)\}'
            matches = re.findall(pattern, config)
            for var_name in matches:
                env_value = os.environ.get(var_name, "")
                config = config.replace(f"${{{var_name}}}", env_value)
            return config
        return config
    
    @classmethod
    def _build_config(cls, raw: Dict[str, Any]) -> "Config":
        """Build Config object from raw dictionary."""
        config = cls()
        
        # Project
        if "project" in raw:
            config.project = ProjectConfig(**raw["project"])
        
        # Data collection
        if "data_collection" in raw:
            dc = raw["data_collection"]
            config.data_collection = DataCollectionConfig(
                categories=dc.get("categories", ["cs.CV", "cs.RO"]),
                time_range=TimeRangeConfig(**dc.get("time_range", {})),
                sampling=SamplingConfig(**dc.get("sampling", {})),
                arxiv_api=ArxivAPIConfig(**dc.get("arxiv_api", {})),
                citation_api=CitationAPIConfig(**dc.get("citation_api", {})),
            )
        
        # Preprocessing
        if "preprocessing" in raw:
            pp = raw["preprocessing"]
            config.preprocessing = PreprocessingConfig(
                text_cleaning=TextCleaningConfig(**pp.get("text_cleaning", {})),
                tokenization=TokenizationConfig(**pp.get("tokenization", {})),
                ngrams=NgramConfig(**pp.get("ngrams", {})),
                stopwords=StopwordsConfig(**pp.get("stopwords", {})),
                acronym_resolution=AcronymConfig(**pp.get("acronym_resolution", {})),
            )
        
        # Analysis
        if "analysis" in raw:
            an = raw["analysis"]
            config.analysis = AnalysisConfig(
                tfidf=TFIDFConfig(**an.get("tfidf", {})),
                burst_detection=BurstConfig(**an.get("burst_detection", {})),
                entropy=EntropyConfig(**an.get("entropy", {})),
                composite_score=CompositeScoreConfig(**an.get("composite_score", {})),
            )
        
        # Visualization
        if "visualization" in raw:
            viz = raw["visualization"]
            config.visualization = VisualizationConfig(
                wordcloud=WordCloudConfig(**viz.get("wordcloud", {})),
                colors=ColorsConfig(**viz.get("colors", {})),
                animation=AnimationConfig(**viz.get("animation", {})),
            )
        
        # Output
        if "output" in raw:
            config.output = OutputConfig(**raw["output"])
        
        # Logging
        if "logging" in raw:
            config.logging = LoggingConfig(**raw["logging"])
        
        return config
    
    def get_path(self, relative_path: str) -> Path:
        """Get absolute path from project-relative path."""
        return self._base_path / relative_path
    
    def get_database_path(self) -> Path:
        """Get absolute path to SQLite database."""
        return self.get_path(self.output.database_path)
    
    def get_processed_dir(self) -> Path:
        """Get absolute path to processed data directory."""
        return self.get_path(self.output.processed_dir)
    
    def get_features_dir(self) -> Path:
        """Get absolute path to features directory."""
        return self.get_path(self.output.features_dir)
    
    def get_results_dir(self) -> Path:
        """Get absolute path to results directory."""
        return self.get_path(self.output.results_dir)
    
    def get_web_data_dir(self) -> Path:
        """Get absolute path to web data directory."""
        return self.get_path(self.output.web_data_dir)


# Default config instance for convenience
_default_config: Optional[Config] = None


def get_config() -> Config:
    """Get the default configuration instance."""
    global _default_config
    if _default_config is None:
        raise RuntimeError("Config not loaded. Call Config.load() first.")
    return _default_config


def set_config(config: Config) -> None:
    """Set the default configuration instance."""
    global _default_config
    _default_config = config
