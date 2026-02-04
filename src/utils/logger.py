"""
Structured logging setup using loguru.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logging(
    log_file: Optional[str] = None,
    level: str = "INFO",
    log_format: Optional[str] = None,
) -> None:
    """
    Configure structured logging with loguru.
    
    Args:
        log_file: Path to log file. If None, only console logging is enabled.
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_format: Custom log format string
    """
    # Remove default handler
    logger.remove()
    
    # Console handler with colored output
    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )
    
    logger.add(
        sys.stdout,
        format=console_format,
        level=level,
        colorize=True,
    )
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_format = log_format or "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
        
        logger.add(
            log_file,
            format=file_format,
            level="DEBUG",  # Log everything to file
            rotation="100 MB",
            retention="30 days",
            compression="zip",
        )
    
    logger.info(f"Logging initialized at level {level}")


def get_logger(name: str = __name__):
    """
    Get a logger instance with the given name.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance bound with the given name
    """
    return logger.bind(name=name)


# Export the base logger for direct use
__all__ = ["setup_logging", "get_logger", "logger"]
