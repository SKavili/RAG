"""
Logging configuration for RBI RAG application.
Sets up structured logging with IST timezone.
"""

import logging
import sys
from datetime import datetime
from typing import Optional
from app.config import settings


class ISTFormatter(logging.Formatter):
    """Custom formatter that converts timestamps to IST timezone."""
    
    def formatTime(self, record, datefmt=None):
        """Format time in IST timezone."""
        # Simple approach: add 5:30 hours to UTC
        dt = datetime.fromtimestamp(record.created)
        ist_offset = 5.5 * 3600  # 5 hours 30 minutes in seconds
        ist_dt = datetime.fromtimestamp(record.created + ist_offset)
        
        if datefmt:
            s = ist_dt.strftime(datefmt)
        else:
            s = ist_dt.strftime('%Y-%m-%d %H:%M:%S IST')
        return s


def setup_logging(log_level: Optional[str] = None) -> None:
    """
    Set up structured logging with IST timezone.
    
    Args:
        log_level: Optional log level override. If None, uses settings.log_level.
    """
    if log_level is None:
        log_level = settings.log_level
    
    # Create formatter
    formatter = ISTFormatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level))
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level))
    console_handler.setFormatter(formatter)
    
    # Add handler to root logger
    root_logger.addHandler(console_handler)
    
    # Set specific logger levels
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("pinecone").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    
    # Log startup message
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized with level: {log_level}")
    logger.info(f"Timezone: Asia/Kolkata")


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the given name.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


# Initialize logging on module import
setup_logging()
