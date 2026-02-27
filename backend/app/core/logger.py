"""
Enhanced central logging configuration for UX Analyzer.

Provides:
- Structured logging with JSON support for production
- Colored console logs with different color schemes per log level
- File logging with automatic rotation and compression
- Context-aware logging with request IDs
- Performance tracking and metrics
- Log level control via config and environment
- Sensitive data redaction
"""

import json
import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional, Dict, Any, Union
from contextvars import ContextVar
import gzip
import shutil
import re

from app.core.config import settings


# =====================================================
# Context Management
# =====================================================

# Context variable for request/transaction ID
request_id_var: ContextVar[Optional[str]] = ContextVar('request_id', default=None)


def set_request_id(request_id: str) -> None:
    """Set request ID for current context."""
    request_id_var.set(request_id)


def get_request_id() -> Optional[str]:
    """Get current request ID."""
    return request_id_var.get()


# =====================================================
# Log Format Configuration
# =====================================================

# ANSI color codes for console output
class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"
    
    @classmethod
    def get_level_color(cls, levelname: str) -> str:
        """Get color for log level."""
        colors = {
            'DEBUG': cls.GRAY,
            'INFO': cls.GREEN,
            'WARNING': cls.YELLOW,
            'ERROR': cls.RED,
            'CRITICAL': cls.RED + cls.BOLD,
        }
        return colors.get(levelname, cls.WHITE)


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for console output."""
    
    def format(self, record: logging.LogRecord) -> str:
        # Add request ID if available
        request_id = get_request_id()
        if request_id and not hasattr(record, 'request_id'):
            record.request_id = request_id
        
        # Add module short name
        if not hasattr(record, 'module_short'):
            record.module_short = record.name.split('.')[-1] if '.' in record.name else record.name
        
        # Color formatting for console
        if sys.stdout.isatty():  # Only color if output is a terminal
            level_color = Colors.get_level_color(record.levelname)
            record.levelname_colored = f"{level_color}{record.levelname}{Colors.RESET}"
            record.asctime_colored = f"{Colors.GRAY}{self.formatTime(record)}{Colors.RESET}"
            record.name_colored = f"{Colors.CYAN}{record.module_short}{Colors.RESET}"
            
            if hasattr(record, 'request_id'):
                record.request_id_colored = f"{Colors.MAGENTA}[{record.request_id}]{Colors.RESET}"
            
            return super().format(record)
        return super().format(record)


# =====================================================
# JSON Formatter for Structured Logging
# =====================================================

class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def __init__(self, **kwargs):
        super().__init__()
        self.json_kwargs = kwargs
    
    def format(self, record: logging.LogRecord) -> str:
        log_record: Dict[str, Any] = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'level': record.levelname,
            'logger': record.name,
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'message': record.getMessage(),
        }
        
        # Add request ID if available
        request_id = get_request_id()
        if request_id:
            log_record['request_id'] = request_id
        
        # Add exception info if present
        if record.exc_info:
            log_record['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info)
            }
        
        # Add extra fields from record
        if hasattr(record, 'extra'):
            log_record['extra'] = record.extra
        
        # Redact sensitive information
        log_record = self._redact_sensitive_data(log_record)
        
        return json.dumps(log_record, **self.json_kwargs)
    
    def _redact_sensitive_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Redact sensitive information from logs."""
        sensitive_patterns = [
            r'password[=:]\s*\S+',
            r'token[=:]\s*\S+',
            r'api[_-]key[=:]\s*\S+',
            r'authorization[=:]\s*\S+',
            r'secret[=:]\s*\S+',
            r'credit[_-]card[=:]\s*\S+',
        ]
        
        def redact_value(value: str) -> str:
            for pattern in sensitive_patterns:
                value = re.sub(pattern, r'\1 [REDACTED]', value, flags=re.IGNORECASE)
            return value
        
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, str):
                    data[key] = redact_value(value)
                elif isinstance(value, dict):
                    data[key] = self._redact_sensitive_data(value)
        return data


# =====================================================
# Performance Tracking
# =====================================================

class PerformanceLogger:
    """Context manager for tracking performance of operations."""
    
    def __init__(self, logger: logging.Logger, operation: str, **context):
        self.logger = logger
        self.operation = operation
        self.context = context
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = (datetime.now() - self.start_time).total_seconds()
        
        extra = {
            'operation': self.operation,
            'duration_ms': round(duration * 1000, 2),
            **self.context
        }
        
        if exc_type:
            extra['error'] = exc_type.__name__
            self.logger.error(f"Operation '{self.operation}' failed after {duration:.3f}s", 
                            extra={'extra': extra})
        else:
            if duration > 1.0:  # Log slow operations as warnings
                self.logger.warning(f"Operation '{self.operation}' took {duration:.3f}s", 
                                  extra={'extra': extra})
            else:
                self.logger.debug(f"Operation '{self.operation}' completed in {duration:.3f}s", 
                                extra={'extra': extra})


# =====================================================
# File Handler with Compression
# =====================================================

class CompressedRotatingFileHandler(RotatingFileHandler):
    """Rotating file handler that compresses old log files."""
    
    def doRollover(self):
        """Do a rollover, as described in __init__."""
        super().doRollover()
        
        # Compress the old log file
        old_log = f"{self.baseFilename}.{self.backupCount}"
        compressed = f"{old_log}.gz"
        
        if Path(old_log).exists():
            with open(old_log, 'rb') as f_in:
                with gzip.open(compressed, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            Path(old_log).unlink()


# =====================================================
# Logger Setup
# =====================================================

class LoggerManager:
    """Manages logger instances and configuration."""
    
    _instances: Dict[str, logging.Logger] = {}
    
    @classmethod
    def get_logger(cls, name: str = "ux-analyzer") -> logging.Logger:
        """Get or create a logger instance."""
        if name in cls._instances:
            return cls._instances[name]
        
        logger = cls._setup_logger(name)
        cls._instances[name] = logger
        return logger
    
    @classmethod
    def _setup_logger(cls, name: str) -> logging.Logger:
        """Setup logger with all handlers."""
        logger = logging.getLogger(name)
        logger.setLevel(settings.LOG_LEVEL)
        
        # Prevent duplicate logs
        if logger.handlers:
            return logger
        
        # Console Handler with colors
        console_handler = cls._create_console_handler()
        logger.addHandler(console_handler)
        
        # File Handler (JSON format for production)
        if settings.ENVIRONMENT == "production":
            file_handler = cls._create_json_file_handler()
        else:
            file_handler = cls._create_text_file_handler()
        logger.addHandler(file_handler)
        
        # Error Handler (separate file for errors)
        error_handler = cls._create_error_file_handler()
        logger.addHandler(error_handler)
        
        logger.propagate = False
        
        return logger
    
    @classmethod
    def _create_console_handler(cls) -> logging.Handler:
        """Create console handler with colored output."""
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(settings.LOG_LEVEL)
        
        # Use colored formatter for console
        if settings.ENVIRONMENT == "production":
            # Simpler format for production
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s",
                datefmt="%H:%M:%S"
            )
        else:
            # Colored format for development
            format_string = (
                "%(asctime_colored)s | "
                "%(levelname_colored)-8s | "
                "%(name_colored)s"
            )
            if get_request_id():
                format_string += " | %(request_id_colored)s"
            format_string += " | %(message)s"
            
            formatter = ColoredFormatter(format_string, datefmt="%H:%M:%S")
        
        handler.setFormatter(formatter)
        return handler
    
    @classmethod
    def _create_text_file_handler(cls) -> logging.Handler:
        """Create rotating file handler with text format."""
        log_dir = settings.BASE_DIR / "backend" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        handler = CompressedRotatingFileHandler(
            filename=log_dir / "app.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8"
        )
        handler.setLevel(settings.LOG_LEVEL)
        
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        return handler
    
    @classmethod
    def _create_json_file_handler(cls) -> logging.Handler:
        """Create rotating file handler with JSON format."""
        log_dir = settings.BASE_DIR / "backend" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        handler = CompressedRotatingFileHandler(
            filename=log_dir / "app.json",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8"
        )
        handler.setLevel(settings.LOG_LEVEL)
        
        formatter = JSONFormatter()
        handler.setFormatter(formatter)
        return handler
    
    @classmethod
    def _create_error_file_handler(cls) -> logging.Handler:
        """Create separate handler for errors."""
        log_dir = settings.BASE_DIR / "backend" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        handler = CompressedRotatingFileHandler(
            filename=log_dir / "error.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8"
        )
        handler.setLevel(logging.ERROR)
        
        if settings.ENVIRONMENT == "production":
            formatter = JSONFormatter()
        else:
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
        
        handler.setFormatter(formatter)
        return handler


# =====================================================
# Convenience Functions
# =====================================================

def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get a logger instance."""
    if name is None:
        # Automatically derive name from caller's module
        import inspect
        frame = inspect.currentframe()
        if frame and frame.f_back:
            name = frame.f_back.f_globals.get('__name__', 'ux-analyzer')
        else:
            name = 'ux-analyzer'
    
    return LoggerManager.get_logger(name)


def log_performance(operation: str, **context):
    """Decorator for performance logging."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            logger = get_logger(func.__module__)
            with PerformanceLogger(logger, operation, **context):
                return func(*args, **kwargs)
        return wrapper
    return decorator


# =====================================================
# Global Logger Instance
# =====================================================

# Create default logger
logger = get_logger()


# =====================================================
# Example Usage
# =====================================================

if __name__ == "__main__":
    # Example usage
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    
    # Example with context
    set_request_id("req-123")
    logger.info("Processing request", extra={'extra': {'user_id': 42}})
    
    # Example with performance tracking
    with PerformanceLogger(logger, "example_operation", data_size=100):
        import time
        time.sleep(0.5)
    
    # Example with error
    try:
        1 / 0
    except Exception:
        logger.error("An error occurred", exc_info=True)