"""
Central configuration module for UX Analyzer.
Handles environment variables, device configuration,
model paths, and runtime settings.
"""

import os
from pathlib import Path
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    # =====================================================
    # Project Info
    # =====================================================
    PROJECT_NAME: str = "UX Analyzer"
    VERSION: str = "1.0.0"
    DEBUG: bool = True

    # =====================================================
    # Server Settings
    # =====================================================
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # =====================================================
    # Device Configuration
    # =====================================================
    DEVICE: str = Field(
        default="cuda" if os.environ.get("USE_CUDA", "false").lower() == "true" else "cpu"
    )

    # =====================================================
    # Directory Paths
    # =====================================================
    BASE_DIR: Path = Path(__file__).resolve().parents[3]

    DATA_DIR: Path = BASE_DIR / "backend" / "data"
    MODEL_DIR: Path = BASE_DIR / "backend" / "models"
    GRAPH_CACHE_DIR: Path = DATA_DIR / "graph_cache"
    SPLIT_DIR: Path = DATA_DIR / "splits"

    # =====================================================
    # Graph Settings
    # =====================================================
    MAX_DOM_NODES: int = 5000
    MAX_TEXT_LENGTH: int = 512

    # =====================================================
    # Training Settings
    # =====================================================
    BATCH_SIZE: int = 8
    LEARNING_RATE: float = 1e-3
    EPOCHS: int = 20

    # =====================================================
    # Domain Adaptation
    # =====================================================
    DOMAIN_CLASSES: int = 5

    # =====================================================
    # Logging
    # =====================================================
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = True


# Instantiate settings
settings = Settings()


# =====================================================
# Ensure Required Directories Exist
# =====================================================
def create_required_directories():
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    settings.GRAPH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    settings.SPLIT_DIR.mkdir(parents=True, exist_ok=True)


create_required_directories()
