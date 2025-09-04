"""
Configuration module for RBI RAG application.
Loads and validates environment variables with proper defaults.
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


class Settings(BaseModel):
    """Application settings loaded from environment variables."""
    
    # OpenAI Configuration
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_embed_model: str = Field("text-embedding-3-large", env="OPENAI_EMBED_MODEL")
    openai_chat_model: str = Field("gpt-4o-mini", env="OPENAI_CHAT_MODEL")
    
    # Pinecone Configuration
    pinecone_api_key: str = Field(..., env="PINECONE_API_KEY")
    pinecone_index: str = Field("rbi-circulars", env="PINECONE_INDEX")
    pinecone_cloud: str = Field("aws", env="PINECONE_CLOUD")
    pinecone_region: str = Field("us-east-1", env="PINECONE_REGION")
    
    # Chunking Configuration
    chunk_size: int = Field(1200, env="CHUNK_SIZE")
    chunk_overlap: int = Field(200, env="CHUNK_OVERLAP")
    
    # Logging Configuration
    log_level: str = Field("INFO", env="LOG_LEVEL")
    
    # Data paths
    data_dir: str = Field("data", env="DATA_DIR")
    rbi_circulars_dir: str = Field("data/rbi_circulars", env="RBI_CIRCULARS_DIR")
    
    @field_validator("chunk_size", "chunk_overlap")
    @classmethod
    def validate_chunk_params(cls, v):
        """Validate chunking parameters."""
        if v <= 0:
            raise ValueError("Chunk size and overlap must be positive")
        return v
    
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v):
        """Validate log level."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of {valid_levels}")
        return v.upper()
    
    model_config = {"env_file": ".env", "case_sensitive": False}


def load_config() -> Settings:
    """Load configuration from environment variables."""
    load_dotenv()
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large"),
        openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        pinecone_api_key=os.getenv("PINECONE_API_KEY", ""),
        pinecone_index=os.getenv("PINECONE_INDEX", "rbi-circulars"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1200")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        data_dir=os.getenv("DATA_DIR", "data"),
        rbi_circulars_dir=os.getenv("RBI_CIRCULARS_DIR", "data/rbi_circulars")
    )


def get_embedding_dimension(model_name: str) -> int:
    """Get the embedding dimension for a given OpenAI model."""
    dimension_map = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }
    return dimension_map.get(model_name, 1536)


def get_pinecone_config() -> Dict[str, Any]:
    """Get Pinecone configuration dictionary."""
    config = load_config()
    return {
        "api_key": config.pinecone_api_key,
        "index_name": config.pinecone_index,
        "cloud": config.pinecone_cloud,
        "region": config.pinecone_region,
        "dimension": get_embedding_dimension(config.openai_embed_model),
    }


def get_openai_config() -> Dict[str, str]:
    """Get OpenAI configuration dictionary."""
    config = load_config()
    return {
        "api_key": config.openai_api_key,
        "embed_model": config.openai_embed_model,
        "chat_model": config.openai_chat_model,
    }


def get_chunking_config() -> Dict[str, int]:
    """Get chunking configuration dictionary."""
    config = load_config()
    return {
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
    }


# Global settings instance
settings = load_config()
