"""
Configuration management for the Multi-Agent Marketplace.

Loads environment variables and provides settings for LLM, memory, and marketplace.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings


# Load .env file from project root
PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class LLMSettings(BaseSettings):
    """LLM configuration settings."""
    
    # Groq settings (PRIORITIZED if set)
    groq_api_key: str = ""
    groq_model_name: str = "llama-3.3-70b-versatile"  # Fast & capable model
    
    # Google Gemini settings (fallback)
    google_api_key: str = ""
    model_name: str = "gemini-2.0-flash-exp"
    
    # Common settings
    temperature: float = 0.7
    max_tokens: int = 1024
    request_delay: float = 1.0  # Groq is faster, less delay needed
    
    class Config:
        env_prefix = "LLM_"
    
    @property
    def use_groq(self) -> bool:
        """Check if Groq should be used (prioritized over Gemini)."""
        return bool(self.groq_api_key)
    
    @property
    def active_model(self) -> str:
        """Get the active model name based on provider."""
        return self.groq_model_name if self.use_groq else self.model_name
    
    @property
    def active_provider(self) -> str:
        """Get the active provider name."""
        return "groq" if self.use_groq else "google"


class MemorySettings(BaseSettings):
    """Memory/ChromaDB configuration settings."""
    
    collection_name: str = "marketplace_memories"
    persist_directory: str = str(PROJECT_ROOT / "data" / "chromadb")
    embedding_model: str = "models/text-embedding-004"
    
    class Config:
        env_prefix = "MEMORY_"


class MarketplaceSettings(BaseSettings):
    """Marketplace simulation settings."""
    
    # Simulation settings
    max_steps: int = 100
    max_negotiation_rounds: int = 5
    checkpoint_interval: int = 5  # Save checkpoint every N steps
    
    # Paths - all data in generative_marketplace/data/
    agents_config_dir: str = str(PROJECT_ROOT / "config" / "agents")
    data_dir: str = str(PROJECT_ROOT / "data")
    ledger_path: str = str(PROJECT_ROOT / "data" / "ledger.jsonl")
    checkpoints_dir: str = str(PROJECT_ROOT / "data" / "checkpoints")
    logs_dir: str = str(PROJECT_ROOT / "data" / "logs")
    
    class Config:
        env_prefix = "MARKETPLACE_"


class Settings(BaseSettings):
    """Main settings class aggregating all configs."""
    
    llm: LLMSettings = LLMSettings()
    memory: MemorySettings = MemorySettings()
    marketplace: MarketplaceSettings = MarketplaceSettings()
    
    # LangSmith (optional)
    langsmith_api_key: str = ""
    langsmith_project: str = "marketplace-simulation"
    langsmith_tracing: bool = False
    
    class Config:
        env_prefix = ""


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings
