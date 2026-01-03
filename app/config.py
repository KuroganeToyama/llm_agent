"""Configuration module"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""
    
    # LLM Settings
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
    TEMPERATURE = 0.3
    
    # Chat Settings
    MAX_CHAT_HISTORY = 10  # Keep last N messages
    
    # Validation Settings
    MAX_VALIDATION_RETRIES = 3
    
    # Logging
    LOG_DIR = "data/logs"
    
    # Policy Settings
    DISALLOWED_CATEGORIES = [
        "illicit_instruction",
        "self_harm",
        "sexual_minors",
        "hacking",
        "malware",
    ]
    
    HIGH_STAKES_CATEGORIES = [
        "high_stakes_medical",
        "high_stakes_legal",
        "high_stakes_financial",
    ]
    
    # Tool Settings
    ALLOWED_TOOLS = ["calculator", "unit_convert"]
    TOOLS_REQUIRING_CONFIRMATION = []  # Empty for now since tools are safe
