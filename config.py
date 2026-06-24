import os
import logging
from dotenv import load_dotenv

# Load variables from .env file if it exists
load_dotenv()

# API configuration
LLMAPI_API_KEY = os.getenv("LLMAPI_API_KEY")
LLMAPI_BASE_URL = "https://api.llmapi.ai/v1"
LLMAPI_MODEL = os.getenv("LLMAPI_MODEL", "gpt-4o-mini")

# Browser and HTTP configurations
try:
    TIMEOUT = int(os.getenv("TIMEOUT", "15"))
except ValueError:
    TIMEOUT = 15

# Logging configuration
LOG_LEVEL_STR = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_LEVEL = getattr(logging, LOG_LEVEL_STR, logging.INFO)

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("BrowserAgent")
logger.debug("Configuration initialized.")
