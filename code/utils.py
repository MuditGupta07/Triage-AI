import os
import random
from dotenv import load_dotenv

def seed_everything(seed: int = 42) -> None:
    """
    Seed random number generators for reproducibility.
    This ensures deterministic behavior for evaluators.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # If numpy or other libraries are added later, seed them here too.
    # try:
    #     import numpy as np
    #     np.random.seed(seed)
    # except ImportError:
    #     pass

def load_env() -> None:
    """
    Load environment variables from a .env file.
    Ensures that secrets like OPENAI_API_KEY or ANTHROPIC_API_KEY
    are read securely without being hardcoded.
    """
    # Look for .env file in the current working directory or parent directories
    load_dotenv()
