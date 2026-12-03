"""Hugging Face ZeroGPU (5-Minute Free GPU) Decorator & Utilities.

On Hugging Face Spaces, @gpu_5min dynamically requests and mounts a serverless
Nvidia A100 GPU for up to 300 seconds (5 minutes) per task.
When running outside of a Space, it provides a transparent local passthrough.
"""

import functools
import logging
import os
from typing import Callable, Any

logger = logging.getLogger(__name__)

# Check if running in a Hugging Face Spaces environment with ZeroGPU
try:
    import spaces
    _HAS_SPACES = True
except ImportError:
    _HAS_SPACES = False


def gpu_5min(duration: int = 300) -> Callable:
    """
    Decorator for Hugging Face Spaces 5-Minute ZeroGPU quota.
    Duration defaults to 300 seconds (5 minutes).
    """
    def decorator(fn: Callable) -> Callable:
        if _HAS_SPACES and os.environ.get("SPACES_ZERO_GPU"):
            logger.info(f"Applying Hugging Face ZeroGPU ({duration}s duration) to {fn.__name__}...")
            return spaces.GPU(duration=duration)(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

        return wrapper

    return decorator
