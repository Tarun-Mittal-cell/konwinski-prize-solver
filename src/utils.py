"""Utility functions for the Konwinski Prize solver."""
import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def truncate_text(text: str, max_length: int = 3000) -> str:
    """Truncate text to max_length characters."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def load_json(path: str) -> Dict:
    """Load JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def save_json(data: Dict, path: str) -> None:
    """Save data to JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def format_patch_for_submission(
    instance_id: str,
    model_patch: str,
    model_name: str = "CodeLlamaFixer",
) -> Dict:
    """Format a patch for competition submission."""
    return {
        "instance_id": instance_id,
        "model_patch": model_patch,
        "model_name_or_path": model_name,
    }
