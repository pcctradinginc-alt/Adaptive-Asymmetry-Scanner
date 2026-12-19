"""Paid inference is opt-in. Credentials alone never enable it."""
import os


def enabled() -> bool:
    return os.environ.get("LLM_ENABLED") == "true"


def require_enabled() -> None:
    if not enabled():
        raise RuntimeError("Paid inference disabled (LLM_ENABLED != true)")
