"""Built-in providers.

Importing this package registers every provider with the registry, so
`get_provider("images", cfg)` works for any name listed in `available()`.
"""
from .base import ProviderError, available, get_provider, register
from . import images, llm, tts  # noqa: F401  (registration side effects)

__all__ = ["ProviderError", "available", "get_provider", "register"]
