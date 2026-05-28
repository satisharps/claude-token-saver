"""
claude-token-saver
==================
A Python toolkit to reduce Claude API token consumption using four techniques:

  1. Prompt compression   – strip redundant text before sending
  2. Context summarization – collapse old history when it grows too large
  3. Prompt caching       – mark stable system prompts with cache_control
  4. Response truncation  – enforce max_tokens and inject brevity instructions

Quick start
-----------
    from claude_token_saver import TokenSaverClient

    client = TokenSaverClient(api_key="sk-ant-...")
    response = client.chat("Explain quantum entanglement in simple terms.")
    print(response.content[0].text)
"""

from .client import TokenSaverClient
from .compressor import PromptCompressor
from .context_manager import ContextManager
from .utils import count_tokens, estimate_savings, SavingsTracker, CallSavings

__version__ = "0.2.0"
__all__ = [
    "TokenSaverClient",
    "PromptCompressor",
    "ContextManager",
    "SavingsTracker",
    "CallSavings",
    "count_tokens",
    "estimate_savings",
]
