"""
Utility helpers for token counting and reporting.
"""

from __future__ import annotations

from typing import Optional


def count_tokens(text: str, method: str = "estimate") -> int:
    """
    Count tokens in *text*.

    Parameters
    ----------
    text   : str  – the text to count
    method : str  – ``"estimate"`` (fast, ~4 chars/token) or
                    ``"tiktoken"``  (accurate, requires tiktoken installed)
    """
    if method == "tiktoken":
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except ImportError:
            pass  # fall through to estimate
    return max(1, len(text) // 4)


def estimate_savings(
    original: str,
    compressed: str,
    price_per_million_input_tokens: float = 3.0,
) -> dict:
    """
    Compute token savings and estimated cost reduction.

    Parameters
    ----------
    original   : str   – original prompt text
    compressed : str   – compressed prompt text
    price_per_million_input_tokens : float
        Cost in USD per 1 million input tokens.
        Defaults to Claude Sonnet list price ($3 / M).

    Returns
    -------
    dict with keys:
        original_tokens, compressed_tokens, tokens_saved,
        saving_pct, cost_saved_usd (per-call estimate)
    """
    orig_tok = count_tokens(original)
    comp_tok = count_tokens(compressed)
    saved = max(0, orig_tok - comp_tok)
    pct = round(saved / orig_tok * 100, 1) if orig_tok else 0.0
    cost_saved = saved / 1_000_000 * price_per_million_input_tokens
    return {
        "original_tokens": orig_tok,
        "compressed_tokens": comp_tok,
        "tokens_saved": saved,
        "saving_pct": pct,
        "cost_saved_usd": round(cost_saved, 6),
    }


def brevity_instruction(max_words: Optional[int] = None) -> str:
    """
    Return a standard brevity-injection string to append to any system prompt.
    This nudges Claude to produce shorter responses.

    Parameters
    ----------
    max_words : int | None
        If given, constrains the response to roughly that many words.
    """
    base = (
        "Be concise. Omit filler sentences, disclaimers, and redundant restatements. "
        "Get straight to the answer."
    )
    if max_words:
        base += f" Aim for under {max_words} words."
    return base
