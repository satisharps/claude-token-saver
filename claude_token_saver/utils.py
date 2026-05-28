"""
Utility helpers for token counting, reporting, and savings tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass
class CallSavings:
    """Savings report for a single API call."""
    original_input_tokens: int = 0
    compressed_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_created_tokens: int = 0
    output_tokens: int = 0
    # pricing defaults (USD per million tokens)
    input_price_per_m: float = 3.0
    cache_read_price_per_m: float = 0.30   # ~10% of input price
    output_price_per_m: float = 15.0

    @property
    def compression_saved_tokens(self) -> int:
        return max(0, self.original_input_tokens - self.compressed_input_tokens)

    @property
    def compression_saving_pct(self) -> float:
        if self.original_input_tokens == 0:
            return 0.0
        return round(self.compression_saved_tokens / self.original_input_tokens * 100, 1)

    @property
    def billable_input_tokens(self) -> int:
        """Tokens actually billed (compressed, minus cache reads)."""
        return max(0, self.compressed_input_tokens - self.cache_read_tokens)

    @property
    def cost_without_savings_usd(self) -> float:
        return self.original_input_tokens / 1_000_000 * self.input_price_per_m

    @property
    def cost_with_savings_usd(self) -> float:
        input_cost  = self.billable_input_tokens / 1_000_000 * self.input_price_per_m
        cache_cost  = self.cache_read_tokens / 1_000_000 * self.cache_read_price_per_m
        output_cost = self.output_tokens / 1_000_000 * self.output_price_per_m
        return input_cost + cache_cost + output_cost

    @property
    def cost_saved_usd(self) -> float:
        return max(0.0, self.cost_without_savings_usd - self.cost_with_savings_usd)

    def report(self) -> str:
        lines = [
            f"  Input:      {self.original_input_tokens} → {self.compressed_input_tokens} tokens "
            f"({self.compression_saving_pct}% compression)",
        ]
        if self.cache_read_tokens:
            lines.append(f"  Cache hit:  {self.cache_read_tokens} tokens served from cache (not rebilled)")
        if self.cache_created_tokens:
            lines.append(f"  Cache write:{self.cache_created_tokens} tokens written to cache")
        lines.append(f"  Output:     {self.output_tokens} tokens")
        lines.append(f"  Cost saved: ${self.cost_saved_usd:.6f} this call")
        return "\n".join(lines)


@dataclass
class SavingsTracker:
    """
    Tracks cumulative token savings across an entire session.

    Attach to TokenSaverClient via ``client.tracker`` or use standalone.

    Usage
    -----
        tracker = SavingsTracker()
        # after each call:
        tracker.record(call_savings)
        print(tracker.session_report())
    """
    input_price_per_m: float = 3.0
    cache_read_price_per_m: float = 0.30
    output_price_per_m: float = 15.0

    _calls: list[CallSavings] = field(default_factory=list, repr=False)

    def record(self, cs: CallSavings) -> None:
        self._calls.append(cs)

    @property
    def total_calls(self) -> int:
        return len(self._calls)

    @property
    def total_original_tokens(self) -> int:
        return sum(c.original_input_tokens for c in self._calls)

    @property
    def total_compressed_tokens(self) -> int:
        return sum(c.compressed_input_tokens for c in self._calls)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(c.cache_read_tokens for c in self._calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(c.output_tokens for c in self._calls)

    @property
    def total_compression_saved(self) -> int:
        return max(0, self.total_original_tokens - self.total_compressed_tokens)

    @property
    def total_cost_saved_usd(self) -> float:
        return sum(c.cost_saved_usd for c in self._calls)

    def session_report(self) -> str:
        if not self._calls:
            return "[SavingsTracker] No calls recorded yet."
        pct = (
            round(self.total_compression_saved / self.total_original_tokens * 100, 1)
            if self.total_original_tokens else 0.0
        )
        return (
            f"\n{'─' * 50}\n"
            f"  SESSION SAVINGS REPORT ({self.total_calls} calls)\n"
            f"{'─' * 50}\n"
            f"  Compression:  {self.total_original_tokens} → {self.total_compressed_tokens} tokens ({pct}% saved)\n"
            f"  Cache hits:   {self.total_cache_read_tokens} tokens served from cache\n"
            f"  Output total: {self.total_output_tokens} tokens\n"
            f"  Total saved:  ${self.total_cost_saved_usd:.6f}\n"
            f"{'─' * 50}"
        )

    def reset(self) -> None:
        self._calls.clear()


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
