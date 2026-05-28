"""
Prompt Compression
==================
Reduces token count by cleaning up text before it is sent to Claude.

Techniques applied (in order):
  1. Collapse whitespace          – remove extra spaces, blank lines, tabs
  2. Remove filler phrases        – strip hedge words that add no meaning
  3. Shorten common verbose forms – e.g. "in order to" → "to"
  4. Trim code fences (optional)  – remove ``` language hints when unneeded

Usage
-----
    from claude_token_saver.compressor import PromptCompressor

    cp = PromptCompressor()
    shorter = cp.compress("Please could you kindly explain to me in detail ...")
    print(cp.stats(original, shorter))
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Filler phrases – ordered longest-first so sub-strings don't shadow longer
# matches (e.g. "please" before "please kindly").
# ---------------------------------------------------------------------------
_FILLER_PHRASES: list[tuple[str, str]] = [
    # verbose hedges
    (r"\bplease\s+could\s+you\s+kindly\b",      ""),
    (r"\bplease\s+kindly\b",                     ""),
    (r"\bcould\s+you\s+please\b",                ""),
    (r"\bI\s+would\s+like\s+you\s+to\b",        ""),
    (r"\bI\s+want\s+you\s+to\b",                ""),
    (r"\bkindly\b",                              ""),
    (r"\bplease\b",                              ""),
    # verbose connectives
    (r"\bin\s+order\s+to\b",                    "to"),
    (r"\bdue\s+to\s+the\s+fact\s+that\b",       "because"),
    (r"\bat\s+this\s+point\s+in\s+time\b",      "now"),
    (r"\bin\s+the\s+event\s+that\b",            "if"),
    (r"\bprior\s+to\b",                         "before"),
    (r"\bsubsequent\s+to\b",                    "after"),
    (r"\bfor\s+the\s+purpose\s+of\b",           "for"),
    (r"\bwith\s+regard\s+to\b",                 "regarding"),
    (r"\bwith\s+respect\s+to\b",                "regarding"),
    (r"\bin\s+the\s+context\s+of\b",            "in"),
    (r"\bit\s+is\s+worth\s+noting\s+that\b",    ""),
    (r"\bit\s+should\s+be\s+noted\s+that\b",    ""),
    (r"\bthe\s+fact\s+that\b",                  "that"),
    # padding
    (r"\bbasically\b",                           ""),
    (r"\bactually\b",                            ""),
    (r"\bliterally\b",                           ""),
    (r"\bvery\s+much\b",                         ""),
    (r"\bquite\b",                               ""),
    (r"\bjust\b",                                ""),
    (r"\bsimply\b",                              ""),
    (r"\bof\s+course\b",                         ""),
    (r"\bneedless\s+to\s+say\b",                 ""),
]

# Compile once for speed
_COMPILED_FILLERS: list[tuple[re.Pattern, str]] = [
    (re.compile(pat, re.IGNORECASE), repl)
    for pat, repl in _FILLER_PHRASES
]


@dataclass
class CompressionStats:
    original_chars: int
    compressed_chars: int
    original_tokens_estimate: int
    compressed_tokens_estimate: int

    @property
    def char_saving_pct(self) -> float:
        if self.original_chars == 0:
            return 0.0
        return round(
            (1 - self.compressed_chars / self.original_chars) * 100, 1
        )

    @property
    def token_saving_pct(self) -> float:
        if self.original_tokens_estimate == 0:
            return 0.0
        return round(
            (1 - self.compressed_tokens_estimate / self.original_tokens_estimate) * 100,
            1,
        )

    def __str__(self) -> str:
        return (
            f"Chars: {self.original_chars} → {self.compressed_chars} "
            f"({self.char_saving_pct}% saved) | "
            f"Tokens ~{self.original_tokens_estimate} → "
            f"~{self.compressed_tokens_estimate} "
            f"({self.token_saving_pct}% saved)"
        )


def _rough_token_estimate(text: str) -> int:
    """~4 chars per token is a good enough heuristic without tiktoken."""
    return max(1, len(text) // 4)


class PromptCompressor:
    """
    Lossless-ish prompt compressor.

    Parameters
    ----------
    remove_fillers : bool
        Apply filler-phrase removal (default True).
    collapse_whitespace : bool
        Collapse runs of whitespace (default True).
    strip_code_language_hints : bool
        Remove the language identifier after opening ``` fences (default False).
        Turn on when you're sending code blocks whose language Claude already
        knows from context.
    preserve_newlines : bool
        Keep single newlines intact (default True). Set False for dense
        single-paragraph prompts.
    """

    def __init__(
        self,
        remove_fillers: bool = True,
        collapse_whitespace: bool = True,
        strip_code_language_hints: bool = False,
        preserve_newlines: bool = True,
    ) -> None:
        self.remove_fillers = remove_fillers
        self.collapse_whitespace = collapse_whitespace
        self.strip_code_language_hints = strip_code_language_hints
        self.preserve_newlines = preserve_newlines

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compress(self, text: str) -> str:
        """Return a compressed version of *text*."""
        if not text:
            return text

        result = text

        if self.remove_fillers:
            result = self._remove_fillers(result)

        if self.strip_code_language_hints:
            result = self._strip_code_hints(result)

        if self.collapse_whitespace:
            result = self._collapse_whitespace(result)

        return result.strip()

    def compress_messages(
        self, messages: list[dict], roles: Optional[list[str]] = None
    ) -> list[dict]:
        """
        Compress the ``content`` field of each message dict.

        Parameters
        ----------
        messages : list[dict]
            Anthropic-style message list, e.g.
            ``[{"role": "user", "content": "..."}, ...]``
        roles : list[str] | None
            Which roles to compress. Defaults to ``["user"]``.
            Pass ``["user", "assistant"]`` to compress all turns.
        """
        target_roles = set(roles or ["user"])
        result = []
        for msg in messages:
            if msg.get("role") in target_roles:
                content = msg.get("content", "")
                if isinstance(content, str):
                    msg = {**msg, "content": self.compress(content)}
                elif isinstance(content, list):
                    # handle multi-part content blocks (text + images)
                    new_blocks = []
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            block = {**block, "text": self.compress(block["text"])}
                        new_blocks.append(block)
                    msg = {**msg, "content": new_blocks}
            result.append(msg)
        return result

    def stats(self, original: str, compressed: str) -> CompressionStats:
        """Return a :class:`CompressionStats` comparing original vs compressed."""
        return CompressionStats(
            original_chars=len(original),
            compressed_chars=len(compressed),
            original_tokens_estimate=_rough_token_estimate(original),
            compressed_tokens_estimate=_rough_token_estimate(compressed),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _remove_fillers(text: str) -> str:
        for pattern, replacement in _COMPILED_FILLERS:
            text = pattern.sub(replacement, text)
        # clean up double spaces left by removals
        text = re.sub(r" {2,}", " ", text)
        return text

    def _collapse_whitespace(self, text: str) -> str:
        if self.preserve_newlines:
            # collapse runs of blank lines to a single blank line
            text = re.sub(r"\n{3,}", "\n\n", text)
            # collapse multiple spaces on a single line
            text = re.sub(r"[ \t]{2,}", " ", text)
            # remove trailing whitespace per line
            text = "\n".join(line.rstrip() for line in text.splitlines())
        else:
            text = re.sub(r"\s+", " ", text)
        return text

    @staticmethod
    def _strip_code_hints(text: str) -> str:
        # ``` python  →  ```
        return re.sub(r"```[a-zA-Z0-9_+\-]+", "```", text)
