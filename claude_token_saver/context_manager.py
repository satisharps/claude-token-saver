"""
Context Manager – Conversation Summarization
=============================================
Keeps the message history under a token budget by summarizing the oldest
turns whenever the running total exceeds ``max_history_tokens``.

How it works
------------
1. Each time you call ``add_and_trim(messages, new_message)``, the manager
   appends the new message then checks the total token count.
2. If it exceeds ``max_history_tokens``, the oldest N messages (everything
   before the last ``keep_last`` turns) are collapsed into a single summary
   turn via a lightweight Claude call.
3. The summary is prepended as a ``user`` turn so Claude always has context
   of prior conversation without re-reading thousands of tokens.

Usage
-----
    from claude_token_saver.context_manager import ContextManager
    import anthropic

    client = anthropic.Anthropic(api_key="...")
    ctx = ContextManager(client=client, max_history_tokens=2000, keep_last=6)

    messages = []
    for user_input in conversation_loop():
        messages = ctx.add_and_trim(messages, {"role": "user", "content": user_input})
        response = client.messages.create(model="claude-haiku-4-5-20251001", messages=messages, max_tokens=512)
        assistant_text = response.content[0].text
        messages = ctx.add_and_trim(messages, {"role": "assistant", "content": assistant_text})
"""

from __future__ import annotations

from typing import Any, Optional


def _rough_token_estimate(text: str) -> int:
    return max(1, len(text) // 4)


def _message_tokens(msg: dict) -> int:
    content = msg.get("content", "")
    if isinstance(content, str):
        return _rough_token_estimate(content)
    if isinstance(content, list):
        return sum(
            _rough_token_estimate(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return 0


def _total_tokens(messages: list[dict]) -> int:
    return sum(_message_tokens(m) for m in messages)


class ContextManager:
    """
    Manages conversation history and keeps it under a token budget.

    Parameters
    ----------
    client : anthropic.Anthropic
        An authenticated Anthropic client used for the summarization call.
    max_history_tokens : int
        Token threshold that triggers summarization (default 4000).
    keep_last : int
        Number of recent messages to leave intact when summarizing (default 6).
        Must be ≥ 2 so at least one user+assistant pair is preserved verbatim.
    summary_model : str
        The model used for summarization (defaults to the cheapest Haiku model).
    summary_max_tokens : int
        Max tokens for the summary response (default 300).
    verbose : bool
        Print a notice when summarization happens (default False).
    """

    def __init__(
        self,
        client: Any,
        max_history_tokens: int = 4_000,
        keep_last: int = 6,
        summary_model: str = "claude-haiku-4-5-20251001",
        summary_max_tokens: int = 300,
        verbose: bool = False,
    ) -> None:
        self._client = client
        self.max_history_tokens = max_history_tokens
        self.keep_last = max(2, keep_last)
        self.summary_model = summary_model
        self.summary_max_tokens = summary_max_tokens
        self.verbose = verbose
        self._summarization_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_and_trim(
        self,
        messages: list[dict],
        new_message: dict,
        system: Optional[str] = None,
    ) -> list[dict]:
        """
        Append *new_message* to *messages*, then summarize if over budget.

        Returns the (possibly trimmed) message list.
        """
        messages = list(messages) + [new_message]
        if _total_tokens(messages) > self.max_history_tokens:
            messages = self._summarize_old(messages, system=system)
        return messages

    def trim(
        self,
        messages: list[dict],
        system: Optional[str] = None,
    ) -> list[dict]:
        """Summarize *messages* in-place if over budget (no new message)."""
        if _total_tokens(messages) > self.max_history_tokens:
            return self._summarize_old(messages, system=system)
        return messages

    @property
    def summarization_count(self) -> int:
        """How many times summarization has been triggered."""
        return self._summarization_count

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _summarize_old(
        self, messages: list[dict], system: Optional[str] = None
    ) -> list[dict]:
        """
        Summarize all but the last ``keep_last`` messages and return
        a new list: [summary_message] + last_messages.
        """
        split = max(0, len(messages) - self.keep_last)
        if split == 0:
            # Nothing old enough to summarize; return as-is
            return messages

        to_summarize = messages[:split]
        keep = messages[split:]

        summary_text = self._call_summary(to_summarize, system=system)
        self._summarization_count += 1

        if self.verbose:
            saved = _total_tokens(to_summarize) - _rough_token_estimate(summary_text)
            print(
                f"[ContextManager] Summarized {len(to_summarize)} messages "
                f"(~{saved} tokens saved). Summary #{self._summarization_count}."
            )

        summary_message: dict = {
            "role": "user",
            "content": (
                "[Conversation summary – earlier context]\n"
                + summary_text
                + "\n[End of summary – continuing from here]"
            ),
        }
        # Insert a synthetic assistant acknowledgement so the history stays
        # in the required user/assistant alternating pattern.
        ack_message: dict = {
            "role": "assistant",
            "content": "Understood. I have the prior context summarized above.",
        }
        return [summary_message, ack_message] + list(keep)

    def _call_summary(
        self, messages: list[dict], system: Optional[str] = None
    ) -> str:
        """Ask Claude to produce a concise summary of *messages*."""
        transcript_lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "unknown").upper()
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            transcript_lines.append(f"{role}: {content}")

        transcript = "\n".join(transcript_lines)

        summarize_prompt = (
            "Summarize the following conversation excerpt concisely. "
            "Preserve all key facts, decisions, and code snippets. "
            "Be brief but complete — this summary will replace the full history.\n\n"
            f"<transcript>\n{transcript}\n</transcript>\n\n"
            "Summary:"
        )

        kwargs: dict[str, Any] = dict(
            model=self.summary_model,
            max_tokens=self.summary_max_tokens,
            messages=[{"role": "user", "content": summarize_prompt}],
        )
        if system:
            kwargs["system"] = system

        response = self._client.messages.create(**kwargs)
        return response.content[0].text.strip()
