"""
TokenSaverClient
================
A drop-in wrapper around ``anthropic.Anthropic`` that wires together all four
token-saving techniques:

  1. **Prompt compression**   – strips filler before sending
  2. **Context summarization** – collapses old history when it grows
  3. **Prompt caching**        – adds ``cache_control`` to stable system prompts
  4. **Response truncation**   – enforces max_tokens & injects brevity hints

Simple usage
------------
    from claude_token_saver import TokenSaverClient

    client = TokenSaverClient(api_key="sk-ant-...")

    # Single-turn
    resp = client.chat("Explain gradient descent in two sentences.")
    print(resp.content[0].text)

    # Multi-turn (history managed automatically)
    session = client.session()
    while True:
        user_input = input("You: ")
        reply = session.send(user_input)
        print("Claude:", reply)

Advanced usage
--------------
    client = TokenSaverClient(
        api_key="sk-ant-...",
        model="claude-sonnet-4-6",
        compress=True,
        cache_system=True,
        max_history_tokens=3000,
        keep_last=8,
        max_tokens=1024,
        inject_brevity=True,
        verbose=True,
    )
"""

from __future__ import annotations

import os
from typing import Any, Optional

import anthropic

from .compressor import PromptCompressor
from .context_manager import ContextManager
from .utils import brevity_instruction, CallSavings, SavingsTracker, count_tokens


class TokenSaverClient:
    """
    Parameters
    ----------
    api_key : str | None
        Your Anthropic API key. Falls back to ``ANTHROPIC_API_KEY`` env var.
    model : str
        Default model for all requests.
    compress : bool
        Compress user messages before sending (default True).
    cache_system : bool
        Attach ``cache_control: {"type": "ephemeral"}`` to system prompts so
        Anthropic caches the prompt prefix (saves ~90 % of system-prompt tokens
        on repeated calls). Default True.
    max_history_tokens : int
        Token budget for conversation history before summarization kicks in.
        Set to 0 to disable summarization. Default 4000.
    keep_last : int
        How many recent messages to preserve verbatim during summarization.
    summary_model : str
        Model used for summarization (cheapest Haiku by default).
    max_tokens : int
        Hard cap on output tokens per request (default 1024).
    inject_brevity : bool
        Append a one-line brevity instruction to every system prompt (default True).
    verbose : bool
        Print per-request stats to stdout (default False).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-haiku-4-5-20251001",
        compress: bool = True,
        cache_system: bool = True,
        max_history_tokens: int = 4_000,
        keep_last: int = 6,
        summary_model: str = "claude-haiku-4-5-20251001",
        max_tokens: int = 1_024,
        inject_brevity: bool = True,
        verbose: bool = False,
    ) -> None:
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No API key provided. Pass api_key= or set ANTHROPIC_API_KEY."
            )

        self._raw_client = anthropic.Anthropic(api_key=resolved_key)
        self.model = model
        self.max_tokens = max_tokens
        self.cache_system = cache_system
        self.inject_brevity = inject_brevity
        self.verbose = verbose

        self._compressor = PromptCompressor() if compress else None
        self._ctx_manager = (
            ContextManager(
                client=self._raw_client,
                max_history_tokens=max_history_tokens,
                keep_last=keep_last,
                summary_model=summary_model,
                verbose=verbose,
            )
            if max_history_tokens > 0
            else None
        )
        self.tracker = SavingsTracker()

    # ------------------------------------------------------------------
    # Single-turn convenience
    # ------------------------------------------------------------------

    def chat(
        self,
        user_message: str,
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> anthropic.types.Message:
        """
        Send a single user message and return the raw Anthropic ``Message``.

        Parameters
        ----------
        user_message : str  – what the user says
        system       : str  – optional system prompt
        **kwargs            – forwarded to ``messages.create``
        """
        messages = [{"role": "user", "content": user_message}]
        return self._send(messages=messages, system=system, **kwargs)

    # ------------------------------------------------------------------
    # Multi-turn session
    # ------------------------------------------------------------------

    def session(
        self,
        system: Optional[str] = None,
    ) -> "ChatSession":
        """
        Create a stateful :class:`ChatSession` that manages history.

        Parameters
        ----------
        system : str | None – optional persistent system prompt for the session
        """
        return ChatSession(client=self, system=system)

    # ------------------------------------------------------------------
    # Core send (used by both chat() and session)
    # ------------------------------------------------------------------

    def _send(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        **kwargs: Any,
    ) -> anthropic.types.Message:
        # 1. Measure original token count before compression
        def _msg_tokens(msgs: list[dict]) -> int:
            total = 0
            for m in msgs:
                c = m.get("content", "")
                if isinstance(c, str):
                    total += count_tokens(c)
                elif isinstance(c, list):
                    total += sum(count_tokens(b.get("text", "")) for b in c if isinstance(b, dict))
            return total

        original_tokens = _msg_tokens(messages)

        # 2. Compress user messages
        if self._compressor:
            messages = self._compressor.compress_messages(messages)

        compressed_tokens = _msg_tokens(messages)

        # 3. Build system prompt (brevity injection + caching)
        system_param = self._build_system(system)

        # 4. Assemble request kwargs
        req: dict[str, Any] = {
            "model": kwargs.pop("model", self.model),
            "max_tokens": kwargs.pop("max_tokens", self.max_tokens),
            "messages": messages,
            **kwargs,
        }
        if system_param is not None:
            req["system"] = system_param

        response = self._raw_client.messages.create(**req)

        # 5. Record savings
        usage = response.usage
        cs = CallSavings(
            original_input_tokens=original_tokens,
            compressed_input_tokens=compressed_tokens,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_created_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )
        self.tracker.record(cs)

        if self.verbose:
            print(f"\n[TokenSaverClient] Call #{self.tracker.total_calls}")
            print(cs.report())

        return response

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_system(
        self, system: Optional[str]
    ) -> Optional[Any]:
        """
        Build the system parameter for the API call.

        - Appends brevity instruction when enabled.
        - Wraps in a list with cache_control when caching is enabled.
        """
        parts: list[str] = []
        if system:
            parts.append(system)
        if self.inject_brevity:
            parts.append(brevity_instruction())

        if not parts:
            return None

        full_system = "\n\n".join(parts)

        if self.cache_system:
            # Prompt caching format: list of content blocks
            return [
                {
                    "type": "text",
                    "text": full_system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        return full_system


# ---------------------------------------------------------------------------
# ChatSession – stateful multi-turn wrapper
# ---------------------------------------------------------------------------


class ChatSession:
    """
    A stateful conversation session.

    Create via ``TokenSaverClient.session()``.

    Usage
    -----
        session = client.session(system="You are a Python tutor.")
        reply = session.send("What is a decorator?")
        print(reply)
        reply2 = session.send("Give me an example.")
        print(reply2)
    """

    def __init__(self, client: TokenSaverClient, system: Optional[str] = None) -> None:
        self._client = client
        self._system = system
        self._messages: list[dict] = []

    def send(self, user_message: str, **kwargs: Any) -> str:
        """
        Send *user_message*, update history, and return the assistant's reply text.
        """
        ctx = self._client._ctx_manager

        # Add user turn (with optional summarization)
        if ctx:
            self._messages = ctx.add_and_trim(
                self._messages,
                {"role": "user", "content": user_message},
                system=self._system,
            )
        else:
            self._messages.append({"role": "user", "content": user_message})

        # Send
        response = self._client._send(
            messages=self._messages,
            system=self._system,
            **kwargs,
        )
        assistant_text = response.content[0].text

        # Add assistant turn
        if ctx:
            self._messages = ctx.add_and_trim(
                self._messages,
                {"role": "assistant", "content": assistant_text},
                system=self._system,
            )
        else:
            self._messages.append({"role": "assistant", "content": assistant_text})

        return assistant_text

    def reset(self) -> None:
        """Clear conversation history."""
        self._messages = []

    @property
    def history(self) -> list[dict]:
        """Read-only view of the current message history."""
        return list(self._messages)

    @property
    def token_estimate(self) -> int:
        """Rough token count of current history."""
        from .utils import count_tokens
        return sum(
            count_tokens(m.get("content", "") if isinstance(m.get("content"), str) else "")
            for m in self._messages
        )
