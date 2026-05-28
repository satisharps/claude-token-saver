# claude-token-saver

A Python toolkit that reduces [Claude API](https://docs.anthropic.com) token consumption using four complementary techniques.

## Techniques

| Technique | What it does | Typical saving |
|---|---|---|
| **Prompt compression** | Strips filler words, redundant whitespace, and verbose phrasing before sending | 5–25 % input tokens |
| **Context summarization** | Collapses old conversation history into a compact summary when it exceeds a budget | 40–70 % history tokens |
| **Prompt caching** | Attaches `cache_control` to system prompts so Anthropic caches the prefix ([docs](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)) | ~90 % of system-prompt cost on repeated calls |
| **Response truncation** | Enforces `max_tokens` and injects a one-line brevity instruction into every system prompt | 10–30 % output tokens |

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/claude-token-saver
cd claude-token-saver
pip install -e .
```

Or directly:

```bash
pip install git+https://github.com/YOUR_USERNAME/claude-token-saver.git
```

---

## Quick Start

```python
from claude_token_saver import TokenSaverClient

client = TokenSaverClient(api_key="sk-ant-...")   # or set ANTHROPIC_API_KEY

# Single-turn
response = client.chat("Explain gradient descent in two sentences.")
print(response.content[0].text)

# Multi-turn session (history managed automatically)
session = client.session(system="You are a Python tutor.")
print(session.send("What is a decorator?"))
print(session.send("Give me an example."))
```

---

## All Options

```python
client = TokenSaverClient(
    api_key="sk-ant-...",          # or ANTHROPIC_API_KEY env var
    model="claude-haiku-4-5-20251001",  # default model
    compress=True,                 # compress prompts before sending
    cache_system=True,             # cache system prompts (saves ~90%)
    max_history_tokens=4000,       # summarize when history exceeds this
    keep_last=6,                   # keep N most recent messages verbatim
    summary_model="claude-haiku-4-5-20251001",  # model for summarization
    max_tokens=1024,               # hard cap on output
    inject_brevity=True,           # append brevity hint to system prompt
    verbose=True,                  # print per-request stats
)
```

---

## Modules

### `PromptCompressor`

Use standalone to compress any text before sending:

```python
from claude_token_saver import PromptCompressor, estimate_savings

cp = PromptCompressor()
compressed = cp.compress("Please could you kindly explain in detail ...")
print(cp.stats(original, compressed))
# Chars: 210 → 163 (22.4% saved) | Tokens ~52 → ~40 (22.4% saved)

info = estimate_savings(original, compressed)
# {'original_tokens': 52, 'compressed_tokens': 40, 'tokens_saved': 12,
#  'saving_pct': 23.1, 'cost_saved_usd': 0.000036}
```

### `ContextManager`

Use standalone in your own message loop:

```python
from claude_token_saver import ContextManager
import anthropic

raw = anthropic.Anthropic(api_key="...")
ctx = ContextManager(client=raw, max_history_tokens=2000, keep_last=6)

messages = []
for user_text in my_loop():
    messages = ctx.add_and_trim(messages, {"role": "user", "content": user_text})
    resp = raw.messages.create(model="claude-haiku-4-5-20251001", messages=messages, max_tokens=512)
    messages = ctx.add_and_trim(messages, {"role": "assistant", "content": resp.content[0].text})
```

---

## Run the Examples

```bash
cd examples
ANTHROPIC_API_KEY=sk-ant-... python basic_usage.py
```

---

## Prompt Caching Notes

Prompt caching is a native Anthropic feature — `cache_control` tells the API to cache the system-prompt prefix.  
Requirements:
- Model must support caching (`claude-haiku-4-5-20251001`, `claude-sonnet-4-6`, `claude-opus-4-6`).
- The cached block must be ≥ 1024 tokens to be eligible. For shorter system prompts it is ignored (no error).
- Cached tokens are billed at ~10 % of normal input cost on cache hits.

See [Anthropic prompt caching docs](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching).

---

## License

MIT
