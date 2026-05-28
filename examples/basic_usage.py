"""
basic_usage.py – claude-token-saver examples
=============================================
Run:
    pip install -e ..
    ANTHROPIC_API_KEY=sk-ant-... python basic_usage.py
"""

import os
from claude_token_saver import TokenSaverClient, PromptCompressor, estimate_savings

API_KEY = os.environ.get("ANTHROPIC_API_KEY", "YOUR_KEY_HERE")


# ─────────────────────────────────────────────
# 1.  Stand-alone compressor (no API needed)
# ─────────────────────────────────────────────
def demo_compression():
    print("=" * 60)
    print("DEMO 1: Prompt Compression")
    print("=" * 60)

    original = """
    Please could you kindly explain to me in detail and in order
    to help me understand, the basic concepts of how neural networks
    actually work? It should be noted that I am basically a beginner,
    and I would like you to keep it quite simple.
    """

    cp = PromptCompressor()
    compressed = cp.compress(original)

    print("ORIGINAL:\n", original.strip())
    print("\nCOMPRESSED:\n", compressed)
    print("\nSTATS:", cp.stats(original, compressed))

    savings = estimate_savings(original, compressed)
    print(f"Token savings: {savings['tokens_saved']} tokens ({savings['saving_pct']}%)")
    print()


# ─────────────────────────────────────────────
# 2.  Single-turn chat with all optimizations
# ─────────────────────────────────────────────
def demo_single_turn():
    print("=" * 60)
    print("DEMO 2: Single-Turn Chat")
    print("=" * 60)

    client = TokenSaverClient(
        api_key=API_KEY,
        model="claude-haiku-4-5-20251001",
        compress=True,
        cache_system=True,
        inject_brevity=True,
        max_tokens=256,
        verbose=True,
    )

    response = client.chat(
        "Please could you kindly explain to me what gradient descent is?",
        system="You are a helpful ML tutor.",
    )
    print("Reply:", response.content[0].text)
    print()


# ─────────────────────────────────────────────
# 3.  Multi-turn session with auto-summarization
# ─────────────────────────────────────────────
def demo_session():
    print("=" * 60)
    print("DEMO 3: Multi-Turn Session (auto-summarization)")
    print("=" * 60)

    client = TokenSaverClient(
        api_key=API_KEY,
        model="claude-haiku-4-5-20251001",
        max_history_tokens=800,   # low threshold to trigger summarization quickly
        keep_last=4,
        max_tokens=200,
        verbose=True,
    )

    session = client.session(system="You are a concise Python tutor.")

    questions = [
        "What is a list comprehension?",
        "Give me a one-line example.",
        "How does it compare to a regular for-loop in terms of speed?",
        "What about generator expressions?",
        "When should I prefer one over the other?",
    ]

    for q in questions:
        print(f"\nUser: {q}")
        reply = session.send(q)
        print(f"Claude: {reply}")
        print(f"  (history ~{session.token_estimate} tokens)")

    print(f"\nTotal summarizations: {client._ctx_manager.summarization_count}")


if __name__ == "__main__":
    demo_compression()           # No API key needed

    if API_KEY != "YOUR_KEY_HERE":
        demo_single_turn()
        demo_session()
    else:
        print("Set ANTHROPIC_API_KEY to run the API demos.")
