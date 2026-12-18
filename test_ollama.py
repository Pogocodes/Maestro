"""Ollama connectivity verification script.

Run:
    python test_ollama.py

Expected output when everything is working:
    Ollama connection : OK
    Model             : qwen3:8b
    Status            : AVAILABLE
    Quick test        : OK -- "4"

Exits with code 1 and a clear error message if anything is wrong.
"""
import sys, os

# Ensure UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError)
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Make sure imports resolve from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm.ollama_client import OllamaClient, OllamaConnectionError, OllamaModelError


def main() -> None:
    print()
    print("=" * 60)
    print("  Maestro — Ollama Connectivity Check")
    print("=" * 60)

    client = OllamaClient()

    print(f"  Base URL  : {client.base_url}")
    print(f"  Model     : {client.model}")
    print(f"  Timeout   : {client.timeout}s")
    print()

    # 1. Ping
    print("  [1/3] Checking Ollama connection...", end=" ", flush=True)
    if not client.ping():
        print("FAIL")
        print()
        print("  ✗ ERROR: Cannot reach Ollama at", client.base_url)
        print("    Make sure Ollama is running:  ollama serve")
        print("    Or set:  OLLAMA_BASE_URL=http://your-host:11434")
        sys.exit(1)
    print("OK")

    # 2. Model check
    print(f"  [2/3] Checking model availability ({client.model})...", end=" ", flush=True)
    if not client.check_model():
        print("FAIL")
        print()
        print(f"  ✗ ERROR: Model '{client.model}' is not available.")
        print(f"    Install it:  ollama pull {client.model}")
        print(f"    Or set:  OLLAMA_MODEL=<installed_model>")
        sys.exit(1)
    print("OK")

    # 3. Quick generation test
    print("  [3/3] Quick generation test...", end=" ", flush=True)
    try:
        response = client.chat(
            system_prompt="You are a calculator. Reply with only the numeric result.",
            user_prompt="What is 2 + 2?",
            temperature=0.0,
        )
        # Strip /think tags if qwen3 emits them
        clean = response.replace("<think>", "").replace("</think>", "").strip()
        # Extract just numbers/answer for display
        answer = clean.split("\n")[0].strip()[:80]
        print(f'OK — "{answer}"')
    except Exception as exc:
        print("FAIL")
        print(f"  ✗ ERROR: {exc}")
        sys.exit(1)

    print()
    print("=" * 60)
    print("  Ollama connection : OK")
    print(f"  Model             : {client.model}")
    print("  Status            : AVAILABLE [OK]")
    print("=" * 60)
    print()


if __name__ == "__main__":
    main()
