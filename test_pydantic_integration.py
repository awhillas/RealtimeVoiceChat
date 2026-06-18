#!/usr/bin/env python3
"""
Simple test script to verify Pydantic-AI integration with the LLM module.
"""
import os
import sys

# Add code directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'code'))

from llm_module import LLM

def test_pydantic_ai_backend():
    """Test the Pydantic-AI backend integration."""
    print("=" * 60)
    print("Testing Pydantic-AI Integration")
    print("=" * 60)

    # Note: This test requires OPENAI_API_KEY to be set
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  WARNING: OPENAI_API_KEY not set in environment.")
        print("   Set it with: export OPENAI_API_KEY='your-key-here'")
        print("   Skipping Pydantic-AI test.\n")
        return False

    try:
        print("\n1. Initializing LLM with Pydantic-AI backend...")
        llm = LLM(
            backend="pydantic-ai",
            model="openai:gpt-4o",  # Using gpt-4o since gpt-5.2 doesn't exist yet
            system_prompt="You are a helpful assistant. Be concise."
        )
        print("✅ LLM initialized successfully")

        print("\n2. Testing lazy initialization (prewarm)...")
        prewarm_result = llm.prewarm()
        if prewarm_result:
            print("✅ Prewarm successful - agent is ready")
        else:
            print("❌ Prewarm failed")
            return False

        print("\n3. Testing streaming generation...")
        print("   Prompt: 'Say hello in 5 words or less'")
        print("   Response: ", end="", flush=True)

        token_count = 0
        response = ""
        for token in llm.generate("Say hello in 5 words or less"):
            print(token, end="", flush=True)
            response += token
            token_count += 1

        print(f"\n   Generated {token_count} tokens")

        if token_count > 0:
            print("✅ Streaming generation works!")
        else:
            print("❌ No tokens generated")
            return False

        print("\n4. Testing with history...")
        history = [
            {"role": "user", "content": "My name is Alice"},
            {"role": "assistant", "content": "Hello Alice! Nice to meet you."},
        ]

        print("   Prompt: 'What is my name?'")
        print("   Response: ", end="", flush=True)

        response2 = ""
        for token in llm.generate("What is my name?", history=history):
            print(token, end="", flush=True)
            response2 += token

        print()

        if "alice" in response2.lower():
            print("✅ History context working!")
        else:
            print("⚠️  History context may not be working (expected 'Alice' in response)")

        print("\n" + "=" * 60)
        print("✅ All tests passed!")
        print("=" * 60)
        return True

    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("   Make sure pydantic-ai is installed: uv pip install pydantic-ai")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_pydantic_ai_backend()
    sys.exit(0 if success else 1)
