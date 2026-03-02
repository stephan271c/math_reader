"""Test script to verify GLM API connection.

Sends a single request to the GLM endpoint to check connectivity.

Usage:
    python scripts/diagnostics/check_glm_api.py
"""
import asyncio
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

# Load environment variables
load_dotenv()


async def test_glm_connection():
    """Send a test request to GLM API."""
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: LLM_API_KEY (or OPENROUTER_API_KEY) not found in environment.")
        print("Please add it to your .env file.")
        return False

    base_url = os.getenv("LLM_BASE_URL", "https://api.z.ai/api/coding/paas/v4")
    model = "GLM-5"

    print(f"Testing GLM API connection...")
    print(f"  Base URL: {base_url}")
    print(f"  Model: {model}")
    print(f"  API Key: {api_key[:8]}...{api_key[-4:]}")
    print()

    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        max_retries=0,
    )

    try:
        print("Sending test request...")
        completion = await client.chat.completions.create(
            extra_headers={
                "HTTP-Referer": "https://github.com/tests",
                "X-Title": "tests",
            },
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say 'Hello, GLM is working!' in exactly those words."},
            ],
            extra_body={"thinking": {"type": "enabled"}},
        )

        print("SUCCESS! Received response:")
        print("-" * 40)
        print(f"Content: {completion.choices[0].message.content}")
        print("-" * 40)

        if completion.usage:
            print(f"Prompt tokens: {completion.usage.prompt_tokens}")
            print(f"Completion tokens: {completion.usage.completion_tokens}")
            print(f"Total tokens: {completion.usage.total_tokens}")

        return True

    except Exception as e:
        print(f"ERROR: Request failed!")
        print(f"  Type: {type(e).__name__}")
        print(f"  Message: {e}")
        return False


if __name__ == "__main__":
    success = asyncio.run(test_glm_connection())
    exit(0 if success else 1)
