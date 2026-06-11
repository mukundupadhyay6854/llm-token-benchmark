from openai import OpenAI
from dotenv import load_dotenv
import pandas as pd
import os
import time

# =====================================================
# Load API Key
# =====================================================

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# =====================================================
# Models
# =====================================================

models = [
    "poolside/laguna-m.1:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "openai/gpt-oss-120b:free",
    "z-ai/glm-4.5-air:free",
    "poolside/laguna-xs.2:free",
    "openai/gpt-oss-20b:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "google/gemma-4-31b-it:free",
    "moonshotai/kimi-k2.6:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "nvidia/nemotron-nano-12b-v2-vl:free"
]

# =====================================================
# Prompt
# =====================================================

prompt = """
Explain Newton's Third Law of Motion.

Include:
1. Definition
2. Formula
3. Real-world examples
"""

# =====================================================
# Storage
# =====================================================

results = []
responses = []

print("\n" + "=" * 120)
print("STARTING LLM TOKEN BENCHMARK")
print("=" * 120)

# =====================================================
# Benchmark Loop
# =====================================================

for model in models:

    print("\n" + "=" * 120)
    print(f"Testing: {model}")
    print("=" * 120)

    try:

        start_time = time.time()

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=300
        )

        end_time = time.time()

        # =================================================
        # Extract Output
        # =================================================

        message = response.choices[0].message

        answer = (
            getattr(message, "content", None)
            or getattr(message, "reasoning", None)
            or ""
        )

        # =================================================
        # Token Usage
        # =================================================

        prompt_tokens = getattr(
            response.usage,
            "prompt_tokens",
            0
        )

        completion_tokens = getattr(
            response.usage,
            "completion_tokens",
            0
        )

        total_tokens = getattr(
            response.usage,
            "total_tokens",
            0
        )

        reasoning_tokens = 0

        if hasattr(response.usage, "completion_tokens_details"):

            reasoning_tokens = getattr(
                response.usage.completion_tokens_details,
                "reasoning_tokens",
                0
            )

        latency = round(
            end_time - start_time,
            2
        )

        word_count = len(answer.split())

        # =================================================
        # Print Model Response
        # =================================================

        print("\nMODEL OUTPUT:")
        print("-" * 120)

        if answer:
            print(answer[:3000])
        else:
            print("No response text found")

        print("-" * 120)

        print(f"Input Tokens     : {prompt_tokens}")
        print(f"Output Tokens    : {completion_tokens}")
        print(f"Total Tokens     : {total_tokens}")
        print(f"Reasoning Tokens : {reasoning_tokens}")
        print(f"Latency (s)      : {latency}")
        print(f"Words            : {word_count}")

        # =================================================
        # Save Results
        # =================================================

        results.append({
            "Model": model,
            "Input Tokens": prompt_tokens,
            "Output Tokens": completion_tokens,
            "Total Tokens": total_tokens,
            "Reasoning Tokens": reasoning_tokens,
            "Latency (s)": latency,
            "Words": word_count
        })

        responses.append({
            "Model": model,
            "Response": answer
        })

        # Save after every model

        pd.DataFrame(results).to_csv(
            "results.csv",
            index=False
        )

        pd.DataFrame(responses).to_csv(
            "responses.csv",
            index=False
        )

        print("\n✓ Success")

    except Exception as e:

        print(f"\n✗ Failed: {e}")

# =====================================================
# Final Summary
# =====================================================

print("\n")
print("=" * 120)
print("FINAL RESULTS")
print("=" * 120)

df = pd.DataFrame(results)

if not df.empty:

    print(df.to_string(index=False))

    print("\n" + "=" * 120)
    print("SUMMARY")
    print("=" * 120)

    fastest = df.loc[df["Latency (s)"].idxmin()]
    slowest = df.loc[df["Latency (s)"].idxmax()]
    most_tokens = df.loc[df["Total Tokens"].idxmax()]
    least_tokens = df.loc[df["Total Tokens"].idxmin()]

    print(f"Fastest Model     : {fastest['Model']} ({fastest['Latency (s)']} sec)")
    print(f"Slowest Model     : {slowest['Model']} ({slowest['Latency (s)']} sec)")
    print(f"Most Tokens Used  : {most_tokens['Model']} ({most_tokens['Total Tokens']})")
    print(f"Least Tokens Used : {least_tokens['Model']} ({least_tokens['Total Tokens']})")

else:

    print("No successful model runs.")

print("\nresults.csv updated")
print("responses.csv updated")
print("Benchmark completed")