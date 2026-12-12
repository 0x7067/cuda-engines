"""Run on an idle Swift server with two text workers and prefix reuse."""

import argparse
import hashlib
import statistics

from bench_swift import chat


def run(port, baseline):
    prompts = [
        f"Read this note about {topic}."
        + " context" * 360
        + f"\nWrite a detailed guide to {topic} for beginners."
        for topic in ["bread baking", "landscape painting"]
    ]
    greedy = {"temperature": 0, "presence_penalty": 0, "reasoning_effort": "off"}
    answers = []
    for prompt in prompts:
        choice, usage, _ = chat(port, prompt, 32, **greedy)
        assert usage["prompt_tokens"] < 512 and usage["completion_tokens"] == 32
        answers.append(choice)
        digest = hashlib.sha256(choice["message"]["content"].encode()).hexdigest()
        print(f"prompt={usage['prompt_tokens']} sha256={digest}")
    times = []
    for _ in range(3):
        for prompt, expected in zip(prompts, answers):
            choice, usage, seconds = chat(port, prompt, 32, **greedy)
            assert choice == expected
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            assert cached == (0 if baseline else usage["prompt_tokens"]), usage
            times.append(seconds)
    print(f"Alternating 32-token responses, median {statistics.median(times):.4f}s")

    sampled = dict(greedy, temperature=0.95, top_k=32)
    for prompt, previous in zip(prompts, answers):
        choice, usage, _ = chat(port, prompt, 32, **sampled)
        assert choice != previous
        chat(port, "Unrelated question A", 1)
        chat(port, "Unrelated question B", 1)
        cold, usage, _ = chat(port, prompt, 32, **sampled)
        assert usage["prompt_tokens_details"]["cached_tokens"] == 0
        assert cold == choice
    print("Seeded resampling matches cold responses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    run(args.port, args.baseline)
