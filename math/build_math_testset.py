"""
Build a fixed 200-question multilingual math test set:
  - English:  MMLU cais/mmlu, config "high_school_mathematics" (270 available)
  - Russian:  KazMMLU MBZUAI/KazMMLU, config "Math (High School in rus)" (1048 available)
  - Kazakh:   KazMMLU MBZUAI/KazMMLU, config "Math (High School in kaz)" (1011 available)

Same difficulty tier (high school) and same multiple-choice format across all
three languages - no translation performed by us, all three are real
academic-source datasets in their native language. Normalized to a single
schema: {id, question, options: [...], correct_letter, source}.

Sampling is seeded for reproducibility - same 200 questions every time this
is run, so results across models are directly comparable.
"""
import json
import os
import random

from datasets import load_dataset

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "testsets")
N = 200
SEED = 42


def build_english():
    ds = load_dataset("cais/mmlu", "high_school_mathematics")["test"]
    letters = ["A", "B", "C", "D"]
    items = []
    for i, ex in enumerate(ds):
        items.append({
            "id": f"en_{i:03d}",
            "question": ex["question"],
            "options": {letters[j]: ex["choices"][j] for j in range(len(ex["choices"]))},
            "correct_letter": letters[ex["answer"]],
            "source": "MMLU high_school_mathematics",
        })
    random.Random(SEED).shuffle(items)
    return items[:N]


def build_kazmmlu(config, lang_tag):
    ds = load_dataset("MBZUAI/KazMMLU", config)["test"]
    items = []
    for i, ex in enumerate(ds):
        options = {}
        for letter in ["A", "B", "C", "D", "E"]:
            val = ex.get(f"Option {letter}")
            if val is not None and str(val).strip():
                options[letter] = val
        if ex["Answer Key"] not in options:
            continue  # skip malformed rows
        items.append({
            "id": f"{lang_tag}_{i:03d}",
            "question": ex["Question"],
            "options": options,
            "correct_letter": ex["Answer Key"],
            "source": config,
        })
    random.Random(SEED).shuffle(items)
    return items[:N]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    en = build_english()
    ru = build_kazmmlu("Math (High School in rus)", "ru")
    kk = build_kazmmlu("Math (High School in kaz)", "kk")

    for lang, items in [("en", en), ("ru", ru), ("kk", kk)]:
        path = os.path.join(OUT_DIR, f"math_{lang}.json")
        with open(path, "w") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        print(f"{lang}: {len(items)} questions -> {path}")


if __name__ == "__main__":
    main()
