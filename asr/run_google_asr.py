"""
Run the local LibriSpeech test-clean baseline (asr_testset/) through Gemini
as an ASR comparison point. Google has no standalone speech-to-text
"transcription" endpoint in the Gemini API the way OpenAI/Qwen do - audio
goes in as multimodal input to generateContent with a transcription prompt,
and we take the model's text response as the hypothesis transcript.
"""
import argparse
import base64
import json
import os
import time

import jiwer
import pandas as pd
import requests

HERE = os.path.dirname(os.path.dirname(__file__))  # student_lab/ root, for .env
ASR_DIR = os.path.dirname(__file__)

TRANSCRIBE_PROMPT = (
    "Transcribe this audio exactly, word for word. "
    "Output ONLY the transcription text, with no preamble, "
    "commentary, quotation marks, or formatting."
)

NORMALIZE = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)


def load_env():
    env = {}
    with open(os.path.join(HERE, ".env")) as f:
        for line in f:
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k] = v
    return env


def transcribe(api_key, model, wav_path, timeout=60, max_retries=6):
    with open(wav_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": TRANSCRIBE_PROMPT},
                    {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0},
    }

    t0 = time.monotonic()
    backoff = 5
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                return {"error": f"request exception: {e}", "latency_sec": time.monotonic() - t0}
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after else backoff
            time.sleep(wait)
            backoff = min(backoff * 2, 60)
            continue
        break
    elapsed = time.monotonic() - t0

    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:500]}", "latency_sec": elapsed}

    body = resp.json()
    try:
        candidate = body["candidates"][0]
        text = "".join(p.get("text", "") for p in candidate["content"]["parts"])
    except (KeyError, IndexError) as e:
        return {"error": f"unexpected response shape: {e}: {json.dumps(body)[:300]}", "latency_sec": elapsed}

    usage = body.get("usageMetadata", {})
    return {
        "text": text.strip(),
        "latency_sec": elapsed,
        "prompt_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--testset", default="asr_testset", help="asr_testset (clean) or asr_testset_other (noisy)")
    args = parser.parse_args()

    testset_dir = os.path.join(ASR_DIR, args.testset)
    manifest_path = os.path.join(testset_dir, "manifest.json")
    suffix = "" if args.testset == "asr_testset" else "_" + args.testset.replace("asr_testset_", "")

    env = load_env()
    api_key = env["GOOGLE_API_KEY"]

    with open(manifest_path) as f:
        manifest = json.load(f)
    if args.limit:
        manifest = manifest[: args.limit]

    out_name = args.out or f"results_google_{args.model}{suffix}.json"
    out_path = os.path.join(ASR_DIR, out_name)

    results = []
    for i, clip in enumerate(manifest):
        wav_path = os.path.join(testset_dir, clip["wav_path"])
        r = transcribe(api_key, args.model, wav_path)
        r["id"] = clip["id"]
        r["reference_text"] = clip["reference_text"]
        r["duration_sec"] = clip["duration_sec"]
        if "error" not in r:
            r["rtf"] = round(r["latency_sec"] / clip["duration_sec"], 4)
        results.append(r)

        status = "ERR" if "error" in r else "ok"
        print(f"[{i + 1}/{len(manifest)}] {clip['id']} {status} ({r['latency_sec']:.2f}s)")

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    df = pd.DataFrame(results)
    ok = df[~df["error"].notna()] if "error" in df.columns else df
    n_err = len(df) - len(ok)

    if len(ok) > 0:
        wer = jiwer.wer(
            ok["reference_text"].tolist(),
            ok["text"].tolist(),
            reference_transform=NORMALIZE,
            hypothesis_transform=NORMALIZE,
        )
        print(f"\n=== google/{args.model} ===")
        print(f"Clips: {len(ok)} ok, {n_err} errored")
        print(f"WER: {wer * 100:.2f}%")
        print(f"Mean latency: {ok['latency_sec'].mean():.2f}s")
        print(f"Mean RTF: {ok['rtf'].mean():.4f}")
        print(f"Total audio duration: {ok['duration_sec'].sum() / 60:.1f} min")
    else:
        print("No successful results.")

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
