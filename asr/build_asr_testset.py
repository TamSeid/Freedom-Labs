"""
Pull a fixed baseline set of clips from LibriSpeech test-clean or test-other
and save them locally as 16kHz mono WAV + a manifest with reference
transcripts.

test-clean: clean, easy read-speech (what the first baseline used).
test-other: noisier, harder speakers/recording conditions - LibriSpeech's
standard "how does it hold up on not-clean audio" counterpart.

Run once per --config to materialize the test set; every provider (Qwen,
OpenAI, Google) gets fed the exact same WAV files afterward, so the
comparison is fair.
"""
import argparse
import json
import os

import soundfile as sf
from datasets import load_dataset

HERE = os.path.dirname(__file__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="clean", choices=["clean", "other"])
    parser.add_argument("--n-clips", type=int, default=100)
    args = parser.parse_args()

    out_dir = os.path.join(HERE, f"asr_testset_{args.config}" if args.config != "clean" else "asr_testset")
    manifest_path = os.path.join(out_dir, "manifest.json")
    os.makedirs(out_dir, exist_ok=True)

    ds = load_dataset(
        "openslr/librispeech_asr",
        args.config,
        split="test",
        streaming=True,
    )

    manifest = []
    for i, example in enumerate(ds):
        if i >= args.n_clips:
            break

        audio = example["audio"]
        array = audio["array"]
        sr = audio["sampling_rate"]
        text = example["text"].strip()

        clip_id = f"ls_{i:03d}"
        wav_path = os.path.join(out_dir, f"{clip_id}.wav")
        sf.write(wav_path, array, sr, subtype="PCM_16")

        manifest.append(
            {
                "id": clip_id,
                "wav_path": os.path.relpath(wav_path, out_dir),
                "reference_text": text,
                "sampling_rate": sr,
                "duration_sec": round(len(array) / sr, 3),
                "speaker_id": example.get("speaker_id"),
                "chapter_id": example.get("chapter_id"),
            }
        )

        if (i + 1) % 10 == 0:
            print(f"  pulled {i + 1}/{args.n_clips}")

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    total_dur = sum(m["duration_sec"] for m in manifest)
    print(f"\nSaved {len(manifest)} clips to {out_dir}")
    print(f"Total audio duration: {total_dur / 60:.1f} min")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
