#!/usr/bin/env python3
"""
Prune / normalize a Step-Audio2 paralinguistic JSONL against the Rasa metadata.

For each row, the audio basename (minus .wav) is looked up in the `filename`
column of metadata.csv to get its style / gender / language. Then:

1. EMOTION (only for files whose metadata `style` is one of the six emotions
   HAPPY, SAD, ANGER, FEAR, DISGUST, SURPRISE -> root Happy/Sad/Angry/Fear/
   Disgust/Surprise):
     - if the caption's "emotion" value does not already contain the root word
       or a morphological derivative, replace it with the root word;
     - if "emotion" is absent, add it with the root word.
   Files with a non-emotion style are left as-is.

2. GENDER (metadata gender column is authoritative, "Male"/"Female"):
     - if the caption has "gender" but it doesn't match the metadata gender,
       replace it with the metadata gender;
     - if "gender" is absent, add it (placed first).

3. ACCENT: append "accent" = metadata `language` to every caption (last field).

The "age" field is NOT modified -- it is passed through exactly as predicted.

Rows whose "caption" is null / missing / empty / not a dict (captioning failed to
produce parseable JSON) are REJECTED -- dropped from the output entirely.

Example:
  python prune_paralinguistic.py \
    -i /workspace/Sougata/InstructIndicTTSEval/paralinguistic_stepaudio2_w_exact_orginal_prompt.jsonl \
    -o /workspace/Sougata/InstructIndicTTSEval/paralinguistic_pruned.jsonl
"""
import argparse
import collections
import csv
import json
import os
import re
import sys

DEFAULT_IN = "/workspace/Sougata/InstructIndicTTSEval/paralinguistic_stepaudio2_w_exact_orginal_prompt.jsonl"
DEFAULT_META = "/workspace/Sougata/dataset_1/TTS_data/Rasa_1/extracted/test/metadata.csv"

# metadata style -> (emotion root word, regex matching root + derivatives)
EMOTION = {
    "HAPPY":    ("Happy",    re.compile(r"happ", re.I)),
    "SAD":      ("Sad",      re.compile(r"sad", re.I)),
    "ANGER":    ("Angry",    re.compile(r"angr|anger", re.I)),
    "FEAR":     ("Fear",     re.compile(r"fear", re.I)),
    "DISGUST":  ("Disgust",  re.compile(r"disgust", re.I)),
    "SURPRISE": ("Surprise", re.compile(r"surpris", re.I)),
}

def meta_key(jsonl_filename):
    return os.path.splitext(os.path.basename(jsonl_filename))[0]


def detect_gender(text):
    """Return 'Male' / 'Female' / None inferred from a free-text gender value."""
    low = text.lower()
    if any(w in low for w in ("female", "woman", "women", "feminine", "girl", "lady")):
        return "Female"
    if any(w in low for w in ("male", "man", "men", "masculine", "boy")):
        return "Male"
    return None


def main():
    ap = argparse.ArgumentParser(description="Prune/normalize paralinguistic JSONL")
    ap.add_argument("-i", "--input", default=DEFAULT_IN)
    ap.add_argument("-o", "--output", default=None,
                    help="default: <input>_pruned.jsonl")
    ap.add_argument("-m", "--metadata", default=DEFAULT_META)
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"no such file: {args.input}")
    out_path = args.output or (os.path.splitext(args.input)[0] + "_pruned.jsonl")
    if os.path.abspath(out_path) == os.path.abspath(args.input):
        sys.exit("refusing to overwrite the input; choose a different --output")

    meta = {r["filename"]: r for r in csv.DictReader(open(args.metadata, encoding="utf-8"))}

    records = []        # [(rec_or_None, raw_line, meta_row_or_None)]
    unmatched = 0
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                records.append((None, line, None))
                continue
            mrow = meta.get(meta_key(rec.get("filename", "")))
            if mrow is None:
                unmatched += 1
            records.append((rec, line, mrow))

    stats = collections.Counter()

    # ---- Pass 1: emotion + gender + accent (per row) ----
    for rec, _, mrow in records:
        if rec is None or mrow is None:
            continue
        cap = rec.get("caption")
        if not isinstance(cap, dict):
            continue

        # 2. gender (authoritative = metadata gender column)
        mg = mrow["gender"].strip()
        if "gender" in cap:
            if detect_gender(str(cap["gender"])) != mg:
                cap["gender"] = mg
                stats["gender_replaced"] += 1
        else:
            rec["caption"] = cap = {"gender": mg, **cap}   # add, placed first
            stats["gender_added"] += 1

        # 1. emotion (only for emotion styles)
        em = EMOTION.get(mrow["style"].strip().upper())
        if em:
            root, rx = em
            if "emotion" in cap:
                if not rx.search(str(cap["emotion"])):
                    cap["emotion"] = root
                    stats["emotion_replaced"] += 1
            else:
                cap["emotion"] = root
                stats["emotion_added"] += 1

        # 3. accent = metadata language (always, last field)
        cap["accent"] = mrow["language"].strip()
        stats["accent_added"] += 1

    # NOTE: the "age" field is intentionally left untouched -- no normalization.

    # ---- write (reject rows whose caption is null/missing/empty/not a dict) ----
    written = rejected = 0
    rejected_files = []
    with open(out_path, "w", encoding="utf-8") as out:
        for rec, raw, _ in records:
            cap = rec.get("caption") if isinstance(rec, dict) else None
            if not isinstance(cap, dict) or not cap:
                rejected += 1          # drop the whole row: no usable caption
                fn = rec.get("filename") if isinstance(rec, dict) else None
                if len(rejected_files) < 20:
                    rejected_files.append(os.path.basename(fn) if fn else "<unparseable line>")
                continue
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(f"rows written: {written} | rejected (null/empty caption): {rejected} | "
          f"unmatched to metadata: {unmatched}")
    if rejected_files:
        print("  rejected:", ", ".join(rejected_files))
    for k in ("gender_replaced", "gender_added", "emotion_replaced", "emotion_added",
              "accent_added"):
        print(f"  {k:<22} {stats[k]}")
    print(f"\nwrote -> {out_path}")


if __name__ == "__main__":
    main()
