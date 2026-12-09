#!/usr/bin/env python3
"""
Per-language field dropping to hit whole-language RETAIN targets.

Language for each sample is resolved from its filename: the basename is looked
up in the `filename` column of a Rasa metadata.csv and `language` is read.

GATE (per language): only process a language if at least 50% of its samples
contain ALL 12 fields (gender, pitch, speed, volume, age, clarity, fluency,
accent, texture, emotion, tone, personality). Otherwise the whole language is
left intact.

For a qualifying language, 50% of samples are kept INTACT (never dropped from);
drops come only from the other 50%. For each field, samples are dropped so the
field's RETAIN count across the whole language equals round(target * N):

  gender, pitch, speed, volume, clarity, fluency : 0.75
  age, texture, accent                           : 0.825
  emotion, tone, personality                     : 0.95

Fields already missing count toward the target (they can't be restored); if a
target exceeds the number of samples that actually have the field, every present
sample is kept (drop nothing) and the shortfall is reported.

Example:
  python random_feature_drop.py \
    -i /workspace/Sougata/InstructIndicTTSEval/paralinguistic_pruned.jsonl \
    -o /workspace/Sougata/InstructIndicTTSEval/paralinguistic_feature_dropped.jsonl --seed 0
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

DEFAULT_IN = "/workspace/Sougata/InstructIndicTTSEval/paralinguistic_pruned.jsonl"
DEFAULT_META = "/workspace/Sougata/dataset_1/TTS_data/Rasa_1/extracted/test/metadata.csv"

# field -> target fraction of each language's samples that should RETAIN it
TARGET_RETAIN = {
    "gender":      0.75,
    "pitch":       0.75,
    "speed":       0.75,
    "volume":      0.75,
    "clarity":     0.75,
    "fluency":     0.75,
    "age":         0.825,
    "texture":     0.825,
    "accent":      0.825,
    "emotion":     0.95,
    "tone":        0.95,
    "personality": 0.95,
}

# all 12 fields must each exist in a sample for it to count toward the gate
GATE_FIELDS = ["gender", "pitch", "speed", "volume", "age", "clarity", "fluency",
               "accent", "texture", "emotion", "tone", "personality"]
GATE_MIN = 0.5


def meta_key(jsonl_filename):
    return os.path.splitext(os.path.basename(jsonl_filename))[0]


def has_field(rec, field):
    cap = rec.get("caption")
    return isinstance(cap, dict) and field in cap


def main():
    ap = argparse.ArgumentParser(
        description="Per-language target-retain field dropping (gated)")
    ap.add_argument("-i", "--input", default=DEFAULT_IN)
    ap.add_argument("-o", "--output", default=None, help="default: <input>_dropped.jsonl")
    ap.add_argument("-m", "--metadata", default=DEFAULT_META)
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (reproducible)")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"no such file: {args.input}")
    if not os.path.exists(args.metadata):
        sys.exit(f"no such metadata: {args.metadata}")
    out_path = args.output or (os.path.splitext(args.input)[0] + "_dropped.jsonl")
    if os.path.abspath(out_path) == os.path.abspath(args.input):
        sys.exit("refusing to overwrite the input; choose a different --output")

    lang_of = {r["filename"]: r["language"]
               for r in csv.DictReader(open(args.metadata, encoding="utf-8"))}

    records = []
    by_lang = collections.defaultdict(list)
    n_no_lang = 0
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            entry = {"line": line, "rec": None}
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                records.append(entry)
                continue
            entry["rec"] = rec
            lang = lang_of.get(meta_key(rec.get("filename", ""))) if rec.get("filename") else None
            if lang is None:
                n_no_lang += 1
                records.append(entry)
                continue
            by_lang[lang].append(len(records))
            records.append(entry)

    field_drops = collections.Counter()
    shortfall = collections.defaultdict(list)     # field -> [(lang, target#, got)]
    applied, skipped = [], []

    for lang in sorted(by_lang):
        idxs = by_lang[lang]
        n = len(idxs)
        # GATE: >= 50% of samples contain ALL 12 gate fields
        complete = sum(1 for i in idxs
                       if all(has_field(records[i]["rec"], f) for f in GATE_FIELDS))
        if complete / n < GATE_MIN:
            skipped.append((lang, n, complete / n))
            continue

        order = idxs[:]
        random.Random(f"{args.seed}:{lang}").shuffle(order)
        n_intact = round(n * 0.5)
        droppable = order[n_intact:]      # only these may be dropped from

        for field, target in TARGET_RETAIN.items():
            present_all = [i for i in idxs if has_field(records[i]["rec"], field)]
            present_drop = [i for i in droppable if has_field(records[i]["rec"], field)]
            target_count = round(target * n)
            retained_target = min(target_count, len(present_all))   # can't exceed present
            drops_needed = len(present_all) - retained_target
            if drops_needed > 0:
                rng = random.Random(f"{args.seed}:{lang}:{field}")
                for i in rng.sample(present_drop, min(drops_needed, len(present_drop))):
                    records[i]["rec"]["caption"].pop(field)
                    field_drops[field] += 1
            if retained_target < target_count:
                shortfall[field].append((lang, target_count, retained_target))
        applied.append((lang, n, n_intact, n - n_intact))

    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for entry in records:
            out.write((entry["line"] if entry["rec"] is None
                       else json.dumps(entry["rec"], ensure_ascii=False)) + "\n")
            written += 1

    print(f"rows: {written} | languages: {len(by_lang)} | unknown-lang rows: {n_no_lang}")
    print(f"processed: {len(applied)} | skipped (failed gate): {len(skipped)}")
    if skipped:
        print("\nskipped -- kept intact (lang: n, % with all 12 fields):")
        for lang, n, frac in skipped:
            print(f"    {lang:<12} n={n:<5} complete={100 * frac:.0f}%")
    print("\nfields dropped (total across processed languages):")
    for f in TARGET_RETAIN:
        if field_drops[f]:
            print(f"    {f:<12} {field_drops[f]}")
    if shortfall:
        print("\ntargets not reachable (not enough samples have the field):")
        for f, lst in shortfall.items():
            print(f"    {f:<12} short in {len(lst)} lang(s), "
                  f"e.g. {lst[0][0]} wanted {lst[0][1]} got {lst[0][2]}")
    print(f"\nwrote -> {out_path}")


if __name__ == "__main__":
    main()
