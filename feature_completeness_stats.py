#!/usr/bin/env python3
"""
Per-language caption-completeness statistics.

The 12 features considered (a caption is "complete" only if it has ALL of them):
  gender, pitch, speed, volume, age, clarity, fluency, accent, texture,
  emotion, tone, personality.

A feature counts as present if its key exists in the caption dict (same rule as
random_feature_drop.py's gate), regardless of the value.

Language for each sample is resolved from its filename: the basename (minus the
extension) is looked up in the `filename` column of the Rasa metadata.csv and the
`language` column is read.

For every language it reports:
  1. how many samples have ALL 12 features          (count + % of the language)
  2. how many are missing at least one feature       (count + % of the language)
  3. among ONLY the incomplete samples (>=1 missing), for each of the 12 features,
     how many of those incomplete samples still contain it. The COUNT is over the
     incomplete samples; the PERCENTAGE is over ALL samples of that language (n).

A TOTAL (all languages) block is printed at the end. Optionally dump the whole
table to CSV with --csv.

Example:
  python feature_completeness_stats.py \
    -i /workspace/Sougata/InstructIndicTTSEval/paralinguistic_feature_dropped.jsonl
"""
import argparse
import collections
import csv
import json
import os
import sys

DEFAULT_IN = "/workspace/Sougata/InstructIndicTTSEval/paralinguistic_feature_dropped.jsonl"
DEFAULT_META = "/workspace/Sougata/dataset_1/TTS_data/Rasa_1/extracted/test/metadata.csv"

FIELDS = ["gender", "pitch", "speed", "volume", "age", "clarity", "fluency",
          "accent", "texture", "emotion", "tone", "personality"]


def meta_key(jsonl_filename):
    return os.path.splitext(os.path.basename(jsonl_filename))[0]


def has_field(cap, field):
    # present == key exists (same rule as random_feature_drop.py's gate)
    return isinstance(cap, dict) and field in cap


def main():
    ap = argparse.ArgumentParser(description="Per-language caption completeness stats")
    ap.add_argument("-i", "--input", default=DEFAULT_IN)
    ap.add_argument("-m", "--metadata", default=DEFAULT_META)
    ap.add_argument("--csv", default=None, help="optional path to also dump the table as CSV")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"no such file: {args.input}")
    if not os.path.exists(args.metadata):
        sys.exit(f"no such metadata: {args.metadata}")

    lang_of = {r["filename"]: r["language"]
               for r in csv.DictReader(open(args.metadata, encoding="utf-8"))}

    # group captions by language
    by_lang = collections.defaultdict(list)     # lang -> [caption dict or None]
    n_no_lang = n_bad = 0
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            lang = lang_of.get(meta_key(rec.get("filename", ""))) if rec.get("filename") else None
            if lang is None:
                n_no_lang += 1
                lang = "UNKNOWN"
            by_lang[lang].append(rec.get("caption"))

    def pct(a, b):
        return (100.0 * a / b) if b else 0.0

    rows_csv = []

    def report(lang, caps):
        n = len(caps)
        complete = [c for c in caps if all(has_field(c, f) for f in FIELDS)]
        incomplete = [c for c in caps if not all(has_field(c, f) for f in FIELDS)]
        nc, ni = len(complete), len(incomplete)
        print(f"\n=== {lang}   (n={n}) ===")
        print(f"  complete (all 12 features)   : {nc:>4}  ({pct(nc, n):5.1f}%)")
        print(f"  incomplete (>=1 missing)     : {ni:>4}  ({pct(ni, n):5.1f}%)")
        if ni:
            print(f"  feature presence within the {ni} incomplete samples"
                  f"  (count = incomplete samples with it; % = of all {n} language samples):")
            for f in FIELDS:
                cnt = sum(1 for c in incomplete if has_field(c, f))
                print(f"      {f:<12} {cnt:>4}  ({pct(cnt, n):5.1f}%)")
        # csv rows
        row = {"language": lang, "n": n,
               "complete": nc, "complete_pct": round(pct(nc, n), 1),
               "incomplete": ni, "incomplete_pct": round(pct(ni, n), 1)}
        for f in FIELDS:
            cnt = sum(1 for c in incomplete if has_field(c, f))
            row[f"inc_{f}"] = cnt
            row[f"inc_{f}_pct"] = round(pct(cnt, n), 1)   # % over ALL language samples
        rows_csv.append(row)

    for lang in sorted(by_lang):
        report(lang, by_lang[lang])

    # overall
    all_caps = [c for caps in by_lang.values() for c in caps]
    report("TOTAL (all languages)", all_caps)

    print(f"\nlanguages: {len([l for l in by_lang if l != 'UNKNOWN'])}"
          f" | unknown-language samples: {n_no_lang} | unparseable lines: {n_bad}")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        cols = (["language", "n", "complete", "complete_pct", "incomplete", "incomplete_pct"]
                + [f"inc_{f}" for f in FIELDS] + [f"inc_{f}_pct" for f in FIELDS])
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows_csv)
        print(f"csv -> {args.csv}")


if __name__ == "__main__":
    main()
