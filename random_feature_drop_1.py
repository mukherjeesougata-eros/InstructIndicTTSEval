#!/usr/bin/env python3
"""
Per-language set-based paralinguistic field dropping (retain-probability scheme).

Language for each sample is resolved from its filename: the basename (minus
.wav) is looked up in the `filename` column of a Rasa metadata.csv, and the
`language` column of that row is used.

Within each language, samples are partitioned into 3 sets by EXACT proportions:

      Set 1 : 50%   (intact -- every feature retained, nothing dropped)
      Set 2 : 25%
      Set 3 : 25%

Set 1 is filled COMPLETE-FIRST: samples that have all 12 features go into Set 1
(so the intact half is the complete half); if a language has fewer complete
samples than the Set-1 size, the remainder is topped up with incomplete samples.
Everything not in Set 1 is shuffled and split into Set 2 and Set 3.

Within a set, each feature present in a caption is RETAINED with the per-set,
per-feature probability below (Bernoulli); otherwise it is dropped. A feature
that is already absent cannot be retained. Set 1's probabilities are all 1.0, so
Set 1 is never touched.

                    Set 1   Set 2   Set 3
      gender         1.0     0.5     0.5
      pitch          1.0     0.5     0.5
      speed          1.0     0.5     0.5
      volume         1.0     0.5     0.5
      age            1.0     0.8     0.5
      clarity        1.0     0.5     0.5
      fluency        1.0     0.5     0.5
      accent         1.0     0.8     0.5
      texture        1.0     0.8     0.5
      emotion        1.0     1.0     0.8
      tone           1.0     1.0     0.8
      personality    1.0     1.0     0.8

Languages in NO_DROP_LANGS (Dogri) are kept entirely intact.

Example:
  python random_feature_drop_1.py -i in.jsonl -o out.jsonl --seed 0
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

DEFAULT_META = "/workspace/Sougata/dataset_1/TTS_data/Rasa_1/extracted/test/metadata.csv"

# the 12 features, in table order
FEATURES = ["gender", "pitch", "speed", "volume", "age", "clarity", "fluency",
            "accent", "texture", "emotion", "tone", "personality"]

# proportion of each language's samples assigned to each set (exact split)
SET_PROBS = {1: 0.5, 2: 0.25, 3: 0.25}

# per-set, per-feature probability that a PRESENT feature is RETAINED (kept)
RETAIN_PROB = {
    1: {f: 1.0 for f in FEATURES},                 # fully intact
    2: {"gender": 0.5, "pitch": 0.5, "speed": 0.5, "volume": 0.5,
        "age": 0.8, "clarity": 0.5, "fluency": 0.5, "accent": 0.8,
        "texture": 0.8, "emotion": 1.0, "tone": 1.0, "personality": 1.0},
    3: {"gender": 0.5, "pitch": 0.5, "speed": 0.5, "volume": 0.5,
        "age": 0.5, "clarity": 0.5, "fluency": 0.5, "accent": 0.5,
        "texture": 0.5, "emotion": 0.8, "tone": 0.8, "personality": 0.8},
}

# Languages left COMPLETELY INTACT -- no feature is ever dropped from them.
# (Dogri has too few samples and does not have all 12 features in >=50% of them.)
NO_DROP_LANGS = {"Dogri"}


def load_lang_map(meta_path):
    lang = {}
    with open(meta_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lang[row["filename"]] = row["language"]
    return lang


def lang_key(jsonl_filename):
    return os.path.splitext(os.path.basename(jsonl_filename))[0]


def has_field(rec, field):
    cap = rec.get("caption")
    return isinstance(cap, dict) and field in cap


def main():
    ap = argparse.ArgumentParser(
        description="Per-language set-based retain-probability field dropping")
    ap.add_argument("-i", "--input", required=True, help="input JSONL")
    ap.add_argument("-o", "--output", default=None,
                    help="output JSONL (default: <input>_dropped.jsonl)")
    ap.add_argument("-m", "--metadata", default=DEFAULT_META,
                    help="Rasa metadata.csv for the filename->language lookup")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (reproducible)")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"no such file: {args.input}")
    if not os.path.exists(args.metadata):
        sys.exit(f"no such metadata: {args.metadata}")
    out_path = args.output or (os.path.splitext(args.input)[0] + "_dropped.jsonl")
    if os.path.abspath(out_path) == os.path.abspath(args.input):
        sys.exit("refusing to overwrite the input; choose a different --output")

    lang_of = load_lang_map(args.metadata)

    # Read all lines; bucket records with a known language.
    records = []            # [{line, rec, lang}]
    by_lang = collections.defaultdict(list)
    n_no_caption = n_no_lang = 0
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            entry = {"line": line, "rec": None, "lang": None}
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                records.append(entry)
                continue
            entry["rec"] = rec
            cap = rec.get("caption")
            has_cap = isinstance(cap, dict)
            lang = lang_of.get(lang_key(rec.get("filename", ""))) if rec.get("filename") else None
            entry["lang"] = lang
            if not has_cap:
                n_no_caption += 1
            if lang is None:
                if has_cap:
                    n_no_lang += 1
                records.append(entry)
                continue
            by_lang[lang].append(len(records))
            records.append(entry)

    # lang -> (n, n1, n2, n3) for reporting the set split
    lang_report = {}

    for lang in sorted(by_lang):
        idxs = by_lang[lang][:]
        n = len(idxs)

        # Dogri (NO_DROP_LANGS): kept entirely intact -> all of it is Set 1.
        if lang in NO_DROP_LANGS:
            lang_report[lang] = (n, n, 0, 0)
            continue

        # --- Set 1 (50%, intact): complete samples first ------------------
        complete = [i for i in idxs
                    if all(has_field(records[i]["rec"], f) for f in FEATURES)]
        complete_set = set(complete)
        incomplete = [i for i in idxs if i not in complete_set]
        rng_split = random.Random(f"{args.seed}:{lang}:split")
        rng_split.shuffle(complete)
        rng_split.shuffle(incomplete)

        n1 = (n + 1) // 2                      # ceil(n/2) -> at least half intact
        set1 = complete[:n1]
        if len(set1) < n1:                     # not enough complete -> top up
            set1 += incomplete[:n1 - len(set1)]
        set1_set = set(set1)

        # --- Sets 2 & 3 (25% / 25%): everything else, shuffled, split -----
        rest = [i for i in idxs if i not in set1_set]
        random.Random(f"{args.seed}:{lang}:rest").shuffle(rest)
        remaining = len(rest)
        n2 = min(round(SET_PROBS[2] * n), remaining)
        n3 = remaining - n2
        set2 = rest[:n2]
        set3 = rest[n2:]
        lang_report[lang] = (n, len(set1), len(set2), len(set3))

        # --- drop within Set 2 and Set 3 by per-feature retain probability -
        for grp, members in ((2, set2), (3, set3)):
            probs = RETAIN_PROB[grp]
            for i in members:
                cap = records[i]["rec"].get("caption")
                if not isinstance(cap, dict):
                    continue
                # one independent draw per feature (fixed order) so a sample's
                # decisions are stable regardless of which fields it happens to
                # have; only PRESENT features can actually be dropped.
                rng = random.Random(f"{args.seed}:{lang}:{i}")
                for f in FEATURES:
                    keep = rng.random() < probs[f]
                    if f in cap and not keep:
                        cap.pop(f)

    # ---- write ----
    written = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for entry in records:
            if entry["rec"] is None:
                out.write(entry["line"] + "\n")
            else:
                out.write(json.dumps(entry["rec"], ensure_ascii=False) + "\n")
            written += 1

    # ---- report ----
    total_known = sum(len(v) for v in by_lang.values())
    print(f"input rows:              {len(records)}")
    print(f"samples w/ known lang:   {total_known}")
    print(f"rows without caption:    {n_no_caption}  (counted in totals; can't be dropped from)")
    print(f"rows w/ unknown lang:    {n_no_lang}  (passed through, excluded from totals)")

    print("\nper-language set split (n = Set1 intact + Set2 + Set3):")
    print(f"    {'language':<12}{'n':>5}{'Set1':>7}{'Set2':>7}{'Set3':>7}")
    for lang in sorted(lang_report):
        n, s1, s2, s3 = lang_report[lang]
        tag = "  (intact)" if lang in NO_DROP_LANGS else ""
        print(f"    {lang:<12}{n:>5}{s1:>7}{s2:>7}{s3:>7}{tag}")

    # achieved retain-rate per feature (present after dropping / total known-lang)
    feat_present = {f: 0 for f in FEATURES}
    for v in by_lang.values():
        for i in v:
            cap = records[i]["rec"].get("caption")
            if isinstance(cap, dict):
                for f in FEATURES:
                    if f in cap:
                        feat_present[f] += 1
    print("\nretain-rate per feature (nominal = 0.5*Set1 + 0.25*Set2 + 0.25*Set3):")
    print(f"    {'feature':<12}{'nominal%':>10}{'achieved%':>11}")
    for f in FEATURES:
        nominal = sum(SET_PROBS[s] * RETAIN_PROB[s][f] for s in (1, 2, 3))
        ach = feat_present[f] / total_known if total_known else 0
        print(f"    {f:<12}{100 * nominal:>9.1f}%{100 * ach:>10.1f}%")
    print("  (achieved can trail nominal where the input was already missing a "
          "feature,\n   and Dogri is counted intact.)")

    print(f"\nwrote {written} rows -> {out_path}")


if __name__ == "__main__":
    main()
