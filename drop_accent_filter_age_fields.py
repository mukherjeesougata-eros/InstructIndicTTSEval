#!/usr/bin/env python3
"""
Drop accent-mentioning fields from paralinguistic caption records.

For each row in a paralinguistic JSONL (as produced by
paralinguistic_caption_stepaudio2.py), look at the `caption` dict and remove any
of these fields whose VALUE mentions the accent of the speaker:

    gender, pitch, speed, volume, age, clarity, fluency, texture,
    emotion, tone, personality

e.g. clarity = "High, with some natural regional accent"  ->  field removed.

A standalone "accent" key, if any record has one, is always dropped too.
Only the offending field is removed; the rest of the row is kept verbatim.

Example:
  python drop_accent_fields.py -i paralinguistic.jsonl -o paralinguistic_noaccent.jsonl
  python drop_accent_fields.py -i paralinguistic.jsonl --dry-run      # just report
"""
import argparse
import collections
import json
import os
import re
import sys

TARGET_FIELDS = ["gender", "pitch", "speed", "volume", "age", "clarity",
                 "fluency", "texture", "emotion", "tone", "personality"]

# Whole-word accent / accents / accented (case-insensitive). Deliberately does
# NOT match "accentuate/accentuated", which can legitimately describe pitch.
ACCENT_RE = re.compile(r"\baccent(?:s|ed)?\b", re.IGNORECASE)


def mentions_accent(value):
    return isinstance(value, str) and ACCENT_RE.search(value) is not None


def main():
    ap = argparse.ArgumentParser(
        description="Drop accent-mentioning fields from paralinguistic captions")
    ap.add_argument("-i", "--input", required=True, help="input JSONL")
    ap.add_argument("-o", "--output", default=None,
                    help="output JSONL (default: <input>_noaccent.jsonl)")
    ap.add_argument("--fields", nargs="+", default=TARGET_FIELDS,
                    help="fields to inspect (default: the 11 non-accent characteristics)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be dropped, write nothing")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"no such file: {args.input}")
    out_path = args.output or (os.path.splitext(args.input)[0] + "_noaccent.jsonl")
    if not args.dry_run and os.path.abspath(out_path) == os.path.abspath(args.input):
        sys.exit("refusing to overwrite the input; choose a different --output")

    target = [f.lower() for f in args.fields]
    dropped = collections.Counter()
    rows = kept_lines = affected = no_caption = bad = 0

    out = None if args.dry_run else open(out_path, "w", encoding="utf-8")
    try:
        with open(args.input, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    if out:            # pass malformed lines through untouched
                        out.write(line + "\n")
                    continue

                cap = rec.get("caption")
                if isinstance(cap, dict):
                    row_hit = False
                    # explicit accent key always goes
                    for k in [k for k in cap if k.lower() == "accent"]:
                        cap.pop(k); dropped["accent"] += 1; row_hit = True
                    # named fields whose value mentions accent
                    for k in [k for k in cap if k.lower() in target and mentions_accent(cap[k])]:
                        cap.pop(k); dropped[k.lower()] += 1; row_hit = True
                    if row_hit:
                        affected += 1
                else:
                    no_caption += 1

                if out:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept_lines += 1
    finally:
        if out:
            out.close()

    print(f"rows read:            {rows}")
    print(f"rows with a drop:     {affected}")
    print(f"rows without caption: {no_caption}")
    if bad:
        print(f"unparseable lines:    {bad} (passed through unchanged)")
    print(f"fields dropped:       {sum(dropped.values())}")
    for k, c in dropped.most_common():
        print(f"    {k:<14} {c}")
    if args.dry_run:
        print("\n(dry run -- nothing written)")
    else:
        print(f"\nwrote {kept_lines} rows -> {out_path}")


if __name__ == "__main__":
    main()
