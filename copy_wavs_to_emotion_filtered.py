#!/usr/bin/env python3
"""
Copy the .wav files listed in paralinguistic_feature_dropped.jsonl from
Duration_filtered_audio/ into a new Emotion_filtered_audio/ directory.

For each row, the basename (the part after the last '/') of the `filename`
column is taken; that file is copied from SOURCE to DEST.

  source: /workspace/Sougata/InstructIndicTTSEval/Duration_filtered_audio/<name>.wav
  dest:   /workspace/Sougata/InstructIndicTTSEval/Emotion_filtered_audio/<name>.wav

Uses shutil.copyfile (not copy2): /workspace is a gcsfuse mount that rejects the
chmod copy2 does, so copyfile is the safe way to duplicate there.

Example:
  python copy_wavs_to_emotion_filtered.py
  python copy_wavs_to_emotion_filtered.py --overwrite
"""
import argparse
import json
import os
import shutil
import sys

DEFAULT_JSONL = "/workspace/Sougata/InstructIndicTTSEval/paralinguistic_feature_dropped.jsonl"
DEFAULT_SRC = "/workspace/Sougata/InstructIndicTTSEval/Duration_filtered_audio"
DEFAULT_DST = "/workspace/Sougata/InstructIndicTTSEval/Emotion_filtered_audio"


def main():
    ap = argparse.ArgumentParser(
        description="Copy wavs named in a JSONL from Duration_filtered_audio to Emotion_filtered_audio")
    ap.add_argument("-j", "--jsonl", default=DEFAULT_JSONL,
                    help="JSONL whose `filename` column lists the wavs")
    ap.add_argument("-s", "--source", default=DEFAULT_SRC, help="source wav directory")
    ap.add_argument("-d", "--dest", default=DEFAULT_DST, help="destination directory (created)")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-copy even if the destination file already exists")
    args = ap.parse_args()

    if not os.path.exists(args.jsonl):
        sys.exit(f"no such JSONL: {args.jsonl}")
    if not os.path.isdir(args.source):
        sys.exit(f"no such source dir: {args.source}")

    # collect unique basenames (after the last '/') from the filename column
    names = []
    seen = set()
    with open(args.jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fn = rec.get("filename")
            if not fn:
                continue
            base = fn.rsplit("/", 1)[-1]        # part after the last '/'
            if base not in seen:
                seen.add(base)
                names.append(base)

    if not names:
        sys.exit("no filenames found in the JSONL")
    os.makedirs(args.dest, exist_ok=True)
    print(f"{len(names)} unique filenames | source={args.source} | dest={args.dest}")

    copied = skipped_exist = missing = failed = 0
    missing_list, failed_list = [], []
    for i, base in enumerate(names, 1):
        src = os.path.join(args.source, base)
        dst = os.path.join(args.dest, base)
        if not os.path.isfile(src):
            missing += 1
            if len(missing_list) < 10:
                missing_list.append(base)
            continue
        if os.path.exists(dst) and not args.overwrite:
            skipped_exist += 1
            continue
        try:
            shutil.copyfile(src, dst)           # gcsfuse-safe (no chmod)
            copied += 1
        except Exception as exc:
            failed += 1
            if len(failed_list) < 10:
                failed_list.append((base, repr(exc)))
        if i % 2000 == 0 or i == len(names):
            print(f"  {i}/{len(names)}  copied={copied} skipped={skipped_exist} "
                  f"missing={missing} failed={failed}", flush=True)

    print(f"\ndone -> {args.dest}")
    print(f"  copied:            {copied}")
    print(f"  skipped (existed): {skipped_exist}")
    print(f"  missing in source: {missing}")
    print(f"  failed:            {failed}")
    if missing_list:
        print(f"  e.g. missing: {missing_list}")
    if failed_list:
        print(f"  e.g. failed: {failed_list[0]}")


if __name__ == "__main__":
    main()
