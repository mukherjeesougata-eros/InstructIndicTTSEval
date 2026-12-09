#!/usr/bin/env python3
"""
Filter a folder of .wav files by duration: keep clips LONGER than --min-duration
(default 3.0 s). Strictly greater than, so a clip of exactly 3.000 s is dropped;
pass --inclusive to keep it.

Durations come from the WAV header (frames / sample-rate), so nothing is decoded
and the scan stays fast even on tens of thousands of files. Uses only the stdlib
`wave` module, falling back to soundfile for non-PCM wavs when it is installed --
so this runs under any python on this box, no env needed.

Examples:
  # just report
  python filter_by_duration.py -i /path/to/wavs

  # report + write a csv + symlink the keepers into another folder
  python filter_by_duration.py -i /path/to/wavs --min-duration 3.0 \
      --csv durations.csv --action symlink --out-dir /path/to/kept
"""
import argparse
import concurrent.futures
import csv
import os
import shutil
import sys
import wave

try:  # optional: only needed for non-PCM / unusual wav encodings
    import soundfile as sf
except ImportError:
    sf = None


def wav_duration(path):
    """Seconds, read from the header only. Raises on unreadable files."""
    try:
        with wave.open(path, "rb") as w:
            frames, rate = w.getnframes(), w.getframerate()
            if rate <= 0:
                raise wave.Error(f"bad sample rate {rate}")
            return frames / rate, rate, w.getnchannels()
    except (wave.Error, EOFError):
        if sf is None:
            raise
        info = sf.info(path)          # handles float/extensible/etc.
        return info.duration, info.samplerate, info.channels


def find_wavs(root, recursive):
    if not recursive:
        return sorted(os.path.join(root, f) for f in os.listdir(root)
                      if f.lower().endswith(".wav"))
    out = []
    for dirpath, _, files in os.walk(root):
        out.extend(os.path.join(dirpath, f) for f in files if f.lower().endswith(".wav"))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(
        description="Keep .wav files longer than a duration threshold")
    ap.add_argument("-i", "--input-dir", required=True)
    ap.add_argument("-d", "--min-duration", type=float, default=3.0,
                    help="seconds; keep clips longer than this (default: 3.0)")
    ap.add_argument("--max-duration", type=float, default=None,
                    help="optional upper bound, seconds (keeps clips shorter than this)")
    ap.add_argument("--inclusive", action="store_true",
                    help="use >= / <= instead of > / < at the bounds")
    ap.add_argument("-o", "--csv", default=None,
                    help="write filename,duration,sr,channels,keep for every file")
    ap.add_argument("--action", choices=["none", "copy", "move", "symlink"], default="none")
    ap.add_argument("--out-dir", default=None, help="destination for --action")
    ap.add_argument("-j", "--jobs", type=int, default=min(32, (os.cpu_count() or 4) * 4))
    ap.add_argument("-r", "--recursive", action="store_true")
    args = ap.parse_args()

    if args.action != "none" and not args.out_dir:
        ap.error("--action requires --out-dir")

    clips = find_wavs(args.input_dir, args.recursive)
    if not clips:
        sys.exit(f"no .wav files under {args.input_dir}")
    print(f"scanning {len(clips)} files")

    rows, failed = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for path, res in zip(clips, ex.map(_safe, clips)):
            if isinstance(res, Exception):
                failed.append((path, repr(res)))
            else:
                dur, sr, ch = res
                rows.append({"filename": path, "duration": dur,
                             "sr": sr, "channels": ch})

    if not rows:
        sys.exit(f"could not read any file; first error: {failed[0]}")

    lo_ok = (lambda d: d >= args.min_duration) if args.inclusive else (lambda d: d > args.min_duration)
    if args.max_duration is None:
        hi_ok = lambda d: True
    else:
        hi_ok = (lambda d: d <= args.max_duration) if args.inclusive else (lambda d: d < args.max_duration)

    for r in rows:
        r["keep"] = lo_ok(r["duration"]) and hi_ok(r["duration"])
    kept = [r for r in rows if r["keep"]]

    if args.csv:
        csv_dir = os.path.dirname(args.csv)
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)   # CSV may live in a not-yet-created dir
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["filename", "duration", "sr", "channels", "keep"])
            w.writeheader()
            w.writerows(rows)
        print(f"durations -> {args.csv}")

    durs = sorted(r["duration"] for r in rows)
    kept_h = sum(r["duration"] for r in kept) / 3600
    total_h = sum(durs) / 3600
    bound = f"> {args.min_duration}s" if not args.inclusive else f">= {args.min_duration}s"
    if args.max_duration is not None:
        bound += f" and {'<=' if args.inclusive else '<'} {args.max_duration}s"
    print(f"\nkept {len(kept)}/{len(rows)} ({100 * len(kept) / len(rows):.1f}%)  [{bound}]")
    print(f"audio: {kept_h:.2f} h kept of {total_h:.2f} h total")
    print(f"duration  min {durs[0]:.3f}  p50 {durs[len(durs) // 2]:.3f}  "
          f"max {durs[-1]:.3f}  mean {sum(durs) / len(durs):.3f}")
    if failed:
        print(f"\n{len(failed)} file(s) unreadable, e.g. {failed[0]}")

    if args.action != "none":
        os.makedirs(args.out_dir, exist_ok=True)
        done, errors = 0, []
        for r in kept:
            src = r["filename"]
            rel = os.path.relpath(src, args.input_dir) if args.recursive else os.path.basename(src)
            dst = os.path.join(args.out_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                if args.action == "copy":
                    place(src, dst)
                elif args.action == "move":
                    try:
                        os.replace(src, dst)        # same filesystem: instant
                    except OSError:
                        place(src, dst)             # across mounts: copy then drop source
                        os.remove(src)
                elif not os.path.lexists(dst):
                    os.symlink(os.path.abspath(src), dst)
                done += 1
            except Exception as exc:
                errors.append((src, repr(exc)))
            if done and done % 5000 == 0:
                print(f"  {args.action}: {done}/{len(kept)}", flush=True)
        print(f"{args.action}: {done}/{len(kept)} files -> {args.out_dir}")
        if errors:
            print(f"  {len(errors)} failed, e.g. {errors[0]}")


def place(src, dst):
    """Copy bytes, then try to carry metadata over.

    shutil.copy/copy2 chmod the destination afterwards, which gcsfuse rejects
    with EPERM *after* the data is already written -- so the copy looks like a
    failure when it actually succeeded. copyfile moves only the bytes, and the
    metadata step is best-effort.
    """
    shutil.copyfile(src, dst)
    try:
        shutil.copystat(src, dst)
    except OSError:
        pass          # gcsfuse and similar mounts have no chmod/utime


def _safe(path):
    try:
        return wav_duration(path)
    except Exception as exc:  # returned, not raised, so one bad file can't kill the scan
        return exc


if __name__ == "__main__":
    main()
