#!/usr/bin/env python3
"""
Filter .wav files by dimensional emotion (arousal / dominance / valence) using
audeering's wav2vec2 model from https://github.com/audeering/w2v2-how-to

Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
Outputs three values in roughly [0, 1], in this order: AROUSAL, DOMINANCE, VALENCE.
The RegressionHead / EmotionModel classes below are the reference implementation
from the model card, unchanged.

Default keeps files with arousal >= 0.8 AND dominance >= 0.8.

NOTE ON LICENCE: the model is CC BY-NC-SA 4.0 -- non-commercial use only.
Commercial use needs a devAIce licence from audEERING.

Example:
  /devwork/MiniConda/miniconda3/envs/stepaudio2/bin/python filter_by_emotion.py \
      -i /path/to/wavs --arousal-min 0.8 --dominance-min 0.8 \
      --csv emotion.csv --action copy --out-dir /path/to/kept
"""
import argparse
import csv
import os
import shutil
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
SAMPLING_RATE = 16000
FIELDS = ["filename", "duration", "source_sr", "arousal", "dominance", "valence", "keep"]


class RegressionHead(nn.Module):
    r"""Classification head."""

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class EmotionModel(Wav2Vec2PreTrainedModel):
    r"""Speech emotion classifier."""

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        # The audeering reference calls init_weights(), which transformers 5.x
        # removed -- a model that skips post_init() there loads half-initialised
        # and dies on `all_tied_weights_keys`. post_init() exists in 4.x too, so
        # this one call is correct on both; outputs are bit-identical either way.
        if hasattr(self, "post_init"):
            self.post_init()
        else:
            self.init_weights()

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits = self.classifier(hidden_states)
        return hidden_states, logits


def load_audio(path):
    """Mono float32 at 16 kHz, plus the true source duration and rate."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    duration = len(audio) / sr
    if sr != SAMPLING_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLING_RATE)
    return audio, duration, sr


@torch.no_grad()
def predict(model, processor, audio, device, dtype, window_s):
    """Returns (arousal, dominance, valence).

    Long files are cut into windows and averaged -- a single forward pass over
    many minutes of audio blows up attention memory, and the model was trained
    on utterance-length input anyway.
    """
    win = int(window_s * SAMPLING_RATE)
    chunks = [audio] if len(audio) <= win else [
        audio[i:i + win] for i in range(0, len(audio), win)
    ]
    chunks = [c for c in chunks if len(c) >= SAMPLING_RATE // 10]  # drop <100 ms tails
    if not chunks:
        chunks = [audio]
    out = []
    for c in chunks:
        y = processor(c, sampling_rate=SAMPLING_RATE)["input_values"][0]
        y = torch.from_numpy(y.reshape(1, -1)).to(device=device, dtype=dtype)
        logits = model(y)[1]
        out.append(logits.float().cpu().numpy()[0])
    return np.mean(out, axis=0)


def find_wavs(root, recursive):
    if not recursive:
        return sorted(os.path.join(root, f) for f in os.listdir(root)
                      if f.lower().endswith(".wav"))
    out = []
    for dirpath, _, files in os.walk(root):
        out.extend(os.path.join(dirpath, f) for f in files if f.lower().endswith(".wav"))
    return sorted(out)


def place(src, dst):
    """Copy bytes, then best-effort metadata (gcsfuse rejects chmod with EPERM)."""
    shutil.copyfile(src, dst)
    try:
        shutil.copystat(src, dst)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser(
        description="Filter wavs by arousal / dominance / valence (audeering w2v2)")
    ap.add_argument("-i", "--input-dir", required=True)
    ap.add_argument("--arousal-min", type=float, default=0.8)
    ap.add_argument("--dominance-min", type=float, default=0.8)
    ap.add_argument("--valence-min", type=float, default=None,
                    help="optional third constraint; off by default")
    ap.add_argument("--mode", choices=["and", "or"], default="and",
                    help="combine the dimension thresholds (default: and)")
    ap.add_argument("-o", "--csv", default=None, help="write scores for every file")
    ap.add_argument("--action", choices=["none", "copy", "move", "symlink"], default="none")
    ap.add_argument("--out-dir", default=None, help="destination for --action")
    ap.add_argument("-r", "--recursive", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16", action="store_true", help="half precision on GPU")
    ap.add_argument("--window", type=float, default=20.0,
                    help="seconds per forward pass for long files (default 20)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files")
    args = ap.parse_args()

    if args.action != "none" and not args.out_dir:
        ap.error("--action requires --out-dir")

    clips = find_wavs(args.input_dir, args.recursive)
    if not clips:
        sys.exit(f"no .wav files under {args.input_dir}")
    if args.limit:
        clips = clips[:args.limit]

    device = torch.device(args.device)
    dtype = torch.float16 if (args.fp16 and device.type == "cuda") else torch.float32
    print(f"loading {MODEL_NAME} on {device} ({dtype})")
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    model = EmotionModel.from_pretrained(MODEL_NAME).to(device=device, dtype=dtype).eval()

    print(f"scoring {len(clips)} files")
    rows, failed = [], []
    for n, path in enumerate(clips, 1):
        try:
            audio, duration, sr = load_audio(path)
            a, d, v = predict(model, processor, audio, device, dtype, args.window)
            rows.append({"filename": path, "duration": round(duration, 3), "source_sr": sr,
                         "arousal": float(a), "dominance": float(d), "valence": float(v)})
        except Exception as exc:
            failed.append((path, repr(exc)))
        if n % 500 == 0:
            print(f"  {n}/{len(clips)}", flush=True)

    if not rows:
        sys.exit(f"every file failed; first error: {failed[0]}")

    def passes(r):
        checks = [r["arousal"] >= args.arousal_min, r["dominance"] >= args.dominance_min]
        if args.valence_min is not None:
            checks.append(r["valence"] >= args.valence_min)
        return all(checks) if args.mode == "and" else any(checks)

    for r in rows:
        r["keep"] = passes(r)
    kept = [r for r in rows if r["keep"]]

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"scores -> {args.csv}")

    rule = (f"arousal >= {args.arousal_min} {args.mode} "
            f"dominance >= {args.dominance_min}")
    if args.valence_min is not None:
        rule += f" {args.mode} valence >= {args.valence_min}"
    print(f"\nkept {len(kept)}/{len(rows)} ({100 * len(kept) / len(rows):.1f}%)  [{rule}]")
    print(f"{'dim':<12}{'min':>8}{'p25':>8}{'p50':>8}{'p75':>8}{'p90':>8}{'max':>8}{'mean':>8}")
    for dim in ("arousal", "dominance", "valence"):
        x = np.array([r[dim] for r in rows])
        print(f"{dim:<12}" + "".join(f"{q:>8.3f}" for q in
              (x.min(), *np.percentile(x, [25, 50, 75, 90]), x.max(), x.mean())))
    if failed:
        print(f"\n{len(failed)} file(s) failed, e.g. {failed[0]}")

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
                        os.replace(src, dst)
                    except OSError:
                        place(src, dst)
                        os.remove(src)
                elif not os.path.lexists(dst):
                    os.symlink(os.path.abspath(src), dst)
                done += 1
            except Exception as exc:
                errors.append((src, repr(exc)))
        print(f"{args.action}: {done}/{len(kept)} files -> {args.out_dir}")
        if errors:
            print(f"  {len(errors)} failed, e.g. {errors[0]}")


if __name__ == "__main__":
    main()
