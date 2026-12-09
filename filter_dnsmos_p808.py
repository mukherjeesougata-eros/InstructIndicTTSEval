#!/usr/bin/env python3
"""Filter WAV files using Microsoft's DNSMOS P.808 model.

The scoring procedure follows microsoft/DNS-Challenge/DNSMOS/dnsmos_local.py:
audio is downmixed to mono, resampled to 16 kHz, loop-padded to 9.01 seconds,
evaluated in one-second hops using model_v8.onnx, and averaged per file.

Files with P808_MOS greater than or equal to the threshold are copied to the
destination. Source files are never modified or deleted. A CSV report is
written to the destination directory.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import shutil
import sys


SAMPLING_RATE = 16_000
INPUT_LENGTH_SECONDS = 9.01

CSV_FIELDS = [
    "filename",
    "len_in_sec",
    "source_sr",
    "scoring_sr",
    "num_hops",
    "P808_MOS",
    "keep",
    "status",
    "destination",
    "error",
]


class P808Scorer:
    """Compute file-level DNSMOS P.808 using Microsoft's model_v8.onnx."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def audio_melspec(
        audio,
        *,
        n_mels: int = 120,
        frame_size: int = 320,
        hop_length: int = 160,
        sampling_rate: int = SAMPLING_RATE,
    ):
        import librosa
        import numpy as np

        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sampling_rate,
            n_fft=frame_size + 1,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        mel_spec = (librosa.power_to_db(mel_spec, ref=np.max) + 40.0) / 40.0
        return mel_spec.T

    def score_file(self, audio_path: Path) -> dict[str, float | int]:
        import librosa
        import numpy as np
        import soundfile as sf

        # always_2d makes mono/stereo handling deterministic. Averaging channels
        # avoids passing a two-dimensional waveform into the mel computation.
        audio_2d, source_sr = sf.read(
            str(audio_path),
            dtype="float32",
            always_2d=True,
        )
        if audio_2d.shape[0] == 0:
            raise ValueError("Empty audio")
        if not np.isfinite(audio_2d).all():
            raise ValueError("Audio contains NaN or infinite samples")

        source_length_seconds = audio_2d.shape[0] / float(source_sr)
        audio = audio_2d.mean(axis=1, dtype=np.float32)

        if source_sr != SAMPLING_RATE:
            audio = librosa.resample(
                audio,
                orig_sr=source_sr,
                target_sr=SAMPLING_RATE,
            ).astype(np.float32, copy=False)

        required_samples = int(INPUT_LENGTH_SECONDS * SAMPLING_RATE)
        if len(audio) < required_samples:
            repeats = math.ceil(required_samples / len(audio))
            audio = np.tile(audio, repeats)

        num_hops = int(
            math.floor(len(audio) / SAMPLING_RATE) - INPUT_LENGTH_SECONDS
        ) + 1
        if num_hops < 1:
            num_hops = 1

        hop_samples = SAMPLING_RATE
        p808_scores: list[float] = []

        for index in range(num_hops):
            start = index * hop_samples
            stop = int((index + INPUT_LENGTH_SECONDS) * hop_samples)
            segment = audio[start:stop]

            if len(segment) < required_samples:
                continue

            # The official implementation removes the final 160 samples before
            # creating the 120-bin mel-spectrogram expected by model_v8.onnx.
            model_features = self.audio_melspec(segment[:-160]).astype(
                "float32",
                copy=False,
            )[None, :, :]
            model_input = {self.input_name: model_features}
            model_output = self.session.run(None, model_input)[0]
            score = float(np.asarray(model_output).reshape(-1)[0])

            if not math.isfinite(score):
                raise ValueError("Model returned a non-finite P.808 score")
            p808_scores.append(score)

        if not p808_scores:
            raise RuntimeError("No valid 9.01-second scoring windows were produced")

        return {
            "len_in_sec": source_length_seconds,
            "source_sr": int(source_sr),
            "scoring_sr": SAMPLING_RATE,
            "num_hops": len(p808_scores),
            "P808_MOS": float(np.mean(p808_scores)),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute DNSMOS P.808 for WAV files and copy files meeting the "
            "threshold to a destination directory."
        )
    )
    parser.add_argument("-i", "--input-dir", type=Path, required=True)
    parser.add_argument(
        "-m",
        "--p808-model",
        type=Path,
        required=True,
        help="Path to Microsoft's DNSMOS/DNSMOS/model_v8.onnx",
    )
    parser.add_argument("-o", "--out-dir", type=Path, required=True)
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.8,
        help="Keep files with P808_MOS >= this value (default: 2.8)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="CSV report path (default: OUT_DIR/dnsmos_p808_scores.csv)",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Search input subdirectories recursively",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    model_path = args.p808_model.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    report_path = (
        args.csv.expanduser().resolve()
        if args.csv
        else out_dir / "dnsmos_p808_scores.csv"
    )

    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    if not model_path.is_file():
        raise SystemExit(f"P.808 model not found: {model_path}")
    if not math.isfinite(args.threshold):
        raise SystemExit("--threshold must be a finite number")
    if out_dir == input_dir:
        raise SystemExit("--out-dir must differ from --input-dir")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise SystemExit("--out-dir must be new or empty")
    if report_path.suffix.lower() != ".csv":
        raise SystemExit("--csv must use the .csv extension")
    if report_path.exists():
        raise SystemExit(f"CSV already exists: {report_path}")

    candidates = input_dir.rglob("*") if args.recursive else input_dir.iterdir()
    wav_files = sorted(
        path
        for path in candidates
        if path.is_file()
        and path.suffix.lower() == ".wav"
        and out_dir not in path.parents
    )
    if not wav_files:
        suffix = "; add -r if WAV files are inside subdirectories" if not args.recursive else ""
        raise SystemExit(f"No WAV files found in {input_dir}{suffix}")

    try:
        from tqdm import tqdm

        scorer = P808Scorer(model_path)
    except Exception as exc:
        raise SystemExit(f"Could not initialize DNSMOS P.808 scorer: {exc}") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    rejected = 0
    failed = 0

    with report_path.open("x", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for audio_path in tqdm(wav_files, desc="DNSMOS P.808", unit="file"):
            row = {
                "filename": str(audio_path),
                "keep": False,
                "status": "error",
                "destination": "",
                "error": "",
            }

            try:
                score_data = scorer.score_file(audio_path)
                row.update(score_data)

                if float(row["P808_MOS"]) >= args.threshold:
                    destination = out_dir / audio_path.relative_to(input_dir)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        raise FileExistsError(
                            f"Destination already exists: {destination}"
                        )
                    shutil.copy2(audio_path, destination)
                    row.update(
                        keep=True,
                        status="kept",
                        destination=str(destination),
                    )
                    kept += 1
                else:
                    row["status"] = "rejected"
                    rejected += 1
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                failed += 1
                tqdm.write(f"ERROR: {audio_path}: {row['error']}")

            writer.writerow(row)
            report_file.flush()

    print(
        f"Total: {len(wav_files)} | Kept (P808_MOS >= {args.threshold}): "
        f"{kept} | Rejected: {rejected} | Errors: {failed}"
    )
    print(f"Accepted audio: {out_dir}")
    print(f"Scores: {report_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
