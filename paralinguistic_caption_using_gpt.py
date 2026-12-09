#!/usr/bin/env python3
"""Analyze a folder of WAV files directly with gpt-audio-1.5.

Python 3.10+; standard library only (no pip installation).

Linux/macOS:
    export OPENAI_API_KEY="your-api-key"
    python3 analyze_wav_gpt_audio.py /path/to/wavs --output /path/to/captions/paralinguistic_gpt.jsonl
    python3 analyze_wav_gpt_audio.py /path/to/wavs --output /path/to/captions/paralinguistic_gpt.jsonl --recursive

Windows PowerShell:
    $env:OPENAI_API_KEY="your-api-key"
    python analyze_wav_gpt_audio.py "C:/audio" --output "C:/captions/paralinguistic_gpt.jsonl" --recursive

Optional:
    --dry-run                 Check WAV headers/sizes without an API key or calls
    --limit 1                 Process one file for an initial trial
    --overwrite               Regenerate completed captions
    --json-attempts 1          Disable the default single JSON-correction retry
    --max-file-mb 50           Raise the local file-size guard from 20 MiB

With --output /path/to/captions/paralinguistic_gpt.jsonl, all captions are written
to that single UTF-8 JSONL file. Each line is one JSON object with a "file" field
(the input-relative WAV path, e.g. "subfolder/clip.wav") and the 12 caption fields.
Parent folders are created automatically. The default output is
./paralinguistic_gpt.jsonl. A directory path remains supported for the old layout.

Resume checkpoints and logs are stored alongside the JSONL in
paralinguistic_gpt.jsonl.state/. For input subfolder/clip.wav, this contains:
    results/subfolder/clip.wav.json    Exactly the requested 12 string fields
    raw/subfolder/clip.wav.json        API responses, including token usage
    metadata/subfolder/clip.wav.json   Provenance and resume checksums
    run_summary.json                  Per-file outcomes for the latest run

The JSONL is rebuilt atomically from validated, completed checkpoints when a
run finishes or is interrupted with Ctrl+C. Reruns and --overwrite produce one
line per input-relative filename, without duplicates. Previous successful
checkpoints remain included when using --limit or when a later analysis fails.
Use a separate output file for each input folder. If forcibly terminated, rerun
the command to rebuild the JSONL using saved checkpoints. One process per output.

Original audio bytes are sent unchanged, with the caption prompt, to
https://api.openai.com/v1/chat/completions. No transcript, resampling, loudness
normalization, intermediate model, or Astra call is used. Each file normally
requires one API request; validation and transient-error retries can add calls.
Only valid captions are saved to results/. Invalid model output is retained in
raw/ for inspection. API refusals are recorded as failures without a repair retry.

Successful outputs resume when the audio, prompt, and request settings match.
Changed inputs are reprocessed. An overwrite failure leaves any prior successful
output intact; use run_summary.json to identify failures from the current run.
Use one process per output folder. This is a sequential folder processor, not
OpenAI's asynchronous Batch API.

The prompt below preserves the requested 12 fields and captioning rules, with
vocal presentation/delivery used for gender/personality and pronunciation used
for accent. These are audible impressions, not identity or psychological tests.

Use one speaker per clip. Multi-speaker audio is described as uncertain/mixed;
this script does not separate speakers. Files are never silently cut or chunked.
The 20 MiB default is a local memory/request-size guard, NOT an API upload limit.
Actual model duration/context limits still apply. RIFF/WAVE containers are
checked locally; the API validates audio encoding. RF64 requires conversion.

Requires an OpenAI API key with gpt-audio-1.5 access and available API credits.
An ambiguous connection timeout can result in a repeated billable request.
Offline tests use mocked API responses; live model quality is not verified here.

Official references (checked 2026-10-28):
https://developers.openai.com/api/docs/models/gpt-audio-1.5
https://developers.openai.com/api/docs/guides/audio-chat-completions
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any


API_BASE = "https://api.openai.com/v1"
MODEL = "gpt-audio-1.5"
FIELDS = (
    "gender", "pitch", "speed", "volume", "age", "clarity", "fluency",
    "accent", "texture", "emotion", "tone", "personality",
)

CAPTION_PROMPT = """
You are a Paralinguistics Analysis Expert trained to decode human vocal characteristics and speaking styles through
acoustic patterns. Here is the instruction for your task.
### Instructions for Speech Style Caption
**Objective**: Based on the provided speech, generate a JSON-style output that includes concise descriptive phrase of
the following vocal characteristcs. Please reply in English.
---
### Vocal Characteristics
- Gender: Speech characteristics associated with different gender identities, including vocal tract differences and
socialized speech patterns.
- Pitch: The perceived frequency of sound, determining whether a voice sounds high or low. Typically, male voices have a
lower pitch, while female voices tend to have a higher pitch. You can express relative pitch levels based on gender, for
example: "high female pitch", "Low and stable male pitch".
- Speed: How quickly or slowly someone is speaking, which often changes throughout dialogue. If the speaker exhibits
specific rhythm patterns, please indicate.
- Volume: How loudly or softly someone speaks which can fluctuate significantly. Examples range from whispering to
normal conversation volume to shouting.
- Age: An inference of the speaker's age group or life stage (such as child, teenager, young adult, middle-aged, elderly)
based on vocal characteristics. If it is challenging to identify the exact stage, you may simply indicate the general phase.
- Clarity: Whether pronunciation is distinct and precise or mumbled and blurred. Low clarity may involve slurring,
mumbling, or running words together, while high clarity features precise articulation of sounds.
- Fluency: The smoothness and continuity of speech, indicating how naturally words flow without excessive hesitation,
repetition, or filler words (such as "um," "uh," "like," "you know").
- Accent: Distinctive way of pronouncing words that indicates geographical origin, socioeconomic background, or nonnative speaker status. If the accent is sufficiently pronounced, please specify the dialect region as precisely as you can.
Otherwise response with the approximate region such as American English, British English or Mandarin Chinese.
- Texture: The timbral quality of a speaker's voice, including descriptors such as sweet, husky, deep, bright, warm, nasal,
mellow, gravelly, or delicate. These attributes reflect both physiological traits (e.g., vocal fold structure) and stylistic
nuances, enabling differentiation between speakers or analysis of emotional/expressive tendencies.
- Emotion: The feeling expressed while speaking. which can shift during conversation. A person might begin speaking
calmly but become increasingly frustrated, or switch from sadness to laughter within the same utterance.
- Tone: The emotional or attitudinal quality conveyed through vocal inflection, encompassing patterns of pitch variation
that signal nuances like sarcasm, formality, enthusiasm, or detachment.
- Personality: Please infer the speaker's overall personality based on the aforementioned voice characteristics, such as
extroversion/introversion, confidence, assertiveness, or anxiety. Only describe the speaker's prominent and consistent
personality traits evident in the speech.
---
### Output Format
{
"gender": "Gender of the speaker",
"pitch": "Description of the speaker's pitch",
"speed": "Description of the speaker's temporal flow",
"volume": "Description of the speaker's dynamic intensity"
......
}
---
### Final Checklist
- Make sure to note how the vocal characteristics change over time throughout the speech.
- The description should be concise phrase, avoid using single words or long sentences.
- When describing changes in characteristics, you may reference spoken content to indicate the timing of the changes,
but ensure to summarize the key points semantically rather than repeating verbatim.
- When analyzing pitch, speed, and volume, ensure to distinctly differentiate their variations rather than uniformly
labeling them as "moderate". Avoid using the word "moderate".
- Please utilize diverse vocabulary and varied expressions, avoiding confinement to the illustrative examples provided.
""".strip()


class APIError(RuntimeError):
    def __init__(self, message: str, *, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward the API key to a redirected destination.


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_caption(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise ValueError("Caption must contain exactly the 12 requested fields.")
    for key in FIELDS:
        phrase = value[key]
        if not isinstance(phrase, str) or not phrase.strip():
            raise ValueError(f"Caption field {key!r} must be a nonempty string.")
        if len(phrase.split()) < 2:
            raise ValueError(f"Caption field {key!r} must be a phrase, not one word.")
        if re.search(r"\bmoderate\b", phrase, re.IGNORECASE):
            raise ValueError(f"Caption field {key!r} contains the prohibited word.")
    return {key: value[key].strip() for key in FIELDS}


def retry_delay(headers: Any, attempt: int) -> float:
    backoff = min(60.0, 2.0 ** attempt + random.random())
    if headers is None or not headers.get("Retry-After"):
        return backoff
    raw = headers.get("Retry-After")
    try:
        delay = float(raw)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(raw).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return backoff
    return max(backoff, delay) if math.isfinite(delay) else backoff


def post_api(endpoint: str, payload: dict, args: argparse.Namespace) -> dict:
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    key = os.environ["OPENAI_API_KEY"].strip()
    request = urllib.request.Request(
        API_BASE + endpoint, data=body, method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(NoRedirect())
    for attempt in range(args.retries + 1):
        headers = None
        try:
            with opener.open(request, timeout=args.timeout) as response:
                result = json.load(response)
            if not isinstance(result, dict):
                raise APIError("The API returned an unexpected response type.")
            return result
        except urllib.error.HTTPError as exc:
            headers = exc.headers
            try:
                error = json.loads(exc.read()).get("error", {})
                code = str(error.get("code") or "")
                message = str(error.get("message") or exc.reason)
            except (ValueError, AttributeError):
                code, message = "", str(exc.reason)
            message = message.replace(key, "[REDACTED]")[:1200]
            fatal = exc.code in {401, 403, 404} or code in {
                "insufficient_quota", "billing_hard_limit_reached",
            }
            problem = APIError(f"HTTP {exc.code} {code}: {message}", fatal=fatal)
            retryable = exc.code in {408, 409, 429} or 500 <= exc.code < 600
            if fatal or not retryable or attempt == args.retries:
                raise problem from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            problem = APIError(f"Connection/timeout failure: {type(exc).__name__}")
            if attempt == args.retries:
                raise problem from None
        delay = retry_delay(headers, attempt)
        print(f"  Retry {attempt + 1}/{args.retries} in {delay:.1f}s: {problem}",
              file=sys.stderr, flush=True)
        time.sleep(delay)
    raise AssertionError("Unreachable retry state")


class CaptionRefusal(ValueError):
    """Do not retry a model refusal as though it were a formatting error."""


def unique_json_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_caption(text: str) -> dict[str, str]:
    text = text.strip()
    # Accept an otherwise valid JSON object enclosed in one Markdown code fence.
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    return validate_caption(json.loads(text, object_pairs_hook=unique_json_object))


def response_text(response: dict) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("Model returned no choices.")
    choice = choices[0]
    message = choice.get("message") or {}
    if message.get("refusal") or choice.get("finish_reason") == "content_filter":
        raise CaptionRefusal("The model declined this analysis; no new caption was saved.")
    if choice.get("finish_reason") != "stop":
        raise ValueError(
            f"Model response incomplete: {choice.get('finish_reason')}. "
            "For a length limit, raise --max-output-tokens."
        )
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Model returned no text caption.")
    return text


def analyze_audio(data: bytes, raw_path: Path, source: str, cache_key: str,
                  args: argparse.Namespace) -> tuple[dict, dict]:
    messages = [
        {"role": "system", "content": CAPTION_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": "Analyze the entire attached recording and return the 12-field JSON caption."},
            {"type": "input_audio", "input_audio": {
                "data": base64.b64encode(data).decode("ascii"), "format": "wav",
            }},
        ]},
    ]
    responses = []
    for attempt in range(1, args.json_attempts + 1):
        response = post_api("/chat/completions", {
            "model": MODEL,
            "modalities": ["text"],
            "messages": messages,
            "max_completion_tokens": args.max_output_tokens,
            "store": False,
            # gpt-audio-1.5 does not support strict Structured Outputs.
            # Request JSON in the prompt and validate it in Python instead.
        }, args)
        responses.append(response)
        write_json(raw_path, {"source": source, "key": cache_key,
                              "created_at": utc_now(), "responses": responses})
        text = response_text(response)  # Refusals/truncation do not trigger repair.
        try:
            caption = parse_caption(text)
            return caption, {
                "model": response.get("model", MODEL),
                "response_id": response.get("id"),
                "response_attempts": len(responses),
                "usage_by_response": [item.get("usage") for item in responses],
            }
        except ValueError as exc:
            if attempt == args.json_attempts:
                raise ValueError(f"Invalid JSON caption after {attempt} attempt(s): {exc}") from None
            print(f"  Requesting JSON correction ({attempt}/{args.json_attempts - 1}): {exc}",
                  file=sys.stderr, flush=True)
            messages.extend([
                {"role": "assistant", "content": text},
                {"role": "user", "content": (
                    f"The previous caption failed validation: {exc}. "
                    "Correct the output using the same audio and instructions. "
                    "Return all 12 keys as concise nonempty English phrases in one valid JSON object. "
                    "Preserve uncertainty; add no unsupported observations."
                )},
            ])
    raise AssertionError("Unreachable JSON retry state")


def read_wav(path: Path, max_file_mb: float) -> bytes:
    limit = int(max_file_mb * 1024 * 1024)
    if path.stat().st_size > limit:
        raise ValueError(f"File exceeds the local {max_file_mb:g} MiB size guard; "
                         "raise --max-file-mb if supported by your API limits.")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File grew beyond the size guard while being read.")
    # Container check only; the API decoder validates the actual audio encoding.
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Expected a nonempty RIFF/WAVE file; convert this input to WAV.")
    return data


def process_file(path: Path, root: Path, output: Path, args: argparse.Namespace) -> str:
    relative = path.relative_to(root)
    target = relative.parent / (relative.name + ".json")
    final_path = output / "results" / target
    raw_path = output / "raw" / target
    metadata_path = output / "metadata" / target
    data = read_wav(path, args.max_file_mb)
    if args.dry_run:
        return "checked"
    audio_sha256 = hashlib.sha256(data).hexdigest()
    cache_key = digest({"version": 1, "audio_sha256": audio_sha256, "model": MODEL,
                        "prompt": CAPTION_PROMPT, "max_completion_tokens": args.max_output_tokens})
    metadata = read_json(metadata_path)
    if not args.overwrite and isinstance(metadata, dict) and metadata.get("key") == cache_key:
        existing = read_json(final_path)
        try:
            validate_caption(existing)
            if metadata.get("caption_sha256") == digest(existing):
                return "skipped"
        except ValueError:
            pass
    caption, api_metadata = analyze_audio(data, raw_path, relative.as_posix(), cache_key, args)
    # Write metadata last so an interrupted write cannot be mistaken for success.
    write_json(final_path, caption)
    write_json(metadata_path, {
        "key": cache_key, "source": relative.as_posix(),
        "audio_sha256": audio_sha256, "caption_sha256": digest(caption),
        "created_at": utc_now(), **api_metadata,
    })
    return "completed"


def export_jsonl(checkpoints: Path, destination: Path) -> tuple[int, list[dict]]:
    """Atomically publish one row per successful checkpoint, without appending."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    results = checkpoints / "results"
    count = 0
    omitted = []
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for path in sorted(results.rglob("*.json")):
                relative = path.relative_to(results)
                source = relative.as_posix()[:-len(".json")]
                try:
                    caption = validate_caption(read_json(path))
                    metadata = read_json(checkpoints / "metadata" / relative)
                    if (not isinstance(metadata, dict)
                            or metadata.get("caption_sha256") != digest(caption)):
                        raise ValueError("Incomplete or modified checkpoint; rerun this file.")
                except ValueError as exc:
                    omitted.append({"file": source, "error": str(exc)})
                    continue
                record = {"file": source, **caption}
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count, omitted


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send each WAV directly to gpt-audio-1.5 and save a 12-field JSON caption.",
        epilog="Python 3.10+; no pip packages. OPENAI_API_KEY and model access are required.",
    )
    parser.add_argument("input_folder", type=Path, help="Folder containing .wav/.WAV files")
    parser.add_argument("--output", type=Path, default=Path("paralinguistic_gpt.jsonl"),
                        help="Destination .jsonl file (default: paralinguistic_gpt.jsonl), or a directory for individual JSON files")
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate completed captions")
    parser.add_argument("--dry-run", action="store_true", help="Check file headers/sizes; no API calls or output writes")
    parser.add_argument("--limit", type=int, help="Process only the first N sorted WAV files")
    parser.add_argument("--json-attempts", type=int, default=2,
                        help="Attempts for JSON/field validation (default: 2; each may incur API usage)")
    parser.add_argument("--max-file-mb", type=float, default=20.0,
                        help="Local WAV size guard in MiB, not an API limit (default: 20)")
    parser.add_argument("--retries", type=int, default=4, help="Transient-error retries per request (default: 4)")
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="Per-request socket timeout in seconds (default: 600)")
    parser.add_argument("--max-output-tokens", type=int, default=2048,
                        help="Maximum text output tokens (default: 2048)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.retries < 0 or args.retries > 10:
        parser.error("--retries must be between 0 and 10")
    if (not math.isfinite(args.max_file_mb) or args.max_file_mb <= 0
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--max-file-mb and --timeout must be positive finite numbers")
    if not 512 <= args.max_output_tokens <= 16384:
        parser.error("--max-output-tokens must be between 512 and 16384")
    if not 1 <= args.json_attempts <= 3:
        parser.error("--json-attempts must be between 1 and 3")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    root = args.input_folder.expanduser().resolve()
    requested_output = args.output.expanduser().resolve()
    jsonl_output = requested_output if requested_output.suffix.lower() == ".jsonl" else None
    output = (jsonl_output.with_name(jsonl_output.name + ".state")
              if jsonl_output is not None else requested_output)
    if jsonl_output is not None and jsonl_output.is_dir():
        parser.error(f"JSONL output is an existing directory: {jsonl_output}. "
                     "Choose a file path or move that directory first.")
    if not root.is_dir():
        parser.error(f"Input folder does not exist: {root}")
    candidates = root.rglob("*") if args.recursive else root.iterdir()
    files = sorted((p for p in candidates if p.is_file() and p.suffix.lower() == ".wav"),
                   key=lambda p: p.relative_to(root).as_posix())
    if args.limit is not None:
        files = files[:args.limit]
    if not files:
        parser.error("No WAV files found. Use --recursive to include subfolders.")
    if not args.dry_run and not os.environ.get("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY in your environment before running.")
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(files)} WAV file(s).", flush=True)
    if not args.dry_run:
        print(f"Model: {MODEL} | original WAV input -> JSON caption", flush=True)
    summary = {"started_at": utc_now(), "input_folder": str(root),
               "output_folder": str(output),
               "jsonl_output": str(jsonl_output) if jsonl_output is not None else None,
               "dry_run": args.dry_run,
               "selected": len(files), "completed": 0, "skipped": 0,
               "checked": 0, "failed": 0, "unprocessed": 0, "files": []}
    interrupted = False
    for index, path in enumerate(files, 1):
        source = path.relative_to(root).as_posix()
        print(f"[{index}/{len(files)}] {source}", flush=True)
        try:
            status = process_file(path, root, output, args)
            summary[status] += 1
            summary["files"].append({"source": source, "status": status})
            print(f"  {status}", flush=True)
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted. Completed files are saved for the next run.", file=sys.stderr)
            break
        except (APIError, OSError, ValueError, KeyError, TypeError) as exc:
            summary["failed"] += 1
            summary["files"].append({"source": source, "status": "failed", "error": str(exc)})
            print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
            if isinstance(exc, APIError) and exc.fatal:
                print("Stopping: resolve account access, model access, or quota before rerunning.",
                      file=sys.stderr, flush=True)
                break
    summary["unprocessed"] = len(files) - len(summary["files"])
    summary["finished_at"] = utc_now()
    if not args.dry_run:
        if jsonl_output is not None:
            try:
                count, omitted = export_jsonl(output, jsonl_output)
                summary["jsonl_records"] = count
                summary["jsonl_omitted"] = omitted
                for item in omitted:
                    print(f"  JSONL omitted {item['file']}: {item['error']}", file=sys.stderr)
            except OSError as exc:
                summary["jsonl_export_error"] = str(exc)
                print(f"JSONL export failed: {exc}", file=sys.stderr)
        write_json(output / "run_summary.json", summary)
    print("Done: " + ", ".join(f"{key}={summary[key]}" for key in
                              ("completed", "skipped", "checked", "failed", "unprocessed")), flush=True)
    if not args.dry_run:
        if jsonl_output is not None:
            if not summary.get("jsonl_export_error"):
                print(f"JSONL: {jsonl_output} ({summary.get('jsonl_records', 0)} records)")
        else:
            print(f"Results: {output / 'results'}")
        print(f"Run summary: {output / 'run_summary.json'}")
    has_errors = (summary["failed"] or summary["unprocessed"]
                  or summary.get("jsonl_omitted") or summary.get("jsonl_export_error"))
    return 130 if interrupted else (1 if has_errors else 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OSError as exc:
        print(f"Filesystem error: {exc}", file=sys.stderr)
        raise SystemExit(1)
