#!/usr/bin/env python3
"""
Run Step-Audio-2-mini paralinguistic analysis over every .wav in a folder.

Follows the paralinguistic_test() pattern in Step-Audio2/examples.py, but asks
for a TEXT reply (JSON caption) instead of a spoken one -- so the assistant turn
is opened with content=None (no <tts_start>) and we keep the returned `text`.

Output is written incrementally to a JSONL file (one record per audio), so a
long run can be interrupted and resumed without rescoring finished files.

Run with the stepaudio2 env (has torch/torchaudio + the model deps):
  CUDA_VISIBLE_DEVICES=1 /devwork/MiniConda/miniconda3/envs/stepaudio2/bin/python \
      paralinguistic_caption_stepaudio2.py \
      -i /workspace/Sougata/InstructIndicTTSEval/Emotion_filtered_audio \
      -o paralinguistic.jsonl
"""
import argparse
import json
import os
import sys
import traceback

STEP_AUDIO2_DIR = "/devwork/Sougata/audio_description/Step-Audio2"
DEFAULT_MODEL = os.path.join(STEP_AUDIO2_DIR, "Step-Audio-2-mini")

PROMPT = """You are a Paralinguistics Analysis Expert trained to decode human vocal characteristics and speaking styles through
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
-Do not mention anything about the accent of the speaker anywhere in the description of any of the vocal characteristics."""


def find_wavs(root, recursive):
    if not recursive:
        return sorted(os.path.join(root, f) for f in os.listdir(root)
                      if f.lower().endswith(".wav"))
    out = []
    for dirpath, _, files in os.walk(root):
        out.extend(os.path.join(dirpath, f) for f in files if f.lower().endswith(".wav"))
    return sorted(out)


def parse_json(text):
    """Best-effort: pull the JSON object out of the model's reply.

    The model may wrap it in ```json fences or add a sentence before/after.
    Returns a dict, or None if nothing parseable is found.
    """
    t = text.strip()
    if "```" in t:                       # strip markdown fences
        seg = t.split("```")[1]
        if seg.lstrip().lower().startswith("json"):
            seg = seg.lstrip()[4:]
        t = seg.strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        return None


def load_done(out_path):
    """Filenames already captioned SUCCESSFULLY, for resume.

    Only ok==True records count as done, so a re-run retries anything that
    errored or failed to parse last time instead of skipping it.
    """
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    if rec.get("ok") and rec.get("filename"):
                        done.add(rec["filename"])
                except json.JSONDecodeError:
                    continue
    return done


def main():
    ap = argparse.ArgumentParser(
        description="Step-Audio-2-mini paralinguistic captioning over a wav folder")
    ap.add_argument("-i", "--input-dir", required=True)
    ap.add_argument("-o", "--output", required=True, help="JSONL output path")
    ap.add_argument("-m", "--model-path", default=DEFAULT_MODEL)
    ap.add_argument("-r", "--recursive", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--greedy", action="store_true",
                    help="deterministic decoding (ignores --temperature)")
    ap.add_argument("--no-resume", action="store_true",
                    help="rescore everything, ignoring existing output")
    args = ap.parse_args()

    clips = find_wavs(args.input_dir, args.recursive)
    if not clips:
        sys.exit(f"no .wav files under {args.input_dir}")

    done = set() if args.no_resume else load_done(args.output)
    todo = [c for c in clips if c not in done]
    print(f"{len(clips)} wavs found; {len(done)} already done; {len(todo)} to process")
    if args.limit:
        todo = todo[:args.limit]

    # torchaudio 2.11 dropped its built-in decoders and routes torchaudio.load()
    # through torchcodec, which isn't installed in this env. Step-Audio2's
    # utils.load_audio() calls torchaudio.load(), so point it at soundfile
    # (installed, works) instead -- no change to their repo or the shared env.
    # Resample stays on torchaudio.transforms (pure torch, needs no codec).
    import torchaudio
    import torch as _torch
    import soundfile as _sf

    def _sf_load(path, *a, **k):
        data, sr = _sf.read(path, dtype="float32", always_2d=True)  # [samples, channels]
        return _torch.from_numpy(data.T.copy()), sr                 # [channels, samples]

    torchaudio.load = _sf_load

    # Step-Audio2 modules import relative to their own directory.
    sys.path.insert(0, STEP_AUDIO2_DIR)
    from stepaudio2 import StepAudio2
    print(f"loading model from {args.model_path}")
    model = StepAudio2(args.model_path)

    gen = {"max_new_tokens": args.max_new_tokens}
    if args.greedy:
        gen["do_sample"] = False
    else:
        gen.update(do_sample=True, temperature=args.temperature)

    ok = bad = 0
    mode = "w" if args.no_resume else "a"
    with open(args.output, mode) as out:
        for n, path in enumerate(todo, 1):
            rec = {"filename": path}
            try:
                messages = [
                    {"role": "system", "content": PROMPT},
                    {"role": "human", "content": [{"type": "audio", "audio": path}]},
                    {"role": "assistant", "content": None},   # text reply, no <tts_start>
                ]
                _, text, _ = model(messages, **gen)
                rec["raw"] = text
                rec["caption"] = parse_json(text)
                rec["ok"] = rec["caption"] is not None
                ok += 1
            except Exception as exc:
                rec["ok"] = False
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["trace"] = traceback.format_exc()
                bad += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  ok={ok} err={bad}", flush=True)

    print(f"\ndone -> {args.output}   processed {ok + bad}, ok {ok}, errors {bad}")


if __name__ == "__main__":
    main()
