#!/usr/bin/env python3
"""
Generate 3 English TTS style instructions per sample with DeepSeek-V4.1-Flash-1017.

Input : a paralinguistic JSONL (e.g. paralinguistic_feature_dropped.jsonl), each
        row having a `caption` dict of voice-style attributes.
Output: a JSONL, one row per input record, with the model's 3 instructions.

The model runs LOCALLY via transformers (free -- no API, no billing). Weights are
downloaded once from HuggingFace. Default is gnani/gnani-evon-v3.3-30B-A3B, a 30B
MoE (~3.5B active) that fits on one 97GB GPU and needs trust_remote_code=True;
override with --model. The run is resumable: re-running skips rows already
completed (ok==True).

Example (GPU 0, stepaudio2 env has transformers+torch for Blackwell):
  CUDA_VISIBLE_DEVICES=0 /devwork/MiniConda/miniconda3/envs/stepaudio2/bin/python \
    generate_style_instructions.py \
    -i /workspace/Sougata/InstructIndicTTSEval/paralinguistic_feature_dropped.jsonl \
    -o /workspace/Sougata/InstructIndicTTSEval/paralinguistic_style_instructions.jsonl
"""
import argparse
import json
import os
import re
import sys
import time

DEFAULT_IN = "/workspace/Sougata/InstructIndicTTSEval/paralinguistic_feature_dropped.jsonl"
MODEL = "gnani/gnani-evon-v3.3-30B-A3B"   # 30B MoE (~3.5B active), local, ungated, needs trust_remote_code

# The voice-style description (the record's caption as JSON) is substituted for
# {style_desc}. .replace() is used, not .format(), because the text has literal
# JSON braces.
PROMPT_TEMPLATE = """Please generate exactly **3 English style instructions** to guide a Text-to-Speech (TTS) system strictly based on the
following voice style description. Return your result in **JSON format** as follows:
```json
{
"instructions": ["Instruction 1...", "Instruction 2...", "Instruction 3..."]
}
```
### Key Requirements
1. **Fine-grained detail**
• Each instruction must draw on **4-5 distinct voice attributes** from the description (e.g., gender, pitch, rate, volume,
clarity, fluency, emotion).
• If an attribute is especially striking (e.g. "hoarse," "furious"), give it prominence; omit subtler traits if needed.
2. **Maximum diversity**
• **No two instructions** should begin or end the same way—vary your openings, sentence length, word order, and
phrasing.
• Use a rich palette of synonyms and idioms; employ different grammatical structures (e.g. active vs. passive,
compound vs. simple sentences).
• Avoid repeating core verbs or adjectives across instructions.
• **Do not** start any instruction with **Speak**, **Deliver**, **Use**, **Adopt**, **Project**, **Maintain**,
**Channel**, **Utilize**.
3. **Idiomatic, fluent English**
• Do **not** lead with framing words like "Imagine," "Envision," or similar.
• Maintain a **natural monologue style**—not dialogue or questions.
4. **Instruction format**
• If quoting a phrase from the description (e.g. "when saying ..., raise your voice"), copy it verbatim.
• Focus each instruction on a **different combination** of attributes—do not echo the same group of features.
### Voice Style Reference
```json
{style_desc}
```
Please return **only** the JSON object—no extra text."""

# This model follows a simple JSON spec but not this long multi-rule prompt; a
# system directive plus prefilling the assistant turn with the opening of the
# JSON array forces the right structure.
SYSTEM_MSG = ('You output ONLY a single valid JSON object of the exact form '
              '{"instructions": ["...", "...", "..."]} containing exactly three '
              'instruction strings. Never echo the requirements. No prose, no '
              'extra keys, no markdown.')
PREFILL = '{\n  "instructions": [\n    "'


def parse_instructions(text):
    """Return up to 3 instruction strings, tolerating unclosed/truncated JSON."""
    t = text.strip()
    if "```" in t:
        seg = t.split("```")[1]
        if seg.lstrip().lower().startswith("json"):
            seg = seg.lstrip()[4:]
        t = seg.strip()
    s, e = t.find("{"), t.rfind("}")
    if s != -1 and e != -1 and e > s:
        try:
            ins = json.loads(t[s:e + 1]).get("instructions")
            if isinstance(ins, list) and ins:
                return [str(x) for x in ins][:3]
        except json.JSONDecodeError:
            pass
    # lenient: pull string literals out of the instructions array even if the
    # model over-generated and the JSON was cut off before closing.
    m = re.search(r'"instructions"\s*:\s*\[(.*)', text, re.S)
    if m:
        out = []
        for lit in re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1)):
            try:
                out.append(json.loads('"' + lit + '"'))
            except Exception:
                out.append(lit)
        if out:
            return out[:3]
    return None


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    if r.get("ok") and r.get("filename"):
                        done.add(r["filename"])
                except json.JSONDecodeError:
                    continue
    return done


def main():
    ap = argparse.ArgumentParser(description="DeepSeek TTS style-instruction generator")
    ap.add_argument("-i", "--input", default=DEFAULT_IN)
    ap.add_argument("-o", "--output", required=True,
                    help="output JSONL path (you choose the name)")
    ap.add_argument("-m", "--model", default=MODEL)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (most reliable for this model)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N to-do rows")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")  # only for gated models
    if not os.path.exists(args.input):
        sys.exit(f"no such file: {args.input}")
    out_path = args.output                     # required -- the user names it
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)    # create the output dir if needed
    if os.path.abspath(out_path) == os.path.abspath(args.input):
        sys.exit("refusing to overwrite the input; choose a different --output")

    records = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    done = set() if args.no_resume else load_done(out_path)
    todo = [r for r in records if r.get("filename") not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(records)} rows | {len(done)} done | {len(todo)} to process")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"loading {args.model} locally (first run downloads the weights)...")
    tok = AutoTokenizer.from_pretrained(args.model, token=token, trust_remote_code=True)
    # no device_map -> no accelerate dependency; a single 97GB GPU holds a 30B MoE
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", token=token, trust_remote_code=True).to("cuda").eval()

    gen_kwargs = dict(max_new_tokens=args.max_tokens, pad_token_id=tok.eos_token_id)
    # These stop greedy repetition loops but apply to EVERY row (not just the
    # degenerate ones) and can distort good outputs, so they are disabled.
    # Re-enable if runaway repetition reappears:
    #   gen_kwargs.update(repetition_penalty=1.15, no_repeat_ngram_size=3)
    if args.temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=args.temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)

    written = skipped = 0
    skipped_files = []
    mode = "w" if args.no_resume else "a"
    with open(out_path, mode, encoding="utf-8") as out:
        for n, rec in enumerate(todo, 1):
            fn = rec.get("filename")
            cap = rec.get("caption")
            if not isinstance(cap, dict) or not cap:
                skipped += 1
                skipped_files.append((fn, "no caption"))
                continue
            style_desc = json.dumps(cap, ensure_ascii=False, indent=2)
            prompt = PROMPT_TEMPLATE.replace("{style_desc}", style_desc)

            text = reason = None
            hit_cap = False
            try:
                # enable_thinking=False stops this model's reasoning ramble; a
                # system directive + prefilling the assistant turn with the JSON
                # opening forces the required structure (it ignores the long
                # prompt's format rules otherwise).
                chat = tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_MSG},
                     {"role": "user", "content": prompt}],
                    add_generation_prompt=True, tokenize=False, enable_thinking=False)
                enc = tok(chat + PREFILL, return_tensors="pt").to(model.device)
                input_len = enc["input_ids"].shape[1]
                with torch.no_grad():
                    gen = model.generate(**enc, **gen_kwargs)
                hit_cap = (gen.shape[1] - input_len) >= args.max_tokens
                text = PREFILL + tok.decode(gen[0][input_len:], skip_special_tokens=True)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc!r}"

            ins = parse_instructions(text) if text is not None else None

            # EXCLUDE degenerate samples from the output: endless/runaway
            # generation that never yields parseable instructions (or a hard
            # error). These rows are simply not written.
            if ins is None:
                skipped += 1
                reason = reason or ("endless/unparseable generation"
                                    + (" (hit token cap)" if hit_cap else ""))
                skipped_files.append((fn, reason))
                if n % 20 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)}  written={written} skipped={skipped}", flush=True)
                continue

            row = {"filename": fn, "caption": cap, "raw": text,
                   "instructions": ins, "ok": True}
            if len(ins) != 3:
                row["warn"] = f"expected 3 instructions, got {len(ins)}"
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
            written += 1
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  written={written} skipped={skipped}", flush=True)

    print(f"\ndone -> {out_path}   written {written}, skipped {skipped}")
    if skipped_files:
        print("skipped (excluded from output):")
        for fn, why in skipped_files:
            print(f"    {os.path.basename(fn) if isinstance(fn, str) else fn}: {why}")


if __name__ == "__main__":
    main()
