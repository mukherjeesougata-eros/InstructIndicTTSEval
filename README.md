# InstructIndicTTSEval

Scripts for building a filtered, paralinguistically-captioned, instruction-annotated
subset of the **Rasa Indic TTS** test split (22 Indian languages) for TTS
style/instruction evaluation.

The pipeline runs in stages; each script is standalone and takes `--input` /
`--output` paths. Large data artifacts (`durations.csv`, `emotion.csv`, `*.jsonl`,
audio folders) are produced by these scripts and are not tracked here.

## Pipeline stages

| Stage | Script | What it does |
|-------|--------|--------------|
| Duration filter | `filter_by_duration.py` | Keep wavs longer than a threshold (default > 3 s); optional copy/move/symlink. |
| DNSMOS filter | `filter_dnsmos_p808.py` | Keep wavs with DNSMOS P.808/P.835 quality above a threshold. |
| Emotion filter | `filter_by_emotion.py` | Filter by audeering wav2vec2 arousal/dominance. |
| Copy selection | `copy_wavs_to_emotion_filtered.py` | Copy the selected wavs into a new folder. |
| Paralinguistic captioning | `paralinguistic_caption_stepaudio2.py` | Caption each wav with Step-Audio-2-mini (JSON of 12 vocal attributes). |
| | `paralinguistic_caption_using_gpt.py`, `paralinguistic_caption_using_gemini.py` | Alternative captioners (OpenAI / Gemini). |
| Prune / normalize | `prune_paralinguistic.py` | Normalize emotion & gender against metadata, append accent; reject null-caption rows. |
| Feature dropping | `random_feature_drop.py`, `random_feature_drop_1.py` | Per-language set-based retain-probability field dropping. |
| Stats | `feature_completeness_stats.py` | Per-language caption-completeness statistics. |
| Instruction generation | `generate_style_instructions.py`, `generate_roleplay_instructions.py` | Generate English TTS style / role-play instructions from captions. |

## The 12 paralinguistic features

`gender, pitch, speed, volume, age, clarity, fluency, accent, texture, emotion,
tone, personality`

## Notes

- Most model scripts expect their own conda environment (Step-Audio2, VoxCPM, etc.)
  and read API keys from environment variables (`OPENAI_API_KEY`, `GENAI_API_KEY`,
  `HF_TOKEN`) — no keys are stored in this repo.
- Default data paths point at an internal workspace; override them with the
  `--input` / `--output` / `--metadata` flags.
