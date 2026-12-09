import os
import json
import glob
import time
import argparse
from google import genai
from google.genai import types

# Initialize the client. It automatically picks up the GEMINI_API_KEY environment variable.
client = genai.Client()

def analyze_audio_directory(source_folder: str, target_folder: str):
    # Expand user paths (like ~/) and get absolute paths
    source_folder = os.path.abspath(os.path.expanduser(source_folder))
    target_folder = os.path.abspath(os.path.expanduser(target_folder))

    # Check if the source path exists
    if not os.path.isdir(source_folder):
        print(f"Error: The source directory '{source_folder}' does not exist.")
        return

    # Ensure the target directory exists
    os.makedirs(target_folder, exist_ok=True)

    # Locate all .wav files in the source directory
    wav_files = glob.glob(os.path.join(source_folder, "*.wav"))
    
    if not wav_files:
        print(f"No .wav files found in: {source_folder}")
        return

    print(f"Found {len(wav_files)} .wav file(s) in '{source_folder}'.")
    print(f"Results will be saved to '{target_folder}'. Starting analysis...\n")

    prompt = """You are a Paralinguistics Analysis Expert trained to decode human vocal characteristics and speaking styles through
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
"volume": "Description of the speaker's dynamic intensity",
"age": "Inferred age group",
"clarity": "Description of clarity",
"fluency": "Description of fluency",
"accent": "Approximate region or accent",
"texture": "Timbral quality",
"emotion": "Feeling expressed while speaking",
"tone": "Emotional or attitudinal quality",
"personality": "Inferred personality traits"
}
---
### Final Checklist
- Make sure to note how the vocal characteristics change over time throughout the speech.
- The description should be concise phrase, avoid using single words or long sentences.
- When describing changes in characteristics, you may reference spoken content to indicate the timing of the changes,
but ensure to summarize the key points semantically rather than repeating verbatim.
- When analyzing pitch, speed, and volume, ensure to distinctly differentiate their variations rather than uniformly
labeling them as "moderate". Avoid using the word "moderate".
- Please utilize diverse vocabulary and varied expressions, avoiding confinement to the illustrative examples provided."""

    output_path = os.path.join(target_folder, "paralinguistics_results.json")

    # Load existing progress if available (resumes interrupted runs)
    if os.path.exists(output_path):
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                results_dictionary = json.load(f)
            print(f"Loaded existing results. {len(results_dictionary)} file(s) already analyzed.")
        except Exception:
            results_dictionary = {}
    else:
        results_dictionary = {}

    for file_path in wav_files:
        filename = os.path.basename(file_path)
        
        # Skip files already processed in a previous run
        if filename in results_dictionary:
            print(f"Skipping {filename} (already processed)")
            continue

        print(f"Processing: {filename}...")
        
        max_retries = 3
        uploaded_file = None

        for attempt in range(max_retries):
            try:
                # 1. Upload audio file
                uploaded_file = client.files.upload(file=file_path)
                
                # 2. Generate content using the correct model string
                response = client.models.generate_content(
                    model='gemini-3.1-pro-preview',
                    contents=[prompt, uploaded_file],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    )
                )
                
                # 3. Parse and store output
                json_output = json.loads(response.text)
                results_dictionary[filename] = json_output
                
                # Save incremental results immediately after each successful file
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(results_dictionary, f, indent=4)
                    
                print(f"  -> Successfully analyzed {filename}")
                break  # Exit retry loop on success

            except Exception as e:
                error_msg = str(e)
                # Retry on temporary server errors (503) or rate limit hits (429)
                if ("503" in error_msg or "UNAVAILABLE" in error_msg or "429" in error_msg) and attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 10
                    print(f"  -> Server busy or rate limited ({e}). Retrying in {wait_time}s... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"  -> Error processing {filename}: {e}")
                    break  # Break for non-transient errors

            finally:
                # Ensure uploaded temporary file is deleted from Google's servers
                if uploaded_file:
                    try:
                        client.files.delete(name=uploaded_file.name)
                    except Exception:
                        pass
        
        # Short pause between files to stay within rate limits (RPM/TPM)
        time.sleep(2)

    print(f"\nBatch processing complete. Results saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze paralinguistics of .wav files using Gemini.")
    
    parser.add_argument("--source", "-s", help="Path to the directory containing .wav files")
    parser.add_argument("--target", "-t", help="Path to the directory where the JSON file will be saved")
    
    args = parser.parse_args()

    source_dir = args.source
    if not source_dir:
        source_dir = input("Enter the SOURCE folder path (where your .wav files are): ").strip()
        
    target_dir = args.target
    if not target_dir:
        target_dir = input("Enter the TARGET folder path (where to save the JSON output): ").strip()

    analyze_audio_directory(source_folder=source_dir, target_folder=target_dir)