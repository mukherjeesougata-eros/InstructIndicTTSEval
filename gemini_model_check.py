import os
from google import genai

# Make sure your GEMINI_API_KEY is still set in your terminal
client = genai.Client()

print("Available Pro models for your API Key:")
for model in client.models.list():
    # Filter to only show 'pro' models to keep the list clean
    if "pro" in model.name.lower():
        print(f"- {model.name}")