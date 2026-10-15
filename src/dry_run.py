import os
import sys

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
from tqdm import tqdm

from groq import Groq

def dry_run():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY environment variable not set.")
        sys.exit(1)
        
    client = Groq(api_key=api_key)
    model_name = "qwen/qwen3.8-27b"
    
    print("Testing Groq API on a dry dataset (2 rows)...")
    
    texts = [
        "bgm vera level but acting was very bad",
        "padam semma mass, shankar direction vere level"
    ]
    
    prompt_template = """
    You are an expert in Tanglish (Tamil-English code-mixing) movie reviews. Always output strictly in JSON.
    Analyze the following review and determine if any of these 4 aspects are mentioned: ["music", "acting", "storytelling", "cinematography"].
    (Note: "bgm" = music, "direction" = storytelling, "visuals" = cinematography).
    
    For each of the 4 aspects:
    1. If it is NOT mentioned, set "present" to false and "sentiment" to "none".
    2. If it IS mentioned, set "present" to true and "sentiment" to exactly one of: "positive", "negative", or "neutral".
    
    Review: "{text}"
    
    Return a strictly formatted JSON object like this:
    {{
        "music": {{"present": true, "sentiment": "positive"}},
        "acting": {{"present": false, "sentiment": "none"}},
        "storytelling": {{"present": true, "sentiment": "negative"}},
        "cinematography": {{"present": false, "sentiment": "none"}}
    }}
    """
    
    for text in tqdm(texts, desc="Dry Run Processing"):
        prompt = prompt_template.format(text=text)
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                model=model_name,
                response_format={"type": "json_object"},
                temperature=0
            )
            
            response_text = response.choices[0].message.content
            if not response_text:
                raise ValueError("Groq returned an empty response")
                
            result = json.loads(response_text)
            print(f"\n[SUCCESS] Text: {text}")
            print(f"Result: {json.dumps(result, indent=2)}")
        except Exception as e:
            print(f"\n[ERROR] Failed on text: {text}")
            print(f"Exception: {str(e)}")

if __name__ == "__main__":
    dry_run()
