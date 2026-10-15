import os
import sys

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import json
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

def annotate_with_local_llm(input_tsv_path, output_csv_path):
    # Setup LM Studio local client
    client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
    model_name = "local-model"  # LM Studio ignores this field
    
    print(f"Loading raw dataset from {input_tsv_path}...")
    df = pd.read_csv(input_tsv_path, sep='\t')
    
    df['category'] = df['category'].str.strip()
    df = df[df['category'].isin(['Positive', 'Negative', 'Mixed_feelings'])].reset_index(drop=True)
    
    # Map overall sentiment to integers
    sentiment_map = {'Positive': 0, 'Negative': 1, 'Mixed_feelings': 2}
    df['overall_sentiment'] = df['category'].map(sentiment_map)
    
    # We also need the emoji features from your original preprocessing
    from src.data_preprocessing import clean_text, extract_emoji_features
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    emoji_feats = df['cleaned_text'].apply(extract_emoji_features).tolist()
    emoji_df = pd.DataFrame(emoji_feats, columns=['emoji_pos', 'emoji_neg', 'emoji_neu', 'emoji_total'])
    df = pd.concat([df, emoji_df], axis=1)

    candidate_labels = ["music", "acting", "storytelling", "cinematography"]
    sentiment_str_to_int = {"positive": 0, "negative": 1, "neutral": 2}

    aspect_sentiments = {lbl: [] for lbl in candidate_labels}
    aspect_present = {lbl: [] for lbl in candidate_labels}
    
    start_idx = 0
    if os.path.exists(output_csv_path):
        saved_df = pd.read_csv(output_csv_path)
        start_idx = len(saved_df)
        print(f"\n[RESUMING] Found existing progress! Resuming from row {start_idx}...")
        for label in candidate_labels:
            aspect_present[label] = saved_df[f'{label}_present'].tolist()
            aspect_sentiments[label] = saved_df[f'{label}_sentiment'].tolist()

    print("Sending reviews to LM Studio for Tanglish Aspect Extraction...")
    
    system_prompt = """You are an expert in Tanglish (Tamil-English code-mixing) movie reviews. 
Always output strictly in JSON.

Use the following Tanglish glossary to understand the context:
- "vera level" / "marana mass" / "verithanam" = excellent / top tier (Positive)
- "padam" / "movie" = the film itself
- "bgm" / "music" = background score / music
- "acting" / "nadippu" = performance
- "mokkai" / "kuppai" / "kola gaandula" = garbage / terrible / angry (Negative)
- "thala" / "thalapathy" / "thalaiva" = respectful terms for actors"""

    prompt_template = """
    Analyze the following review and determine if any of these 4 aspects are mentioned: ["music", "acting", "storytelling", "cinematography"].
    
    For each of the 4 aspects:
    1. If it is NOT mentioned, set "present" to false and "sentiment" to "none".
    2. If it IS mentioned, set "present" to true and "sentiment" to exactly one of: "positive", "negative", or "neutral".
    
    Review: "{text}"
    
    Return a strictly formatted JSON object like this without any markdown formatting:
    {{
        "music": {{"present": true, "sentiment": "positive"}},
        "acting": {{"present": false, "sentiment": "none"}},
        "storytelling": {{"present": true, "sentiment": "negative"}},
        "cinematography": {{"present": false, "sentiment": "none"}}
    }}
    """

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="LLM Annotation"):
        if idx < start_idx:
            continue
            
        text = row['cleaned_text']
        prompt = prompt_template.format(text=text)
        
        success = False
        retries = 3
        
        while not success and retries > 0:
            try:
                response = client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    model=model_name,
                    response_format={"type": "json_object"},
                    temperature=0,
                    max_tokens=150
                )
                
                response_text = response.choices[0].message.content
                if not response_text:
                    raise ValueError("LM Studio returned an empty response")
                    
                result = json.loads(response_text)
                
                for label in candidate_labels:
                    asp_data = result.get(label, {"present": False, "sentiment": "none"})
                    if asp_data.get("present", False):
                        aspect_present[label].append(1)
                        snt = asp_data.get("sentiment", "none").lower()
                        if snt in sentiment_str_to_int:
                            aspect_sentiments[label].append(sentiment_str_to_int[snt])
                        else:
                            # fallback to overall if confused
                            aspect_sentiments[label].append(row['overall_sentiment'])
                    else:
                        aspect_present[label].append(0)
                        aspect_sentiments[label].append(-1)
                        
                success = True
                # No delay needed for local inference
                
            except Exception as e:
                retries -= 1
                print(f"\nError processing index {idx}: {type(e).__name__}: {e}")
                
                if retries > 0:
                    wait_time = 2 
                    print(f"Retrying... {retries} attempts remaining. Waiting {wait_time} seconds.")
                    time.sleep(wait_time)
                else:
                    print(f"Failed processing index {idx} after all retries. Falling back to unmentioned.")
                    for label in candidate_labels:
                        aspect_present[label].append(0)
                        aspect_sentiments[label].append(-1)

        # Periodic Saving every 50 rows
        if (idx + 1) % 50 == 0:
            temp_df = df.iloc[:idx+1].copy()
            for label in candidate_labels:
                temp_df[f'{label}_present'] = aspect_present[label]
                temp_df[f'{label}_sentiment'] = aspect_sentiments[label]
            temp_df.to_csv(output_csv_path, index=False)
            print(f"\nProgress saved at row {idx + 1}")

    # Final save
    for label in candidate_labels:
        df[f'{label}_present'] = aspect_present[label]
        df[f'{label}_sentiment'] = aspect_sentiments[label]
        
    df.to_csv(output_csv_path, index=False)
    print(f"\nLLM Annotated dataset saved successfully to {output_csv_path}")

if __name__ == "__main__":
    input_path = os.path.join("data", "test.tsv")
    output_path = os.path.join("data", "annotated_dataset.csv")
    
    if not os.path.exists("data"):
        os.makedirs("data")
        
    annotate_with_local_llm(input_path, output_path)
