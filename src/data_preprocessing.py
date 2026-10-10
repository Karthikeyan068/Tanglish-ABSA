import os
import re
import pandas as pd
import numpy as np
import emoji
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, pipeline
from tqdm import tqdm

# Predefined keywords for romanized/tamil film reviews
ASPECT_KEYWORDS = {
    'music': ['music', 'bgm', 'song', 'sing', 'singer', 'composer', 'rahman', 'anirudh', 'gv', 'yuvan', 
              'santhosh', 'ghibran', 'tune', 'paatu', 'isai', 'paadal', 'music director', 'composer', 'background score'],
    'acting': ['acting', 'actor', 'performance', 'nadipu', 'nadikka', 'hero', 'heroine', 'cast', 'vikram', 
               'ajith', 'vijay', 'rajini', 'dhanush', 'karthi', 'sivakarthikeyan', 'sk', 'vjs', 'sethupathi', 
               'simran', 'trisha', 'manju', 'prakash raj', 'chiyan', 'thala', 'thalapathy', 'thalaivar', 
               'superstar', 'acting-wise', 'performance-wise'],
    'storytelling': ['story', 'storytelling', 'direction', 'director', 'shankar', 'screenplay', 'karthik subburaj', 
                     'lokesh', 'vinoth', 'vetrimaran', 'kadhai', 'padam', 'movie', 'trailer', 'teaser', 
                     'remake', 'pink', 'script', 'climax', 'scene', 'dialogue', 'punch', 'vazhthukal', 'fdfs', 
                     'writing', 'plot', 'twists'],
    'cinematography': ['vfx', 'graphics', 'cinematography', 'camera', 'visual', 'cg', 'editing', 'visuals', 
                       'frame', 'screen', 'colour', 'color', 'dop', 'camera-work', 'shots']
}

# Positive, negative, neutral emoji categories
POS_EMOJIS = set("😊😍❤️👍🔥😂🤩👏🌟✨🎉👌🚀💪💃🕺🤝🥇🏆💯💝💖💗💓💌💘💙💚💛💜🧡🤎🤍🖤💟❣️")
NEG_EMOJIS = set("😡😢👎🤢😭😠🤮😞👿🤬💔💔😖😣😩😫😤😰😡🥵🥶😱😷🤒🤕🗑️💀☠️👿👹👺")
NEU_EMOJIS = set("😐🤔😮🙄👀🤷‍♂️🤷‍♀️🤦‍♂️🤦‍♀️🙌👏💬📣📢❓❔💤🎈")

def extract_emoji_features(text):
    """
    Extract emoji counts and return a 4D feature representation:
    [positive_count, negative_count, neutral_count, total_count]
    """
    if not isinstance(text, str):
        return [0.0, 0.0, 0.0, 0.0]
    
    pos_count = 0
    neg_count = 0
    neu_count = 0
    
    # Extract list of emojis in the text
    emojis_in_text = [c for c in text if emoji.is_emoji(c)]
    
    for em in emojis_in_text:
        if em in POS_EMOJIS:
            pos_count += 1
        elif em in NEG_EMOJIS:
            neg_count += 1
        else:
            neu_count += 1
            
    total = len(emojis_in_text)
    return [float(pos_count), float(neg_count), float(neu_count), float(total)]

def clean_text(text):
    """
    Clean review text: remove extra spaces, fix linebreaks, and isolate emojis
    """
    if not isinstance(text, str):
        return ""
    text = text.replace('\r', ' ').replace('\n', ' ')
    # Add spacing around emojis so tokenizers don't merge them with text
    text_with_spaces_around_emojis = "".join(f" {c} " if emoji.is_emoji(c) else c for c in text)
    text = re.sub(r'\s+', ' ', text_with_spaces_around_emojis).strip()
    return text

def annotate_dataset(input_tsv_path, output_csv_path):
    """
    Runs a zero-shot classification model combined with keyword heuristics
    to label the dataset with aspects and aspect-level sentiments.
    """
    print(f"Loading raw dataset from {input_tsv_path}...")
    df = pd.read_csv(input_tsv_path, sep='\t')
    
    # 1. Data Cleaning
    df['category'] = df['category'].str.strip()
    # Filter out noisy out-of-domain categories
    df = df[df['category'].isin(['Positive', 'Negative', 'Mixed_feelings'])].reset_index(drop=True)
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Map overall sentiment to integers
    # Positive -> 0, Negative -> 1, Mixed_feelings/Neutral -> 2
    sentiment_map = {'Positive': 0, 'Negative': 1, 'Mixed_feelings': 2}
    df['overall_sentiment'] = df['category'].map(sentiment_map)
    
    # 2. Extract Emojis Features
    emoji_feats = df['cleaned_text'].apply(extract_emoji_features).tolist()
    emoji_df = pd.DataFrame(emoji_feats, columns=['emoji_pos', 'emoji_neg', 'emoji_neu', 'emoji_total'])
    df = pd.concat([df, emoji_df], axis=1)
    
    # 3. Setup Zero-Shot Classifier
    device = 0 if torch.cuda.is_available() else -1
    print(f"Using device for Zero-Shot Classification: {'GPU (cuda)' if device == 0 else 'CPU'}")
    
    # We use a state-of-the-art multilingual NLI model for zero-shot aspect classification
    classifier = pipeline(
        "zero-shot-classification", 
        model="MoritzLaurer/bge-m3-zeroshot-v2.0", 
        device=device
    )
    
    candidate_labels = ["music", "acting", "storytelling", "cinematography"]
    
    print("Running batch Zero-Shot NLI Classification...")
    texts = df['cleaned_text'].tolist()
    nli_results = []
    batch_size = 16  # Efficient batch size for CPU/GPU NLI inference
    
    for i in tqdm(range(0, len(texts), batch_size), desc="NLI Batches"):
        batch_texts = texts[i : i + batch_size]
        try:
            res_batch = classifier(batch_texts, candidate_labels=candidate_labels, multi_label=True)
            if isinstance(res_batch, dict):
                res_batch = [res_batch]
            nli_results.extend(res_batch)
        except Exception as e:
            print(f"Error at batch {i}: {e}")
            nli_results.extend([{"labels": candidate_labels, "scores": [0.0]*4} for _ in batch_texts])
            
    aspect_labels = {lbl: [] for lbl in candidate_labels}
    
    print("Combining NLI predictions with keyword heuristics...")
    for idx, row in df.iterrows():
        text = row['cleaned_text']
        text_lower = text.lower()
        
        # Keyword checks (Heuristics)
        keyword_matches = {lbl: False for lbl in candidate_labels}
        for label, keywords in ASPECT_KEYWORDS.items():
            for kw in keywords:
                if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                    keyword_matches[label] = True
                    break
        
        # NLI scores
        res = nli_results[idx]
        nli_scores = dict(zip(res['labels'], res['scores']))
        
        for label in candidate_labels:
            # Aspect is present if keyword matches or zero-shot score is high (threshold 0.45)
            is_present = int(nli_scores[label] > 0.45 or keyword_matches[label])
            aspect_labels[label].append(is_present)
            
    print("Running Zero-Shot Sentiment Classification for present aspects...")
    sentiment_labels_candidates = ["positive", "negative", "neutral"]
    sentiment_map_zero_shot = {'positive': 0, 'negative': 1, 'neutral': 2}
    
    aspect_sentiments = {lbl: [] for lbl in candidate_labels}
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Sentiment NLI"):
        text = row['cleaned_text']
        for label in candidate_labels:
            if aspect_labels[label][idx] == 1:
                try:
                    res = classifier(
                        text, 
                        candidate_labels=sentiment_labels_candidates, 
                        hypothesis_template=f"The sentiment of this review towards {label} is {{}}."
                    )
                    top_sentiment = res['labels'][0]
                    aspect_sentiments[label].append(sentiment_map_zero_shot[top_sentiment])
                except Exception as e:
                    aspect_sentiments[label].append(row['overall_sentiment']) # fallback
            else:
                aspect_sentiments[label].append(-1)
                
    # Add aspect columns to dataframe
    for label in candidate_labels:
        df[f'{label}_present'] = aspect_labels[label]
        df[f'{label}_sentiment'] = aspect_sentiments[label]
        
    # If a review has no aspects mapped (Unlabelled), we map it to 'storytelling' (movie in general) by default,
    # as movie reviews generally reflect the storytelling/direction if nothing else is specified.
    df['total_aspects'] = df[[f'{lbl}_present' for lbl in candidate_labels]].sum(axis=1)
    df.loc[df['total_aspects'] == 0, 'storytelling_present'] = 1
    df.loc[df['total_aspects'] == 0, 'storytelling_sentiment'] = df.loc[df['total_aspects'] == 0, 'overall_sentiment']
    df.drop(columns=['total_aspects'], inplace=True)
    
    df.to_csv(output_csv_path, index=False)
    print(f"Annotated dataset saved successfully to {output_csv_path}")

class TanglishDataset(Dataset):
    """
    PyTorch Dataset for Tanglish ABSA
    """
    def __init__(self, df, tokenizer, max_len=128):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.aspects = ["music", "acting", "storytelling", "cinematography"]
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, index):
        row = self.df.iloc[index]
        text = str(row['cleaned_text'])
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        # Extract emoji features
        emoji_features = torch.tensor([
            row['emoji_pos'],
            row['emoji_neg'],
            row['emoji_neu'],
            row['emoji_total']
        ], dtype=torch.float32)
        
        # Multi-task labels: aspect presence (binary) and aspect sentiments (-1, 0, 1, 2)
        aspect_labels = torch.tensor([row[f'{asp}_present'] for asp in self.aspects], dtype=torch.float32)
        sentiment_labels = torch.tensor([row[f'{asp}_sentiment'] for asp in self.aspects], dtype=torch.long)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'emoji_features': emoji_features,
            'aspect_labels': aspect_labels,
            'sentiment_labels': sentiment_labels
        }
