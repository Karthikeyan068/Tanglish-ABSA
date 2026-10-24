import pandas as pd
import sys
import os

sys.path.append("src")
from data_preprocessing import extract_emoji_features, clean_text

def main():
    print("Loading 1550 new synthetic rows...")
    df_new = pd.read_excel("tanglish_balanced_synthetic_1550_no_hyphens.xlsx")
    
    records = []
    sentiment_map = {"Positive": 0, "Negative": 1, "Neutral": 2}
    
    for _, row in df_new.iterrows():
        text = str(row['text'])
        aspect = str(row['aspect']).lower()
        sentiment = str(row['sentiment'])
        
        # Emoji and text
        features = extract_emoji_features(text)
        c_text = clean_text(text)
        
        # Use synthetic_id directly as template_id for grouping in CV
        syn_id = str(row.get('synthetic_id', 'syn_' + str(abs(hash(text)))))
        
        rec = {
            'text': text,
            'category': sentiment,
            'overall_sentiment': sentiment_map.get(sentiment, 2),
            'cleaned_text': c_text,
            'emoji_pos': features[0],
            'emoji_neg': features[1],
            'emoji_neu': features[2],
            'emoji_total': features[3],
            'template_id': syn_id,
            'is_synthetic': 1.0
        }
        
        # Initialize all aspects to 0/-1
        for asp in ['music', 'acting', 'storytelling', 'cinematography']:
            rec[f'{asp}_present'] = 0.0
            rec[f'{asp}_sentiment'] = -1
            
        # Set the target aspect
        if aspect in ['music', 'acting', 'storytelling', 'cinematography']:
            rec[f'{aspect}_present'] = 1.0
            rec[f'{aspect}_sentiment'] = sentiment_map.get(sentiment, 2)
            
        records.append(rec)
        
    df_syn = pd.DataFrame(records)
    
    print("Loading main dataset...")
    df_main = pd.read_csv("data/annotated_dataset.csv")
    
    # Drop old synthetic rows (is_synthetic == 1.0)
    df_real = df_main[df_main.get('is_synthetic', pd.Series(0)).fillna(0) == 0].copy()
    print(f"Dropped {len(df_main) - len(df_real)} old synthetic templates.")
    
    df_merged = pd.concat([df_real, df_syn], ignore_index=True)
    df_merged.to_csv("data/annotated_dataset.csv", index=False)
    print(f"Saved new dataset with {len(df_merged)} rows total (including 1550 new synthetic).")

if __name__ == "__main__":
    main()
