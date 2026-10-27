import sys; sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
sys.path.append('.')
from src.data_preprocessing import clean_text, extract_emoji_features

hybrid = pd.read_csv('data/hybrid_dataset.csv')
boost  = pd.read_csv('data/mixed_sentiment_boost.csv')

# Remove previously appended boost rows if any (identified by NaN in cleaned_text)
hybrid_clean = hybrid[hybrid['cleaned_text'].notna()].copy()

for col in hybrid_clean.columns:
    if col not in boost.columns:
        boost[col] = None

# Compute missing preprocessing columns for new rows
print("Computing cleaned_text and emoji features for new rows...")
boost['cleaned_text'] = boost['text'].apply(clean_text)
emoji_feats = boost['text'].apply(extract_emoji_features)
boost['emoji_pos']   = emoji_feats.apply(lambda x: x[0])
boost['emoji_neg']   = emoji_feats.apply(lambda x: x[1])
boost['emoji_neu']   = emoji_feats.apply(lambda x: x[2])
boost['emoji_total'] = emoji_feats.apply(lambda x: x[3])
boost['template_id'] = [f"MIX_{i:04d}" for i in range(len(boost))]
boost['category']    = 'mixed_synthetic'
boost['overall_sentiment'] = boost.apply(
    lambda r: max([v for v in [r['music_sentiment'], r['acting_sentiment'],
                                r['storytelling_sentiment'], r['cinematography_sentiment']]
                   if v != -1], default=0), axis=1
)
# Fill any remaining NaN
for col in hybrid_clean.columns:
    if col not in boost.columns:
        boost[col] = 0

combined = pd.concat([hybrid_clean, boost[hybrid_clean.columns]], ignore_index=True)
combined.to_csv('data/hybrid_dataset.csv', index=False)

print(f'hybrid_dataset.csv updated: {len(hybrid_clean)} + {len(boost)} = {len(combined)} rows')
print()
print('New per-aspect distribution:')
for col, name in zip(['music_sentiment','acting_sentiment','storytelling_sentiment','cinematography_sentiment'],
                     ['Music','Acting','Storytelling','Cinematography']):
    counts = combined[combined[col] != -1][col].value_counts().sort_index()
    lmap = {0:'Pos',1:'Neg',2:'Neu'}
    dist = ' | '.join([f"{lmap[int(k)]}: {v}" for k,v in counts.items()])
    print(f'  {name:<16}: {dist}')

print()
print('NaN check on critical columns:')
for col in ['cleaned_text','emoji_pos','emoji_neg','emoji_neu','emoji_total']:
    print(f'  {col}: {combined[col].isna().sum()} NaNs')

