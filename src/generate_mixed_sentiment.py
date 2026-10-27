"""
generate_mixed_sentiment.py
----------------------------
Generates diverse, multi-aspect mixed-sentiment Tanglish sentences.
Focus on:
  1. Neutral hedging patterns (the misclassification fix)
  2. Multi-aspect combinations (e.g., Music Pos + Acting Neu + Story Neg)
  3. Diverse connectors, vocabulary, and clause ordering

Output: data/mixed_sentiment_boost.csv  (ready to merge into hybrid_dataset.csv)
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
import random
import pandas as pd
from itertools import product

random.seed(42)

# ── Aspect phrase banks ───────────────────────────────────────────────────────
# Each entry: (clause_text, sentiment)  where 0=Pos, 1=Neg, 2=Neu

MUSIC = [
    # Positive
    ("BGM semma ah irunthuchu", 0),
    ("songs super hit ah irukku", 0),
    ("music vere level irunthuchu", 0),
    ("background score goosebumps kuduthuchu", 0),
    ("paattugal romba nalaa irunthuchu", 0),
    ("anirudh bgm mass ah feel panrom", 0),
    ("isai azhagana irunthuchu", 0),
    ("songs repeat ah kekanum pola irukku", 0),
    ("bgm scenes ku life kuduthuchu", 0),
    ("music department semma work pannanga", 0),
    # Negative
    ("BGM romba loud ah irunthuchu", 1),
    ("songs waste ah irunthuchu", 1),
    ("bgm irritating ah feel aaguchu", 1),
    ("music nothing special ah irunthuchu", 1),
    ("paattugal bore ah irunthuchu", 1),
    ("songs skip panna thonuchu", 1),
    ("bgm overdone ah irunthuchu", 1),
    ("music department disappoint pannanga", 1),
    # Neutral
    ("BGM okay va irunthuchu", 2),
    ("songs average dhan irunthuchu", 2),
    ("music parvalaa irunthuchu", 2),
    ("paattugal so so ah feel aaguchu", 2),
    ("bgm oru maadhiri dhan", 2),
    ("songs not bad but not great ah irunthuchu", 2),
    ("music decent ah irunthuchu", 2),
    ("bgm acceptable ah irunthuchu", 2),
    ("songs hit and miss ah irunthuchu", 2),
    ("music just okay va irunthuchu", 2),
    ("paattugal watchable but not memorable ah irunthuchu", 2),
]

ACTING = [
    # Positive
    ("hero acting mass ah irunthuchu", 0),
    ("nadippu semma top notch", 0),
    ("villain character super ah portray pannanga", 0),
    ("heroine performance romba natural ah irunthuchu", 0),
    ("actor expressions goosebumps kuduthuchu", 0),
    ("lead pair chemistry semma irunthuchu", 0),
    ("character artist nadippu scene steal pannanga", 0),
    ("actor screen presence vere level ah irunthuchu", 0),
    ("hero emotional scenes la cry pannavechanga", 0),
    ("acting department full marks kudukalam", 0),
    # Negative
    ("acting romba waste ah irunthuchu", 1),
    ("hero nadippu worst ah irunthuchu", 1),
    ("performance romba weak ah irunthuchu", 1),
    ("heroine acting thappu ah irunthuchu", 1),
    ("actor overacting pannanga", 1),
    ("lead pair chemistry zero ah irunthuchu", 1),
    ("hero expressions paakaave kastam ah irunthuchu", 1),
    ("acting boring ah irunthuchu", 1),
    # Neutral
    ("acting wise okay va irunthuchu", 2),
    ("hero performance average dhan", 2),
    ("nadippu parvalaa irunthuchu", 2),
    ("acting oru maadhiri dhan irunthuchu", 2),
    ("hero okay ah act pannanga but nothing special", 2),
    ("performance so so ah irunthuchu", 2),
    ("actor decent ah irunthuchu but could be better", 2),
    ("acting not bad but not great ah irunthuchu", 2),
    ("hero nadippu acceptable ah irunthuchu", 2),
    ("lead pair chemistry average ah irunthuchu", 2),
    ("actor performance hit and miss ah irunthuchu", 2),
]

STORY = [
    # Positive
    ("story engaging ah irunthuchu", 0),
    ("screenplay tightly written ah irunthuchu", 0),
    ("plot twists mind blowing ah irunthuchu", 0),
    ("narrative semma flow la irunthuchu", 0),
    ("direction romba nalla irunthuchu", 0),
    ("screenplay crisp ah irunthuchu", 0),
    ("kadhai interesting ah irunthuchu", 0),
    ("story second half pick up pannuchu", 0),
    ("script well crafted ah irunthuchu", 0),
    # Negative
    ("story bore ah irunthuchu", 1),
    ("screenplay mokka ah irunthuchu", 1),
    ("plot holes romba irunthuchu", 1),
    ("second half drag ah irunthuchu", 1),
    ("kadhai predictable ah irunthuchu", 1),
    ("direction thappu ah irunthuchu", 1),
    ("script lazy ah irunthuchu", 1),
    ("story logic illama irunthuchu", 1),
    # Neutral
    ("story average dhan irunthuchu", 2),
    ("screenplay okay va irunthuchu", 2),
    ("kadhai oru maadhiri dhan", 2),
    ("plot so so ah feel aaguchu", 2),
    ("direction decent but nothing new", 2),
    ("story not bad but predictable ah irunthuchu", 2),
    ("script parvalaa ah irunthuchu", 2),
    ("narrative acceptable ah irunthuchu", 2),
    ("story hit and miss ah irunthuchu", 2),
]

CINEMATOGRAPHY = [
    # Positive
    ("visuals paakka azhagah irunthuchu", 0),
    ("cinematography brilliant ah irunthuchu", 0),
    ("camera work superb ah irunthuchu", 0),
    ("frames beautiful ah irunthuchu", 0),
    ("DOP work romba nalaa irunthuchu", 0),
    ("VFX semma irunthuchu", 0),
    ("lighting and camera work goosebumps kuduthuchu", 0),
    ("visuals grand ah irunthuchu", 0),
    # Negative
    ("visuals romba poor ah irunthuchu", 1),
    ("camera work worst ah irunthuchu", 1),
    ("VFX pathetic ah irunthuchu", 1),
    ("cinematography boring ah irunthuchu", 1),
    ("frames badly shot ah irunthuchu", 1),
    ("DOP work disappoint pannanga", 1),
    # Neutral
    ("visuals okay va irunthuchu", 2),
    ("camera work average dhan", 2),
    ("cinematography parvalaa irunthuchu", 2),
    ("frames so so ah irunthuchu", 2),
    ("VFX decent but nothing special", 2),
    ("visuals acceptable ah irunthuchu", 2),
    ("DOP work oru maadhiri dhan", 2),
    ("camera work not bad but not great", 2),
]

# ── Connectors ────────────────────────────────────────────────────────────────
CONNECTORS = ["but", "aana", "but aana", "and", "adhavadhu", "appo paathal",
               ",", "whereas", "in contrast"]

# ── Sentence openers ──────────────────────────────────────────────────────────
OPENERS = ["", "Overall ", "Padam la ", "Indha movie la ", "Theatre la paathapo ",
           "Honest ga sonna ", ""]

def pick(lst, sentiment=None):
    if sentiment is not None:
        pool = [x for x in lst if x[1] == sentiment]
    else:
        pool = lst
    return random.choice(pool)

def build_row(clauses, aspect_cols):
    """
    clauses: list of (text, sentiment, aspect_col)
    Returns a dict row.
    """
    row = {
        "music_sentiment":         -1,
        "acting_sentiment":        -1,
        "storytelling_sentiment":  -1,
        "cinematography_sentiment":-1,
        "is_synthetic":             1,
    }
    texts = []
    for i, (text, sentiment, col) in enumerate(clauses):
        texts.append(text)
        row[col] = sentiment

    connector = random.choice(CONNECTORS)
    opener    = random.choice(OPENERS)
    full_text = f"{opener}{f' {connector} '.join(texts)}".strip()
    row["text"] = full_text
    return row

rows = []

aspect_map = {
    "music":          (MUSIC,          "music_sentiment"),
    "acting":         (ACTING,         "acting_sentiment"),
    "story":          (STORY,          "storytelling_sentiment"),
    "cinematography": (CINEMATOGRAPHY, "cinematography_sentiment"),
}

aspects = list(aspect_map.keys())

# ── 1. Pure Neutral examples for each aspect (80 rows) ───────────────────────
for asp_name, (bank, col) in aspect_map.items():
    for _ in range(20):
        clause_text, sentiment = pick(bank, sentiment=2)
        rows.append({
            "text": clause_text,
            col: sentiment,
            "music_sentiment":         -1 if col != "music_sentiment"         else sentiment,
            "acting_sentiment":        -1 if col != "acting_sentiment"        else sentiment,
            "storytelling_sentiment":  -1 if col != "storytelling_sentiment"  else sentiment,
            "cinematography_sentiment":-1 if col != "cinematography_sentiment"else sentiment,
            "is_synthetic": 1,
        })

# ── 2. Two-aspect mixed combos (160 rows) ────────────────────────────────────
two_aspect_pairs = [
    ("music",   "acting"),
    ("music",   "story"),
    ("acting",  "story"),
    ("acting",  "cinematography"),
    ("story",   "cinematography"),
    ("music",   "cinematography"),
]
sentiments = [0, 1, 2]

for (a1, a2) in two_aspect_pairs:
    bank1, col1 = aspect_map[a1]
    bank2, col2 = aspect_map[a2]
    for s1, s2 in [(0,2),(1,2),(2,0),(2,1),(2,2),(0,1),(1,0)]:
        t1, _ = pick(bank1, s1)
        t2, _ = pick(bank2, s2)
        row = {
            "music_sentiment":         -1,
            "acting_sentiment":        -1,
            "storytelling_sentiment":  -1,
            "cinematography_sentiment":-1,
            "is_synthetic":             1,
        }
        row[col1] = s1
        row[col2] = s2
        conn = random.choice(CONNECTORS)
        opener = random.choice(OPENERS)
        row["text"] = f"{opener}{t1} {conn} {t2}".strip()
        rows.append(row)

# ── 3. Three-aspect mixed combos (90 rows) ────────────────────────────────────
three_aspect_sets = [
    ("music",   "acting",  "story"),
    ("music",   "acting",  "cinematography"),
    ("acting",  "story",   "cinematography"),
]
for (a1, a2, a3) in three_aspect_sets:
    bank1, col1 = aspect_map[a1]
    bank2, col2 = aspect_map[a2]
    bank3, col3 = aspect_map[a3]
    # Mix sentiments: a few each combo focusing on Neutral in at least one
    for s1, s2, s3 in [(0,2,1),(2,0,1),(1,2,0),(2,2,0),(0,1,2),(2,1,0),(1,0,2),(0,0,2),(1,1,2),(2,0,0)]:
        t1, _ = pick(bank1, s1)
        t2, _ = pick(bank2, s2)
        t3, _ = pick(bank3, s3)
        row = {
            "music_sentiment":         -1,
            "acting_sentiment":        -1,
            "storytelling_sentiment":  -1,
            "cinematography_sentiment":-1,
            "is_synthetic":             1,
        }
        row[col1] = s1
        row[col2] = s2
        row[col3] = s3
        c1 = random.choice(CONNECTORS)
        c2 = random.choice(CONNECTORS)
        opener = random.choice(OPENERS)
        row["text"] = f"{opener}{t1} {c1} {t2} {c2} {t3}".strip()
        rows.append(row)

# ── 4. All-four-aspect sentences (20 rows) ────────────────────────────────────
for _ in range(20):
    sentiments_4 = random.choices([0,1,2], k=4)
    t_m, _ = pick(MUSIC,          sentiments_4[0])
    t_a, _ = pick(ACTING,         sentiments_4[1])
    t_s, _ = pick(STORY,          sentiments_4[2])
    t_c, _ = pick(CINEMATOGRAPHY, sentiments_4[3])
    connectors = [random.choice(CONNECTORS) for _ in range(3)]
    opener = random.choice(OPENERS)
    row = {
        "text": f"{opener}{t_m} {connectors[0]} {t_a} {connectors[1]} {t_s} {connectors[2]} {t_c}".strip(),
        "music_sentiment":          sentiments_4[0],
        "acting_sentiment":         sentiments_4[1],
        "storytelling_sentiment":   sentiments_4[2],
        "cinematography_sentiment": sentiments_4[3],
        "is_synthetic":             1,
    }
    rows.append(row)

# ── Build and save ────────────────────────────────────────────────────────────
out_df = pd.DataFrame(rows)
out_df = out_df[[
    "text",
    "music_sentiment",
    "acting_sentiment",
    "storytelling_sentiment",
    "cinematography_sentiment",
    "is_synthetic",
]]

os.makedirs("data", exist_ok=True)
out_path = "data/mixed_sentiment_boost.csv"
out_df.to_csv(out_path, index=False)

print(f"Generated {len(out_df)} mixed-sentiment rows -> {out_path}")
print("\nSentiment distribution per aspect:")
for col in ["music_sentiment","acting_sentiment","storytelling_sentiment","cinematography_sentiment"]:
    sub = out_df[out_df[col] != -1][col].value_counts().sort_index()
    label = {0:"Pos",1:"Neg",2:"Neu"}
    dist = " | ".join([f"{label[int(k)]}: {v}" for k,v in sub.items()])
    print(f"  {col:<28}: {dist}")

print("\nSample rows:")
print(out_df.sample(10, random_state=1)[["text","music_sentiment","acting_sentiment","storytelling_sentiment","cinematography_sentiment"]].to_string())
