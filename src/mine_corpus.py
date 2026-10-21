"""
mine_corpus.py
--------------
Mines tanglish_corpus.jsonl for candidate negative/neutral examples
per aspect using keyword heuristics, then saves them to a review file
so you can quickly approve or reject each sentence.

Usage:
    python src/mine_corpus.py

Output:
    data/mined_candidates.csv   -- all candidates found (for review)
    data/reviewed_approved.csv  -- copy approved ones here to merge
"""

import os
import json
import re
import pandas as pd
from tqdm import tqdm

CORPUS_FILE  = "tanglish_corpus.jsonl"
OUTPUT_FILE  = "data/mined_candidates.csv"
EXISTING_CSV = "data/annotated_dataset.csv"

# ── Negative & Neutral keyword patterns per aspect ─────────────────────────
NEGATIVE_PATTERNS = {
    "music": [
        r"\bbgm\b.*\b(mokka|worst|bad|boring|pathetic|weak|waste|sucks|terrible|horrible|useless|worst|disappoint)\b",
        r"\b(mokka|worst|bad|boring|pathetic|weak|waste|terrible|horrible|disappoint)\b.*\bbgm\b",
        r"\b(music|song|paatu|isai|bgm|album|background score)\b.*\b(mokka|worst|bad|boring|pathetic|weak|flop|waste|terrible|horrible|disappoint|illaye|nalla illa|suit aagala|not good|not great|not impressive|not working|irritating|loud|mismatched|failed)\b",
        r"\b(mokka|worst|bad|boring|pathetic|weak|flop|waste|terrible|horrible|disappoint|nalla illa)\b.*\b(music|song|paatu|isai|bgm|album)\b",
        r"\bpaatu\b.*\b(nalla|seri|suit)\b.*\billa\b",
        r"\bmusic\b.*\b(not|no|never|without|zero|nil)\b",
        r"\b(songs|bgm|music|album)\b.*\b(skip|fast forward|mute|off)\b",
        r"\bmusic.*ruined\b",
        r"\b(bgm|music|songs)\b.*\b(annoying|irritating|cringe|forced|bad)\b",
        r"\bdisappoint.*\b(anirudh|yuvan|arr|rahman|gv|ghibran|santhosh|harris|imman)\b",
        r"\b(anirudh|yuvan|arr|rahman|gv|ghibran|santhosh|harris|imman)\b.*\bdisappoint\b",
    ],
    "acting": [
        r"\b(acting|nadippu|performance|nadikka)\b.*\b(mokka|worst|bad|boring|weak|flop|waste|terrible|horrible|disappoint|illaye|nalla illa|not good|not great|wooden|forced|fake|over acting|overacting|unconvincing|emotionless)\b",
        r"\b(mokka|worst|bad|boring|weak|flop|waste|terrible|horrible|disappoint|nalla illa|over acting|overacting)\b.*\b(acting|nadippu|performance)\b",
        r"\b(hero|heroine|actor|actress|cast|villain)\b.*\b(acting|nadippu|performance)\b.*\b(worst|bad|mokka|weak|fail|terrible|disappoint|nalla illa|not good)\b",
        r"\b(acting|nadippu)\b.*\bsuit aagala\b",
        r"\bover acting\b",
        r"\boveracting\b",
        r"\b(hero|heroine|actor|actress)\b.*\b(not suitable|miscast|lost|emotionless|robotic|wooden)\b",
        r"\bperformance.*\b(weak|terrible|bad|worst|disappoint)\b",
        r"\bnot.*acting\b",
        r"\b(cast|actor|heroine)\b.*\b(wasted|misused|miscast)\b",
    ],
    "storytelling": [
        r"\b(story|kadhai|screenplay|script|direction|director|plot|climax|scene|dialogue)\b.*\b(mokka|worst|bad|boring|weak|flop|waste|terrible|horrible|disappoint|illaye|nalla illa|not good|logic illaye|no logic|makes no sense|copy|copied|dragging|predictable|slow|dull)\b",
        r"\b(mokka|worst|bad|boring|weak|flop|waste|terrible|horrible|disappoint|nalla illa|no logic|logic illaye|copy|copied|dragging|predictable)\b.*\b(story|kadhai|screenplay|script|direction|plot|climax)\b",
        r"\b(second half|interval|climax|screenplay)\b.*\b(boring|waste|drag|slow|bad|terrible|disappoint|weak|mokka)\b",
        r"\bplot holes\b",
        r"\bno logic\b",
        r"\blogic\b.*\billaye\b",
        r"\bkadhai\b.*\b(boring|waste|mokka|weak|bad|illaye)\b",
        r"\bscreenplay\b.*\b(boring|dragging|weak|bad|terrible|predictable)\b",
        r"\bdirection\b.*\b(bad|worst|weak|terrible|fail|disappoint)\b",
        r"\bstory\b.*\b(copy|copied|no sense|makes no sense|boring|weak|bad)\b",
        r"\btime waste\b",
        r"\bthokkam\b.*\b(varuthu|vandhu)\b",
        r"\bpadam\b.*\b(boring|mokka|worst|bad|weak|logic illaye)\b",
    ],
    "cinematography": [
        r"\b(vfx|graphics|cg|visual|cinematography|camera|dop|editing|colour grading|color grading|shots)\b.*\b(mokka|worst|bad|boring|weak|flop|waste|terrible|horrible|disappoint|pathetic|poor|cheap|fake|dull|flat)\b",
        r"\b(mokka|worst|bad|boring|weak|flop|waste|terrible|horrible|disappoint|pathetic|poor|cheap|fake)\b.*\b(vfx|graphics|cg|visual|cinematography|camera|dop|editing)\b",
        r"\bvfx\b.*\b(pathetic|bad|terrible|worst|poor|cheap|fake|student project|low quality)\b",
        r"\b(visuals|graphics)\b.*\b(bad|worst|pathetic|poor|terrible|cheap|fake|disappoint)\b",
        r"\bcinematography\b.*\b(bad|boring|dull|flat|poor|dark|unclear)\b",
        r"\bediting\b.*\b(bad|worst|choppy|poor|terrible|random|jump)\b",
        r"\bcamera\b.*\b(bad|boring|dull|flat|basic|no creativity)\b",
    ],
}

NEUTRAL_PATTERNS = {
    "music": [
        r"\b(music|songs|bgm|paatu|album)\b.*\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|nothing memorable|passable|mediocre|ordinary|just okay)\b",
        r"\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|passable|mediocre)\b.*\b(music|songs|bgm|paatu|album)\b",
    ],
    "acting": [
        r"\b(acting|nadippu|performance)\b.*\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|passable|mediocre|ordinary|just okay)\b",
        r"\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|passable|mediocre)\b.*\b(acting|nadippu|performance)\b",
        # Tanglish-specific lukewarm acting patterns
        r"\b(acting|nadippu|performance)\b.*\bparavaayill(ai|a)\b",
        r"\bparavaayill(ai|a)\b.*\b(acting|nadippu|performance)\b",
        r"\b(acting|nadippu)\b.*\bokay level\b",
        r"\bokay level\b.*\b(acting|nadippu)\b",
        r"\b(actor|hero|heroine|cast)\b.*\b(okay|ok|sari thaan|paravaayilla|average)\b.*\b(nadichirukaar|nadichirukanga|pannirukaar)\b",
        r"\b(acting|performance)\b.*\bsuit aagudhu\b",
        r"\b(hero|heroine|actor|cast)\b.*\b(average|okay|sari)\b.*\b(performance|nadippu)\b",
        r"\bacting department\b.*\b(average|okay|decent|paravaayilla)\b",
        r"\b(acting|performance)\b.*\bnothing (special|extraordinary|impressive|memorable)\b",
        r"\b(actor|hero)\b.*\b(didn.t|did not|doesnt|does not)\b.*\b(impress|stand out|shine|wow)\b",
    ],
    "storytelling": [
        r"\b(story|kadhai|screenplay|direction|plot)\b.*\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|passable|mediocre|ordinary|mixed)\b",
        r"\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|passable|mediocre)\b.*\b(story|kadhai|screenplay|direction|plot)\b",
    ],
    "cinematography": [
        r"\b(vfx|visuals|camera|cinematography|editing|graphics)\b.*\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|passable|mediocre|ordinary)\b",
        r"\b(average|okay|ok|decent|so so|sari thaan|not bad|not great|nothing special|passable|mediocre)\b.*\b(vfx|visuals|camera|cinematography|editing|graphics)\b",
    ],
}

def compile_patterns(pattern_dict):
    compiled = {}
    for aspect, patterns in pattern_dict.items():
        compiled[aspect] = [re.compile(p, re.IGNORECASE) for p in patterns]
    return compiled

def matches_any(text, compiled_patterns):
    for pattern in compiled_patterns:
        if pattern.search(text):
            return True
    return False

def main():
    if not os.path.exists(CORPUS_FILE):
        print(f"ERROR: Corpus file not found at '{CORPUS_FILE}'")
        print("Make sure you run this script from the project root directory.")
        return

    # Load existing texts to avoid duplicates
    existing_texts = set()
    if os.path.exists(EXISTING_CSV):
        df_existing = pd.read_csv(EXISTING_CSV)
        existing_texts = set(df_existing["cleaned_text"].str.lower().str.strip().tolist())
        print(f"Loaded {len(existing_texts)} existing texts to deduplicate against.")

    neg_compiled  = compile_patterns(NEGATIVE_PATTERNS)
    neu_compiled  = compile_patterns(NEUTRAL_PATTERNS)

    candidates = []

    print(f"\nScanning {CORPUS_FILE} for candidate negative/neutral examples...")
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="Mining corpus"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            text = obj.get("text", "").strip()
        except Exception:
            continue

        if not text or len(text) < 10 or len(text) > 300:
            continue

        # Skip if already in existing dataset
        if text.lower().strip() in existing_texts:
            continue

        # Check negative patterns
        for aspect in ["music", "acting", "storytelling", "cinematography"]:
            if matches_any(text, neg_compiled[aspect]):
                candidates.append({
                    "text": text,
                    "aspect": aspect,
                    "suggested_sentiment": "Negative (1)",
                    "approve": ""   # annotator fills: YES or NO
                })
                break  # avoid duplicating same sentence for multiple aspects

        # Check neutral patterns (only if not already caught as negative)
        else:
            for aspect in ["music", "acting", "storytelling", "cinematography"]:
                if matches_any(text, neu_compiled[aspect]):
                    candidates.append({
                        "text": text,
                        "aspect": aspect,
                        "suggested_sentiment": "Neutral (2)",
                        "approve": ""
                    })
                    break

    # Remove duplicate texts
    df_cand = pd.DataFrame(candidates).drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Show summary
    print(f"\n{'='*55}")
    print(f"  Mining Complete! Found {len(df_cand)} unique candidate sentences")
    print(f"{'='*55}")
    for asp in ["music", "acting", "storytelling", "cinematography"]:
        asp_df = df_cand[df_cand["aspect"] == asp]
        neg_count = len(asp_df[asp_df["suggested_sentiment"].str.startswith("Negative")])
        neu_count = len(asp_df[asp_df["suggested_sentiment"].str.startswith("Neutral")])
        print(f"  {asp.capitalize():<16}: {neg_count} Negative, {neu_count} Neutral candidates")

    df_cand.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\nSaved to: {OUTPUT_FILE}")
    print("\nNEXT STEPS:")
    print("  1. Open data/mined_candidates.csv in Excel or VS Code")
    print("  2. For each row, type YES in the 'approve' column if the label is correct")
    print("  3. Fix the 'suggested_sentiment' if the auto-label is wrong")
    print("  4. Save the file, then run: python src/add_approved.py")

if __name__ == "__main__":
    main()
