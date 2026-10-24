"""
augment_acting_neutral.py
--------------------------
Generates synthetic Acting-Neutral training examples using two techniques:

  1. Template expansion  -- fills hand-crafted lukewarm Acting templates with
     actor/film name variants from the corpus.

  2. Paraphrase augmentation -- applies basic lexical substitutions to the
     existing real Acting-Neutral examples to multiply them.

Critical design decisions
~~~~~~~~~~~~~~~~~~~~~~~~~
* Every generated row is tagged with template_id and is_synthetic=1.
  train.py uses template_id as a GROUP KEY so that all near-duplicates
  from the same template backbone land in the SAME fold — preventing the
  model from seeing a template at train time and evaluating on a trivial
  lexical variant of it at test time (template leakage).

* Real paraphrase rows get template_id='real_aug_{i}' (one per source
  sentence) so they are also group-isolated from each other.

* Default --cap 200 prevents synthetic rows from overwhelming the 15 real
  ones at an 85:1 ratio. The cap samples proportionally across templates.

Usage (from project root):
    python src/augment_acting_neutral.py            # default cap=200
    python src/augment_acting_neutral.py --cap 300  # allow more
    python src/augment_acting_neutral.py --cap 0    # no cap (all 1260)

Output:
    data/acting_neutral_augmented.csv  -- rows in annotated_dataset.csv schema
                                          PLUS template_id, is_synthetic columns

After reviewing:
    copy data\acting_neutral_augmented.csv data\minority_examples.csv
    python src/add_approved.py
    python src/train.py --model_name ./xlm-roberta-tanglish
"""

import os
import re
import random
import argparse
import pandas as pd

random.seed(42)

ASPECTS  = ["music", "acting", "storytelling", "cinematography"]
MAIN_CSV = os.path.join("data", "annotated_dataset.csv")
OUT_CSV  = os.path.join("data", "acting_neutral_augmented.csv")

# ── Template bank for Acting-Neutral ─────────────────────────────────────────
# These express lukewarm, mixed or "not bad but not great" acting opinions.
# {actor} and {film} are filled from real names extracted from the corpus.

TEMPLATES = [
    "{actor} acting okay dhan, not great but not bad either.",
    "{actor} performance average level mattum irundhudhu.",
    "{actor} nadippu paravaayilla, but nothing extraordinary.",
    "{actor} did an okay job, nothing to write home about.",
    "{actor} acting sari thaan, expectation vera level la irundha.",
    "{actor} performance decent, but the character didn't have much scope.",
    "{actor} acting not bad but not impressive also.",
    "{actor} okay la nadichirukaar, but the role was weak.",
    "Cast performance average, {actor} va thavira baaki ok.",
    "{actor} acting paarkalave paravaayillai, but didn't stand out.",
    "{actor} did what was required, nothing more.",
    "{actor} performance mediocre but fits the role.",
    "{actor} acting suit aagudhu but not memorable.",
    "Hero acting okay level dhan, heroine decent.",
    "Acting department average but doesn't hurt the film.",
    "Cast performance decent la irundhudhu, not the highlight though.",
    "{actor} la expectations irundhudhu, but average performance dhan.",
    "{actor} role ku suit aagudhu but not showcasing full potential.",
    "Acting paravaayillai but nothing spectacular from {actor}.",
    "{actor} performance neither impressive nor disappointing.",
    "{actor} nadippu average, screenplay dhan weak.",
    "{actor} acted okay, character ku vendum pola irundhudhu.",
    "Performance okay, but {actor} has done much better before.",
    "{actor} decent performance, screen time limited.",
    "Cast performance is passable, {actor} stands out slightly.",
    "{actor} acting not his best but acceptable for the role.",
    "{actor} did okay but the role didn't challenge him.",
    "Performance wise {actor} average, story thaan save panna mudiyala.",
    "{actor} action okay but emotional scenes average.",
    "Acting so-so from most of the cast, {actor} slightly better.",
]

ACTOR_NAMES = [
    "Vijay", "Ajith", "Rajini", "Dhanush", "Vikram", "Karthi",
    "Sivakarthikeyan", "Surya", "Vishal", "Arya", "STR", "Simbu",
    "Jiiva", "Jai", "Siddharth", "GV Prakash", "Atharvaa",
    "Trisha", "Nayanthara", "Anushka", "Samantha", "Keerthy Suresh",
    "Rashmika", "Aishwarya Rajesh", "Aparna Balamurali",
    "Hero", "Heroine", "Actor",  # generic fallbacks
]

PARAPHRASE_MAP = {
    r"\bokay\b":          ["ok", "okk", "ok dhan", "sari dhan"],
    r"\bparavaayillai\b": ["paravailla", "paravaayilla", "not bad"],
    r"\baverage\b":       ["average level", "so so", "mediocre", "middle la"],
    r"\bdecent\b":        ["sari dhaan", "not bad", "okay okay"],
    r"\bnot bad\b":       ["paravaayilla", "okk okk", "not great not bad"],
    r"\bnot great\b":     ["not impressive", "nothing special", "average dhaan"],
    r"\bsari thaan\b":    ["average dhan", "okay dhan", "so so"],
}


def paraphrase(text: str) -> str:
    """Apply a random subset of the substitution map to diversify a template."""
    result = text
    items = list(PARAPHRASE_MAP.items())
    random.shuffle(items)
    for pattern, options in items[:random.randint(1, 3)]:
        result = re.sub(pattern, random.choice(options), result, flags=re.IGNORECASE)
    return result


def build_row(text: str, template_id: str, is_synthetic: int = 1) -> dict:
    """Build a full annotated_dataset.csv-compatible row for Acting-Neutral.

    Extra columns:
      template_id  -- group key used by train.py for group-aware fold splitting.
                      All rows sharing a template_id are assigned to the SAME
                      fold, preventing near-duplicate leakage.
      is_synthetic -- 1 for generated rows, 0 for real ones (real rows are not
                      written by this script; this flag is for augmented real
                      paraphrases).
    """
    row = {
        "text":              text,
        "category":          "Mixed_feelings",
        "overall_sentiment": 2,
        "cleaned_text":      text,
        "emoji_pos":         0.0,
        "emoji_neg":         0.0,
        "emoji_neu":         0.0,
        "emoji_total":       0.0,
        "template_id":       template_id,
        "is_synthetic":      is_synthetic,
    }
    for asp in ASPECTS:
        if asp == "acting":
            row[f"{asp}_present"]   = 1
            row[f"{asp}_sentiment"] = 2   # Neutral
        else:
            row[f"{asp}_present"]   = 0
            row[f"{asp}_sentiment"] = -1
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cap", type=int, default=200,
        help="Max synthetic rows to keep (0 = no cap). Default 200 avoids an "
             "85:1 synthetic:real ratio that would make the Neutral class "
             "representation purely templated in the model's feature space."
    )
    args = parser.parse_args()

    # ── Load existing texts to avoid duplicates ────────────────────────────
    existing_texts: set = set()
    if os.path.exists(MAIN_CSV):
        df_existing = pd.read_csv(MAIN_CSV)
        existing_texts = set(
            df_existing["cleaned_text"].str.lower().str.strip().dropna()
        )
        neutral_acting_count = (df_existing["acting_sentiment"] == 2).sum()
        print(f"[INFO] Current Acting-Neutral examples in dataset: {neutral_acting_count}")

    # ── 1. Template expansion (30 templates × 28 actors × 4 variants) ─────
    # Each template gets its own template_id so train.py can group-split.
    template_rows: dict[str, list] = {}   # template_id -> list of row dicts
    seen_texts: set = set()

    for t_idx, template in enumerate(TEMPLATES):
        tid = f"tmpl_{t_idx:02d}"         # e.g. 'tmpl_00', 'tmpl_01', ...
        template_rows[tid] = []
        for actor in ACTOR_NAMES:
            base = template.replace("{actor}", actor).replace("{film}", "the film")
            variants = [base] + [paraphrase(base) for _ in range(3)]
            for text in variants:
                text_lower = text.lower().strip()
                if text_lower in existing_texts or text_lower in seen_texts:
                    continue
                seen_texts.add(text_lower)
                template_rows[tid].append(build_row(text, template_id=tid, is_synthetic=1))

    # ── 2. Paraphrase existing real Acting-Neutral examples ───────────────
    # Each source sentence is its own group so its paraphrases don't leak.
    real_aug_rows: list = []
    if os.path.exists(MAIN_CSV):
        df_existing = pd.read_csv(MAIN_CSV)
        acting_neutral = (
            df_existing[df_existing["acting_sentiment"] == 2]["cleaned_text"].dropna()
        )
        print(f"[INFO] Augmenting {len(acting_neutral)} real Acting-Neutral examples "
              f"x4 paraphrases (each source = its own group)...")
        for r_idx, orig_text in enumerate(acting_neutral):
            tid = f"real_aug_{r_idx:03d}"
            for _ in range(4):
                variant  = paraphrase(str(orig_text))
                v_lower  = variant.lower().strip()
                if v_lower in existing_texts or v_lower in seen_texts:
                    continue
                seen_texts.add(v_lower)
                real_aug_rows.append(build_row(variant, template_id=tid, is_synthetic=1))

    # ── 3. Apply cap (proportional across templates) ───────────────────────
    all_template_rows = [row for rows in template_rows.values() for row in rows]
    total_tmpl = len(all_template_rows)
    total_real_aug = len(real_aug_rows)
    total_raw = total_tmpl + total_real_aug

    if args.cap > 0 and total_raw > args.cap:
        # Reserve up to 20% of cap for real-augmented rows (they are higher quality)
        real_aug_budget = min(total_real_aug, max(1, args.cap // 5))
        tmpl_budget     = args.cap - real_aug_budget

        # Sample proportionally across template groups to preserve diversity
        sampled_tmpl_rows: list = []
        tids = list(template_rows.keys())
        per_tmpl = max(1, tmpl_budget // len(tids))
        for tid in tids:
            sampled_tmpl_rows.extend(template_rows[tid][:per_tmpl])
        # top-up if rounding left budget spare
        remaining = tmpl_budget - len(sampled_tmpl_rows)
        for tid in tids:
            if remaining <= 0:
                break
            extras = template_rows[tid][per_tmpl: per_tmpl + remaining]
            sampled_tmpl_rows.extend(extras)
            remaining -= len(extras)

        sampled_real_aug = real_aug_rows[:real_aug_budget]
        generated_rows   = sampled_tmpl_rows + sampled_real_aug
        print(f"[INFO] Cap={args.cap}: kept {len(sampled_tmpl_rows)} template rows "
              f"+ {len(sampled_real_aug)} real-aug rows (from {total_raw} total).")
    else:
        generated_rows = all_template_rows + real_aug_rows
        if args.cap == 0:
            print(f"[INFO] No cap applied. Using all {total_raw} rows.")

    # ── 4. Save ───────────────────────────────────────────────────────────
    df_out = pd.DataFrame(generated_rows).drop_duplicates(subset=["cleaned_text"])
    df_out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"\n[DONE] Generated {len(df_out)} Acting-Neutral augmented rows.")
    print(f"       Saved to: {OUT_CSV}")
    print()

    # Per-template summary so you can spot which templates generate bad output
    print("  Per-template row counts (in output):")
    tid_counts = df_out["template_id"].value_counts().sort_index()
    for tid, cnt in tid_counts.items():
        # Find source template text for this tid
        if tid.startswith("tmpl_"):
            idx = int(tid.split("_")[1])
            src = TEMPLATES[idx][:70] + "..."
        else:
            src = "(real-sentence paraphrase)"
        print(f"    {tid}: {cnt:>3} rows  | {src}")

    print()
    print("NEXT STEPS:")
    print("  1. Skim data/acting_neutral_augmented.csv -- mark bad template rows")
    print("     for deletion (the per-template breakdown above helps locate them).")
    print("  2. Copy to data/minority_examples.csv, then run:")
    print("       python src/add_approved.py")
    print("  3. Retrain:")
    print("       python src/train.py --model_name ./xlm-roberta-tanglish")
    print()
    print("NOTE: train.py will use the template_id column for GROUP-AWARE fold")
    print("      splitting automatically -- no action needed on your side.")

    # ─────────────────────────────────────────────────────────────────────────
    # OPTIONAL: Back-translation via Groq LLM
    # Uncomment the block below if you have a GROQ_API_KEY and want
    # higher-quality paraphrases beyond simple lexical substitution.
    # ─────────────────────────────────────────────────────────────────────────
    # import os as _os
    # from groq import Groq
    #
    # def back_translate(text: str, client) -> str:
    #     prompt = (
    #         f"You are a Tamil movie review writer who writes in Tanglish "
    #         f"(Tamil mixed with English). Paraphrase the following neutral "
    #         f"acting review in a natural Tanglish style, keeping the sentiment "
    #         f"lukewarm/neutral (not positive, not negative):\n\n\"{text}\"\n\n"
    #         f"Return ONLY the paraphrased sentence, no explanation."
    #     )
    #     resp = client.chat.completions.create(
    #         model="llama3-8b-8192",
    #         messages=[{"role": "user", "content": prompt}],
    #         max_tokens=80,
    #     )
    #     return resp.choices[0].message.content.strip().strip('"')
    #
    # groq_key = _os.environ.get("GROQ_API_KEY")
    # if groq_key:
    #     client   = Groq(api_key=groq_key)
    #     bt_rows  = []
    #     for r_idx, orig in enumerate(acting_neutral):
    #         try:
    #             bt_text = back_translate(str(orig), client)
    #             # back-translated rows each get their own group
    #             bt_rows.append(build_row(bt_text, template_id=f"bt_{r_idx:03d}", is_synthetic=1))
    #         except Exception as e:
    #             print(f"  [WARN] back-translate failed: {e}")
    #     if bt_rows:
    #         bt_df  = pd.DataFrame(bt_rows)
    #         df_out = pd.concat([df_out, bt_df], ignore_index=True).drop_duplicates(subset=["cleaned_text"])
    #         df_out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    #         print(f"  [INFO] Added {len(bt_rows)} back-translated rows. Total: {len(df_out)}")


if __name__ == "__main__":
    main()
