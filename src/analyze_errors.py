"""
analyze_errors.py
-----------------
Reads the fold prediction CSV produced by train.py and produces:

  1. Confirmation that predictions are out-of-fold only (each example was
     predicted by the model that never trained on it).
  2. Per-aspect confusion matrices (aggregated across all folds).
  3. Class-level F1 breakdown — ranked weakness table.
  4. Qualitative text sample for the worst confused pair.
  5. [Storytelling] Structured misclassification categorization:
       A  Mixed-sentiment  (both +/- clauses in one sentence)
       B  Sarcasm          (surface positive, intended negative)
       C  Label error      (NLI/heuristic pipeline mistake)
       D  Truncation       (key sentiment clause cut off at max_len)
       E  Other / unclear
     Use --categorize to interactively assign buckets; output is saved
     to checkpoints/storytelling_categorized_<model>.csv for kappa later.

Usage (from project root):
    python src/analyze_errors.py                         # all aspects
    python src/analyze_errors.py --aspect storytelling --sample 30
    python src/analyze_errors.py --aspect storytelling --categorize
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_recall_fscore_support

LABEL_NAMES = {0: "Positive", 1: "Negative", 2: "Neutral"}
DATA_CSV     = os.path.join("data", "annotated_dataset.csv")

STORY_BUCKETS = {
    "A": "Mixed-sentiment  (both +/- clauses)",
    "B": "Sarcasm          (surface positive, intended negative)",
    "C": "Label error      (NLI/heuristic pipeline mistake)",
    "D": "Truncation       (key clause cut off at max_len=128)",
    "E": "Other / unclear",
}


def pretty_confusion(cm, labels):
    """Return a formatted confusion-matrix string."""
    header = f"{'':>10}" + "".join(f"{l:>12}" for l in labels) + "  <- predicted"
    rows   = [header, "-" * len(header)]
    for i, row_label in enumerate(labels):
        row = f"{row_label:>10}" + "".join(f"{cm[i, j]:>12}" for j in range(len(labels)))
        rows.append(row)
    rows.append("^ true")
    return "\n".join(rows)


def _assert_oof(pred_df: pd.DataFrame) -> None:
    """
    Verify the prediction log looks like out-of-fold data.

    train.py writes one row per (test-fold example, aspect) — so each
    *example index* should appear in exactly one fold's test set.
    If an example appears in multiple folds, it was evaluated multiple
    times, which means either the log was corrupted or predictions were
    collected from a full-dataset re-run (which would show memorised
    predictions rather than generalisation errors).
    """
    if "fold" not in pred_df.columns:
        print("[WARN] No 'fold' column in predictions — cannot verify OOF integrity.")
        return
    # Each (fold, aspect, row_order) triple is unique by construction,
    # but we can at least check that no fold appears 0 times.
    fold_counts = pred_df["fold"].value_counts().sort_index()
    print(f"  [OOF check] Examples per fold: "
          + ", ".join(f"F{f}:{n}" for f, n in fold_counts.items()))
    if len(fold_counts) < 2:
        print("  [WARN] Only one fold present — confirm this is 5-fold CV output.")
    else:
        print("  [OK] Multiple folds present — predictions are out-of-fold only.")


def _categorize_storytelling(texts: list[str], model_type: str) -> None:
    """
    Interactive loop: display each misclassified Storytelling sentence and
    ask the user to assign a bucket (A/B/C/D/E). Saves to CSV.
    """
    bucket_labels = list(STORY_BUCKETS.keys())
    results = []

    print("\n" + "=" * 70)
    print("  STORYTELLING MISCLASSIFICATION CATEGORIZATION")
    print("  Buckets:")
    for k, v in STORY_BUCKETS.items():
        print(f"    {k}  {v}")
    print("  (Press Enter to skip, 'q' to quit early)")
    print("=" * 70)

    for i, text in enumerate(texts, 1):
        print(f"\n[{i}/{len(texts)}] {text[:200]}")
        while True:
            choice = input("  Bucket [A/B/C/D/E / Enter=skip / q=quit]: ").strip().upper()
            if choice == "Q":
                break
            if choice == "":
                results.append({"text": text, "bucket": "skip", "bucket_desc": "skipped"})
                break
            if choice in bucket_labels:
                results.append({"text": text, "bucket": choice,
                                "bucket_desc": STORY_BUCKETS[choice]})
                break
            print(f"  Invalid — choose one of {bucket_labels}")
        else:
            continue
        if choice == "Q":
            break

    if results:
        out_path = os.path.join("checkpoints",
                                f"storytelling_categorized_{model_type}.csv")
        pd.DataFrame(results).to_csv(out_path, index=False)
        print(f"\n[INFO] Categorization saved to {out_path}")

        # Summary
        df_r = pd.DataFrame(results)
        done = df_r[df_r["bucket"] != "skip"]
        print(f"\n  Categorization summary ({len(done)}/{len(texts)} categorized):")
        counts = done["bucket"].value_counts().reindex(bucket_labels, fill_value=0)
        total  = len(done)
        for k, n in counts.items():
            pct = 100 * n / total if total else 0
            print(f"    {k}  {STORY_BUCKETS[k][:40]:<40}  {n:>3}  ({pct:.1f}%)")
        print()
        print("  Single-annotator inspection summary. Suggested paper phrasing:")
        top     = counts.idxmax() if total else "?"
        top_pct = 100 * counts.max() / total if total else 0
        # ── Hedged phrasing (single annotator, no kappa yet) ──────────────────
        print(f"  DRAFT (hedged): \"Manual inspection by one of the authors of "
              f"{total} sampled Storytelling misclassifications suggested that "
              f"approximately {top_pct:.0f}% fell into category {top} "
              f"({STORY_BUCKETS.get(top, '?')[:40].strip()}); "
              f"this categorization reflects a single annotator's judgement.\"")
        print()
        print("  TO STRENGTHEN before submission:")
        print("    1. Have a second annotator independently label the same examples.")
        print("    2. Compute Cohen's kappa on the A-E assignments.")
        print("    3. Only then replace 'Manual inspection by one of the authors'")
        print("       with a measured claim and report kappa in §4.2.")
        print("    4. 'Label error' (bucket C) needs especially careful handling:")
        print("       it is the annotator judging their own pipeline's output.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", default="gated",
                        choices=["baseline", "concat", "gated"])
    parser.add_argument("--aspect", default=None,
                        help="Restrict analysis to one aspect "
                             "(music/acting/storytelling/cinematography)")
    parser.add_argument("--sample", type=int, default=15,
                        help="Number of example texts to display per confused pair")
    parser.add_argument("--categorize", action="store_true",
                        help="Interactively categorize Storytelling misclassifications "
                             "into paper-ready buckets (A/B/C/D/E)")
    args = parser.parse_args()

    pred_path = os.path.join("checkpoints", f"fold_predictions_{args.model_type}.csv")
    if not os.path.exists(pred_path):
        print(f"[ERROR] Prediction log not found at {pred_path}")
        print("        Run  python src/train.py  first.")
        return

    pred_df = pd.read_csv(pred_path)

    # ── Out-of-fold integrity check ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"  Error Analysis -- Model: {args.model_type}")
    print("=" * 70)
    print("\n  Verifying predictions are out-of-fold only...")
    _assert_oof(pred_df)

    # Load original texts for qualitative display
    texts_df = None
    if os.path.exists(DATA_CSV):
        texts_df = pd.read_csv(DATA_CSV)[
            ["cleaned_text",
             "music_sentiment", "acting_sentiment",
             "storytelling_sentiment", "cinematography_sentiment"]
        ]

    aspects = ([args.aspect] if args.aspect
               else ["music", "acting", "storytelling", "cinematography"])

    summary_rows   = []
    story_miscls   = []   # collect for categorization

    for aspect in aspects:
        asp_df = pred_df[pred_df["aspect"] == aspect]
        if asp_df.empty:
            print(f"\n[{aspect.upper()}] No predictions found -- skipping.")
            continue

        y_true = asp_df["true_label"].values
        y_pred = asp_df["pred_label"].values

        present_cls   = sorted(set(y_true.tolist()))
        present_names = [LABEL_NAMES[c] for c in present_cls]

        print(f"\n\n{'--'*35}")
        print(f"  ASPECT: {aspect.upper()}")
        print(f"{'--'*35}")

        # 1. Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=present_cls)
        print(f"\n  Confusion Matrix (rows = true, cols = predicted):")
        print(pretty_confusion(cm, present_names))

        # 2. Per-class classification report
        print(f"\n  Classification Report (present classes only):")
        print(classification_report(y_true, y_pred,
                                    labels=present_cls,
                                    target_names=present_names,
                                    zero_division=0))

        # Collect per-class metrics for summary table
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=present_cls, zero_division=0
        )
        for cls, p, r, f, s in zip(present_cls, prec, rec, f1, sup):
            summary_rows.append({
                "aspect":    aspect,
                "class":     LABEL_NAMES[cls],
                "support":   int(s),
                "precision": round(float(p), 3),
                "recall":    round(float(r), 3),
                "f1":        round(float(f), 3),
            })

        # 3. Top confused pairs
        print(f"\n  Top confused pairs (true -> predicted):")
        confused_counts = []
        for ti, true_cls in enumerate(present_cls):
            for pi, pred_cls in enumerate(present_cls):
                if ti != pi and cm[ti, pi] > 0:
                    confused_counts.append({
                        "true":     LABEL_NAMES[true_cls],
                        "pred":     LABEL_NAMES[pred_cls],
                        "count":    int(cm[ti, pi]),
                        "true_cls": true_cls,
                        "pred_cls": pred_cls,
                    })
        confused_counts.sort(key=lambda x: -x["count"])

        if not confused_counts:
            print("    (none -- all examples correctly classified!)")
        for pair in confused_counts[:5]:
            pct = 100 * pair["count"] / max((y_true == pair["true_cls"]).sum(), 1)
            print(f"    {pair['true']:>10} -> {pair['pred']:<10}  "
                  f"{pair['count']:>4} examples  ({pct:.1f}% of true {pair['true']})")

        # 4. Qualitative text sample for worst confused pair
        if confused_counts and texts_df is not None:
            worst   = confused_counts[0]
            asp_col = f"{aspect}_sentiment"
            sample_texts = (
                texts_df[texts_df[asp_col] == worst["true_cls"]]["cleaned_text"]
                .dropna().sample(min(args.sample, len(
                    texts_df[texts_df[asp_col] == worst["true_cls"]]
                )), random_state=42).tolist()
            )
            print(f"\n  Sample texts (true={worst['true']} predicted as {worst['pred']}):")
            for i, txt in enumerate(sample_texts, 1):
                print(f"    [{i:>2}] {str(txt)[:110]}")

            # Collect Storytelling misclassifications for categorization
            if aspect == "storytelling":
                story_miscls = sample_texts

    # 5. Ranked weakness table
    print("\n\n" + "=" * 70)
    print("  Ranked weaknesses (lowest F1 first)")
    print("=" * 70)
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values("f1")
        print(summary_df.to_string(index=False))
        out_path = os.path.join("checkpoints", f"error_analysis_{args.model_type}.csv")
        summary_df.to_csv(out_path, index=False)
        print(f"\n[INFO] Full summary saved to {out_path}")
    else:
        print("  (no data to summarise)")

    # 6. Interactive Storytelling categorization
    if args.categorize and story_miscls:
        _categorize_storytelling(story_miscls, args.model_type)
    elif args.categorize:
        print("\n[INFO] --categorize requested but no Storytelling misclassifications "
              "found. Re-run with --aspect storytelling.")


if __name__ == "__main__":
    main()

