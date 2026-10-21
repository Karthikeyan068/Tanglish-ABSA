"""
review_candidates.py
--------------------
Interactive terminal-based reviewer for mined_candidates.csv.
Shows each candidate sentence and lets you approve/reject with
a single keypress. Saves progress automatically so you can stop
and resume anytime.

Usage:
    python src/review_candidates.py
    python src/review_candidates.py --aspect music      (review only music)
    python src/review_candidates.py --reset             (clear all approvals)
"""

import os
import sys
import argparse
import pandas as pd

CANDIDATES_CSV = "data/mined_candidates.csv"
ASPECTS = ["music", "acting", "storytelling", "cinematography"]
SENTIMENT_DISPLAY = {
    "Negative (1)": "\033[91mNEGATIVE\033[0m",  # red
    "Neutral (2)":  "\033[93mNEUTRAL\033[0m",   # yellow
    "Positive (0)": "\033[92mPOSITIVE\033[0m",  # green
}
ASPECT_COLORS = {
    "music":          "\033[94m",  # blue
    "acting":         "\033[95m",  # magenta
    "storytelling":   "\033[96m",  # cyan
    "cinematography": "\033[93m",  # yellow
}
RESET = "\033[0m"

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def print_header(current, total, aspect_filter, approved_so_far):
    print("=" * 65)
    print("  Tanglish Corpus Candidate Reviewer")
    print(f"  Progress : {current}/{total}   |   Approved so far: {approved_so_far}")
    if aspect_filter:
        print(f"  Filter   : {aspect_filter.upper()} only")
    print("=" * 65)

def print_controls():
    print("\n  Controls:")
    print("  \033[92m[Y]\033[0m Approve (label is correct)")
    print("  \033[91m[N]\033[0m Reject  (label is wrong / not relevant)")
    print("  \033[93m[S]\033[0m Skip    (unsure, decide later)")
    print("  \033[94m[C]\033[0m Change sentiment (fix the label before approving)")
    print("  \033[90m[Q]\033[0m Quit and save progress")
    print()

def get_input(prompt):
    try:
        return input(prompt).strip().lower()
    except (KeyboardInterrupt, EOFError):
        return "q"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aspect", choices=ASPECTS, help="Review only a specific aspect")
    parser.add_argument("--reset", action="store_true", help="Clear all existing approvals")
    args = parser.parse_args()

    if not os.path.exists(CANDIDATES_CSV):
        print(f"ERROR: {CANDIDATES_CSV} not found. Run mine_corpus.py first.")
        sys.exit(1)

    df = pd.read_csv(CANDIDATES_CSV)

    # Ensure columns exist
    if "approve" not in df.columns:
        df["approve"] = ""
    if "suggested_sentiment" not in df.columns:
        df["suggested_sentiment"] = "Negative (1)"

    df["approve"] = df["approve"].fillna("").astype(str)

    if args.reset:
        df["approve"] = ""
        df.to_csv(CANDIDATES_CSV, index=False)
        print("All approvals cleared.")
        return

    # Filter by aspect if requested
    if args.aspect:
        mask = df["aspect"] == args.aspect
    else:
        mask = pd.Series([True] * len(df))

    # Only show unreviewed rows (approve is empty or "S" for skip)
    unreviewed_mask = mask & df["approve"].isin(["", "S", "s"])
    indices = df[unreviewed_mask].index.tolist()

    total = len(indices)
    approved_count = len(df[df["approve"].str.upper() == "YES"])

    if total == 0:
        print("All candidates have been reviewed!")
        # Print summary
        print("\nFinal approval summary:")
        for asp in ASPECTS:
            asp_df = df[df["aspect"] == asp]
            yes = len(asp_df[asp_df["approve"].str.upper() == "YES"])
            no  = len(asp_df[asp_df["approve"].str.upper() == "NO"])
            skip = len(asp_df[~asp_df["approve"].str.upper().isin(["YES", "NO"])])
            print(f"  {asp.capitalize():<16}: Approved={yes}, Rejected={no}, Pending={skip}")
        print("\nRun: python src/add_approved.py  to merge into your dataset.")
        return

    print(f"\nFound {total} unreviewed candidates. Starting review...\n")
    print_controls()
    input("Press ENTER to begin...")

    for i, idx in enumerate(indices):
        row = df.loc[idx]
        text = str(row["text"])
        aspect = str(row["aspect"])
        sentiment = str(row["suggested_sentiment"])
        color = ASPECT_COLORS.get(aspect, "")
        sent_display = SENTIMENT_DISPLAY.get(sentiment, sentiment)

        clear()
        print_header(i + 1, total, args.aspect, approved_count)
        print()
        print(f"  Aspect    : {color}{aspect.upper()}{RESET}")
        print(f"  Sentiment : {sent_display}")
        print()
        print(f"  Text:")
        print(f"  \033[1m{text}\033[0m")
        print()
        print_controls()

        while True:
            choice = get_input("  Your choice > ")

            if choice == "y":
                df.at[idx, "approve"] = "YES"
                approved_count += 1
                break
            elif choice == "n":
                df.at[idx, "approve"] = "NO"
                break
            elif choice == "s":
                df.at[idx, "approve"] = "S"
                break
            elif choice == "c":
                print("\n  Change sentiment to:")
                print("  [1] Negative (1)")
                print("  [2] Neutral  (2)")
                print("  [0] Positive (0)")
                new_sent = get_input("  Enter number > ")
                mapping = {"1": "Negative (1)", "2": "Neutral (2)", "0": "Positive (0)"}
                if new_sent in mapping:
                    df.at[idx, "suggested_sentiment"] = mapping[new_sent]
                    sentiment = mapping[new_sent]
                    sent_display = SENTIMENT_DISPLAY[mapping[new_sent]]
                    print(f"  Sentiment changed to: {sent_display}")
                    print("  Now press [Y] to approve with the new label.")
                else:
                    print("  Invalid choice. Try again.")
            elif choice == "q":
                df.to_csv(CANDIDATES_CSV, index=False)
                print(f"\nProgress saved. Reviewed {i+1}/{total} sentences.")
                print(f"Total approved so far: {approved_count}")
                print("Run this script again anytime to continue.")
                return
            else:
                print("  Invalid key. Press Y, N, S, C, or Q.")

        # Save after every 10 reviews
        if (i + 1) % 10 == 0:
            df.to_csv(CANDIDATES_CSV, index=False)
            print(f"\n  [Auto-saved at {i+1}/{total}]")

    # Final save
    df.to_csv(CANDIDATES_CSV, index=False)
    clear()
    print("=" * 65)
    print("  Review Complete!")
    print("=" * 65)
    print(f"\n  Total approved: {approved_count}")
    print("\n  Approval summary per aspect:")
    for asp in ASPECTS:
        asp_df = df[df["aspect"] == asp]
        yes  = len(asp_df[asp_df["approve"].str.upper() == "YES"])
        no   = len(asp_df[asp_df["approve"].str.upper() == "NO"])
        skip = len(asp_df[~asp_df["approve"].str.upper().isin(["YES", "NO"])])
        print(f"    {asp.capitalize():<16}: Approved={yes}, Rejected={no}, Pending={skip}")

    print("\nNEXT: Run  python src/add_approved.py  to merge into your dataset.")

if __name__ == "__main__":
    main()
