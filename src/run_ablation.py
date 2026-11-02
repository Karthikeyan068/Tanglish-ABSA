"""
run_ablation.py
---------------
Runs the 3-condition ablation sweep in sequence and writes a summary table.

Conditions:
  1. Weighted Cross-Entropy  (focal_gamma=0.0, alpha=None)
  2. Focal Loss gamma=2      (focal_gamma=2.0, alpha=None)   <- default
  3. Focal + alpha=0.25      (focal_gamma=2.0, alpha=0.25)

Why three and not two:
  "Does focal loss help at all over weighted CE?" is a different question
  from "Does the alpha variant help over plain focal?"  Reviewers expect
  both questions answered in the ablation table.

Usage (from project root):
    python src/run_ablation.py
    python src/run_ablation.py --model_name ./xlm-roberta-tanglish
    python src/run_ablation.py --epochs 3  # quick smoke-test

Output:
    checkpoints/ablation_summary.csv   -- machine-readable
    Printed table                      -- copy-paste ready for LaTeX
"""

import os
import sys
import re
import argparse
import subprocess
import pandas as pd
from datetime import datetime

ABLATION_CONDITIONS = [
    {
        "label":       "Weighted CE (gamma=0)",
        "focal_gamma": 0.0,
        "focal_alpha": None,
        "note":        "Baseline: class-weighted cross-entropy, no focal modulation",
    },
    {
        "label":       "Focal (gamma=2)",
        "focal_gamma": 2.0,
        "focal_alpha": None,
        "note":        "Standard focal loss (Lin et al. 2017)",
    },
    {
        "label":       "Focal + alpha=0.25",
        "focal_gamma": 2.0,
        "focal_alpha": 0.25,
        "note":        "Class-balanced focal loss",
    },
]

# Regex to parse the summary lines printed by train.py
_RE_MEAN_F1    = re.compile(r"Mean Macro-F1:\s+([\d.]+)\s+\(\+/-\s+([\d.]+)\)")
_RE_POOLED_F1  = re.compile(r"Pooled macro-F1 \(all (\d+) real examples\):\s+([\d.]+)")
_RE_CI         = re.compile(r"Accuracy Wilson 95% CI:\s+\[([\d.]+),\s*([\d.]+)\]")


def parse_output(stdout: str) -> dict:
    """Extract key metrics from train.py stdout."""
    result = {}
    m = _RE_MEAN_F1.search(stdout)
    if m:
        result["mean_macro_f1"] = float(m.group(1))
        result["std_macro_f1"]  = float(m.group(2))

    m = _RE_POOLED_F1.search(stdout)
    if m:
        result["acting_real_n"]        = int(m.group(1))
        result["acting_real_pooled_f1"] = float(m.group(2))

    m = _RE_CI.search(stdout)
    if m:
        result["acting_real_ci_lo"] = float(m.group(1))
        result["acting_real_ci_hi"] = float(m.group(2))

    return result


def run_condition(cond: dict, base_args: list[str], dry: bool = False) -> dict:
    """Run one training condition and return parsed metrics."""
    cmd = [sys.executable, "src/train.py"] + base_args + [
        f"--focal_gamma={cond['focal_gamma']}",
    ]
    if cond["focal_alpha"] is not None:
        cmd.append(f"--focal_alpha={cond['focal_alpha']}")

    print(f"\n{'='*65}")
    print(f"  CONDITION: {cond['label']}")
    print(f"  Note:      {cond['note']}")
    print(f"  Command:   {' '.join(cmd)}")
    print(f"{'='*65}\n")

    if dry:
        print("[DRY RUN] Skipping actual training.")
        return {"mean_macro_f1": 0.0, "std_macro_f1": 0.0}

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=os.getcwd(),
        env=env,
        encoding="utf-8",
        errors="replace"
    )
    
    output_lines = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        output_lines.append(line)
        
    proc.wait()
    full_output = "".join(output_lines)
    return parse_output(full_output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", default="gated",
                        choices=["baseline", "concat", "gated"])
    parser.add_argument("--model_name", default="xlm-roberta-base",
                        help="HuggingFace checkpoint or local path")
    parser.add_argument("--epochs",     type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--folds",      type=int, default=5)
    parser.add_argument("--data_path",  default=os.path.join("data", "annotated_dataset.csv"))
    parser.add_argument("--dry",        action="store_true",
                        help="Print commands without running training")
    args = parser.parse_args()

    base_args = [
        f"--model_type={args.model_type}",
        f"--model_name={args.model_name}",
        f"--epochs={args.epochs}",
        f"--batch_size={args.batch_size}",
        f"--folds={args.folds}",
        f"--data_path={args.data_path}",
    ]

    print(f"\nAblation sweep — {len(ABLATION_CONDITIONS)} conditions")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Base args: {' '.join(base_args)}\n")

    # ── Run each condition and collect results ─────────────────────────────
    # To avoid double-running: use a log file + tee pattern instead of
    # calling subprocess twice. We write stdout to a temp file then parse it.
    rows = []
    for cond in ABLATION_CONDITIONS:
        log_path = os.path.join(
            "checkpoints",
            f"ablation_log_{cond['focal_gamma']}_{cond['focal_alpha']}.txt"
        )
        cmd = [sys.executable, "src/train.py"] + base_args + [
            f"--focal_gamma={cond['focal_gamma']}",
        ]
        if cond["focal_alpha"] is not None:
            cmd.append(f"--focal_alpha={cond['focal_alpha']}")

        print(f"\n{'='*65}")
        print(f"  CONDITION: {cond['label']}")
        print(f"  {cond['note']}")
        print(f"{'='*65}")

        if args.dry:
            print(f"  [DRY RUN] Would run: {' '.join(cmd)}")
            rows.append({**cond, "mean_macro_f1": "—", "std_macro_f1": "—",
                         "acting_real_pooled_f1": "—"})
            continue

        os.makedirs("checkpoints", exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=os.getcwd(),
            )
            output_lines = []
            for line in proc.stdout:
                print(line, end="")          # stream live
                log_f.write(line)
                output_lines.append(line)
            proc.wait()

        raw_output = "".join(output_lines)
        metrics    = parse_output(raw_output)
        print(f"\n  [Parsed] {metrics}")

        rows.append({
            "condition":            cond["label"],
            "focal_gamma":          cond["focal_gamma"],
            "focal_alpha":          str(cond["focal_alpha"]),
            "mean_macro_f1":        metrics.get("mean_macro_f1", ""),
            "std_macro_f1":         metrics.get("std_macro_f1", ""),
            "acting_real_n":        metrics.get("acting_real_n", ""),
            "acting_real_pooled_f1": metrics.get("acting_real_pooled_f1", ""),
            "acting_ci_lo":         metrics.get("acting_real_ci_lo", ""),
            "acting_ci_hi":         metrics.get("acting_real_ci_hi", ""),
            "log":                  log_path,
        })

    # ── Print and save summary table ───────────────────────────────────────
    df = pd.DataFrame(rows)
    print(f"\n\n{'='*65}")
    print("  ABLATION SUMMARY")
    print(f"{'='*65}")
    display_cols = ["condition", "mean_macro_f1", "std_macro_f1",
                    "acting_real_pooled_f1", "acting_ci_lo", "acting_ci_hi"]
    available = [c for c in display_cols if c in df.columns]
    print(df[available].to_string(index=False))

    out_path = os.path.join("checkpoints", "ablation_summary.csv")
    df.to_csv(out_path, index=False)
    print(f"\n[INFO] Ablation summary saved to {out_path}")

    # ── LaTeX ablation table snippet ───────────────────────────────────────
    print("\n\n--- LaTeX ablation table snippet ---")
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Ablation: Loss function variants on Tanglish ABSA}")
    print("\\begin{tabular}{lcccc}")
    print("\\hline")
    print("Loss & $\\gamma$ & $\\alpha$ & Mean Macro-F1 & Acting Real-only F1 \\\\")
    print("\\hline")
    for _, row in df.iterrows():
        g     = row.get("focal_gamma", "")
        a     = row.get("focal_alpha", "None")
        mf1   = f"{row['mean_macro_f1']:.4f}" if isinstance(row.get("mean_macro_f1"), float) else "—"
        rf1   = f"{row['acting_real_pooled_f1']:.4f}" if isinstance(row.get("acting_real_pooled_f1"), float) else "—"
        std   = f"$\\pm${row['std_macro_f1']:.4f}" if isinstance(row.get("std_macro_f1"), float) else ""
        print(f"{row['condition']} & {g} & {a} & {mf1} {std} & {rf1} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")

    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
