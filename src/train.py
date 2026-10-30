import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    _HAS_ITERSTRAT = True
except ImportError:
    from sklearn.model_selection import StratifiedKFold
    _HAS_ITERSTRAT = False
    print("[WARN] iterstrat not installed — falling back to StratifiedKFold."
          " Run: pip install iterative-stratification  for proper multi-label splits.")

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import TanglishDataset
from src.models import XLMRobertaBaseline, XLMRobertaConcat, XLMRobertaGatedFusion

# Set seed for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_model(model_type, model_name="xlm-roberta-base", num_aspects=4, num_classes=4):
    if model_type == "baseline":
        return XLMRobertaBaseline(model_name, num_aspects, num_classes)
    elif model_type == "concat":
        return XLMRobertaConcat(model_name, num_aspects, num_classes)
    elif model_type == "gated":
        return XLMRobertaGatedFusion(model_name, num_aspects, num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# ── Focal Loss ────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss (Lin et al., 2017).
    Reduces the loss contribution of easy, well-classified examples and forces
    the model to focus on hard, minority-class examples (e.g. Acting-Neutral).

    gamma=2  is the standard 'focusing parameter'.
    weight    is the same per-class weight tensor used in CrossEntropyLoss.
    ignore_index=-1 masks out 'aspect not present' entries.
    """
    def __init__(self, weight=None, gamma: float = 2.0, alpha: float = None,
                 ignore_index: int = -1):
        super().__init__()
        self.gamma        = gamma
        self.alpha        = alpha          # scalar; if set, scales minority-class loss
        self.weight       = weight         # [C] per-class weight tensor (or None)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits : [B, C]   targets : [B]
        mask    = targets != self.ignore_index
        logits  = logits[mask]
        targets = targets[mask]
        if targets.numel() == 0:
            return logits.sum() * 0.0

        ce_loss    = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        pt         = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        # Optional per-sample alpha scaling (class-balanced focal variant)
        if self.alpha is not None:
            at = torch.full_like(focal_loss, self.alpha)
            focal_loss = at * focal_loss

        return focal_loss.mean()


def train_epoch(model, dataloader, optimizer, scheduler, loss_fns, device):
    """loss_fns: list of 4 per-aspect FocalLoss instances"""
    model.train()
    total_loss = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        optimizer.zero_grad()

        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        emoji_features = batch['emoji_features'].to(device)
        targets        = batch['sentiment_labels'].to(device)

        logits_list = model(input_ids, attention_mask, emoji_features)

        # Each aspect head uses its OWN focal loss
        loss = 0
        active_heads = 0
        for i, (logits, loss_fn) in enumerate(zip(logits_list, loss_fns)):
            active_targets = targets[:, i]
            if (active_targets != -1).sum() > 0:
                loss += loss_fn(logits, active_targets)
                active_heads += 1

        if active_heads > 0:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

    return total_loss / len(dataloader)

def _macro_f1_exclude_zero_support(targets, preds, class_labels=(0, 1, 2)):
    """
    Compute macro-F1 averaging ONLY over classes that have ≥1 true example
    in this fold's test set.  A class with zero true examples has undefined
    precision/recall — silently treating it as F1=0 artificially deflates
    the reported score.
    """
    target_arr = np.array(targets)
    present_classes = [c for c in class_labels if (target_arr == c).sum() > 0]
    if not present_classes:
        return 0.0
    return f1_score(targets, preds, labels=present_classes, average='macro', zero_division=0)


def evaluate(model, dataloader, loss_fns, device, verbose=False, fold=None):
    """loss_fns: list of 4 per-aspect FocalLoss instances"""
    model.eval()
    total_loss = 0
    all_preds   = [[] for _ in range(4)]
    all_targets = [[] for _ in range(4)]

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            emoji_features = batch['emoji_features'].to(device)
            targets        = batch['sentiment_labels'].to(device)

            logits_list = model(input_ids, attention_mask, emoji_features)

            loss = 0
            active_heads = 0
            for i, (logits, loss_fn) in enumerate(zip(logits_list, loss_fns)):
                active_targets = targets[:, i]
                if (active_targets != -1).sum() > 0:
                    loss += loss_fn(logits, active_targets)
                    active_heads += 1

                preds_i      = torch.argmax(logits, dim=-1)
                active_mask  = (targets[:, i] != -1).cpu().numpy()
                active_preds = preds_i.cpu().numpy()[active_mask]
                active_gts   = targets[:, i].cpu().numpy()[active_mask]

                all_preds[i].extend(active_preds.tolist())
                all_targets[i].extend(active_gts.tolist())

            if active_heads > 0:
                total_loss += loss.item()

    aspect_names = ["music", "acting", "storytelling", "cinematography"]
    f1_scores  = {}
    acc_scores = {}
    report_rows = []   # for CSV export

    for i, name in enumerate(aspect_names):
        if len(all_targets[i]) > 0:
            # ── FIX: exclude zero-support classes from macro average ──────
            f1_scores[name]  = _macro_f1_exclude_zero_support(all_targets[i], all_preds[i])
            acc_scores[name] = accuracy_score(all_targets[i], all_preds[i])

            if verbose:
                target_arr     = np.array(all_targets[i])
                present_labels = [c for c in [0, 1, 2] if (target_arr == c).sum() > 0]
                present_names  = [["Positive", "Negative", "Neutral"][c] for c in present_labels]
                print(f"\n  [{name.upper()}] Per-class report (classes present in test fold):")
                print(classification_report(
                    all_targets[i], all_preds[i],
                    labels=present_labels,
                    target_names=present_names,
                    zero_division=0
                ))

            # ── Collect misclassification rows for error analysis ─────────
            if fold is not None:
                for gt, pred in zip(all_targets[i], all_preds[i]):
                    report_rows.append({
                        "fold": fold, "aspect": name,
                        "true_label": gt, "pred_label": pred,
                        "correct": int(gt == pred)
                    })
        else:
            f1_scores[name]  = 0.0
            acc_scores[name] = 0.0

    mean_f1  = np.mean(list(f1_scores.values()))
    mean_acc = np.mean(list(acc_scores.values()))

    return total_loss / len(dataloader), mean_f1, mean_acc, f1_scores, acc_scores, report_rows

def run_training():
    parser = argparse.ArgumentParser(description="Train ABSA Models on Tanglish Dataset")
    parser.add_argument("--model_type", type=str, default="gated",
                        choices=["baseline", "concat", "gated"],
                        help="Which model architecture to train")
    parser.add_argument("--epochs",     type=int,   default=5,   help="Number of training epochs")
    parser.add_argument("--batch_size", type=int,   default=16,  help="Batch size")
    parser.add_argument("--lr",         type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--folds",      type=int,   default=5,   help="Number of CV folds")
    parser.add_argument("--model_name", type=str,   default="xlm-roberta-base",
                        help="Hugging Face model checkpoint")
    parser.add_argument("--data_path",  type=str,
                        default=os.path.join("data", "annotated_dataset.csv"),
                        help="Path to annotated dataset")
    # ── Focal-loss ablation hyperparameters (report both in the paper) ───────
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Focal loss focusing parameter gamma (default 2.0, "
                             "Lin et al. 2017 standard). Try 0.0 to ablate back "
                             "to plain weighted cross-entropy.")
    parser.add_argument("--focal_alpha", type=float, default=None,
                        help="Optional scalar alpha for class-balanced focal loss. "
                             "If None (default), pure focal loss is used. "
                             "Ablation: compare gamma=2/alpha=None vs gamma=2/alpha=0.25.")
    args = parser.parse_args()
    
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training using device: {device}")
    
    # Load annotated dataset
    data_path = args.data_path
    if not os.path.exists(data_path):
        print(f"Error: Annotated dataset not found at {data_path}. Run src/run_annotation.py first.")
        return
        
    df = pd.read_csv(data_path)
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # ── K-Fold setup with group-aware + multi-label iterative stratification ──
    #
    # TEMPLATE LEAKAGE PREVENTION
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Synthetic rows generated by augment_acting_neutral.py carry a template_id
    # column. All rows sharing the same template_id are near-duplicates (same
    # sentence skeleton, different actor name / synonym). If one lands in train
    # and another in test, the model pattern-matches a memorised template rather
    # than genuinely generalising — inflating minority-class metrics.
    #
    # Fix: assign every row a GROUP label. MultilabelStratifiedKFold (or
    # StratifiedGroupKFold) then ensures all members of a group go to the same
    # fold. Real rows each get their own unique group (group = their own index)
    # so they are distributed normally across folds.
    #
    # is_synthetic column (0/1) is propagated into val_df so evaluate() can
    # split real vs. synthetic test examples and report real-only Neutral F1.

    aspect_cols = ["music_sentiment", "acting_sentiment",
                   "storytelling_sentiment", "cinematography_sentiment"]

    # Build group vector ---------------------------------------------------
    if "template_id" in df.columns:
        # Synthetic rows share a template_id group; real rows get unique groups
        groups = df["template_id"].copy()
        real_mask = groups.isna() | (groups == "") | (~df.get("is_synthetic", pd.Series(0, index=df.index)).astype(bool))
        # Assign unique group per real row (their df index as string)
        groups[real_mask] = [f"real_{i}" for i in df.index[real_mask]]
        groups = groups.fillna("real_unknown")
        n_synthetic = (~real_mask).sum()
        n_groups    = groups.nunique()
        print(f"[INFO] Group-aware splitting: {n_synthetic} synthetic rows in "
              f"{df['template_id'].dropna().nunique()} template groups; "
              f"{real_mask.sum()} real rows as singleton groups. "
              f"Total groups: {n_groups}.")
    else:
        # No template_id column — every row is its own group (fallback)
        groups = pd.Series([f"real_{i}" for i in range(len(df))], index=df.index)
        print("[INFO] No template_id column found — treating every row as its own group.")

    groups_arr = groups.values   # shape [N], dtype object

    if _HAS_ITERSTRAT:
        # Build binary indicator matrix: one column per (aspect, class) combo
        indicator_cols = []
        for col in aspect_cols:
            for cls in [0, 1, 2]:
                bin_col = f"{col}_{cls}"
                df[bin_col] = (df[col] == cls).astype(int)
                indicator_cols.append(bin_col)
        Y = df[indicator_cols].values

        # iterstrat doesn't support groups natively, so we collapse the dataset
        # to group level first (one row per group, summing indicators), stratify
        # groups across folds, then expand back to row indices.
        grp_df = pd.DataFrame({"group": groups_arr})
        grp_df[indicator_cols] = Y
        grp_summary = grp_df.groupby("group")[indicator_cols].max().reset_index()
        grp_labels  = grp_summary[indicator_cols].values
        grp_ids     = grp_summary["group"].values

        grp_splitter = MultilabelStratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
        grp_splits   = list(grp_splitter.split(grp_summary, grp_labels))

        # Map group-level fold assignments back to row indices
        splits = []
        for grp_train_idx, grp_val_idx in grp_splits:
            train_groups = set(grp_ids[grp_train_idx])
            val_groups   = set(grp_ids[grp_val_idx])
            train_idx = np.where(np.isin(groups_arr, list(train_groups)))[0]
            val_idx   = np.where(np.isin(groups_arr, list(val_groups)))[0]
            splits.append((train_idx, val_idx))

        print(f"[INFO] Using MultilabelStratifiedKFold with group-aware splitting "
              f"for {args.folds}-fold CV.")
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        # StratifiedGroupKFold stratifies on overall_sentiment while respecting groups
        sgkf   = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
        splits = list(sgkf.split(df, df["overall_sentiment"], groups=groups_arr))
        print(f"[INFO] Using StratifiedGroupKFold (single-label) with group-aware "
              f"splitting for {args.folds}-fold CV.")

    fold_metrics    = []
    all_report_rows = []   # aggregated misclassification rows across folds
    # Accumulate RAW real-only Acting predictions across folds so we can
    # pool them into one estimate instead of averaging 5 single-digit-support numbers.
    acting_neutral_real_f1      = []   # per-fold (for variance display)
    acting_real_pool_targets    = []   # pooled across folds
    acting_real_pool_preds      = []
    acting_real_support_by_fold = []   # support count per fold

    print(f"\nStarting {args.folds}-Fold Cross Validation for '{args.model_type}' "
          f"model (gamma={args.focal_gamma}, alpha={args.focal_alpha})...")

    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\n--- Fold {fold+1} / {args.folds} ---")
        
        train_df = df.iloc[train_idx].copy()
        val_df   = df.iloc[val_idx].copy()

        # Check for group leakage (sanity assertion)
        if "template_id" in df.columns:
            train_groups = set(train_df["template_id"].dropna())
            val_groups   = set(val_df["template_id"].dropna())
            leaked = train_groups & val_groups
            if leaked:
                # This should never happen after group-aware splitting
                print(f"  [WARN] Fold {fold+1}: {len(leaked)} template_id(s) appear "
                      f"in BOTH train and val — leakage detected! "
                      f"Example: {next(iter(leaked))}")
            else:
                print(f"  [OK] Fold {fold+1}: zero template-group leakage confirmed.")

        # Identify real Acting-Neutral indices in val for real-only reporting
        acting_neutral_mask_val = (
            (val_df["acting_sentiment"] == 2) &
            (~val_df.get("is_synthetic", pd.Series(0, index=val_df.index)).astype(bool))
        )
        n_real_neutral_val = acting_neutral_mask_val.sum()
        print(f"  [INFO] Val set: {len(val_df)} rows, "
              f"{n_real_neutral_val} real Acting-Neutral examples.")
        
        train_dataset = TanglishDataset(train_df, tokenizer)
        val_dataset = TanglishDataset(val_df, tokenizer)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        
        model = get_model(args.model_type, args.model_name).to(device)
        
        # Setup Optimizer and Scheduler
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = len(train_loader) * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=int(0.1 * total_steps), 
            num_training_steps=total_steps
        )
        
        # ── Per-aspect FocalLoss with class weights ────────────────────────────
        aspect_cols_train    = ["music_sentiment", "acting_sentiment",
                                "storytelling_sentiment", "cinematography_sentiment"]
        aspect_names_display = ["Music", "Acting", "Storytelling", "Cinematography"]

        print("\n  [INFO] Label distribution per aspect (this fold's training data):")
        loss_fns = []
        for col, asp_name in zip(aspect_cols_train, aspect_names_display):
            valid_labels = train_df[train_df[col] != -1][col].values.astype(int)
            counts       = pd.Series(valid_labels).value_counts().sort_index()
            count_str    = " | ".join(
                [f"{['Pos','Neg','Neu'][int(k)]}: {int(v)}" for k, v in counts.items()]
            )
            print(f"    {asp_name:<16}: {count_str}")

            # Only compute weights for classes that actually appear in training
            present_classes = np.unique(valid_labels)
            if len(present_classes) >= 2:
                present_weights = compute_class_weight(
                    class_weight="balanced", classes=present_classes, y=valid_labels
                )
                weights = np.ones(3)
                for cls, w in zip(present_classes, present_weights):
                    weights[cls] = w
            else:
                weights = np.ones(3)

            # Pad to 4 (class-3 is unused; weight=0 so it never contributes)
            weights_padded = np.append(weights, 0.0)
            weight_tensor  = torch.tensor(weights_padded, dtype=torch.float32).to(device)

            # FocalLoss(gamma, alpha) focuses gradient on hard minority examples.
            # --focal_gamma 0.0 ablates to plain weighted cross-entropy.
            # --focal_alpha 0.25 adds class-balanced weighting on top.
            loss_fns.append(FocalLoss(
                weight=weight_tensor,
                gamma=args.focal_gamma,
                alpha=args.focal_alpha,
                ignore_index=-1
            ))
        print()
        
        best_val_f1      = 0.0
        best_val_loss    = float('inf')
        best_report_rows = []
        best_val_df      = val_df   # used for real-only reporting

        for epoch in range(args.epochs):
            train_loss = train_epoch(model, train_loader, optimizer, scheduler, loss_fns, device)
            is_last_epoch = (epoch + 1 == args.epochs)
            val_loss, val_f1, val_acc, f1_s, acc_s, report_rows = evaluate(
                model, val_loader, loss_fns, device,
                verbose=is_last_epoch, fold=fold + 1
            )

            print(
                f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} "
                f"| Val Loss: {val_loss:.4f} | Val Macro-F1: {val_f1:.4f} "
                f"| Val Acc: {val_acc:.4f}"
            )

            if val_f1 > best_val_f1:
                best_val_f1      = val_f1
                best_val_loss    = val_loss
                best_report_rows = report_rows
                os.makedirs("checkpoints", exist_ok=True)
                checkpoint_path  = os.path.join(
                    "checkpoints", f"best_{args.model_type}_fold{fold+1}.pt"
                )
                torch.save(model.state_dict(), checkpoint_path)

        # ── Real-only Acting-Neutral F1 ──────────────────────────────────────────
        # Each example's prediction comes from the fold where it was in the
        # TEST set (out-of-fold only) — not a re-run on the full dataset.
        # Synthetic rows are excluded so template memorisation can't inflate score.
        real_only_neutral_f1 = None
        if best_report_rows:
            acting_rows   = [r for r in best_report_rows if r["aspect"] == "acting"]
            acting_val_df = best_val_df[best_val_df["acting_sentiment"] != -1].reset_index(drop=True)
            is_real_series = (~acting_val_df.get(
                "is_synthetic", pd.Series(0, index=acting_val_df.index)
            ).fillna(0).astype(bool)).values

            if len(acting_rows) == len(is_real_series):
                real_targets = [r["true_label"] for r, real in zip(acting_rows, is_real_series) if real]
                real_preds   = [r["pred_label"] for r, real in zip(acting_rows, is_real_series) if real]
                real_support = len(real_targets)
                acting_real_support_by_fold.append(real_support)

                if real_targets:
                    real_only_neutral_f1 = _macro_f1_exclude_zero_support(real_targets, real_preds)
                    acting_neutral_real_f1.append(real_only_neutral_f1)
                    # Accumulate into cross-fold pool for the final pooled estimate
                    acting_real_pool_targets.extend(real_targets)
                    acting_real_pool_preds.extend(real_preds)
                    gap = abs(f1_s.get("acting", 0) - real_only_neutral_f1)
                    gap_flag = "OK" if gap < 0.10 else "WARNING: gap > 0.10, possible leakage"
                    print(f"  [Acting Fold {fold+1}] support(real)={real_support:>2} | "
                          f"combined={f1_s.get('acting', 0):.4f} | "
                          f"real-only={real_only_neutral_f1:.4f} | {gap_flag}")
                else:
                    print(f"  [Acting Fold {fold+1}] 0 real examples in val — real-only F1 skipped.")
            else:
                print(f"  [Acting Fold {fold+1}] Row count mismatch "
                      f"({len(acting_rows)} preds vs {len(is_real_series)} val rows) — skipped.")

        print(f"Fold {fold+1} Best Val Macro-F1: {best_val_f1:.4f} (Loss: {best_val_loss:.4f})")
        fold_metrics.append(best_val_f1)
        all_report_rows.extend(best_report_rows)


    # ── Save fold-level prediction log for error analysis ─────────────────────
    if all_report_rows:
        os.makedirs("checkpoints", exist_ok=True)
        report_df   = pd.DataFrame(all_report_rows)
        report_path = os.path.join("checkpoints", f"fold_predictions_{args.model_type}.csv")
        report_df.to_csv(report_path, index=False)
        print(f"\n[INFO] Fold prediction log saved -> {report_path}")
        print("       Run: python src/analyze_errors.py  to inspect misclassifications.")

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  {args.folds}-Fold Cross Validation Complete")
    print(f"  Model: {args.model_type} | gamma={args.focal_gamma} | alpha={args.focal_alpha}")
    print(f"{'='*65}")
    print(f"  Mean Macro-F1: {np.mean(fold_metrics):.4f} (+/- {np.std(fold_metrics):.4f})")

    # ── Pooled real-only Acting-Neutral F1 with bootstrap 95% CI ─────────────
    # Pooling all out-of-fold real examples across 5 folds (≈15 total) gives a
    # single estimate backed by all real data. Bootstrap CI directly targets
    # macro-F1 (the metric we report), unlike Wilson which bounds accuracy.
    if acting_real_pool_targets:
        t_arr  = np.array(acting_real_pool_targets)
        p_arr  = np.array(acting_real_pool_preds)
        pooled_f1    = _macro_f1_exclude_zero_support(t_arr.tolist(), p_arr.tolist())
        total_real_n = len(t_arr)

        # ── Stratified Bootstrap 95% CI on macro-F1 (1000 resamples) ───────
        # Resample with replacement *within* each class. This ensures every 
        # resample has at least one example per class, avoiding the conditioning 
        # bias of silently dropping draws that happen to sample zero Neutral examples.
        rng         = np.random.default_rng(42)
        n_boot      = 1000
        boot_f1s    = []
        classes = np.unique(t_arr)
        class_indices = {c: np.where(t_arr == c)[0] for c in classes}

        for b in range(n_boot):
            sample_idx = []
            for c, idxs in class_indices.items():
                if len(idxs) > 0:
                    sample_idx.extend(rng.choice(idxs, size=len(idxs), replace=True))
            
            bt = t_arr[sample_idx].tolist()
            bp = p_arr[sample_idx].tolist()
            f1_val = _macro_f1_exclude_zero_support(bt, bp)
            if f1_val is not None:
                boot_f1s.append(f1_val)
        
        valid_draws = len(boot_f1s)
        ci_lo = float(np.percentile(boot_f1s, 2.5)) if valid_draws > 0 else 0.0
        ci_hi = float(np.percentile(boot_f1s, 97.5)) if valid_draws > 0 else 0.0
        
        # ── Per-class Wilson CIs ──────────────────────────────────────────
        def wilson_ci(k, n, z=1.96):
            if n == 0: return 0.0, 0.0
            p_hat = k / n
            denom = 1 + z**2 / n
            centre = (p_hat + z**2 / (2 * n)) / denom
            half_width = (z * np.sqrt(p_hat*(1-p_hat)/n + z**2/(4*n**2))) / denom
            return max(0.0, centre - half_width), min(1.0, centre + half_width)

        support_str = ", ".join(
            [f"F{i+1}:{s}" for i, s in enumerate(acting_real_support_by_fold)]
        )
        combined_mean = np.mean(acting_neutral_real_f1) if acting_neutral_real_f1 else 0.0

        print(f"\n  [Acting — REAL examples only]")
        print(f"    Pooled macro-F1 (all {total_real_n} real examples): {pooled_f1:.4f}")
        print(f"    Bootstrap 95% CI ({valid_draws}/{n_boot} valid resamples): [{ci_lo:.4f}, {ci_hi:.4f}]")
        
        print(f"\n    Per-Class Metrics (with Wilson 95% CI):")
        for c in [0, 1, 2]:
            t_c = (t_arr == c)
            p_c = (p_arr == c)
            tp = np.sum(t_c & p_c)
            
            n_true = np.sum(t_c)
            rec = tp / n_true if n_true > 0 else 0.0
            rec_lo, rec_hi = wilson_ci(tp, n_true)
            
            n_pred = np.sum(p_c)
            prec = tp / n_pred if n_pred > 0 else 0.0
            prec_lo, prec_hi = wilson_ci(tp, n_pred)
            
            c_name = ["Positive", "Negative", "Neutral"][c]
            print(f"      {c_name:<10} Support: {n_true:>2} | Recall: {rec:.2f} [{rec_lo:.2f}, {rec_hi:.2f}] | Precision: {prec:.2f} [{prec_lo:.2f}, {prec_hi:.2f}]")
        
        print(f"\n    Per-fold real support:  {support_str}")
        print(f"    Per-fold real-only F1:  "
              + ", ".join([f"F{i+1}:{v:.3f}" for i, v in enumerate(acting_neutral_real_f1)]))
        print(f"\n    NOTE: Report pooled macro-F1 + bootstrap CI in the paper.")
        if abs(pooled_f1 - combined_mean) > 0.05:
            print(f"    [INFO] Pooled ({pooled_f1:.3f}) differs from fold-average "
                  f"({combined_mean:.3f}) by >{abs(pooled_f1-combined_mean):.3f} -- "
                  f"fold average is misleading at N~=3/fold; use pooled.")
        if total_real_n < 30:
            print(f"    [CAUTION] N={total_real_n} is small — CI width will be wide. "
                  f"Consider collecting more real Neutral examples before finalising.")
    else:
        print("\n  [Acting] No real examples evaluated — real-only F1 not available.")

    print(f"\n  Hyperparams: focal_gamma={args.focal_gamma}, focal_alpha={args.focal_alpha}")
    print(f"{'='*65}")

if __name__ == "__main__":
    run_training()
