import os
import sys
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, classification_report

sys.path.append(os.path.abspath("."))
from src.data_preprocessing import TanglishDataset
from src.models import XLMRobertaGatedFusion

try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
except ImportError:
    pass

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    df = pd.read_csv("data/annotated_dataset.csv")
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    
    # Recreate CV splits exactly as in train.py to ensure strictly out-of-fold evaluation
    aspect_cols = ["music_sentiment", "acting_sentiment", "storytelling_sentiment", "cinematography_sentiment"]
    groups = df["template_id"].copy()
    real_mask = groups.isna() | (groups == "") | (~df.get("is_synthetic", pd.Series(0, index=df.index)).fillna(0).astype(bool))
    groups[real_mask] = [f"real_{i}" for i in df.index[real_mask]]
    groups = groups.fillna("real_unknown")
    groups_arr = groups.values

    indicator_cols = []
    for col in aspect_cols:
        for cls in [0, 1, 2]:
            bin_col = f"{col}_{cls}"
            df[bin_col] = (df[col] == cls).astype(int)
            indicator_cols.append(bin_col)
    Y = df[indicator_cols].values

    grp_df = pd.DataFrame({"group": groups_arr})
    grp_df[indicator_cols] = Y
    grp_summary = grp_df.groupby("group")[indicator_cols].max().reset_index()
    grp_labels = grp_summary[indicator_cols].values
    grp_ids = grp_summary["group"].values

    grp_splitter = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grp_splits = list(grp_splitter.split(grp_summary, grp_labels))

    splits = []
    for _, grp_val_idx in grp_splits:
        val_groups = set(grp_ids[grp_val_idx])
        val_idx = np.where(np.isin(groups_arr, list(val_groups)))[0]
        splits.append(val_idx)

    print("Running out-of-fold inference on Real Acting data...")
    all_real_targets = []
    all_real_probs = []

    for fold, val_idx in enumerate(splits):
        val_df = df.iloc[val_idx].copy()
        
        # Keep ONLY real Acting examples
        acting_val_df = val_df[val_df["acting_sentiment"] != -1].copy()
        acting_val_df = acting_val_df[~acting_val_df.get("is_synthetic", pd.Series(0, index=acting_val_df.index)).fillna(0).astype(bool)]
        
        if len(acting_val_df) == 0:
            continue
            
        dataset = TanglishDataset(acting_val_df, tokenizer)
        loader = DataLoader(dataset, batch_size=16, shuffle=False)
        
        model = XLMRobertaGatedFusion("xlm-roberta-base", 4, 4).to(device)
        model.load_state_dict(torch.load(f"checkpoints/best_gated_fold{fold+1}.pt", map_location=device, weights_only=True))
        model.eval()
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                emoji_features = batch['emoji_features'].to(device)
                targets = batch['sentiment_labels'][:, 1].cpu().numpy() # Acting is index 1
                
                logits_list = model(input_ids, attention_mask, emoji_features)
                acting_logits = logits_list[1] 
                probs = torch.softmax(acting_logits, dim=-1).cpu().numpy()
                
                all_real_targets.extend(targets)
                all_real_probs.extend(probs)
                
    all_real_targets = np.array(all_real_targets)
    all_real_probs = np.array(all_real_probs)
    
    print(f"\nGathered predictions for {len(all_real_targets)} Real Acting examples.")
    
    # Baseline F1 (argmax)
    baseline_preds = np.argmax(all_real_probs, axis=-1)
    baseline_f1 = f1_score(all_real_targets, baseline_preds, labels=[0, 1, 2], average='macro', zero_division=0)
    print(f"Baseline Macro-F1 (Standard argmax): {baseline_f1:.4f}")
    
    print("\n--- Tuning Decision Thresholds ---")
    best_f1 = 0
    best_thresh_neg = 0.5
    best_thresh_neu = 0.5
    
    for t_neg in np.arange(0.1, 0.6, 0.05):
        for t_neu in np.arange(0.1, 0.6, 0.05):
            preds = []
            for prob in all_real_probs:
                # Give priority to the most confident minority class that crosses its threshold
                if prob[1] >= t_neg and prob[1] > prob[2]:
                    preds.append(1)
                elif prob[2] >= t_neu:
                    preds.append(2)
                elif prob[1] >= t_neg:
                    preds.append(1)
                else:
                    preds.append(0) # Default back to Positive
            
            f1 = f1_score(all_real_targets, preds, labels=[0, 1, 2], average='macro', zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh_neg = t_neg
                best_thresh_neu = t_neu
                
    print(f"Optimal Thresholds -> Negative: >={best_thresh_neg:.2f} | Neutral: >={best_thresh_neu:.2f}")
    print(f"NEW CALIBRATED MACRO-F1: {best_f1:.4f}")
    
    # Re-compute best preds for the report
    best_preds = []
    for prob in all_real_probs:
        if prob[1] >= best_thresh_neg and prob[1] > prob[2]:
            best_preds.append(1)
        elif prob[2] >= best_thresh_neu:
            best_preds.append(2)
        elif prob[1] >= best_thresh_neg:
            best_preds.append(1)
        else:
            best_preds.append(0)
            
    print("\n[Calibrated Classification Report]")
    print(classification_report(all_real_targets, best_preds, target_names=["Positive", "Negative", "Neutral"], zero_division=0))

if __name__ == "__main__":
    main()
