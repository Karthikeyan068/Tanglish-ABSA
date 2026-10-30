import os
import sys
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tabulate import tabulate

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import TanglishDataset
from src.models import XLMRobertaBaseline, XLMRobertaConcat, XLMRobertaGatedFusion

def get_model(model_type, model_name="xlm-roberta-base", num_aspects=4, num_classes=4):
    if model_type == "baseline":
        return XLMRobertaBaseline(model_name, num_aspects, num_classes)
    elif model_type == "concat":
        return XLMRobertaConcat(model_name, num_aspects, num_classes)
    elif model_type == "gated":
        return XLMRobertaGatedFusion(model_name, num_aspects, num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def evaluate_model_on_fold(model_type, fold, df, val_idx, tokenizer, device):
    val_df = df.iloc[val_idx]
    val_dataset = TanglishDataset(val_df, tokenizer)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Load model
    model = get_model(model_type).to(device)
    checkpoint_path = os.path.join("checkpoints", f"best_{model_type}_fold{fold+1}.pt")
    
    if not os.path.exists(checkpoint_path):
        # Return empty metrics if checkpoint doesn't exist yet
        return None
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    aspect_names = ["music", "acting", "storytelling", "cinematography"]
    all_preds = [[] for _ in range(4)]
    all_targets = [[] for _ in range(4)]
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            emoji_features = batch['emoji_features'].to(device)
            targets = batch['sentiment_labels'].to(device)
            
            logits_list = model(input_ids, attention_mask, emoji_features)
            
            for i, logits in enumerate(logits_list):
                preds = torch.argmax(logits, dim=-1)
                active_mask = (targets[:, i] != -1).cpu().numpy()
                
                active_preds = preds.cpu().numpy()[active_mask]
                active_gts = targets[:, i].cpu().numpy()[active_mask]
                
                all_preds[i].extend(active_preds.tolist())
                all_targets[i].extend(active_gts.tolist())
                
    # Compute metrics for this fold
    fold_metrics = {}
    for i, name in enumerate(aspect_names):
        if len(all_targets[i]) > 0:
            acc = accuracy_score(all_targets[i], all_preds[i])
            prec, rec, f1, _ = precision_recall_fscore_support(
                all_targets[i], all_preds[i], average='macro', zero_division=0
            )
            fold_metrics[name] = {"acc": acc, "prec": prec, "rec": rec, "f1": f1}
        else:
            fold_metrics[name] = {"acc": 0.0, "prec": 0.0, "rec": 0.0, "f1": 0.0}
            
    return fold_metrics

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating checkpoints using device: {device}")
    
    data_path = os.path.join("data", "annotated_dataset.csv")
    if not os.path.exists(data_path):
        print(f"Error: Dataset {data_path} not found.")
        return
        
    df = pd.read_csv(data_path)
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(skf.split(df, df['overall_sentiment']))
    
    model_types = ["baseline", "concat", "gated"]
    aspects = ["music", "acting", "storytelling", "cinematography"]
    
    # Store aggregated metrics: {model_type: {aspect: {metric: []}}}
    results = {
        m_type: {
            asp: {"acc": [], "prec": [], "rec": [], "f1": []} for asp in aspects
        } for m_type in model_types
    }
    
    # Run evaluation across folds
    for model_type in model_types:
        print(f"Evaluating model: {model_type}...")
        for fold, (train_idx, val_idx) in enumerate(splits):
            fold_metrics = evaluate_model_on_fold(model_type, fold, df, val_idx, tokenizer, device)
            
            if fold_metrics is None:
                continue
                
            for asp in aspects:
                for metric in ["acc", "prec", "rec", "f1"]:
                    results[model_type][asp][metric].append(fold_metrics[asp][metric])
                    
    # Generate tables
    print("\n" + "="*50)
    print("      IEEE ABSA Tanglish Benchmark Evaluation")
    print("="*50 + "\n")
    
    table_data = []
    
    for model_type in model_types:
        for asp in aspects:
            # Check if we have records
            f1_list = results[model_type][asp]["f1"]
            if len(f1_list) == 0:
                continue
                
            mean_acc = np.mean(results[model_type][asp]["acc"]) * 100
            mean_prec = np.mean(results[model_type][asp]["prec"]) * 100
            mean_rec = np.mean(results[model_type][asp]["rec"]) * 100
            mean_f1 = np.mean(f1_list) * 100
            
            model_name = "XLM-RoBERTa (Baseline)" if model_type == "baseline" else \
                         "XLM-RoBERTa + Concat" if model_type == "concat" else \
                         "XLM-R-EGF (Proposed Gated)"
                         
            table_data.append([model_name, asp.capitalize(), f"{mean_acc:.2f}%", f"{mean_prec:.2f}%", f"{mean_rec:.2f}%", f"{mean_f1:.2f}%"])
            
    if len(table_data) > 0:
        headers = ["Model Architecture", "Aspect", "Accuracy", "Precision", "Recall", "Macro-F1"]
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        # Also print LaTeX table code (highly useful for IEEE paper writers)
        print("\n\n--- LaTeX Code for IEEE Journal Table ---")
        latex_str = "\\begin{table}[h]\n\\centering\n\\caption{Comparative Performance of ABSA Models on Tanglish Reviews}\n"
        latex_str += "\\begin{tabular}{|l|l|c|c|c|c|}\n\\hline\n"
        latex_str += "\\textbf{Model} & \\textbf{Aspect} & \\textbf{Acc (\\%)} & \\textbf{Prec (\\%)} & \\textbf{Rec (\\%)} & \\textbf{Macro-F1 (\\%)} \\\\ \\hline\n"
        for row in table_data:
            latex_str += f"{row[0]} & {row[1]} & {row[2][:-1]} & {row[3][:-1]} & {row[4][:-1]} & {row[5][:-1]} \\\\ \\hline\n"
        latex_str += "\\end{tabular}\n\\end{table}"
        print(latex_str)
    else:
        print("No checkpoints found. Run training (src/train.py) before evaluating.")

if __name__ == "__main__":
    main()
