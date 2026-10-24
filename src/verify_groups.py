"""Scratch script to verify group-aware split produces zero leakage."""
import sys, os
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

df_aug  = pd.read_csv('data/acting_neutral_augmented.csv')
df_main = pd.read_csv('data/annotated_dataset.csv')
df_merged = pd.concat([df_main, df_aug], ignore_index=True)

# Reproduce group vector logic from train.py
if 'template_id' in df_merged.columns:
    groups    = df_merged['template_id'].copy()
    real_mask = groups.isna() | (groups == '')
    groups[real_mask] = ['real_' + str(i) for i in df_merged.index[real_mask]]
    groups = groups.fillna('real_unknown')
else:
    groups    = pd.Series(['real_' + str(i) for i in range(len(df_merged))], index=df_merged.index)
    real_mask = pd.Series([True]*len(df_merged), index=df_merged.index)

print('Total rows:       ', len(df_merged))
print('Total groups:     ', groups.nunique())
print('Synthetic rows:   ', int((~real_mask).sum()))
print('Real rows:        ', int(real_mask.sum()))

# Check leakage across all 5 folds
sgkf   = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(sgkf.split(df_merged, df_merged['overall_sentiment'], groups=groups.values))
print()
any_leak = False
for fold_i, (train_idx, val_idx) in enumerate(splits):
    train_g = set(groups.iloc[train_idx].values)
    val_g   = set(groups.iloc[val_idx].values)
    leaked  = train_g & val_g
    status  = 'CLEAN' if not leaked else 'LEAK!'
    print(f'Fold {fold_i+1}: {status}  train={len(train_idx)} val={len(val_idx)} leaked_groups={len(leaked)}')
    if leaked:
        any_leak = True
        print('  Examples:', list(leaked)[:3])

print()
if any_leak:
    print('WARNING: Leakage detected. Review group-vector logic.')
else:
    print('OK: Zero leakage across all 5 folds. Safe to train.')
