import os
import sys
import argparse
import torch
from transformers import AutoTokenizer
import numpy as np

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import clean_text, extract_emoji_features
from src.models import XLMRobertaGatedFusion

def main():
    parser = argparse.ArgumentParser(description="Predict Aspects and Sentiments on Custom Tanglish Reviews")
    parser.add_argument("--text", type=str, help="Tanglish review statement to classify")
    parser.add_argument("--model_name", type=str, default="xlm-roberta-base", help="Base transformer name")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Initialize aspects and sentiments mappings
    aspects = ["music", "acting", "storytelling", "cinematography"]
    sentiment_labels = {0: "Positive", 1: "Negative", 2: "Neutral"}
    
    # Check if we have checkpoints
    checkpoint_dir = "checkpoints"
    available_folds = []
    if os.path.exists(checkpoint_dir):
        for file in os.listdir(checkpoint_dir):
            if file.startswith("best_gated_fold") and file.endswith(".pt"):
                available_folds.append(os.path.join(checkpoint_dir, file))
                
    if len(available_folds) == 0:
        print("Error: No trained model checkpoints found in 'checkpoints/' directory. Please train the model first.")
        return
        
    print(f"Loaded {len(available_folds)} fold model(s) for ensemble inference.")
    
    # Load models
    models = []
    for checkpoint_path in available_folds:
        model = XLMRobertaGatedFusion(args.model_name)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.to(device)
        model.eval()
        models.append(model)
        
    # Get review input
    if args.text:
        review_text = args.text
    else:
        print("\nEnter a Tanglish movie review to analyze:")
        review_text = input(">> ")
        
    if not review_text.strip():
        print("Empty input. Exiting.")
        return
        
    # Preprocess input
    cleaned = clean_text(review_text)
    import re
    
    # Define keyword heuristics locally
    ASPECT_KEYWORDS = {
        "music": ["bgm", "music", "song", "paatu", "anirudh", "arr", "isai", "audio", "score", "ghibran"],
        "acting": ["acting", "act", "nadippu", "performance", "hero", "heroine", "villain", "thala", "thalapathy", "rajini", "kamal", "actor"],
        "storytelling": ["story", "direction", "screenplay", "director", "script", "plot", "shankar", "atlee", "kadhai"],
        "cinematography": ["visual", "camera", "dop", "cinematography", "graphics", "vfx", "cameraman", "frame"]
    }
    
    print("\n" + "="*40)
    print(f"Original Review: {review_text}")
    print(f"Cleaned Text   : {cleaned}")
    print("="*40)
    print("Detected Aspects & Sentiment (Clause-Based):")
    print("-" * 40)
    
    # Split text into clauses based on common Tanglish conjunctions
    clauses = re.split(r'\b(?:ana|aana|aanal|but|and|so|adhavadhu|appo)\b', cleaned.lower())
    
    any_detected = False
    
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
            
        # Check which aspects are present in this specific clause
        present_aspects = []
        for i, name in enumerate(aspects):
            is_present = False
            if name in ASPECT_KEYWORDS:
                for kw in ASPECT_KEYWORDS[name]:
                    if re.search(r'\b' + re.escape(kw) + r'\b', clause):
                        is_present = True
                        break
            if is_present:
                present_aspects.append(i)
                
        if len(present_aspects) > 0:
            # Process only this clause
            emoji_feats = extract_emoji_features(clause)
            encoding = tokenizer(
                clause,
                add_special_tokens=True,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)
            emoji_features = torch.tensor([emoji_feats], dtype=torch.float32).to(device)
            
            # Aggregate logits across all models for this clause
            clause_logits = [None] * 4
            with torch.no_grad():
                for model in models:
                    logits_list = model(input_ids, attention_mask, emoji_features)
                    for i in present_aspects:
                        if clause_logits[i] is None:
                            clause_logits[i] = logits_list[i]
                        else:
                            clause_logits[i] += logits_list[i]
                            
            # Average the logits and print prediction for aspects in this clause
            for i in present_aspects:
                clause_logits[i] /= len(models)
                probs = torch.softmax(clause_logits[i][:, :3], dim=-1).flatten().cpu().numpy()
                
                # Apply Calibrated Thresholds for Acting
                if aspects[i] == "acting":
                    if probs[1] >= 0.20 and probs[1] > probs[2]:
                        pred_class = 1
                    elif probs[2] >= 0.15:
                        pred_class = 2
                    elif probs[1] >= 0.20:
                        pred_class = 1
                    else:
                        pred_class = 0
                else:
                    pred_class = np.argmax(probs)
                
                sentiment_str = sentiment_labels[pred_class]
                confidence = probs[pred_class] * 100
                prob_str = f"Pos: {probs[0]*100:.1f}% | Neg: {probs[1]*100:.1f}% | Neu: {probs[2]*100:.1f}%"
                
                print(f"- {aspects[i].capitalize():<15}: {sentiment_str:<10} (Confidence: {confidence:.2f}%)")
                print(f"  [Probabilities ]: {prob_str}")
                print(f"  [Matched Clause]: '{clause}'")
                any_detected = True
                
    if not any_detected:
        print("No specific aspects detected via keywords in this review.")
        
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
