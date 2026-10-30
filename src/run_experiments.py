import os
import subprocess
import sys

def run_cmd(cmd):
    print(f"\nRunning command: {cmd}")
    # By not capturing stdout/stderr, the subprocess writes directly to the terminal.
    # This preserves the tqdm progress bars completely!
    process = subprocess.run(cmd, shell=True)
    
    if process.returncode != 0:
        print(f"Command failed with exit code: {process.returncode}")
        sys.exit(process.returncode)

if __name__ == "__main__":
    epochs = 2
    folds = 3
    
    print("="*60)
    print("   IEEE Tanglish ABSA - Running Full Ablation Study")
    print("="*60)
    
    # 1. Train Baseline
    print("\n[Experiment 1/3] Fine-tuning Text-Only XLM-RoBERTa Baseline Model...")
    run_cmd(f"python -u src/train.py --model_type baseline --epochs {epochs} --folds {folds}")
    
    # 2. Train Concat
    print("\n[Experiment 2/3] Fine-tuning XLM-RoBERTa + Emoji Concatenation Model...")
    run_cmd(f"python -u src/train.py --model_type concat --epochs {epochs} --folds {folds}")
    
    # 3. Train Gated
    print("\n[Experiment 3/3] Fine-tuning XLM-R-EGF (Gated Emoji-Text Fusion) Proposed Model...")
    run_cmd(f"python -u src/train.py --model_type gated --epochs {epochs} --folds {folds}")
    
    # 4. Evaluate and Compile Results
    print("\n[Evaluation] Benchmarking Models and Compiling IEEE Performance Table...")
    run_cmd("python -u src/eval.py")
    
    print("\n" + "="*60)
    print("All Experiments Completed Successfully!")
    print("="*60)
