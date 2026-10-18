import os
from huggingface_hub import hf_hub_download

def main():
    repo_id = 'mradermacher/ECE-Tanglish-Llama-3-API-GGUF'
    filename = 'ECE-Tanglish-Llama-3-API.Q4_K_M.gguf'
    
    # Save to Downloads folder
    download_dir = os.path.join(os.path.expanduser('~'), 'Downloads', 'TanglishModel')
    os.makedirs(download_dir, exist_ok=True)
    
    print(f"Starting download of {filename}...")
    print(f"Destination: {download_dir}")
    print("The huggingface_hub library will display a progress bar below.")
    print("-" * 50)
    
    try:
        # hf_hub_download inherently uses tqdm for a progress bar
        file_path = hf_hub_download(
            repo_id=repo_id, 
            filename=filename, 
            local_dir=download_dir,
            local_dir_use_symlinks=False # Ensure the actual file is copied to the folder
        )
        print("-" * 50)
        print(f"Download Complete! File saved successfully to:\n{file_path}")
        print("\nYou can now open LM Studio, click the Folder icon, and drag this file into your LM Studio models folder.")
    except Exception as e:
        print(f"\nError during download: {e}")

if __name__ == "__main__":
    main()
