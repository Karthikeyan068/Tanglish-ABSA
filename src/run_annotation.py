import os
import sys

# Ensure src can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_preprocessing import annotate_dataset

if __name__ == "__main__":
    input_path = os.path.join("data", "test.tsv")
    output_path = os.path.join("data", "annotated_dataset.csv")
    
    if not os.path.exists("data"):
        os.makedirs("data")
        
    annotate_dataset(input_path, output_path)
