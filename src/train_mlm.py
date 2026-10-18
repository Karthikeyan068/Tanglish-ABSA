import os
import argparse
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)

def main():
    parser = argparse.ArgumentParser(description="Domain Adaptation using Masked Language Modeling (MLM)")
    parser.add_argument("--corpus_file", type=str, default="tanglish_corpus.jsonl", help="Path to your unlabelled Tanglish corpus")
    parser.add_argument("--base_model", type=str, default="xlm-roberta-base", help="The base model to adapt")
    parser.add_argument("--output_dir", type=str, default="xlm-roberta-tanglish", help="Where to save the adapted model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per device")
    args = parser.parse_args()

    print(f"Loading {args.base_model} and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model)

    print(f"Loading dataset from {args.corpus_file}...")
    # This automatically reads your JSONL file, extracting the "text" field
    dataset = load_dataset("json", data_files=args.corpus_file, split="train")

    # We need to split into train and validation to see how well it's learning
    dataset = dataset.train_test_split(test_size=0.1)

    # Tokenization function
    def tokenize_function(examples):
        # We tokenize the texts. max_length=128 is usually enough for internet comments.
        # truncation=True ensures we don't crash on super long reviews.
        return tokenizer(examples["text"], return_special_tokens_mask=True, truncation=True, max_length=128)

    print("Tokenizing the corpus (this might take a few minutes)...")
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=4, # Use multiple CPU cores for faster processing
        remove_columns=dataset["train"].column_names # Remove the raw text strings to save memory
    )

    # The Data Collator is the MAGIC part. 
    # It dynamically hides (masks) 15% of the words in every batch before feeding it to the model.
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        learning_rate=2e-5,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        save_strategy="epoch",
        fp16=True, # Use Mixed Precision for faster training if you have a GPU
        push_to_hub=False,
    )

    print("Starting MLM training...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        data_collator=data_collator,
    )

    trainer.train()

    print(f"Saving the adapted model to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print("\n✅ Done! You can now use this adapted model instead of the base model.")
    print(f"Example: model = XLMRobertaGatedFusion('{args.output_dir}')")

if __name__ == "__main__":
    main()
