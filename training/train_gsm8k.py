import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.tokenizer import load_tokenizer, tokenize_dataset
from training.evaluate import print_evaluation

def train():
    """Pipeline for fine-tuning on GSM8K using LoRA."""
    print("Loading GSM8K dataset...")
    try:
        dataset = load_dataset("gsm8k", "main")
        train_data = dataset["train"].select(range(3000))
        test_data = dataset["test"].select(range(1000))
        print(f"Loaded {len(train_data)} train samples and {len(test_data)} test samples.")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
        
    print("Loading Model and Tokenizer (distilgpt2 used for resource-limited environments)...")
    # Swap 'distilgpt2' to 'meta-llama/Llama-3.2-1B' when HF tokens and adequate compute are present
    model_name = "distilgpt2" 
    tokenizer = load_tokenizer(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    print("Configuring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, 
        r=8,
        lora_alpha=32,
        lora_dropout=0.1
    )
    model = get_peft_model(model, lora_config)
    
    print("Tokenizing the dataset...")
    train_tokenized = tokenize_dataset(train_data, tokenizer)
    test_tokenized = tokenize_dataset(test_data, tokenizer)
    
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        logging_dir='./logs',
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_steps=50,
        learning_rate=2e-4,
        fp16=torch.cuda.is_available()
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=test_tokenized,
    )
    
    print("Starting Training Loop...")
    trainer.train()
    
    print("Evaluating Model...")
    eval_results = trainer.evaluate()
    print_evaluation(eval_results)
    
    model.save_pretrained("./fine_tuned_gsm8k")
    print("Training Complete. Model saved to ./fine_tuned_gsm8k")

if __name__ == "__main__":
    train()
