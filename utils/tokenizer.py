from transformers import AutoTokenizer

def load_tokenizer(model_name: str):
    """Load standard tokenizer for model."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def tokenize_dataset(dataset, tokenizer, max_length=128):
    """Tokenize the GSM8K dataset entries."""
    def tokenize_function(examples):
        texts = [f"Question: {q}\nAnswer: {a}" for q, a in zip(examples["question"], examples["answer"])]
        return tokenizer(texts, padding="max_length", truncation=True, max_length=max_length)
    
    return dataset.map(tokenize_function, batched=True, remove_columns=["question", "answer"])
