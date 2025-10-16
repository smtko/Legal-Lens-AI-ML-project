from transformers import BartForConditionalGeneration, BartTokenizer, Trainer, TrainingArguments
from datasets import load_dataset

def train_summarization_model():
    # Load pre-trained model and tokenizer
    model_name = "facebook/bart-large-cnn"
    model = BartForConditionalGeneration.from_pretrained(model_name)
    tokenizer = BartTokenizer.from_pretrained(model_name)

    # Load dataset (replace with your summarization dataset)
    dataset = load_dataset("cnn_dailymail", "3.0.0", split="train[:1%]")
    
    # Preprocess dataset
    def preprocess_data(example):
        inputs = tokenizer(example['article'], max_length=1024, truncation=True, padding="max_length")
        targets = tokenizer(example['highlights'], max_length=128, truncation=True, padding="max_length")
        inputs['labels'] = targets['input_ids']
        return inputs

    tokenized_dataset = dataset.map(preprocess_data, batched=True)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir="./summarization_model",
        evaluation_strategy="steps",
        per_device_train_batch_size=2,
        num_train_epochs=3,
        save_steps=500,
        save_total_limit=2,
        remove_unused_columns=False,
        logging_dir="./logs"
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset
    )

    # Train the model
    trainer.train()

    # Save the model
    model.save_pretrained("./summarization_model")
    tokenizer.save_pretrained("./summarization_model")
    print("Summarization model training complete.")

train_summarization_model()
