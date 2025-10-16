from transformers import RobertaForQuestionAnswering, RobertaTokenizer, Trainer, TrainingArguments
from datasets import load_dataset

def train_qa_model():
    # Load pre-trained model and tokenizer
    model_name = "deepset/roberta-base-squad2"
    model = RobertaForQuestionAnswering.from_pretrained(model_name)
    tokenizer = RobertaTokenizer.from_pretrained(model_name)

    
    dataset = load_dataset("squad", split="train[:1%]")

    # Preprocess dataset
    def preprocess_data(example):
        inputs = tokenizer(
            example['context'], example['question'],
            max_length=512, truncation=True, padding="max_length"
        )
        inputs['start_positions'] = example['answers']['answer_start'][0]
        inputs['end_positions'] = example['answers']['answer_start'][0] + len(example['answers']['text'][0])
        return inputs

    tokenized_dataset = dataset.map(preprocess_data, batched=True)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir="./qa_model",
        evaluation_strategy="steps",
        per_device_train_batch_size=4,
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
    model.save_pretrained("./qa_model")
    tokenizer.save_pretrained("./qa_model")
    print("QA model training complete.")

train_qa_model()
