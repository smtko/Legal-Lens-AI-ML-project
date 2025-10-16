from sentence_transformers import SentenceTransformer, losses, InputExample
from torch.utils.data import DataLoader

def train_retrieval_model():
    # Load pre-trained model
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name)

    # Load or create training data (replace with your data)
    train_examples = [
        InputExample(texts=["The Eiffel Tower is in Paris.", "The landmark is in France."]),
        InputExample(texts=["The Great Wall is in China.", "A famous wall located in China."])
    ]

    # Define DataLoader
    train_dataloader = DataLoader(train_examples, batch_size=16, shuffle=True)

    # Define loss function
    train_loss = losses.CosineSimilarityLoss(model)

    # Train the model
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=5,
        warmup_steps=100,
        output_path="./retrieval_model"
    )
    print("Retrieval model training complete.")

train_retrieval_model()
