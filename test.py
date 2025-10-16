# Import required libraries
from transformers import pipeline
from sentence_transformers import SentenceTransformer

# Initialize summarization pipeline
def create_summarization_pipeline():
    try:
        summarization_pipeline = pipeline('summarization', model='facebook/bart-large-cnn')
        print("Summarization pipeline created successfully.")
        return summarization_pipeline
    except Exception as e:
        print("Error initializing summarization pipeline:", e)
        return None

# Initialize question-answering pipeline
def create_qa_pipeline():
    try:
        qa_pipeline = pipeline('question-answering', model='deepset/roberta-base-squad2')
        print("Question-Answering pipeline created successfully.")
        return qa_pipeline
    except Exception as e:
        print("Error initializing QA pipeline:", e)
        return None

# Initialize retrieval model
def create_retrieval_model():
    try:
        retrieval_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("Retrieval model created successfully.")
        return retrieval_model
    except Exception as e:
        print("Error initializing retrieval model:", e)
        return None

# Create and test the models
if __name__ == "__main__":
    # Create pipelines/models
    summarization_pipeline = create_summarization_pipeline()
    qa_pipeline = create_qa_pipeline()
    retrieval_model = create_retrieval_model()

    # Dummy examples to test the pipelines/models
    if summarization_pipeline:
        text = "The quick brown fox jumps over the lazy dog. This is a long sentence just to test summarization."
        summary = summarization_pipeline(text, max_length=50, min_length=10, do_sample=False)
        print("Summary:", summary)

    if qa_pipeline:
        context = "The Eiffel Tower is one of the most famous landmarks in Paris, France."
        question = "Where is the Eiffel Tower located?"
        answer = qa_pipeline({'context': context, 'question': question})
        print("Answer:", answer)

    if retrieval_model:
        sentences = ["The Eiffel Tower is in Paris.", "The Great Wall of China is in China.", 
                     "The Colosseum is in Rome."]
        embeddings = retrieval_model.encode(sentences)
        print("Embeddings generated for sentences:", embeddings.shape)
