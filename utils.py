# from transformers import pipeline
# from sentence_transformers import SentenceTransformer, util

# summarization_pipeline = pipeline('summarization', model='facebook/bart-large-cnn')  
# qa_pipeline = pipeline('question-answering', model='deepset/roberta-base-squad2')  
# retrieval_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# def generate_summary(document):
#     """
#     Generate a summary of the provided document using a pre-trained summarization model.
#     """
#     summary = summarization_pipeline(document, max_length=2000, min_length=50, do_sample=False)
#     return summary[0]['summary_text']

# def retrieve_cases(document, case_database):
#     """
#     Retrieve similar cases from the case database based on the document text.
#     """
    
#     query_embedding = retrieval_model.encode(document, convert_to_tensor=True)
#     case_embeddings = retrieval_model.encode(case_database, convert_to_tensor=True)

    
#     similarity_scores = util.pytorch_cos_sim(query_embedding, case_embeddings)

    
#     top_indices = similarity_scores.argsort(descending=True)[0][:5]
#     return [case_database[i] for i in top_indices]

# def answer_questions(question, document):
#     """
#     Answer questions based on the document context using a pre-trained QA model.
#     """
#     qa_input = {'context': document, 'question': question}
#     answer = qa_pipeline(qa_input)
#     return answer['answer']

from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import logging


logging.basicConfig(level=logging.DEBUG)


summarization_pipeline = pipeline('summarization', model='facebook/bart-large-cnn')  
qa_pipeline = pipeline('question-answering', model='deepset/roberta-base-squad2')  
retrieval_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def chunk_text(text, chunk_size=512):
    """
    Split text into chunks of specified size.
    """
    words = text.split()
    for i in range(0, len(words), chunk_size):
        chunk = ' '.join(words[i:i + chunk_size])
        logging.debug(f"Chunk size: {len(chunk.split())}")
        yield chunk

def generate_summary(document):
    """
    Generate a summary of the provided document using a pre-trained summarization model.
    Handles long documents by processing in chunks.
    """
    summaries = []
    for chunk in chunk_text(document, chunk_size=500):  
        if len(chunk.split()) > 1024: 
            raise ValueError("Chunk size exceeds the model's token limit.")
        summary = summarization_pipeline(chunk, max_length=200, min_length=50, do_sample=False)
        summaries.append(summary[0]['summary_text'])
    return ' '.join(summaries)

def retrieve_cases(document, case_database):
    """
    Retrieve similar cases from the case database based on the document text.
    """
    query_embedding = retrieval_model.encode(document, convert_to_tensor=True)
    case_embeddings = retrieval_model.encode(case_database, convert_to_tensor=True)
    similarity_scores = util.pytorch_cos_sim(query_embedding, case_embeddings)
    top_indices = similarity_scores.argsort(descending=True)[0][:5]
    return [case_database[i] for i in top_indices]

def answer_questions(question, document):
    """
    Answer questions based on the document context using a pre-trained QA model.
    """
    qa_input = {'context': document, 'question': question}
    answer = qa_pipeline(qa_input)
    return answer['answer']


if __name__ == "__main__":
    long_document = """Your long text here..."""  
    case_database = [
        "Case 1: This is an example case.",
        "Case 2: Another example case.",
        "Case 3: Yet another example case."
    ]
    question = "What is the key takeaway from the document?"

    try:
        
        print("Generating summary...")
        summary = generate_summary(long_document)
        print("Summary:", summary)

        
        print("\nRetrieving similar cases...")
        similar_cases = retrieve_cases(long_document, case_database)
        print("Similar Cases:", similar_cases)

        
        print("\nAnswering a question...")
        answer = answer_questions(question, long_document)
        print("Answer:", answer)
    except Exception as e:
        print(f"Error: {e}")
