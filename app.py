from flask import Flask, request, render_template, jsonify
from preprocess import preprocess_document
from utils import generate_summary, retrieve_cases, answer_questions
import pandas as pd

df = pd.read_csv('judgments.csv')
df=df.head(1000)
case_database = df.apply(
    lambda row: f"Case No: {row['case_no']}, Petitioner: {row['pet']}, Respondent: {row['res']}, "
                f"Judgement By: {row['judgement_by']}, Bench: {row['bench']}, "
                f"Judgement Date: {row['judgment_dates']}", axis=1
).tolist()


app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['document']
    if not file:
        return "Please upload a document."

    processed_doc = preprocess_document(file)

    summary = generate_summary(processed_doc)

    similar_cases = retrieve_cases(processed_doc, case_database)  

    return render_template('results.html', summary=summary, cases=similar_cases)


@app.route('/ask', methods=['POST'])
def ask():
    question = request.json.get('question')
    document = request.json.get('document')
    answer = answer_questions(question, document)
    return jsonify({'answer': answer})

if __name__ == '__main__':
    app.run(debug=True)
