# College FAQ Chatbot

A simple AI-powered College FAQ Chatbot built using Python, NLP, Flask, NLTK, and Scikit-learn.

The chatbot uses TF-IDF vectorization and cosine similarity to understand a user's question and return the most relevant FAQ answer.

## Features

- Natural Language Processing
- TF-IDF text vectorization
- Cosine similarity matching
- College FAQ question-answer system
- Web-based chatbot interface
- Unrelated question detection
- Simple and user-friendly interface

## Technologies Used

- Python
- Flask
- NLTK
- Scikit-learn
- HTML
- CSS

## How It Works

1. The user enters a question.
2. The question is converted into lowercase text and punctuation is removed.
3. TF-IDF converts the question into a numerical vector.
4. Cosine similarity compares the user question with stored FAQ questions.
5. The chatbot identifies the closest matching question.
6. The corresponding answer is displayed.
7. Questions outside the college domain are rejected.

## Project Structure

```text
FAQChatbot/
│
├── templates/
│   └── index.html
│
├── chatbot.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md