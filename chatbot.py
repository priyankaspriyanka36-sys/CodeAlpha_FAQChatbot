import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data
nltk.download("punkt")


# --------------------------------------------------
# FAQ QUESTIONS
# --------------------------------------------------

faq_questions = [
    "What is the college name?",
    "What courses are offered?",
    "What are the college timings?",
    "When does the college start?",
    "When does the college end?",
    "How can I apply for admission?",
    "How do I get admission?",
    "Where is the college located?",
    "What documents are required for admission?",
    "Which documents should I bring for admission?",
    "Is hostel facility available?",
    "Does the college provide hostel accommodation?",
    "How can I contact the college?",
    "What are the admission requirements?",
    "Is there a library in the college?",
    "Does the college have a computer lab?",
    "Are scholarships available for students?",
    "How can I apply for a scholarship?"
]


# --------------------------------------------------
# FAQ ANSWERS
# --------------------------------------------------

faq_answers = [
    "The college offers undergraduate and postgraduate programs.",
    "The college offers various undergraduate and postgraduate courses.",
    "The college timings are generally from 9 AM to 4 PM.",
    "The college generally starts at 9 AM.",
    "The college generally ends at 4 PM.",
    "You can apply for admission by contacting the college admission office.",
    "For admission, contact the college admission office for the application process.",
    "Please contact the college office for the exact location details.",
    "Students generally need academic certificates, identity proof, photographs, and other required documents.",
    "Please bring your academic certificates, identity proof, photographs, and other documents requested by the college.",
    "Please contact the college administration to confirm hostel availability.",
    "Hostel accommodation may be available depending on the college facilities. Contact the administration for details.",
    "You can contact the college office for further information.",
    "Admission requirements depend on the course. Contact the admission office for the latest requirements.",
    "Yes, the college provides library facilities for students.",
    "Yes, computer lab facilities are available for academic and practical learning.",
    "Scholarships may be available for eligible students. Contact the college office for current scholarship opportunities.",
    "You can apply for scholarships through the college or the relevant scholarship portal."
]


# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

def preprocess_text(text):
    text = text.lower()
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    return text


# Preprocess FAQ questions
processed_questions = [
    preprocess_text(question)
    for question in faq_questions
]


# --------------------------------------------------
# TF-IDF VECTORIZATION
# --------------------------------------------------

vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    processed_questions
)


# --------------------------------------------------
# GET CHATBOT RESPONSE
# --------------------------------------------------

def get_response(user_question):

    # Preprocess user question
    user_question = preprocess_text(user_question)

    # Convert user question into TF-IDF vector
    user_vector = vectorizer.transform(
        [user_question]
    )

    # Calculate similarity
    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )

    # Find best matching FAQ
    best_match_index = similarity_scores.argmax()

    # Get similarity score
    best_score = similarity_scores[0][best_match_index]

    # Keywords related to the college domain
    college_keywords = [
        "college",
        "admission",
        "course",
        "courses",
        "timing",
        "start",
        "end",
        "document",
        "documents",
        "hostel",
        "contact",
        "library",
        "computer",
        "lab",
        "scholarship",
        "study",
        "student",
        "students",
        "campus"
    ]

    # Reject unrelated questions
    if best_score < 0.5 or not any(
        word in user_question.split()
        for word in college_keywords
    ):
        return (
            "Sorry, I don't understand that question. "
            "Please ask something related to the college."
        )

    # Return best matching answer
    return faq_answers[best_match_index]


# --------------------------------------------------
# TERMINAL CHATBOT
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 50)
    print("        COLLEGE FAQ CHATBOT")
    print("=" * 50)
    print("Ask your questions below.")
    print("Type 'exit' to close the chatbot.")
    print("=" * 50)

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print(
                "Bot: Thank you for using the College FAQ Chatbot!"
            )
            break

        if not user_input:
            print("Bot: Please enter a question.")
            continue

        response = get_response(user_input)

        print("Bot:", response)