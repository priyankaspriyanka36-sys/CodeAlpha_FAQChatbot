from flask import Flask, render_template, request
from chatbot import get_response

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():

    user_question = ""
    bot_response = ""

    if request.method == "POST":
        user_question = request.form.get("question", "").strip()

        if user_question:
            bot_response = get_response(user_question)
        else:
            bot_response = "Please enter a question."

    return render_template(
        "index.html",
        question=user_question,
        response=bot_response
    )


if __name__ == "__main__":
    app.run(debug=True)