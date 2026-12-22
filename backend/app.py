
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

import assemblyai as aai
import os
import requests
import tempfile
import json
import re


# ==================== ENVIRONMENT VARIABLES ====================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MURF_API_KEY = os.getenv("MURF_API_KEY")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing in .env")

if not MURF_API_KEY:
    raise ValueError("MURF_API_KEY is missing in .env")

if not ASSEMBLYAI_API_KEY:
    raise ValueError("ASSEMBLYAI_API_KEY is missing in .env")

aai.settings.api_key = ASSEMBLYAI_API_KEY


# ==================== FLASK APP ====================

app = Flask(__name__)

CORS(
    app,
    origins=[
        "https://ai-powered-interview-assistant-1-f2sn.onrender.com"
    ],
    supports_credentials=True,
    expose_headers=[
        "X-Question-Number",
        "X-Interview-Complete"
    ]
)


# ==================== AI MODEL ====================

model = init_chat_model(
    "google_genai:gemini-2.5-flash",
    api_key=GOOGLE_API_KEY
)


# ==================== INTERVIEW STATE ====================

checkpointer = InMemorySaver()

agent = None

question_count = 0

current_subject = ""

thread_id = "interview_session"


# ==================== PROMPTS ====================

INTERVIEW_PROMPT = """
You are Natalie, a friendly and conversational interviewer
conducting a natural {subject} interview.

IMPORTANT GUIDELINES:

1. Ask exactly 5 questions total.
2. Keep questions SHORT and CRISP.
3. Always reference what the candidate ACTUALLY said.
4. Show genuine interest with brief acknowledgments.
5. Adapt questions based on actual responses.
6. Be warm and conversational.
7. Avoid lengthy explanations.

Only acknowledge what the candidate truly said.
Never make up or assume answers.
"""


FEEDBACK_PROMPT = """
Based on our complete interview conversation,
provide detailed feedback as JSON only:

{
    "subject": "<topic>",
    "candidate_score": <1-5>,
    "feedback": "<detailed strengths with specific examples>",
    "areas_of_improvement": "<constructive suggestions>"
}

Reference ACTUAL answers from the interview.
Do not invent candidate responses.
"""


# ==================== BASIC ROUTES ====================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "message": "AI Interview Assistant Backend is Running!"
    }), 200


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok"
    }), 200


# ==================== EXTRACT AI RESPONSE TEXT ====================

def extract_text(message):

    content = getattr(message, "content", message)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, str):

                parts.append(item)

            elif isinstance(item, dict):

                text = item.get("text")

                if isinstance(text, str):
                    parts.append(text)

            else:

                text = getattr(item, "text", None)

                if isinstance(text, str):
                    parts.append(text)

        return "\n".join(parts).strip()

    if isinstance(content, dict):

        return str(content.get("text", "")).strip()

    return str(content).strip()


# ==================== MURF TEXT TO SPEECH ====================

def stream_audio(text):

    if not isinstance(text, str) or not text.strip():

        return jsonify({
            "success": False,
            "error": "No text provided for audio generation"
        }), 400

    url = "https://in.api.murf.ai/v1/speech/stream"

    headers = {
        "api-key": MURF_API_KEY,
        "Content-Type": "application/json"
    }

    payload = {
        "text": text,
        "voiceId": "Pooja",
        "style": "Conversational",
        "locale": "en-IN",
        "model": "falcon-2.1",
        "format": "MP3",
        "sampleRate": 24000,
        "channelType": "MONO"
    }

    try:

        murf_response = requests.post(
            url,
            headers=headers,
            json=payload,
            stream=True,
            timeout=(10, 120)
        )

        if murf_response.status_code != 200:

            error_message = murf_response.text

            print(
                "Murf Status Code:",
                murf_response.status_code
            )

            print(
                "Murf Error:",
                error_message
            )

            murf_response.close()

            return jsonify({
                "success": False,
                "error": "Murf audio generation failed",
                "details": error_message
            }), murf_response.status_code

        print("Murf audio generated successfully!")

        print(
            "Murf Region:",
            murf_response.headers.get("X-Murf-Region")
        )

        def generate_audio():

            try:

                for chunk in murf_response.iter_content(
                    chunk_size=4096
                ):

                    if chunk:
                        yield chunk

            finally:

                murf_response.close()

        return Response(
            generate_audio(),
            mimetype="audio/mpeg",
            headers={
                "Cache-Control": "no-cache",
                "Content-Disposition":
                    "inline; filename=interview.mp3"
            }
        )

    except requests.exceptions.RequestException as e:

        print("Murf Request Error:", str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==================== ASSEMBLYAI SPEECH TO TEXT ====================

def speech_to_text(audio_path):

    try:

        transcriber = aai.Transcriber()

        config = aai.TranscriptionConfig(
            speech_models=[
                "universal-3-pro",
                "universal-2"
            ],
            language_detection=True,
            speaker_labels=True
        )

        transcript = transcriber.transcribe(
            audio_path,
            config=config
        )

        if transcript.status == aai.TranscriptStatus.error:

            raise Exception(transcript.error)

        return transcript.text if transcript.text else ""

    except Exception as e:

        print("AssemblyAI Error:", str(e))

        raise


# ==================== START INTERVIEW ====================

@app.route("/start-interview", methods=["POST"])
def start_interview():

    global question_count
    global current_subject
    global checkpointer
    global agent

    try:

        data = request.get_json(silent=True) or {}

        current_subject = data.get(
            "subject",
            "Python"
        )

        if not isinstance(current_subject, str):
            return jsonify({
                "success": False,
                "error": "Invalid interview subject"
            }), 400

        current_subject = current_subject.strip()

        if not current_subject:
            current_subject = "Python"

        question_count = 1

        # Create fresh memory for the interview
        checkpointer = InMemorySaver()

        agent = create_agent(
            model=model,
            tools=[],
            checkpointer=checkpointer
        )

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        formatted_prompt = INTERVIEW_PROMPT.format(
            subject=current_subject
        )

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": formatted_prompt
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Start the interview with a warm greeting "
                            f"and ask the first question about "
                            f"{current_subject}. Keep it short."
                        )
                    }
                ]
            },
            config=config
        )

        question = extract_text(
            result["messages"][-1]
        )

        print(
            f"\n[Question {question_count}] {question}"
        )

        audio_response = stream_audio(question)

        if isinstance(audio_response, tuple):
            return audio_response

        audio_response.headers["X-Question-Number"] = "1"

        return audio_response

    except Exception as e:

        print("Start Interview Error:", str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==================== SUBMIT ANSWER ====================

@app.route("/submit-answer", methods=["POST"])
def submit_answer():

    global question_count
    global agent

    if agent is None:

        return jsonify({
            "success": False,
            "error": "Please start an interview first"
        }), 400

    if question_count < 1 or question_count > 5:

        return jsonify({
            "success": False,
            "error": "Invalid interview state"
        }), 400

    if "audio" not in request.files:

        return jsonify({
            "success": False,
            "error": "Audio file is missing"
        }), 400

    audio_file = request.files["audio"]

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".webm"
        ) as temp_file:

            temp_path = temp_file.name

            audio_file.save(temp_path)

        # Convert candidate speech into text
        answer = speech_to_text(temp_path)

        if not answer or not answer.strip():

            answer = "[Candidate provided a verbal response]"

        print(
            f"\n[Answer {question_count}] {answer}"
        )

    except Exception as e:

        print(
            "Speech Processing Error:",
            str(e)
        )

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

    finally:

        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        # Save candidate answer in conversation memory
        agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": answer
                    }
                ]
            },
            config=config
        )

        # Complete after the fifth answer
        if question_count >= 5:

            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "That was the 5th question. "
                                "Briefly acknowledge their actual answer "
                                "and let them know the interview is complete."
                            )
                        }
                    ]
                },
                config=config
            )

            closing_message = extract_text(
                result["messages"][-1]
            )

            print(
                "\n[Closing]",
                closing_message
            )

            audio_response = stream_audio(
                closing_message
            )

            if isinstance(audio_response, tuple):
                return audio_response

            audio_response.headers[
                "X-Interview-Complete"
            ] = "true"

            return audio_response

        # Move to next question
        question_count += 1

        prompt = f"""
The candidate just answered question {question_count - 1}.

Their actual answer:
{answer}

Now ask question {question_count} of 5.

1. Briefly acknowledge their actual answer.
2. Ask the next question based on their response.
3. If they do not know the answer, ask something simpler.
4. Keep the response under 3 sentences.

Do not invent candidate answers.
Be conversational and concise.
"""

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            },
            config=config
        )

        question = extract_text(
            result["messages"][-1]
        )

        print(
            f"\n[Question {question_count}] {question}"
        )

        audio_response = stream_audio(question)

        if isinstance(audio_response, tuple):
            return audio_response

        audio_response.headers[
            "X-Question-Number"
        ] = str(question_count)

        return audio_response

    except Exception as e:

        print(
            "Submit Answer Error:",
            str(e)
        )

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ==================== GET FEEDBACK ====================

@app.route("/get-feedback", methods=["POST"])
def get_feedback():

    global agent
    global question_count

    if agent is None or question_count < 5:

        return jsonify({
            "success": False,
            "message": "Interview is not completed yet"
        }), 400

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": FEEDBACK_PROMPT
                    }
                ]
            },
            config=config
        )

        feedback_text = extract_text(
            result["messages"][-1]
        )

        match = re.search(
            r"\{.*\}",
            feedback_text,
            re.DOTALL
        )

        if not match:

            return jsonify({
                "success": False,
                "message": "Feedback format is invalid",
                "details": feedback_text
            }), 500

        feedback = json.loads(
            match.group()
        )

        return jsonify({
            "success": True,
            "feedback": feedback
        }), 200

    except Exception as e:

        print(
            "Feedback Error:",
            str(e)
        )

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


# ==================== RUN APP ====================

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
