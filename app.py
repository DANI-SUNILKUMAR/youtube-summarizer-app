import os
import re
import time
import html
import traceback
from flask import Flask, render_template, request, redirect
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi

app = Flask(__name__)

PROJECT_ID = "involuted-box-491010-j0"
LOCATION = "global"

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION,
)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


def extract_video_id(youtube_url: str) -> str:
    patterns = [
        r"v=([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
        r"youtube\.com/shorts/([a-zA-Z0-9_-]{11})",
        r"youtube\.com/embed/([a-zA-Z0-9_-]{11})",
    ]

    for pattern in patterns:
        match = re.search(pattern, youtube_url)
        if match:
            return match.group(1)

    raise ValueError("Invalid YouTube URL. Could not extract video ID.")


def get_transcript_text(video_id: str) -> str:
    api = YouTubeTranscriptApi()
    fetched_transcript = api.fetch(video_id)
    return " ".join(snippet.text for snippet in fetched_transcript)


def shorten_transcript(transcript_text: str, max_chars: int = 6000) -> str:
    transcript_text = transcript_text.strip()
    if len(transcript_text) <= max_chars:
        return transcript_text
    return transcript_text[:max_chars] + "\n\n[Transcript truncated for length]"


def build_prompt(transcript_text: str, youtube_link: str, additional_prompt: str) -> str:
    prompt = f"""
You are a YouTube video summarizer.

Your job is to summarize ONLY the content present in the transcript below.

Rules:
- Do not add outside knowledge.
- Do not guess missing details.
- Do not use childish tone unless explicitly requested.
- If something is unclear in the transcript, say it is unclear.
- Keep the response professional and accurate.

Output format:
1. Summary
2. Key Points
3. Important Takeaways
4. One-line Conclusion

YouTube Link:
{youtube_link}

Transcript:
{transcript_text}
""".strip()

    if additional_prompt and additional_prompt.strip():
        prompt += f"\n\nAdditional user instruction:\n{additional_prompt.strip()}"

    return prompt

def call_gemini_with_retry(model: str, prompt: str, retries: int = 3, delay: int = 8) -> str:
    config = types.GenerateContentConfig(
        temperature=0.0,
        top_p=0.8,
        max_output_tokens=900,
        response_modalities=["TEXT"],
    )

    last_error = None

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )

            if response and getattr(response, "text", None):
                return response.text

            return "No summary generated."

        except Exception as e:
            last_error = e
            error_text = str(e)

            if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
                if attempt < retries - 1:
                    time.sleep(delay * (attempt + 1))
                    continue

            raise e

    raise last_error


def generate_summary_from_transcript(youtube_link: str, model: str, additional_prompt: str) -> str:
    video_id = extract_video_id(youtube_link)
    transcript_text = get_transcript_text(video_id)
    transcript_text = shorten_transcript(transcript_text, max_chars=6000)

    print("\n--- TRANSCRIPT PREVIEW START ---")
    print(transcript_text[:1500])
    print("--- TRANSCRIPT PREVIEW END ---\n")

    prompt = build_prompt(transcript_text, youtube_link, additional_prompt)
    return call_gemini_with_retry(model, prompt)


@app.route("/summarize", methods=["GET", "POST"])
def summarize():
    if request.method == "GET":
        return redirect("/")

    youtube_link = request.form.get("youtube_link", "").strip()
    additional_prompt = ""
    model = request.form.get("model", "").strip() or "gemini-2.5-flash-lite"

    if not youtube_link:
        return "Error: Please provide a YouTube link.", 400

    try:
        summary = generate_summary_from_transcript(youtube_link, model, additional_prompt)
        return f"<pre style='white-space: pre-wrap; word-wrap: break-word;'>{html.escape(summary)}</pre>"

    except Exception as e:
        traceback.print_exc()
        error_text = str(e)

        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return (
                "<h3>Quota or capacity issue</h3>"
                "<p>Vertex AI is currently rejecting the request due to quota or temporary capacity limits.</p>"
                "<p>Try again after a few minutes, or use a lighter model like <b>gemini-2.5-flash-lite</b>.</p>",
                429,
            )

        return (
            f"<h3>Something went wrong</h3>"
            f"<p><b>Error:</b> {html.escape(error_text)}</p>"
            f"<p>Possible reasons:</p>"
            f"<ul>"
            f"<li>The video has no captions/transcript available</li>"
            f"<li>The YouTube link is invalid</li>"
            f"<li>Your Vertex AI project/model setup is incorrect</li>"
            f"</ul>",
            500,
        )


if __name__ == "__main__":
    server_port = int(os.environ.get("PORT", "8080"))
    app.run(debug=True, host="0.0.0.0", port=server_port)