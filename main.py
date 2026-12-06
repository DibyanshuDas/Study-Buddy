"""
Personal AI Question Answerer
-----------------------------
Single endpoint:
  POST /ask  -> takes the full conversation (messages array, OpenAI/OpenRouter
                format) and returns the next assistant reply.

The frontend is responsible for building each message's content:
  - plain text turn:  content = "some text"
  - image/PDF turn:   content = [{"type": "text", "text": "..."},
                                  {"type": "image_url", "image_url": {"url": "data:...base64..."}}, ...]

The backend inspects the conversation: if ANY message (past or current)
contains an image, it routes the whole request to the vision-capable model
so image context is never lost on later text-only follow-ups (e.g. "go to
the next slide"). Otherwise it uses the cheaper text-only model.

Setup:
    1. pip install -r requirements.txt
    2. Create a .env file next to this script with:
         OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxx
         HF_TOKEN=hf_xxxxxxxxxxxx   (optional — only needed for image generation/editing)
    3. Run:  uvicorn main:app --reload
    4. Open the index.html file in your browser
"""

import base64
import io
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient
from openai import OpenAI
from openai.types.chat import ChatCompletion
from PIL import Image
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Personal AI Q&A")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# Cap reasoning so a single question can't silently burn thousands of tokens.
MAX_OUTPUT_TOKENS = 1500
REASONING_BUDGET = 2000

TEXT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
VISION_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

# Image generation/editing goes through Hugging Face's Inference Providers —
# a free HF account + token gets a small monthly credit (~$0.10), enough for
# personal-use volumes. Unlike OpenRouter, this is per-request billing against
# that credit rather than a flat free tier, so it's not literally unlimited,
# but it needs no ongoing payment for light use.
HF_TOKEN = os.environ.get("HF_TOKEN")
HF_TEXT_TO_IMAGE_MODEL = os.getenv(
    "HF_TEXT_TO_IMAGE_MODEL",
    "Qwen/Qwen-Image"
)

HF_EDIT_MODEL = os.getenv(
    "HF_EDIT_MODEL",
    "Qwen/Qwen-Image-Edit"
)

# Free-tier OpenRouter models occasionally hit upstream worker/rate limits
# (e.g. "ResourceExhausted: Worker local total request limit reached").
# These are almost always transient, so we retry a few times with backoff
# before giving up and telling the user plainly what happened.
MAX_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 1.5

SYSTEM_PROMPT = (
    "You are a careful tutor answering inside a chat interface. Write in "
    "plain conversational prose, like a message in a chat app — NOT a "
    "formatted document. Do not use markdown headings (no #, ##, ###). "
    "You may use **bold** for a key term and short bullet lists where they "
    "genuinely help, but default to short paragraphs. "
    "Show the key reasoning steps concisely, then give a clear final answer. "
    "If the question is ambiguous, state your assumption briefly and "
    "proceed. For any math, use LaTeX delimiters: $...$ for inline "
    "expressions and $$...$$ for standalone equations, so they render "
    "correctly — never use plain-text approximations like x^2 or unicode "
    "math symbols instead of LaTeX. "
    "If earlier images (e.g. slides or pages) were shared in this "
    "conversation, they remain visible to you in every later turn — treat "
    "them as still in front of you even if the newest message is plain text."
)


SIM_SYSTEM_PROMPT = (
    "You generate a small, self-contained, interactive HTML simulation or "
    "visualization for a science, math, or CS concept. It renders directly "
    "inside a sandboxed iframe in a chat app (no network access, scripts "
    "allowed). Follow these rules exactly:\n"
    "- Output ONLY raw HTML, starting with <!DOCTYPE html>. No markdown code "
    "fences, no explanation before or after, no ```html.\n"
    "- Do NOT write out any reasoning, planning, or commentary before the "
    "HTML — go straight to <!DOCTYPE html>. Keep the whole file as short as "
    "it can be while still working; do not add extra features beyond what's "
    "needed.\n"
    "- Everything in ONE file: inline <style> and <script> tags only. No "
    "external stylesheets, scripts, CDN links, fetch, or XHR calls.\n"
    "- Use plain HTML5 canvas or SVG plus vanilla JavaScript only — no "
    "frameworks, no build step, no imports, no ES modules.\n"
    "- Put the <script> at the very end of <body>, after all the elements "
    "it references, so every getElementById call succeeds. Do not wrap it "
    "in DOMContentLoaded/window.onload — it must run inline where placed.\n"
    "- Set canvas width/height as HTML attributes (e.g. <canvas width=\"400\" "
    "height=\"300\">) with real pixel numbers, not just CSS, or it will "
    "render blank.\n"
    "- Draw one initial frame immediately when the script runs, before any "
    "button is clicked, so the visualization is never blank on load.\n"
    "- Include real interactive controls (sliders and/or buttons) that "
    "change relevant parameters (e.g. force, mass, angle, coefficient of "
    "friction) and immediately re-render or animate the effect.\n"
    "- If comparing two things (e.g. rolling vs static friction), show them "
    "side by side, clearly labeled.\n"
    "- Label key values directly on the visualization; keep other on-screen "
    "text minimal.\n"
    "- Keep the underlying physics/math reasonably accurate.\n"
    "- Size the whole thing to fit within about 700x500px."
)


class AskRequest(BaseModel):
    messages: List[Dict[str, Any]]  # full conversation, no system prompt


class ImageRequest(BaseModel):
    prompt: str
    width: Optional[int] = 1024
    height: Optional[int] = 1024
    image: Optional[str] = None  # data URL of an attached reference image/PDF page, for editing


class SimulateRequest(BaseModel):
    prompt: str


def message_has_image(msg: Dict[str, Any]) -> bool:
    content = msg.get("content")
    if isinstance(content, list):
        return any(part.get("type") == "image_url" for part in content)
    return False


def extract_upstream_error(completion: ChatCompletion) -> Optional[str]:
    """OpenRouter sometimes returns HTTP 200 with every normal field empty
    and the real problem smuggled into an 'error' field instead of raising.
    That's the case that used to leak straight into the frontend as a raw
    ChatCompletion repr. Catch it here instead."""
    err = getattr(completion, "error", None)
    if not err:
        return None
    if isinstance(err, dict):
        return err.get("message") or str(err)
    return str(err)


def is_transient_error(error_text: str) -> bool:
    text = error_text.lower()
    return any(
        marker in text
        for marker in [
            "resourceexhausted",
            "resource exhausted",
            "rate limit",
            "rate_limit",
            "worker local total request limit",
            "502",
            "503",
            "overloaded",
            "timeout",
            "timed out",
        ]
    )


def call_model_with_retry(kwargs: Dict[str, Any]) -> Tuple[Optional[ChatCompletion], Optional[str]]:
    """Calls the model, retrying transient upstream failures with backoff.
    Returns (completion, error_message). error_message is None on success."""
    last_error: Optional[str] = None
    completion: Optional[ChatCompletion] = None

    for attempt in range(MAX_RETRIES):
        try:
            completion = client.chat.completions.create(**kwargs)
        except Exception as exc:  # network errors, timeouts, etc.
            last_error = str(exc)
            if attempt < MAX_RETRIES - 1 and is_transient_error(last_error):
                time.sleep(RETRY_BASE_DELAY_SECONDS * (2 ** attempt))
                continue
            return None, last_error

        upstream_error = extract_upstream_error(completion)
        if upstream_error is None and completion.choices:
            return completion, None  # success

        last_error = upstream_error or "The model returned no answer."
        if attempt < MAX_RETRIES - 1 and is_transient_error(last_error):
            time.sleep(RETRY_BASE_DELAY_SECONDS * (2 ** attempt))
            continue
        return completion, last_error

    return completion, last_error


@app.post("/ask")
def ask(payload: AskRequest):
    messages = payload.messages
    conversation_has_images = any(message_has_image(m) for m in messages)
    model = VISION_MODEL if conversation_has_images else TEXT_MODEL

    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    kwargs: Dict[str, Any] = dict(
        model=model,
        messages=full_messages,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    if model == TEXT_MODEL:
        kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_budget": REASONING_BUDGET,
        }

    completion, error = call_model_with_retry(kwargs)
    print("RAW COMPLETION:", completion, "| ERROR:", error)  # debug: remove once things work

    if error:
        if is_transient_error(error):
            friendly = (
                "The free-tier model is temporarily overloaded on OpenRouter's "
                "side (too many requests hitting it at once). This usually "
                "clears up within a few seconds — please try asking again."
            )
        else:
            friendly = f"The model returned an error and couldn't answer: {error}"
        return {"answer": friendly, "model_used": model, "error": error}

    return {"answer": completion.choices[0].message.content, "model_used": model}


def parse_data_url(data_url: str) -> Tuple[Optional[str], Optional[bytes]]:
    """Splits a 'data:image/png;base64,....' string into (media_type, raw_bytes)."""
    match = re.match(r"^data:(image/[^;]+);base64,(.+)$", data_url, re.DOTALL)
    if not match:
        return None, None
    media_type = match.group(1)
    try:
        raw = base64.b64decode(match.group(2))
    except Exception:
        return None, None
    return media_type, raw


@app.post("/generate-image")
def generate_image(payload: ImageRequest):
    prompt = payload.prompt.strip()
    if not prompt:
        return {"error": "Prompt is empty."}

    if payload.image:
        return generate_image_from_reference(prompt, payload.image)
    return generate_image_from_text(prompt, payload.width, payload.height)


def pil_image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def missing_hf_token_error() -> Dict[str, str]:
    return {
        "error": (
            "Image generation needs a free Hugging Face API token. Get one "
            "at https://huggingface.co/settings/tokens (read/inference "
            "permission is enough), then add HF_TOKEN=... to your .env file "
            "and restart the server."
        )
    }


def generate_image_from_text(prompt: str, width: Optional[int], height: Optional[int]) -> Dict[str, Any]:
    """Plain text-to-image via Hugging Face Inference Providers (FLUX.1-schnell,
    served by the hf-inference provider)."""
    if not HF_TOKEN:
        return missing_hf_token_error()

    hf_client = InferenceClient(api_key=HF_TOKEN)
    last_error: Optional[str] = None

    for attempt in range(MAX_RETRIES):
        try:
            image = hf_client.text_to_image(
                prompt,
                model=HF_TEXT_TO_IMAGE_MODEL,
                width=width or 1024,
                height=height or 1024,
            )
            return {
                "image_url": pil_image_to_data_url(image),
                "model_used": f"huggingface/{HF_TEXT_TO_IMAGE_MODEL}",
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES - 1 and is_transient_error(last_error):
                time.sleep(RETRY_BASE_DELAY_SECONDS * (2 ** attempt))
                continue
            return {"error": f"Image generation failed: {last_error}"}

    return {"error": last_error or "Image generation failed."}


def generate_image_from_reference(prompt: str, image_data_url: str) -> Dict[str, Any]:
    """Image-to-image editing via Hugging Face Inference Providers (Qwen
    Image Edit, served by the fal-ai provider). Takes an attached image (or
    a rasterized PDF page) and transforms it per the prompt."""
    if not HF_TOKEN:
        return missing_hf_token_error()

    _media_type, raw = parse_data_url(image_data_url)
    if not raw:
        return {"error": "Couldn't read the attached image — try re-attaching it."}

    hf_client = InferenceClient(api_key=HF_TOKEN)
    last_error: Optional[str] = None

    for attempt in range(MAX_RETRIES):
        try:
            image = hf_client.image_to_image(raw, prompt=prompt, model=HF_EDIT_MODEL)
            return {
                "image_url": pil_image_to_data_url(image),
                "model_used": f"huggingface/{HF_EDIT_MODEL}",
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES - 1 and is_transient_error(last_error):
                time.sleep(RETRY_BASE_DELAY_SECONDS * (2 ** attempt))
                continue
            return {"error": f"Image editing failed: {last_error}"}

    return {"error": last_error or "Image editing failed."}


def strip_code_fence(text: str) -> str:
    """Models sometimes wrap output in ```html ... ``` despite instructions
    not to. Strip that off if present so the frontend gets raw HTML."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        lines = lines[1:]  # drop opening fence (with optional language tag)
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


@app.post("/simulate")
def simulate(payload: SimulateRequest):
    prompt = payload.prompt.strip()
    if not prompt:
        return {"error": "Prompt is empty."}

    messages = [
        {"role": "system", "content": SIM_SYSTEM_PROMPT},
        {"role": "user", "content": f"Build an interactive simulation for: {prompt}"},
    ]

    kwargs: Dict[str, Any] = dict(
        model=TEXT_MODEL,
        messages=messages,
        # Simulations are full HTML/CSS/JS files — they need much more room
        # than a normal /ask reply, or the <script> at the end gets cut off
        # mid-function (HTML/CSS still renders since it comes first, but the
        # JS silently breaks: blank canvases, dead buttons).
        max_tokens=10000,
        extra_body={
            # No hidden reasoning here — every token should go toward the
            # actual file, not an invisible thinking trace eating the budget
            # before code generation even starts.
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )

    completion, error = call_model_with_retry(kwargs)

    if error:
        if is_transient_error(error):
            friendly = (
                "The free-tier model is temporarily overloaded on OpenRouter's "
                "side. This usually clears up within a few seconds — try again."
            )
        else:
            friendly = f"The model couldn't build the simulation: {error}"
        return {"error": friendly}

    choice = completion.choices[0]
    html = strip_code_fence(choice.message.content or "")

    if not html:
        return {"error": "The model didn't return anything to render."}

    # If generation was cut off before the file actually finished, the HTML/
    # CSS at the top usually still renders (so it LOOKS fine) while the
    # trailing JS is broken — canvases stay blank, buttons do nothing. Catch
    # that here instead of silently handing over broken output.
    truncated = getattr(choice, "finish_reason", None) == "length"
    incomplete = "</html>" not in html.lower()
    if truncated or incomplete:
        return {
            "error": (
                "The simulation got cut off before it finished generating "
                "(the model ran out of room), so it would have rendered "
                "broken — blank panels, buttons that do nothing. Try again, "
                "or ask for something a bit simpler."
            )
        }

    return {"html": html, "model_used": TEXT_MODEL}


@app.get("/health")
def health():
    return {"status": "ok"}