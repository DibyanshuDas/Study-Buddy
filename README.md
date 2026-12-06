# Personal AI Q&A

A minimal app: type a question or upload a photo of one, get an answer from
Nemotron 3 Ultra (text) or Nemotron 3 Nano Omni (images), via OpenRouter.
It can also generate and edit images via Hugging Face's Inference Providers,
and build interactive HTML simulations from a text description.

## Setup

1. Get an OpenRouter API key: https://openrouter.ai/keys (free account, free tier works fine for personal use)

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Create a `.env` file in this folder:
   ```
   OPENROUTER_API_KEY=sk-or-v1-your-key-here
   HF_TOKEN=hf_your-token-here
   ```
   Get a Hugging Face token (free) at https://huggingface.co/settings/tokens
   — "read" or "fine-grained: inference" permission is enough. This powers
   image generation and editing; the rest of the app works without it.

4. Start the backend:
   ```
   uvicorn main:app --reload
   ```
   It runs at http://localhost:8000

5. Open `index.html` directly in your browser (double-click it, or drag it
   into a browser tab). It talks to the backend at localhost:8000.

## Image generation & editing

Click the 🎨 button in the input bar to switch the text box into
"generate an image" mode — type a description and it'll come back as an
image in the chat instead of a text answer. Click 🎨 again to go back to
normal Q&A.

You can also **attach an image or PDF** (📎) while in this mode: instead of
generating from scratch, the attached image (or the first page of the PDF,
converted to an image) gets edited according to your prompt — e.g. attach a
photo and type "make it look like a watercolor painting."

Every plain-text answer from the AI also gets a small **"🎨 Visualize
this"** button underneath it — click it to generate an illustrative
diagram/image based on that specific answer, without retyping anything.

All of this runs through **Hugging Face's Inference Providers**:
- Text-to-image uses `black-forest-labs/FLUX.1-schnell`.
- Image editing (attach mode) uses `Qwen/Qwen-Image-Edit`.

Trade-offs to know about:

- Requires a free Hugging Face account + `HF_TOKEN` (see Setup above). No
  token means image features return a clear error, but the rest of the app
  keeps working.
- The free monthly credit is small (roughly $0.10 worth of usage at the
  time of writing) — enough for occasional personal use, not heavy daily
  generation. If you exhaust it, either wait for the monthly reset or
  upgrade to Hugging Face PRO ($9/mo) for a much larger allowance.
- Cold starts and per-provider rate limits can make the first request in a
  while slower than the rest.

If you'd rather swap in a different image backend (Pollinations, OpenRouter,
etc.), the frontend doesn't care — it just expects `/generate-image` to
return `{"image_url": "data:..."}`, so you can replace
`generate_image_from_text` / `generate_image_from_reference` in `main.py`
independently.

## Interactive simulations

Click ⚙️ to switch the input into "build a simulation" mode — describe a
concept (e.g. "rolling friction vs static friction", "pendulum with
adjustable length and gravity") and the AI writes a small self-contained
HTML/CSS/JS simulation with real controls (sliders, buttons) that renders
directly in the chat as an interactive `<iframe>`.

A few notes:

- This uses the same free Nemotron text model as regular Q&A — no extra
  cost, but it's asking a general chat model to write working front-end
  code on the fly, so quality varies. Physics-y, mechanical concepts
  (friction, projectile motion, pendulums, circuits) tend to work better
  than anything requiring precise data or 3D.
- The iframe is sandboxed with `allow-scripts` only (no same-origin, no
  network, no top-level navigation), so a broken or odd simulation can't
  do anything to the rest of the page.
- Simulate mode and image-generation mode are mutually exclusive — turning
  one on turns the other off.
- If the model's output isn't valid HTML for some reason, you'll see an
  error message in the chat instead of a blank iframe.

## Notes

- `MAX_OUTPUT_TOKENS` and `REASONING_BUDGET` in `main.py` cap how much the
  model "thinks" per question. At 100 questions/day for personal use, the
  free tier should comfortably cover you — but if you notice rate-limit
  errors, that's OpenRouter's free-tier request cap, not a code bug.
- If you later want to run this from your phone/other devices on your wifi,
  change `API_BASE` in `index.html` from `localhost` to your computer's local
  IP address (e.g. `http://192.168.1.23:8000`).
- No login, no database, no rate limiting — intentionally bare-bones since
  this is just for you right now. Add those later if you open it up to
  others.
