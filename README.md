# English AI Voice Agent 🎙️

**Open‑Source Python Voice Assistant — Powered by Ollama, Whisper, and Kokoro Voice**

A fully open‑source real‑time English AI voice assistant built in Python. The agent listens, understands, and responds using **Whisper (STT)**, **Ollama (LLM)**, and **Kokoro (TTS)** — all locally hosted and open‑weight. Designed for real‑time, privacy‑preserving conversation and easily integrable with LiveKit, WebRTC, or any FastAPI backend.

---

## 🌍 Overview

The English AI Voice Agent processes live speech from users and replies in a natural English voice — entirely offline. It uses:

* **Speech‑to‑Text (STT)**: [Whisper Tiny‑EN] for fast, CPU‑based English transcription.
* **Language Model (LLM)**: [Ollama] running `qwen2.5:0.5b‑instruct‑q8_0` or `phi3:mini` for intelligent responses.
* **Text‑to‑Speech (TTS)**: [Kokoro Voice] using voice model `af_bella` to speak English replies.

All components are self‑hosted, requiring **no external APIs**, ensuring data privacy and complete control.

---

## 🚀 Features

* 🗣️ Real‑time English voice conversation
* 🧠 Smart responses from Ollama‑powered open LLMs
* 🎧 High‑quality TTS using Kokoro Voice (`af_bella`)
* 🪶 Lightweight Python codebase, fully offline
* ⚙️ Flexible — easily connect with LiveKit or web clients
* 💻 Runs on CPU or GPU (quantized models available)

---

## 🧠 Architecture

```text
User Speech → Whisper (STT) → Ollama (LLM) → Kokoro (TTS) → Spoken Reply
```

| Component           | Function                    | Model                                      | Notes                        |
| ------------------- | --------------------------- | ------------------------------------------ | ---------------------------- |
| Speech Recognition  | Convert speech to text      | `whisper‑tiny.en`                          | Small, CPU‑friendly          |
| Response Generation | Generate conversation reply | `qwen2.5:0.5b‑instruct‑q8_0` / `phi3:mini` | Ollama local server          |
| Speech Synthesis    | Speak reply aloud           | Kokoro Voice `af_bella`                    | Fast, expressive English TTS |
| Backend Server      | Handle STT‑LLM‑TTS flow     | FastAPI / Flask                            | Simple, async ready          |

---

## ⚙️ Environment Variables (.env)

```bash
KOKORO_VOICE=af_bella
KOKORO_HOST=127.0.0.1
KOKORO_PORT=8020

WHISPER_MODEL=tiny.en

OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
OLLAMA_MODEL=qwen2.5:0.5b-instruct-q8_0
# Optional alternative model
# OLLAMA_MODEL=phi3:mini
```

---

## 🖥️ Requirements

* Python ≥ 3.10
* pip + virtualenv
* [Ollama](https://ollama.ai) installed and running locally
* Whisper (tiny.en) model available
* Kokoro TTS server running locally on port `8020`

Optional:

* GPU for faster inference
* LiveKit integration for real‑time streaming

---

## ⚡ Quick Setup

### 2. Setup Environment

```bash
python -m venv .venv
source .venv/bin/activate  # (Windows: .venv\\Scripts\\activate)
pip install -r requirements.txt
```

Example `requirements.txt`:

```
fastapi
uvicorn[standard]
soundfile
pydub
requests
python-dotenv
torch
transformers
openai
```

### 3. Run Ollama Models

```bash
ollama pull qwen2.5:0.5b-instruct-q8_0
ollama pull phi3:mini
ollama serve
```

### 4. Start Kokoro TTS

```bash
python -m kokoro.server --host 127.0.0.1 --port 8020 --voice af_bella
```

### 5. Run the Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🔁 Example Flow

1. You speak: “Hello there, what time is it?”
2. Whisper transcribes → `"Hello there, what time is it?"`
3. Ollama (Qwen or Phi3) responds → `"It's 4:35 PM, have a great evening!"`
4. Kokoro converts text → natural speech (af_bella voice)
5. System plays or streams audio back to you

---

## 🧩 Core Modules

### 🗣️ stt.py — Whisper Speech‑to‑Text

```python
import whisper
model = whisper.load_model("tiny.en")

def transcribe_audio(file_path):
    result = model.transcribe(file_path)
    return result['text']
```

### 🧠 llm.py — Ollama Language Model

```python
import requests, os

def generate_reply(prompt):
    url = os.getenv("OLLAMA_BASE_URL")
    model = os.getenv("OLLAMA_MODEL")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}]
    }
    r = requests.post(f"{url}/chat/completions", json=payload)
    return r.json()['choices'][0]['message']['content']
```

### 🔊 tts.py — Kokoro Voice TTS

```python
import requests, os

def synthesize_speech(text):
    host = os.getenv("KOKORO_HOST")
    port = os.getenv("KOKORO_PORT")
    voice = os.getenv("KOKORO_VOICE")
    resp = requests.post(f"http://{host}:{port}/speak", json={"voice": voice, "text": text})
    out_path = "output.wav"
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path
```

### ⚙️ main.py — Server

```python
from fastapi import FastAPI, UploadFile
from dotenv import load_dotenv
import os
from stt import transcribe_audio
from llm import generate_reply
from tts import synthesize_speech

load_dotenv()
app = FastAPI()

@app.post("/voice-agent")
async def voice_agent(file: UploadFile):
    audio_path = f"temp/{file.filename}"
    with open(audio_path, "wb") as f:
        f.write(await file.read())

    text = transcribe_audio(audio_path)
    reply = generate_reply(text)
    output = synthesize_speech(reply)

    return {"input": text, "reply": reply, "audio_file": output}
```

---

## 🔒 Best Practices

* Keep `.env` values consistent across devices
* Use small models (`tiny.en`, `qwen2.5:0.5b`) for faster inference
* Ensure Kokoro and Ollama ports are open and not blocked
* For real‑time streaming, replace file I/O with in‑memory audio buffers
* Add logging and async queues for high‑volume usage

---

## 🧩 Future Enhancements

* 🎛️ LiveKit or WebRTC duplex integration
* 🔁 Streaming LLM responses (real‑time TTS)
* 🗄️ Conversation memory & history
* 🧩 Multi‑voice switching (Kokoro voices)
* 🧠 Emotion control for TTS output

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repo
2. Create a new branch (`feature/your-feature`)
3. Add your changes with clear commit messages
4. Open a Pull Request

All PRs should follow **PEP8** and include test coverage.
---

## 🙏 Credits

* [Ollama](https://ollama.ai) — Local LLM inference engine
* [OpenAI Whisper](https://github.com/openai/whisper) — Open STT model
* [Kokoro Voice](https://github.com/hexgrad/kokoro) — TTS runtime
* [FastAPI](https://fastapi.tiangolo.com) — Modern async backend

---

> **English AI Voice Agent** — your personal local voice companion powered entirely by open models.
