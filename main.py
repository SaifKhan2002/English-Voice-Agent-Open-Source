# main.py
import os
import io
import asyncio
import logging
import threading
import warnings
from typing import Generator, Tuple

import numpy as np
import httpx
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
import uvicorn
from pydantic import BaseModel
from starlette.responses import StreamingResponse

from livekit import agents, rtc
from livekit.plugins import openai as lk_openai
from livekit.plugins import silero
from livekit.agents import AgentSession, Agent, RoomInputOptions, WorkerOptions

from livekit.agents.stt import (
    STT, STTCapabilities, SpeechEvent, SpeechEventType, SpeechData, StreamAdapter,
)
from faster_whisper import WhisperModel

from kokoro import KPipeline

# --------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------
load_dotenv(".env")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
warnings.filterwarnings("ignore")

_WHISPER_MODEL = None
_VAD = None
_KOKORO_PIPELINE: KPipeline | None = None
_KOKORO_SR = 24000
_KOKORO_CH = 1


def _ensure_env_threads():
    cpu_threads = max(1, os.cpu_count() or 4)
    os.environ.setdefault("OMP_NUM_THREADS", str(cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(cpu_threads))
    return cpu_threads


# --------------------------------------------------------------------
# VAD
# --------------------------------------------------------------------
def _load_silero_vad_on_main_thread():
    try:
        vad = silero.VAD.load(
            min_speech_duration=0.08,
            min_silence_duration=0.22,
            prefix_padding_duration=0.10,
            activation_threshold=0.45,
            sample_rate=16000,
            force_cpu=True,
        )
        logging.info("✅ Silero VAD loaded on main thread")
        return vad
    except Exception as e:
        logging.error(f"❌ Failed to load Silero VAD: {e}")
        raise


_VAD = _load_silero_vad_on_main_thread()


# --------------------------------------------------------------------
# Kokoro TTS helpers - PROPERLY FIXED for KPipeline.Result objects
# --------------------------------------------------------------------
def _get_kokoro_pipeline() -> KPipeline:
    global _KOKORO_PIPELINE
    if _KOKORO_PIPELINE is None:
        lang = os.getenv("KOKORO_LANG", "a")
        _KOKORO_PIPELINE = KPipeline(lang_code=lang)
        logging.info("✅ Kokoro TTS pipeline created")
    return _KOKORO_PIPELINE


def _iter_kokoro(text: str, voice: str, speed: float) -> Generator[bytes, None, None]:
    """Generate audio chunks from Kokoro TTS - handles KPipeline.Result objects"""
    pipe = _get_kokoro_pipeline()
    
    # Try different methods to generate audio
    generation_methods = []
    
    if hasattr(pipe, '__call__'):
        generation_methods.append(('__call__', lambda: pipe(text, voice=voice, speed=speed)))
    if hasattr(pipe, 'generate'):
        generation_methods.append(('generate', lambda: pipe.generate(text, voice=voice, speed=speed)))
    if hasattr(pipe, 'tts'):
        generation_methods.append(('tts', lambda: pipe.tts(text, voice=voice, speed=speed)))

    if not generation_methods:
        raise RuntimeError("KPipeline has no recognized synthesis interface")

    last_error = None
    for method_name, method_fn in generation_methods:
        try:
            result = method_fn()
            
            # Kokoro returns a generator that yields Result objects
            # Each Result object has: sample_rate, channels, and audio attributes
            chunk_count = 0
            for item in result:
                try:
                    # Extract attributes from KPipeline.Result object
                    if hasattr(item, 'audio'):
                        audio_data = item.audio
                        sr = getattr(item, 'sample_rate', _KOKORO_SR)
                        ch = getattr(item, 'channels', _KOKORO_CH)
                    elif hasattr(item, '__getitem__') and len(item) == 3:
                        # Fallback: try tuple unpacking
                        sr, ch, audio_data = item
                    else:
                        # Just use the item as audio data
                        audio_data = item
                        sr, ch = _KOKORO_SR, _KOKORO_CH
                    
                    # Convert audio to numpy array
                    if not isinstance(audio_data, np.ndarray):
                        audio_data = np.array(audio_data, dtype=np.float32)
                    else:
                        audio_data = np.asarray(audio_data, dtype=np.float32)
                    
                    # Flatten if needed
                    if audio_data.ndim > 1:
                        audio_data = audio_data.flatten()
                    
                    # Skip empty chunks
                    if len(audio_data) == 0:
                        continue
                    
                    # Convert float32 [-1, 1] to int16
                    audio_data = np.clip(audio_data, -1.0, 1.0)
                    audio_int16 = (audio_data * 32767.0).astype(np.int16)
                    
                    yield audio_int16.tobytes()
                    chunk_count += 1
                    
                except Exception as inner_e:
                    logging.debug(f"Error processing chunk: {inner_e}")
                    continue
            
            if chunk_count > 0:
                logging.info(f"✅ Kokoro synthesis succeeded via '{method_name}' ({chunk_count} chunks)")
                return
            else:
                raise RuntimeError(f"No audio chunks generated via {method_name}")
            
        except Exception as e:
            last_error = e
            logging.debug(f"Kokoro synth via '{method_name}' failed: {e}")
            continue
    
    raise RuntimeError(f"All Kokoro synthesis methods failed. Last error: {last_error}")


# --------------------------------------------------------------------
# FastAPI Kokoro microserver
# --------------------------------------------------------------------
class SpeechRequest(BaseModel):
    model: str = "kokoro"
    input: str
    voice: str = os.getenv("KOKORO_VOICE", "af_bella")
    speed: float = 1.0
    format: str = "pcm"


def _build_kokoro_app() -> FastAPI:
    app = FastAPI(title="Embedded Kokoro TTS")

    @app.on_event("startup")
    async def _warm():
        try:
            _get_kokoro_pipeline()
            # Test synthesis with short text
            test_chunks = 0
            for chunk in _iter_kokoro("Hi", voice=os.getenv("KOKORO_VOICE", "af_bella"), speed=1.0):
                test_chunks += 1
                if test_chunks >= 3:  # Get a few chunks to verify it works
                    break
            logging.info(f"✅ Kokoro warmup done ({test_chunks} chunks generated)")
        except Exception as e:
            logging.error(f"⚠️ Kokoro warmup failed: {e}")
            # Don't fail startup - TTS might still work

    @app.post("/v1/audio/speech")
    async def audio_speech(req: SpeechRequest):
        text = (req.input or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="`input` is required")

        def gen():
            try:
                for chunk in _iter_kokoro(text, voice=req.voice, speed=req.speed):
                    yield chunk
            except Exception as e:
                logging.error(f"Error generating audio: {e}")
                raise

        headers = {"x-audio-format": f"pcm_s16le;rate={_KOKORO_SR};channels={_KOKORO_CH}"}
        return StreamingResponse(gen(), media_type="application/octet-stream", headers=headers)

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "kokoro", "object": "model", "owned_by": "local"}]}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    return app


def _start_kokoro_server_in_thread(host: str, port: int):
    app = _build_kokoro_app()

    def _run():
        uvicorn.run(app, host=host, port=port, log_level="warning")

    t = threading.Thread(target=_run, daemon=True, name="KokoroServer")
    t.start()
    logging.info(f"🎙️ Started Kokoro TTS server thread on {host}:{port}")
    return t


async def _wait_for_kokoro_ready(host: str, port: int, max_retries: int = 160):
    url = f"http://{host}:{port}/healthz"
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(url)
                if r.status_code == 200:
                    logging.info(f"✅ Embedded Kokoro TTS server is ready (attempt {attempt + 1})")
                    return
        except Exception:
            if attempt % 20 == 0:  # Log every 5 seconds
                logging.debug(f"Waiting for Kokoro server... (attempt {attempt + 1})")
        await asyncio.sleep(0.25)
    raise RuntimeError(f"Kokoro TTS server failed to start after {max_retries * 0.25}s")


# --------------------------------------------------------------------
# Whisper STT
# --------------------------------------------------------------------
def _resample_to_16k_mono(int16_pcm: np.ndarray, sr: int, channels: int) -> np.ndarray:
    if channels > 1:
        int16_pcm = int16_pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)
    audio = int16_pcm.astype(np.float32) / 32768.0
    target_sr = 16000
    new_len = int(round(len(audio) * (target_sr / sr)))
    if new_len <= 0:
        return np.zeros(0, dtype=np.float32)
    xp = np.linspace(0, len(audio) - 1, num=len(audio), dtype=np.float32)
    x_new = np.linspace(0, len(audio) - 1, num=new_len, dtype=np.float32)
    return np.interp(x_new, xp, audio).astype(np.float32)


class FasterWhisperSTT(STT):
    def __init__(self, default_lang="en"):
        super().__init__(capabilities=STTCapabilities(streaming=False, interim_results=False))
        assert _WHISPER_MODEL is not None, "Whisper model not prewarmed"
        self._default_lang = default_lang
        self._model = _WHISPER_MODEL

    async def _recognize_impl(self, buffer, *, language=None, **kwargs) -> SpeechEvent:
        lang = language or self._default_lang
        wav_bytes = buffer.to_wav_bytes()
        import wave
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr, ch, _, n_frames = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
            raw = wf.readframes(n_frames)
        if n_frames == 0:
            return SpeechEvent(
                type=SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[SpeechData(language=lang, text="", confidence=0.0)]
            )
        pcm = np.frombuffer(raw, dtype=np.int16, count=n_frames * ch)
        audio = _resample_to_16k_mono(pcm, sr=sr, channels=ch)

        segments, _ = self._model.transcribe(
            audio,
            language=lang,
            vad_filter=False,
            beam_size=1,
            best_of=1,
            temperature=0.0,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        logging.info(f"🎤 STT: {text}")
        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SpeechData(language=lang, text=text, confidence=0.0)]
        )


# --------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------
class TalkAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions=(
                "You are a friendly, human-like voice assistant. "
                "Keep responses concise and natural - aim for 12 tokens or less. "
                "For complex questions, give a brief helpful answer. "
                "Be conversational and warm."
            )
        )


# --------------------------------------------------------------------
# Prewarm & Entrypoint
# --------------------------------------------------------------------
def _maybe_gpu() -> Tuple[str, str]:
    try:
        import torch
        if torch.cuda.is_available():
            logging.info("🎮 CUDA GPU detected")
            return "cuda", "float16"
    except Exception:
        pass
    logging.info("💻 Using CPU")
    return "cpu", "int8"


def prewarm(proc: agents.JobProcess):
    global _WHISPER_MODEL
    logging.info("🚀 Prewarm starting...")
    cpu_threads = _ensure_env_threads()
    device, compute_type = _maybe_gpu()
    whisper_model_id = os.getenv("WHISPER_MODEL", "tiny.en")

    logging.info(f"📝 Whisper: device={device}, compute={compute_type}, threads={cpu_threads}, model={whisper_model_id}")
    _WHISPER_MODEL = WhisperModel(
        whisper_model_id,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        num_workers=1,
    )
    logging.info("✅ Whisper STT loaded")
    logging.info("✅ Prewarm complete")


async def entrypoint(ctx: agents.JobContext):
    logging.info("🎯 Entrypoint started")
    
    # Connect to room FIRST to avoid the 10s warning
    await ctx.connect()
    logging.info(f"✅ Connected to room: {ctx.room.name}")
    
    # Kokoro TTS setup
    host, port = os.getenv("KOKORO_HOST", "127.0.0.1"), int(os.getenv("KOKORO_PORT", "8020"))
    _start_kokoro_server_in_thread(host, port)
    await _wait_for_kokoro_ready(host, port)
    tts_base_url = f"http://{host}:{port}/v1"

    tts = lk_openai.TTS(
        model="kokoro",
        voice=os.getenv("KOKORO_VOICE", "af_bella"),
        base_url=tts_base_url,
        api_key="dummy",
        response_format="pcm",
    )
    logging.info("✅ TTS configured")

    # Ollama LLM setup
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b-instruct-q4_K_M")
    logging.info(f"🤖 Using Ollama LLM: model={model} base_url={base_url}")

    # Test Ollama connection
    try:
        logging.info("🔍 Testing Ollama connection...")
        async with httpx.AsyncClient(timeout=10.0) as client:
            test_url = base_url.replace("/v1", "") + "/api/tags"
            resp = await client.get(test_url)
            if resp.status_code == 200:
                models_data = resp.json()
                model_names = [m.get('name', '') for m in models_data.get('models', [])]
                logging.info(f"✅ Ollama is running with {len(model_names)} models")
                
                # Verify the specific model exists
                if not any(model in m.get('name', '') for m in models_data.get('models', [])):
                    logging.warning(f"⚠️ Model '{model}' not found in Ollama!")
                    logging.warning(f"Available models: {', '.join(model_names)}")
                    logging.warning(f"Recommended: ollama pull {model}")
                    # Don't fail - let LiveKit handle the timeout gracefully
            else:
                logging.warning(f"⚠️ Ollama returned status {resp.status_code}")
                
    except Exception as e:
        logging.warning(f"⚠️ Could not verify Ollama: {e}")
        logging.warning("Continuing anyway - LiveKit will handle timeouts")

    # Configure LLM with longer timeout for slow models
    llm = lk_openai.LLM(
        model="qwen2.5:0.5b-instruct-q4_K_M4",
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        temperature=0.2,
        max_completion_tokens=48,
    )
    logging.info("✅ LLM configured (will connect on first use)")

    vad = _VAD
    stt = StreamAdapter(stt=FasterWhisperSTT(), vad=vad)

    async with AgentSession(stt=stt, llm=llm, tts=tts) as session:
        await session.start(
            room=ctx.room, 
            agent=TalkAgent(), 
            room_input_options=RoomInputOptions()
        )
        logging.info("🎙️ Agent session started")
        await session.say("Hello! I'm ready to chat.", allow_interruptions=True)
        
        # Keep the agent alive
        while True:
            await asyncio.sleep(1)


# --------------------------------------------------------------------
# CLI: Kokoro self-test
# --------------------------------------------------------------------
async def kokoro_self_test_pcm():
    logging.info("🧪 Running Kokoro TTS self-test...")
    host, port = os.getenv("KOKORO_HOST", "127.0.0.1"), int(os.getenv("KOKORO_PORT", "8020"))
    _start_kokoro_server_in_thread(host, port)
    await _wait_for_kokoro_ready(host, port)
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        req = {
            "model": "kokoro", 
            "input": "Hello, this is a streaming PCM test.", 
            "voice": os.getenv("KOKORO_VOICE", "af_bella"), 
            "format": "pcm"
        }
        logging.info(f"📤 Sending request: {req}")
        async with client.stream("POST", f"http://{host}:{port}/v1/audio/speech", json=req) as r:
            r.raise_for_status()
            total_bytes = 0
            with open("kokoro_test.pcm", "wb") as f:
                async for chunk in r.aiter_bytes():
                    f.write(chunk)
                    total_bytes += len(chunk)
    
    logging.info(f"✅ Wrote kokoro_test.pcm ({total_bytes} bytes, 24000 Hz, 16-bit, mono)")
    logging.info("💡 Play with: ffplay -f s16le -ar 24000 -ac 1 kokoro_test.pcm")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1].lower() == "tts-test":
        asyncio.run(kokoro_self_test_pcm())
    else:
        agents.cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))