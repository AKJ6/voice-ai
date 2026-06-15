import os
import queue
import wave
from datetime import datetime

import numpy as np
import sounddevice as sd
import torch

from silero_vad import load_silero_vad, get_speech_timestamps
from transformers import pipeline

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "./model/whisper-tiny"
SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
OUTPUT_DIR = "recordings"

# -----------------------------
# SETUP
# -----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading VAD...")
vad_model = load_silero_vad()

print("Loading Whisper...")
pipe = pipeline(
    "automatic-speech-recognition",
    model=MODEL_PATH,
    device="cuda:0",  # use -1 for CPU
)

audio_queue = queue.Queue()


def callback(indata, frames, time, status):
    if status:
        print(status)

    audio_queue.put(indata.copy())


print("Listening... Press Ctrl+C to stop.")

with sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype=np.int16,
    callback=callback,
):

    buffer = []

    while True:
        chunk = audio_queue.get()
        buffer.append(chunk)

        current_samples = sum(len(x) for x in buffer)

        if current_samples < SAMPLE_RATE * CHUNK_SECONDS:
            continue

        audio = np.concatenate(buffer, axis=0)
        buffer = []

        audio_int16 = audio.flatten()

        # Convert for VAD
        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        timestamps = get_speech_timestamps(
            torch.from_numpy(audio_float32),
            vad_model,
            sampling_rate=SAMPLE_RATE,
        )

        # Skip silence
        if not timestamps:
            continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        wav_path = os.path.join(
            OUTPUT_DIR,
            f"{timestamp}.wav"
        )

        txt_path = os.path.join(
            OUTPUT_DIR,
            f"{timestamp}.txt"
        )

        # Save audio
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_int16.tobytes())

        # Transcribe
        result = pipe(
            wav_path,
            generate_kwargs={
                "language": "english",
                "task": "transcribe"
            }
        )

        text = result["text"].strip()

        if not text:
            continue

        # Save text
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"> {text}")
        print(f"Audio saved: {wav_path}")
        print(f"Text saved : {txt_path}")
        print("-" * 50)