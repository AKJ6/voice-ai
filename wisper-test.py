import os
import tempfile
from datetime import datetime

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample

from silero_vad import load_silero_vad, get_speech_timestamps
from transformers import pipeline

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "./model/whisper-tiny"
OUTPUT_DIR = "recordings"
TARGET_SR = 16000
CHUNK_SECONDS = 30

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# LOAD MODELS
# -----------------------------
print("Loading VAD...")
vad_model = load_silero_vad()

print("Loading Whisper...")
pipe = pipeline(
    "automatic-speech-recognition",
    model=MODEL_PATH,
    device="cuda:0",  # change to -1 for CPU
)

# -----------------------------
# INPUT
# -----------------------------
audio_file = input("Enter path to audio file: ").strip()

if not os.path.exists(audio_file):
    raise FileNotFoundError(audio_file)

# -----------------------------
# LOAD AUDIO
# -----------------------------
print("Loading audio...")
sr, audio = wavfile.read(audio_file)

print("Sample rate:", sr)
print("Dtype:", audio.dtype)
print("Shape:", audio.shape)

# Stereo -> Mono
if len(audio.shape) > 1:
    audio = np.mean(audio, axis=1)

# Convert to float32
if np.issubdtype(audio.dtype, np.integer):
    audio_float = audio.astype(np.float32) / np.iinfo(audio.dtype).max
else:
    audio_float = audio.astype(np.float32)

# Resample if needed
if sr != TARGET_SR:
    print(f"Resampling {sr} -> {TARGET_SR}")
    num_samples = int(len(audio_float) * TARGET_SR / sr)
    audio_float = resample(audio_float, num_samples)
    sr = TARGET_SR

# -----------------------------
# PROCESS CHUNKS
# -----------------------------
chunk_samples = CHUNK_SECONDS * TARGET_SR

all_text = []

for start in range(0, len(audio_float), chunk_samples):

    end = min(start + chunk_samples, len(audio_float))
    chunk = audio_float[start:end]

    print(
        f"Processing chunk "
        f"{start // TARGET_SR:.1f}s - {end // TARGET_SR:.1f}s"
    )

    timestamps = get_speech_timestamps(
        torch.from_numpy(chunk),
        vad_model,
        sampling_rate=TARGET_SR,
    )

    if not timestamps:
        print("No speech detected.")
        continue

    # Save temporary wav
    chunk_int16 = (chunk * 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as tmp:

        temp_wav = tmp.name

    wavfile.write(
        temp_wav,
        TARGET_SR,
        chunk_int16
    )

    try:
        result = pipe(
            temp_wav,
            generate_kwargs={
                "language": "english",
                "task": "transcribe"
            }
        )

        text = result["text"].strip()

        if text:
            print(">", text)
            all_text.append(text)

    finally:
        os.remove(temp_wav)

# -----------------------------
# SAVE OUTPUT
# -----------------------------
final_text = "\n".join(all_text)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

txt_file = os.path.join(
    OUTPUT_DIR,
    f"transcript_{timestamp}.txt"
)

with open(
    txt_file,
    "w",
    encoding="utf-8"
) as f:
    f.write(final_text)

print("\nDone.")
print("Transcript saved to:")
print(txt_file)