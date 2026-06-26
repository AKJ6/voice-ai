"""Microphone -> ``/events/live`` streaming client.

A deliberately thin, standalone sender (design point 10): it captures the laptop
mic and streams raw PCM to the server's WebSocket, printing events as they come
back. It knows nothing about the server's internals — only the wire protocol —
so the same protocol can later be driven by an Android app, a browser, a Pi, or
dedicated hardware without server changes.

Wire format (must match ``main.events_live``):
  * send ``{"type":"start","model":...,"language":...}`` once,
  * then binary frames of 16 kHz, mono, 16-bit little-endian PCM,
  * send ``{"type":"stop"}`` on exit.

Run (from the project venv):
    /home/akhilesh/Desktop/Uball/my/bin/python client/live_mic.py
    /home/akhilesh/Desktop/Uball/my/bin/python client/live_mic.py --host 1.2.3.4 --language english

Press Ctrl+C to stop.
"""

import argparse
import asyncio
import json
import queue
import sys

import sounddevice as sd
import websockets

# The server (and Whisper, and Silero VAD) all work at 16 kHz mono — capture
# natively at that rate so no resampling is needed anywhere in the path.
SAMPLE_RATE = 16000
CHANNELS = 1


def _format_event(msg: dict) -> str | None:
    """Render a server message as a console line (or None to stay quiet)."""
    kind = msg.get("type")
    if kind == "ready":
        return (
            f"● connected — model={msg.get('model')} language={msg.get('language')} "
            f"timestamp_source={msg.get('timestamp_source')}"
        )
    if kind == "transcript":
        return f"  ……  [{msg.get('start')}s] {msg.get('text')}"
    if kind == "event":
        when = msg.get("start")
        absolute = msg.get("absolute_start")
        return f"▶ EVENT  {msg.get('event'):<14} @ {when}s  ({absolute})"
    if kind == "error":
        return f"! error [{msg.get('stage')}]: {msg.get('detail')}"
    return None


async def _receive(ws) -> None:
    """Print every event/message the server streams back."""
    async for raw in ws:
        try:
            msg = json.loads(raw)
        except (ValueError, TypeError):
            continue
        line = _format_event(msg)
        if line:
            print(line, flush=True)


async def stream(
    uri: str,
    model: str,
    language: str | None,
    block_ms: int,
    device,
    started_at: str | None,
) -> None:
    # sounddevice's callback fires on a separate (non-async) thread, so it hands
    # frames to the asyncio side through a thread-safe queue.
    frames: "queue.Queue[bytes]" = queue.Queue()

    def callback(indata, _frames, _time, status):  # runs on the audio thread
        if status:
            print(f"(audio: {status})", file=sys.stderr, flush=True)
        frames.put(bytes(indata))

    blocksize = int(SAMPLE_RATE * block_ms / 1000)

    async with websockets.connect(uri, max_size=None) as ws:
        start_msg = {"type": "start", "model": model, "language": language}
        if started_at:
            # Optional recording-start metadata (ISO 8601); the server anchors
            # absolute event timestamps to it, else to the connect time.
            start_msg["started_at"] = started_at
        await ws.send(json.dumps(start_msg))
        receiver = asyncio.create_task(_receive(ws))

        print(f"🎙  streaming mic -> {uri}  (Ctrl+C to stop)", flush=True)
        loop = asyncio.get_event_loop()
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=blocksize,
            channels=CHANNELS,
            dtype="int16",
            device=device,
            callback=callback,
        ):
            try:
                while True:
                    # Block the audio queue read in a thread so the event loop
                    # (and the receiver task) keeps running.
                    data = await loop.run_in_executor(None, frames.get)
                    await ws.send(data)
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
            finally:
                try:
                    await ws.send(json.dumps({"type": "stop"}))
                except websockets.ConnectionClosed:
                    pass
        receiver.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream mic audio to /events/live")
    parser.add_argument("--host", default="localhost", help="server host")
    parser.add_argument("--port", type=int, default=8000, help="server port")
    parser.add_argument("--uri", default=None, help="full ws:// URI (overrides host/port)")
    parser.add_argument("--model", default="faster-whisper", help="streaming model")
    parser.add_argument("--language", default=None, help="language hint, e.g. english")
    parser.add_argument("--block-ms", type=int, default=100, help="mic frame size (ms)")
    parser.add_argument("--device", default=None, help="input device (name or index)")
    parser.add_argument(
        "--started-at",
        default=None,
        help="recording start time (ISO 8601), anchors absolute event timestamps",
    )
    args = parser.parse_args()

    uri = args.uri or f"ws://{args.host}:{args.port}/events/live"
    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    try:
        asyncio.run(
            stream(uri, args.model, args.language, args.block_ms, device, args.started_at)
        )
    except KeyboardInterrupt:
        print("\nstopped.", flush=True)


if __name__ == "__main__":
    main()
