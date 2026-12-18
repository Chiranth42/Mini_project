import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from Emitter_signals import SpectrumEnvironmentGenerator
from q_scanner import LinearSequentialScanner, QLearningScanner


app = FastAPI(title="Electromagnetic Spectrum Emitter Simulator")
INDEX_FILE = Path(__file__).with_name("index.html")
FRAME_INTERVAL_SECONDS = 0.3


@app.get("/")
async def home() -> FileResponse:
    return FileResponse(INDEX_FILE)


@app.websocket("/ws")
async def stream_spectrum(websocket: WebSocket) -> None:
    await websocket.accept()
    environment = SpectrumEnvironmentGenerator(num_bands=16)
    sequential_scanner = LinearSequentialScanner(num_bands=16)
    q_learning_scanner = QLearningScanner(num_bands=16)
    playing = False
    total_signals = 0
    critical_bursts = 0
    last_critical_pulse: dict[str, int] = {}
    critical_burst_start: dict[str, int] = {}

    try:
        while True:
            try:
                command = await asyncio.wait_for(
                    websocket.receive_text(), timeout=FRAME_INTERVAL_SECONDS
                )
            except asyncio.TimeoutError:
                if playing:
                    frame: dict[str, Any] = environment.step()
                    total_signals += len(frame["pdws"])
                    for pulse in frame["pdws"]:
                        if pulse["priority"] == 5:
                            emitter_id = pulse["emitter_id"]
                            previous_tick = last_critical_pulse.get(emitter_id)
                            if previous_tick is None or frame["tick"] - previous_tick > 3:
                                critical_bursts += 1
                                critical_burst_start[emitter_id] = frame["tick"]
                            last_critical_pulse[emitter_id] = frame["tick"]
                            pulse["critical_burst_id"] = (
                                f"{emitter_id}:{critical_burst_start[emitter_id]}"
                            )

                    sequential_band = sequential_scanner.select_band()
                    q_learning_band = q_learning_scanner.select_band()
                    sequential_pdws = [
                        pulse
                        for pulse in frame["pdws"]
                        if pulse["band_index"] == sequential_band
                    ]
                    q_learning_pdws = [
                        pulse
                        for pulse in frame["pdws"]
                        if pulse["band_index"] == q_learning_band
                    ]
                    sequential_metrics = sequential_scanner.observe(
                        frame["tick"], sequential_pdws, critical_bursts
                    )
                    q_learning_metrics = q_learning_scanner.observe(
                        frame["tick"],
                        q_learning_band,
                        q_learning_pdws,
                        any(
                            pulse["priority"] == 5
                            and pulse["band_index"] != q_learning_band
                            for pulse in frame["pdws"]
                        ),
                        critical_bursts,
                    )
                    frame.update(
                        type="frame",
                        total_signals=total_signals,
                        critical_bursts=critical_bursts,
                        scanners={
                            "sequential": sequential_metrics,
                            "q_learning": q_learning_metrics,
                        },
                    )
                    await websocket.send_json(frame)
                continue

            command = command.strip().upper()
            if command == "PLAY":
                playing = True
            elif command == "PAUSE":
                playing = False
            elif command == "RESET":
                environment = SpectrumEnvironmentGenerator(num_bands=16)
                sequential_scanner.reset()
                q_learning_scanner.reset()
                total_signals = 0
                critical_bursts = 0
                last_critical_pulse.clear()
                critical_burst_start.clear()
                await websocket.send_json(
                    {
                        "type": "reset",
                        "tick": 0,
                        "total_signals": 0,
                        "critical_bursts": 0,
                    }
                )
            else:
                await websocket.send_json(
                    {"type": "error", "message": f"Unknown command: {command}"}
                )
    except WebSocketDisconnect:
        pass
