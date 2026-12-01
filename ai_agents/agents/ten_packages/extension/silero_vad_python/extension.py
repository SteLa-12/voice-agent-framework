#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
#
import asyncio
import os
import time
from typing import Any

import numpy as np
import torch
from silero_vad import load_silero_vad
from ten_runtime import (
    AsyncExtension,
    AsyncTenEnv,
    AudioFrame,
    Cmd,
    CmdResult,
    StatusCode,
)

from .config import SileroVADConfig

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
WINDOW_SAMPLES = 512
WINDOW_BYTES = WINDOW_SAMPLES * BYTES_PER_SAMPLE
WINDOW_MS = 32


class SileroVADPythonExtension(AsyncExtension):
    def __init__(self, name: str):
        super().__init__(name)
        self.name = name
        self.config = SileroVADConfig()
        self.vad: Any = None
        self.audio_buffer = bytearray()
        self.speaking = False
        self.consecutive_windows = 0
        self.lock = asyncio.Lock()
        self.model_ready = asyncio.Event()
        self.stopping = False
        self.logged_startup_wait = False
        self.logged_first_frame = False

    async def on_init(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log_info(f"Silero VAD [{self.name}]: initializing")
        config_json, error = await ten_env.get_property_to_json("")
        if error is not None:
            raise RuntimeError(f"Failed to read VAD configuration: {error}")
        self.config = SileroVADConfig.model_validate_json(config_json)
        ten_env.log_info(f"config: {self.config}")

    async def on_start(self, ten_env: AsyncTenEnv) -> None:
        started = time.monotonic()
        ten_env.log_info(f"Silero VAD [{self.name}]: loading bundled model")
        try:
            async with self.lock:
                self.vad = await asyncio.to_thread(load_silero_vad)
                ten_env.log_info(
                    f"Silero VAD [{self.name}]: model ready after "
                    f"{time.monotonic() - started:.3f}s "
                    f"(sample_rate={SAMPLE_RATE}, window_samples={WINDOW_SAMPLES})"
                )
        except Exception as error:
            ten_env.log_error(
                f"Silero VAD [{self.name}]: model loading failed after "
                f"{time.monotonic() - started:.3f}s: "
                f"{type(error).__name__}: {error}"
            )
            raise
        finally:
            self.model_ready.set()

    async def on_stop(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log_info(f"Silero VAD [{self.name}]: stopping")
        self.stopping = True
        self.model_ready.set()
        async with self.lock:
            ten_env.log_debug(
                f"Silero VAD [{self.name}]: discarding "
                f"{len(self.audio_buffer)} buffered bytes, speaking={self.speaking}"
            )
            self.vad = None
            self.audio_buffer.clear()
            self.speaking = False
            self.consecutive_windows = 0
        ten_env.log_info(f"Silero VAD [{self.name}]: stopped")

    async def on_cmd(self, ten_env: AsyncTenEnv, cmd: Cmd) -> None:
        error = await ten_env.return_result(
            CmdResult.create(StatusCode.OK, cmd)
        )
        if error is not None:
            ten_env.log_error(f"Failed to return command result: {error}")

    def _predict(self, audio: bytes) -> float:
        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32)
        samples /= 32768.0
        with torch.inference_mode():
            return float(
                self.vad(torch.from_numpy(samples), SAMPLE_RATE).item()
            )

    def _dump_audio(self, audio: bytes, suffix: str) -> None:
        path = os.path.join(self.config.dump_path, f"{self.name}_{suffix}.pcm")
        with open(path, "ab") as output:
            output.write(audio)

    async def _update_state(
        self, ten_env: AsyncTenEnv, probability: float
    ) -> None:
        matches_transition = (probability < self.config.vad_threshold) == (
            self.speaking
        )
        if not matches_transition:
            self.consecutive_windows = 0
            return

        self.consecutive_windows += 1
        duration_ms = (
            self.config.silence_duration_ms
            if self.speaking
            else self.config.prefix_padding_ms
        )
        if self.consecutive_windows * WINDOW_MS < duration_ms:
            return

        ten_env.log_info(
            f"Silero VAD [{self.name}]: "
            f"{'SPEAKING -> IDLE' if self.speaking else 'IDLE -> SPEAKING'}, "
            f"probability={probability:.4f}, "
            f"matched_ms={self.consecutive_windows * WINDOW_MS}, "
            f"required_ms={duration_ms}"
        )
        self.speaking = not self.speaking
        self.consecutive_windows = 0
        name = "start_of_sentence" if self.speaking else "end_of_sentence"
        ten_env.log_info(f"send_cmd: {name}")
        result, error = await ten_env.send_cmd(Cmd.create(name))
        if error is not None:
            ten_env.log_error(f"Failed to send {name}: {error}")
        elif result is None or result.get_status_code() != StatusCode.OK:
            ten_env.log_error(f"Command {name} was not accepted: {result}")

    async def on_audio_frame(
        self, ten_env: AsyncTenEnv, audio_frame: AudioFrame
    ) -> None:
        if self.vad is None and not self.model_ready.is_set():
            if not self.logged_startup_wait:
                ten_env.log_info(
                    f"Silero VAD [{self.name}]: audio arrived before model "
                    "readiness; waiting for startup"
                )
                self.logged_startup_wait = True
            await self.model_ready.wait()
        async with self.lock:
            if self.stopping:
                ten_env.log_debug(
                    f"Silero VAD [{self.name}]: ignoring audio during shutdown"
                )
                return
            if self.vad is None:
                ten_env.log_error(
                    f"Silero VAD [{self.name}]: audio cannot be processed; "
                    "model unavailable after startup (see model loading logs)"
                )
                return
            if not self.logged_first_frame:
                ten_env.log_info(
                    f"Silero VAD [{self.name}]: first audio frame, "
                    f"sample_rate={audio_frame.get_sample_rate()}, "
                    f"bytes_per_sample={audio_frame.get_bytes_per_sample()}, "
                    f"channels={audio_frame.get_number_of_channels()}"
                )
                self.logged_first_frame = True
            if (
                audio_frame.get_sample_rate() != SAMPLE_RATE
                or audio_frame.get_bytes_per_sample() != BYTES_PER_SAMPLE
                or audio_frame.get_number_of_channels() != 1
            ):
                ten_env.log_error("Silero VAD requires 16 kHz mono PCM16")
                return

            audio = bytes(audio_frame.get_buf())
            if len(audio) % BYTES_PER_SAMPLE:
                ten_env.log_error(
                    "Silero VAD received an incomplete PCM sample"
                )
                return

            if self.config.dump:
                await asyncio.to_thread(self._dump_audio, audio, "in")
            error = await ten_env.send_audio_frame(audio_frame)
            if error is not None:
                ten_env.log_error(f"Failed to forward PCM frame: {error}")
            if self.config.dump:
                await asyncio.to_thread(self._dump_audio, audio, "out")

            self.audio_buffer.extend(audio)
            while len(self.audio_buffer) >= WINDOW_BYTES:
                window = bytes(self.audio_buffer[:WINDOW_BYTES])
                del self.audio_buffer[:WINDOW_BYTES]
                probability = await asyncio.to_thread(self._predict, window)
                ten_env.log_debug(
                    f"Silero VAD [{self.name}]: probability={probability:.4f}, "
                    f"speaking={self.speaking}, "
                    f"buffered_bytes={len(self.audio_buffer)}"
                )
                await self._update_state(ten_env, probability)
