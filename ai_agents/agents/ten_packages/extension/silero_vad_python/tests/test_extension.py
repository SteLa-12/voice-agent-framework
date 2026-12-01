#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
#
import asyncio
import math
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from silero_vad import load_silero_vad

from ten_packages.extension.silero_vad_python.config import SileroVADConfig
from ten_packages.extension.silero_vad_python.extension import (
    WINDOW_BYTES,
    SileroVADPythonExtension,
)


class Frame:
    def __init__(self, data: bytes, sample_rate: int = 16000):
        self.data = data
        self.sample_rate = sample_rate

    def get_buf(self):
        return self.data

    def get_sample_rate(self):
        return self.sample_rate

    def get_bytes_per_sample(self):
        return 2

    def get_number_of_channels(self):
        return 1


class Env:
    def __init__(self):
        self.frames = []
        self.commands = []
        self.errors = []
        self.logs = []

    async def send_audio_frame(self, frame):
        self.frames.append(frame.data)
        return None

    async def send_cmd(self, cmd):
        self.commands.append(cmd)
        return Result(), None

    def log_info(self, message):
        self.logs.append(message)

    def log_debug(self, message):
        self.logs.append(message)

    def log_error(self, message):
        self.errors.append(message)


class Result:
    def get_status_code(self):
        from ten_runtime import StatusCode

        return StatusCode.OK


def test_window_buffering_transitions_and_passthrough():
    async def run():
        ext = SileroVADPythonExtension("vad")
        ext.config = SileroVADConfig(
            prefix_padding_ms=64, silence_duration_ms=64
        )
        ext.vad = object()
        env = Env()
        probabilities = iter([0.8, 0.1, 0.8, 0.8, 0.1, 0.8, 0.1, 0.1])
        windows = []

        def predict(window):
            windows.append(window)
            return next(probabilities)

        ext._predict = predict
        data = bytes(range(256)) * (WINDOW_BYTES * 8 // 256)
        parts = [
            data[:200],
            data[200 : WINDOW_BYTES * 5 + 6],
            data[WINDOW_BYTES * 5 + 6 :],
        ]
        with patch(
            "ten_packages.extension.silero_vad_python.extension.Cmd"
        ) as cmd:
            cmd.create.side_effect = lambda name: name
            for part in parts:
                await ext.on_audio_frame(env, Frame(part))

        assert env.frames == parts
        assert b"".join(windows) == data
        assert len(windows) == 8
        assert env.commands == ["start_of_sentence", "end_of_sentence"]
        assert not env.errors
        await ext.on_stop(env)
        assert not ext.audio_buffer and not ext.speaking

    asyncio.run(run())


def test_duration_rounding_and_partial_window():
    async def run():
        ext = SileroVADPythonExtension("vad")
        ext.config = SileroVADConfig(
            prefix_padding_ms=33, silence_duration_ms=33
        )
        ext.vad = object()
        ext._predict = lambda _: 0.9
        env = Env()
        with patch(
            "ten_packages.extension.silero_vad_python.extension.Cmd"
        ) as cmd:
            cmd.create.side_effect = lambda name: name
            await ext.on_audio_frame(
                env, Frame(b"\x00" * (2 * WINDOW_BYTES - 2))
            )
            assert env.commands == []
            await ext.on_audio_frame(env, Frame(b"\x00\x00"))
        assert env.commands == ["start_of_sentence"]

    asyncio.run(run())


def test_invalid_audio_and_config():
    async def run():
        ext = SileroVADPythonExtension("vad")
        ext.vad = object()
        env = Env()
        await ext.on_audio_frame(env, Frame(b"\x00\x00", sample_rate=48000))
        await ext.on_audio_frame(env, Frame(b"\x00"))
        assert len(env.errors) == 2
        assert not env.frames
        assert not ext.audio_buffer

    asyncio.run(run())
    with pytest.raises(ValidationError):
        SileroVADConfig(hop_size_ms=16)
    with pytest.raises(ValidationError):
        SileroVADConfig(silence_duration_ms=-1)
    with pytest.raises(ValidationError):
        SileroVADConfig(vad_threshold=1.1)


def test_real_silero_model_on_pcm_silence():
    ext = SileroVADPythonExtension("vad")
    ext.vad = load_silero_vad()
    probability = ext._predict(b"\x00" * WINDOW_BYTES)
    assert math.isfinite(probability)
    assert 0 <= probability <= 1


def test_audio_waits_for_model_startup():
    async def run():
        ext = SileroVADPythonExtension("vad")
        env = Env()
        loading = asyncio.Event()
        finish_loading = asyncio.Event()
        model = object()

        async def load_in_thread(_function):
            loading.set()
            await finish_loading.wait()
            return model

        frame_task = asyncio.create_task(
            ext.on_audio_frame(env, Frame(b"\x00\x00"))
        )
        await asyncio.sleep(0)
        assert not frame_task.done()
        with patch(
            "ten_packages.extension.silero_vad_python.extension.asyncio.to_thread",
            side_effect=load_in_thread,
        ):
            start_task = asyncio.create_task(ext.on_start(env))
            await loading.wait()
            assert not env.frames
            finish_loading.set()
            await asyncio.wait_for(
                asyncio.gather(start_task, frame_task), timeout=2
            )
        assert ext.vad is model
        assert env.frames == [b"\x00\x00"]
        assert not env.errors
        assert any("waiting for startup" in message for message in env.logs)
        assert any("model ready after" in message for message in env.logs)

    asyncio.run(run())


def test_model_load_failure_is_logged_and_releases_waiters():
    async def run():
        ext = SileroVADPythonExtension("vad")
        env = Env()
        frame_task = asyncio.create_task(
            ext.on_audio_frame(env, Frame(b"\x00\x00"))
        )
        await asyncio.sleep(0)
        with patch(
            "ten_packages.extension.silero_vad_python.extension.load_silero_vad",
            side_effect=OSError("model missing"),
        ):
            with pytest.raises(OSError, match="model missing"):
                await ext.on_start(env)
        await asyncio.wait_for(frame_task, timeout=2)
        assert any("model loading failed" in message for message in env.errors)
        assert not env.frames

    asyncio.run(run())


def test_stop_releases_pending_audio_and_ignores_late_frames():
    async def run():
        ext = SileroVADPythonExtension("vad")
        env = Env()
        frame_task = asyncio.create_task(
            ext.on_audio_frame(env, Frame(b"\x00\x00"))
        )
        await asyncio.sleep(0)
        await ext.on_stop(env)
        await asyncio.wait_for(frame_task, timeout=2)
        await ext.on_audio_frame(env, Frame(b"\x00\x00"))
        assert not env.frames
        assert not env.errors

    asyncio.run(run())
