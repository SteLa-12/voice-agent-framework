#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#

import asyncio

from ten_runtime import (
    AudioFrame,
    VideoFrame,
    AsyncExtension,
    AsyncTenEnv,
    Cmd,
    StatusCode,
    CmdResult,
    Data,
    LogLevel,
)
try:
    from .backchannel_detection import RealtimeBackchanneler
    from .backchannel_processor import BackchannelProcessor
    _BC_DEPS_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    _BC_DEPS_AVAILABLE = False
from .config import BackchannelConfig


class Extension(AsyncExtension):
    async def on_init(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_init")
        self.disabled = False
        self.main_runtime_task: asyncio.Task | None = None
        self.backchannel_predictor = None
        self.backchannel_processor = None

        config_json, _ = await ten_env.get_property_to_json("")

        self.config = BackchannelConfig.model_validate_json(config_json)

        # Apply params to the config if present
        self.config.update(self.config.params)

        self.language = self.config.params.get("language", "") or ""
        self.voice_id = self.config.params.get("voice_id", "") or ""

        ten_env.log_info(
            f"pitch_fall_threshold_hz={self.config.pitch_fall_threshold_hz:.2f}"
        )

        ten_env.log_info(
            f"Setting language to {self.language} and voice type to {self.voice_id}"
        )

        if not _BC_DEPS_AVAILABLE:
            self.disabled = True
            self._enabled = False
            ten_env.log_warn("backchannel disabled: torch/transformers not installed")
            return

        self.last_pitch_hz: float | None = None
        try:
            self.backchannel_predictor = RealtimeBackchanneler(
                ten_env=ten_env,
                backchannel_intensity=self.config.backchannel_intensity,
                frame_rate=self.config.frame_rate,
                chunk_size=self.config.chunk_size,
                silence_threshold=self.config.silence_threshold,
                pause_req_ms=self.config.pause_req_ms,
                speech_req_ms=self.config.speech_req_ms,
                pitch_window_ms=self.config.pitch_window_ms,
                pitch_shift_hz=self.config.pitch_shift_hz,
                bc_cooldown_ms=self.config.bc_cooldown_ms,
                volume_factor=self.config.volume_factor,
                pepper_connected=self.config.pepper_connected,
                language=self.language,
                voice_id=self.voice_id,
            )
            self.backchannel_processor = BackchannelProcessor(self.backchannel_predictor, ten_env)
            self._enabled = True
        except FileNotFoundError as e:
            self.disabled = True
            self._enabled = False
            ten_env.log_warn(f"backchannel disabled: {e}")

    async def on_start(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_start")
        if not self._enabled:
            return

        if self.disabled or self.backchannel_processor is None:
            ten_env.log_info("backchannel on_start skipped (disabled)")
            return

        self.backchannel_processor.finish_event.clear()

        # Keep the frame processor in the background so on_start can return quickly.
        self.main_runtime_task = asyncio.create_task(self.backchannel_processor.run())


    async def on_stop(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_stop")
        if not self._enabled:
            return

        if self.disabled:
            return

        if self.backchannel_processor is None or self.backchannel_predictor is None:
            return

        await self.backchannel_processor.stop()
        await self.backchannel_predictor.stop()

        if self.main_runtime_task is not None:
            self.main_runtime_task.cancel()
            try:
                await self.main_runtime_task
            except asyncio.CancelledError:
                pass
            self.main_runtime_task = None

    async def on_deinit(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_deinit")

    async def on_cmd(self, ten_env: AsyncTenEnv, cmd: Cmd) -> None:
        cmd_name = cmd.get_name()
        ten_env.log(LogLevel.DEBUG, "on_cmd name {}".format(cmd_name))

        if self.disabled or self.backchannel_predictor is None:
            cmd_result = CmdResult.create(StatusCode.OK, cmd)
            await ten_env.return_result(cmd_result)
            return

        if self._enabled:
            if cmd_name == "start_of_sentence":
                self.backchannel_predictor.set_talking()

            if cmd_name == "end_of_sentence":
                self.backchannel_predictor.set_silence()

        cmd_result = CmdResult.create(StatusCode.OK, cmd)
        await ten_env.return_result(cmd_result)

    async def on_data(self, ten_env: AsyncTenEnv, data: Data) -> None:
        data_name = data.get_name()
        ten_env.log(LogLevel.DEBUG, "on_data name {}".format(data_name))

        if not self._enabled or self.disabled or self.backchannel_predictor is None:
            return

        if data_name == 'asr_result':
            utterance, error = data.get_property_string("text")
            self.backchannel_predictor.add_to_utterance_buffer(utterance) if error is None else ten_env.log_debug(f"Error getting ASR result from data property: {error}")

    async def on_audio_frame(
        self, ten_env: AsyncTenEnv, audio_frame: AudioFrame
    ) -> None:
        if not self._enabled:
            return

        audio_frame_name = audio_frame.get_name()
        ten_env.log(LogLevel.DEBUG, "on_audio_frame name {}".format(audio_frame_name))

        if self.disabled or self.backchannel_processor is None:
            return

        bytes_per_sample = audio_frame.get_bytes_per_sample()
        if bytes_per_sample != 2:
            ten_env.log_debug(
                f"skip pitch detection: unsupported bytes_per_sample={bytes_per_sample}"
            )
            return

        await self.backchannel_processor.add_audio(audio_frame)

    async def on_video_frame(
        self, ten_env: AsyncTenEnv, video_frame: VideoFrame
    ) -> None:
        video_frame_name = video_frame.get_name()
        ten_env.log(LogLevel.DEBUG, "on_video_frame name {}".format(video_frame_name))

        # IMPLEMENT: process video frame
