#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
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

import asyncio
from pydantic import BaseModel
from .pepper_client import PepperClient

class MovementConfig(BaseModel):
    ip_address: str = "192.168.0.114"
    bridge_host: str = "host.docker.internal"
    bridge_port: int = 5001
    pepper_ssh_user: str = "nao"


class Extension(AsyncExtension):
    async def on_init(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_init")

        config_json, _ = await ten_env.get_property_to_json("")

        self.config = MovementConfig.model_validate_json(config_json)

        # Start the pepper_naoqi_bridge main.py
        self._bridge_ready = asyncio.Event()
        self._bridge_log_tasks = []
        self._bridge_process = None
        try:
            self._bridge_process = await asyncio.create_subprocess_exec(
                "python3",
                "/app/pepper_naoqi_bridge/main.py",
                "--ip",
                self.config.ip_address,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            ten_env.log_info(
                f"[pepper_movement] Started pepper_naoqi_bridge main.py (pid={self._bridge_process.pid})"
            )

            if self._bridge_process.stdout is not None:
                self._bridge_log_tasks.append(
                    asyncio.create_task(
                        self._stream_bridge_output(
                            ten_env, self._bridge_process.stdout, "stdout"
                        )
                    )
                )
            if self._bridge_process.stderr is not None:
                self._bridge_log_tasks.append(
                    asyncio.create_task(
                        self._stream_bridge_output(
                            ten_env, self._bridge_process.stderr, "stderr"
                        )
                    )
                )
        except Exception as e:
            ten_env.log_error(f"[pepper_movement] Failed to start pepper_naoqi_bridge: {e}")
            return

        ten_env.log_warn("[pepper_movement] Waiting for bridge to be ready...")
        try:
            await asyncio.wait_for(self._bridge_ready.wait(), timeout=60.0)
            ten_env.log_info("[pepper_movement] Bridge is ready")
        except asyncio.TimeoutError:
            return_code = self._bridge_process.returncode if self._bridge_process else None
            ten_env.log_error(
                f"[pepper_movement] Bridge startup timeout (returncode={return_code})"
            )

        ten_env.log_warn("[pepper_movement] Starting PepperClient connection...")

    async def on_start(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_start")

        # IMPLEMENT: read properties, initialize resources

        self._client = PepperClient(self.config.bridge_host, self.config.bridge_port)
        try:
            await self._client.connect(retries=30, delay=2.0)
            ten_env.log_info("[pepper_tts] Connected to NAOqi bridge")
        except ConnectionError as e:
            ten_env.log_error(f"[pepper_tts] Failed to connect to bridge: {e}")
            return

    async def on_stop(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_stop")

        # Stop log streaming tasks first.
        for task in getattr(self, "_bridge_log_tasks", []):
            task.cancel()
        if getattr(self, "_bridge_log_tasks", None):
            await asyncio.gather(*self._bridge_log_tasks, return_exceptions=True)

        # Clean up the bridge process
        if self._bridge_process and self._bridge_process.returncode is None:
            self._bridge_process.terminate()
            try:
                await asyncio.wait_for(self._bridge_process.wait(), timeout=5.0)
                ten_env.log_info("[pepper_movement] Bridge process terminated")
            except asyncio.TimeoutError:
                self._bridge_process.kill()
                ten_env.log_warn("[pepper_movement] Bridge process killed")

    async def on_deinit(self, ten_env: AsyncTenEnv) -> None:
        ten_env.log(LogLevel.DEBUG, "on_deinit")

    async def on_cmd(self, ten_env: AsyncTenEnv, cmd: Cmd) -> None:
        cmd_name = cmd.get_name()
        ten_env.log(LogLevel.DEBUG, "on_cmd name {}".format(cmd_name))

        # IMPLEMENT: process cmd

        cmd_result = CmdResult.create(StatusCode.OK, cmd)
        await ten_env.return_result(cmd_result)

    async def on_data(self, ten_env: AsyncTenEnv, data: Data) -> None:
        data_name = data.get_name()
        ten_env.log(LogLevel.DEBUG, "on_data name {}".format(data_name))

        # IMPLEMENT: process data

        if data_name == 'text_movement':
            text, error = data.get_property_string("text")
            if error is not None:
                ten_env.log_debug(f"Error getting movement command from data property: {error}")
                return
            try:
                await self._client.send_message(f"_TEXT_MOVEMENT_{text}")
                ten_env.log_info(f"Sent movement command to bridge: {text}")
            except Exception as e:
                ten_env.log_error(f"Failed to send movement command to bridge: {e}")
        
        if data_name == "backchannel_movement":
            try:
                await self._client.send_message("_BACKCHANNEL_MOVEMENT")
                ten_env.log_info("Sent backchannel movement command to bridge")
            except Exception as e:
                ten_env.log_error(f"Failed to send backchannel movement command to bridge: {e}")


    async def on_audio_frame(
        self, ten_env: AsyncTenEnv, audio_frame: AudioFrame
    ) -> None:
        audio_frame_name = audio_frame.get_name()
        ten_env.log(LogLevel.DEBUG, "on_audio_frame name {}".format(audio_frame_name))

        # IMPLEMENT: process audio frame

    async def on_video_frame(
        self, ten_env: AsyncTenEnv, video_frame: VideoFrame
    ) -> None:
        video_frame_name = video_frame.get_name()
        ten_env.log(LogLevel.DEBUG, "on_video_frame name {}".format(video_frame_name))

        # IMPLEMENT: process video frame

    async def _stream_bridge_output(
        self,
        ten_env: AsyncTenEnv,
        stream: asyncio.StreamReader,
        stream_name: str,
    ) -> None:
        """Continuously read and forward bridge logs from one stream."""
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                line_str = line.decode(errors="replace").strip()
                ten_env.log_info(f"[pepper_naoqi_bridge:{stream_name}] {line_str}")

                if "Waiting for Docker extension to connect..." in line_str:
                    self._bridge_ready.set()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            ten_env.log_error(
                f"[pepper_movement] Error reading bridge {stream_name}: {e}"
            )
