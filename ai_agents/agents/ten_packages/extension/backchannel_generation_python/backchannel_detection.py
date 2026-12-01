import json
import os
import wave
import torch
import asyncio
import numpy as np
from aubio import pitch
from pathlib import Path
from collections import deque
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from ten_runtime import Data, AsyncTenEnv, AudioFrame, AudioFrameDataFmt
from .backchannel_type import BackchannelType
from .backchannel_predictor import BackchannelPredictor
from .generate_backchannels import generate_backchannels


class RealtimeBackchanneler:
    def __init__(self, ten_env: AsyncTenEnv,
            backchannel_intensity: float = 0.5,
            frame_rate: int = 16000,
            chunk_size: int = 160,
            silence_threshold: float = 0.015,
            pause_req_ms: int = 400,
            speech_req_ms: int = 1000,
            pitch_window_ms: int = 100,
            pitch_shift_hz: float = 30.0,
            bc_cooldown_ms: int = 1400,
            volume_factor: float = 1.0,
            multiclass_prediction: bool = False,
            pepper_connected: bool = False,
            language: str = "",
            voice_id: str = ""
        ) -> None:
        """
        Backchannel processor: listen to audio frames and find backchannel opportunities,
        generate backchannel frames and output to next extension

        Args:
            backchannel_intensity (float): intensity of the backchannel when a backchannel opportunity is detected, between 0 and 1
            ten_env (AsyncTenEnv): Asynchronous Ten Environment
            frame_rate (int, optional): Rate of the frames send to the backchannel extension. Defaults to 16000.
            chunk_size (int, optional): Size of the frames. Defaults to 160.
            silence_threshold (float, optional): Threshold of MSE at which the frame is considered silent. Defaults to 0.015.
            pause_req_ms (int, optional): Duration of silence after a pitch rising. Defaults to 400.
            speech_req_ms (int, optional): Duration of speech required before pitch fall or rising. Defaults to 1000.
            pitch_window_ms (int, optional): Frame duration in which pitch falls and risings are considered. Defaults to 100.
            pitch_shift_hz (float, optional): Amount of shift in the pitch. Defaults to 30.0.
            bc_cooldown_ms (int, optional): Minimal duration between subsequent backchannels. Defaults to 1400.
            volume_factor (float, optional): Volume factor to adjust the volume of the backchannel audio. Defaults to 1.0 (no change).
            pepper_connected (bool, optional): Whether pepper is connected and should receive backchannel type data. Defaults to False.
            language (str, optional): Language code for the backchannel prediction model and backchannel audio generation. Defaults to "Dutch-BE".
            voice_id (str, optional): Voice ID for the backchannel audio generation. Defaults to "".
        Raises:
            FileNotFoundError: If model path is not found for backchannel prediction
        """

        self.ten_env = ten_env
        self.backchannel_intensity = backchannel_intensity
        self.frame_rate = frame_rate
        self.chunk_size = chunk_size
        self.silence_threshold = silence_threshold
        self.pause_req_ms = pause_req_ms
        self.speech_req_ms = speech_req_ms
        self.pitch_window_ms = pitch_window_ms
        self.pitch_shift_hz = pitch_shift_hz
        self.bc_cooldown_ms = bc_cooldown_ms
        self.pepper_connected = pepper_connected
        self.volume_factor = volume_factor

        # Initialize Real-time Pitch Tracker
        self.pitch_detector = pitch("yin", 2048, chunk_size, frame_rate)
        self.pitch_detector.set_unit("Hz")
        self.pitch_detector.set_silence(-40)

        # State Tracking
        self.is_speaking: bool = False
        self.speech_start_time: int = 0
        self.silence_start_time: int = 0
        self.last_bc_time: int = 0
        self.backchannel_opportunity: bool = False
        self.time_since_bop: int = 0
        self.latest_bc_class: BackchannelType | None = None
        self.speaking_change: bool = False

        # Calculate how many chunks fit into 100ms (100ms / 32ms ≈ 3 chunks)
        buffer_len = max(1, int((self.pitch_window_ms / 1000.0) / (self.chunk_size / self.frame_rate)))
        self.pitch_buffer = deque(maxlen=buffer_len)

        # Latched states at the moment speech ends
        self.pitch_valid_at_speech_end = False
        self.speech_duration_at_end = 0.0

        # Utterance buffer which gets filled as soon as results from the ASR module are available
        self.utterance_buffer: str = ""
        self.backchannel_frames: list[AudioFrame] = []

        # Intialize backchannel predictor
        openai_api_key = os.environ.get("OPENAI_API_KEY", "")
        self.backchannel_predictor = BackchannelPredictor(
            ten_logger=ten_env,
            openai_api_key=openai_api_key,
            multiclass=multiclass_prediction,
        )
        self.send_backchannel_task: asyncio.Task | None = None
        self.classify_task: asyncio.Task | None = None

        # Define which voice and language needs to be used
        # Currently we are retrieving the voice_id from the environment, I guess in the future we retrieve it based on the language
        self.language = language
        self.voice_id = voice_id
        self.project_base_dir = Path(__file__).resolve().parents[3]
        ten_env.log_info(f"Using voice id: {self.voice_id} for backchannel audio output")

        ten_env.log_info(f"Pepper connected: {self.pepper_connected}")

        self.load_backchannel_audio_folder()
        
    def load_backchannel_audio_folder(self) -> bool:
        """Checks whether the folder with correct backchannels already exists and creates new backchannel audio files if needed

        Returns:
            bool: returns true if generation succeeded or folder already exists, false if generation failed
        """
        audio_file_dir = f"ten_packages/extension/backchannel_generation_python/backchannel_audio_{self.language}_{self.voice_id}/"
        output_folder = self.project_base_dir / audio_file_dir

        if output_folder.exists() and all((output_folder / f"{bc_type.value}.wav").exists() for bc_type in BackchannelType):
            self.ten_env.log_info(f"Backchannel audio folder already exists with all required backchannel files: {output_folder.resolve()}")
            return True
        
        self.ten_env.log_info(f"Backchannel audio folder not found or missing files, generating new backchannel audio files at: {output_folder.resolve()}")

        try:
            generate_backchannels(os.environ.get("ELEVENLABS_API_KEY"), self.voice_id, self.language)
            return True
        except Exception as exc:
            self.ten_env.log_error(f"Error during backchannel audio generation: {exc}")
            return False

    def detect_pitch_variation(self, samples: bytearray) -> bool:
        """
        Detect wheter there is a pitch variation which is larger than the predefined threshold

        Args:
            audio_frame (AudioFrame): Current processed Audio Frame

        Returns:
            bool: True when a pitch rising or fall is detected which is higher than {self.pitch_shift_hz}
        """

        samples_np = np.frombuffer(samples, dtype=np.int16).astype(np.float32)

        pitch = self.pitch_detector(samples_np)[0]

        # Detect whether there was an actual pitch change (speech)
        if pitch > 0:
            # Add pitch value to buffer
            self.pitch_buffer.append(pitch)

        # Continuously evaluate if the current rolling 100ms window has a 30Hz drop/rise
        current_pitch_shift = 0.0
        if len(self.pitch_buffer) > 1:
            current_pitch_shift = max(self.pitch_buffer) - min(self.pitch_buffer)

        # Check if a pitch rising or fall is detected in the current window
        return current_pitch_shift >= self.pitch_shift_hz

    def set_talking(self) -> None:
        """
        Set current state to talking

        Args:
            current_time (int): Time at which function call is invoked
        """
        self.is_speaking = True
        self.speaking_change = True

    def set_silence(self) -> None:
        """
        Set current state to silent

        Args:
            current_time (int): Time at which function call is invoked
        """
        self.is_speaking = False
        self.speaking_change = True
        self.flush_utterance_buffer()

    def get_latest_speech_time(self, current_time: int) -> int:
        """
        Retrieve the duration of speech going on before this function call

        Args:
            current_time (int): current ms of audioframe

        Returns:
            int: amount of ms of speech. If -1 currently silent
        """

        if self.is_speaking:
            return current_time - self.speech_start_time

        return -1

    def get_latest_silence_time(self, current_time: int) -> int:
        """
        Retrieve the duration of silence going on before this function call

        Args:
            current_time (int): current ms of audioframe

        Returns:
            int: amount of ms of silence. If -1 currently talking
        """

        if not self.is_speaking:
            return current_time - self.silence_start_time

        return -1

    def get_time_since_latest_bc(self, current_time: int) -> int:
        """
        Retrieve the time in ms since the latest backchannel was outputted

        Args:
            current_time (int): current time of invoking the function

        Returns:
            int: amount of ms since latest backchannel
        """

        return current_time - self.last_bc_time

    def add_to_utterance_buffer(self, utterance: str) -> None:
        """
        Add a new utterance to the buffer

        Args:
            utterance (str): Small piece of text outputted by the user
        """
        self.utterance_buffer = utterance
        self.ten_env.log_debug(f"Updated utterance buffer: {self.utterance_buffer}")

    def flush_utterance_buffer(self) -> None:
        """
        Flush the utterance buffer on a conversation partner switch (when user stops talking and no backchannel detected) or when a backchannel was outputted
        """

        self.utterance_buffer = ""

    async def get_backchannel_class(self, utterance: str, timestamp: int) -> None:
        """
        Retrieve type of backchannel based on previous utterance

        Returns:
            BackchannelType: Type of backchannel, could be either ASSESSMENT or CONTINUER
        """

        self.ten_env.log_debug(f"Predicting backchannel class for utterance: '{utterance}' with current buffer: '{self.utterance_buffer}'")

        self.latest_bc_class, probs = await asyncio.to_thread(
            self.backchannel_predictor.predict, utterance
        )

        self.ten_env.log_debug(
            f"Predicted backchannel class: {self.latest_bc_class.value} with probabilities {probs} for utterance: '{utterance}'"
        )

        # Immediately generate frames that can be sent when pause conditions are met.
        await self.create_backchannel(self.latest_bc_class, timestamp)

    async def create_backchannel(self, type: BackchannelType, timestamp: int) -> None:
        """
        Send a backchannel audio frame to the next extension in line

        Args:
            type (BackchannelType): Exact backchannel type needed to decide which backchannel should be outputted.
        """

        audio_file_dir = self.project_base_dir / f"ten_packages/extension/backchannel_generation_python/backchannel_audio_{self.language}_{self.voice_id}/"
        backchannel_file = (
            audio_file_dir
            / f"{type.value}.wav"
        )

        self.backchannel_frames.clear()

        with wave.open(str(backchannel_file), "rb") as audio:
            sample_rate = audio.getframerate()
            channels = audio.getnchannels()
            bytes_per_sample = audio.getsampwidth()
            raw_data = audio.readframes(audio.getnframes())

        # To lower the volume of the backchannels, we apply a volume factor which lowers the intensity of the audio frames.
        if bytes_per_sample == 2:
            # Convert bytes to a numpy array of 16-bit integers
            audio_array = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
            audio_array *= self.volume_factor
            
            # Clip to prevent overflow and convert back to int16
            audio_array = np.clip(audio_array, -32768, 32767).astype(np.int16)
            raw_data = audio_array.tobytes()

        frame_duration_ms = 10
        samples_per_frame = int(sample_rate * frame_duration_ms / 1000)
        bytes_per_frame = samples_per_frame * bytes_per_sample * channels

        if bytes_per_frame == 0:
            return

        total_frames = len(raw_data) // bytes_per_frame

        for frame_idx in range(total_frames):

            start_byte = frame_idx * bytes_per_frame
            end_byte = start_byte + bytes_per_frame
            frame_data = raw_data[start_byte:end_byte]

            # Create AudioFrame
            backchannel_frame = AudioFrame.create("pcm_frame")
            backchannel_frame.set_data_fmt(AudioFrameDataFmt.INTERLEAVE)
            backchannel_frame.set_bytes_per_sample(bytes_per_sample)
            backchannel_frame.set_sample_rate(sample_rate)
            backchannel_frame.set_number_of_channels(channels)
            backchannel_frame.set_samples_per_channel(samples_per_frame)
            backchannel_frame.set_timestamp(timestamp + frame_idx * frame_duration_ms)
            backchannel_frame.set_eof(False)

            # Fill with PCM data
            backchannel_frame.alloc_buf(len(frame_data))
            buf = backchannel_frame.lock_buf()
            buf[:] = frame_data
            backchannel_frame.unlock_buf(buf)

            self.backchannel_frames.append(backchannel_frame)

        self.ten_env.log_debug(f"Created {len(self.backchannel_frames)} frames for backchannel type {type} with utterance '{self.utterance_buffer}'")

    async def send_backchannel(self, type: BackchannelType) -> None:
        """
        Send the backchannel frames to the next extension in the graph
        Additionally if pepper is connected, also send backchannel type to pepper extension for sending backchannel command to pepper.
        """

        if not self.backchannel_frames:
            return
        
        if self.pepper_connected:
            # Send backchannel type to pepper extension when pepper is enabled
            self.ten_env.log_info(f"Sending backchannel movement command to pepper for backchannel type {type.value}")

            data = Data.create("backchannel_movement")
            data.set_property_from_json(None, json.dumps({"backchannel_type": str(type.value)}))

            await self.ten_env.send_data(data)
        
        for backchannel_frame in self.backchannel_frames:
            await self.ten_env.send_audio_frame(backchannel_frame)
        self.backchannel_frames.clear()

    async def process_frame(self, samples: bytearray, timestamp: int) -> None:
        """
        Process a specific audio frame and detect whether a backchannel should be outputted or not

        Args:
            samples (bytearray): The exact data of the current audio frame which should be processed
            timestamp (int): time in ms at which the audio frame is in the current conversation
        """

        # Initializing last_bc_time to correct timestamp
        if self.last_bc_time == 0:
            self.last_bc_time = timestamp

        if not self.is_speaking:
            return

        if self.is_speaking and self.speaking_change:
            self.speech_start_time = timestamp
        elif self.speaking_change:
            self.silence_start_time = timestamp
        self.speaking_change = False

        if self.backchannel_opportunity and timestamp - self.time_since_bop > self.pause_req_ms and self.latest_bc_class is not None:
            self.last_bc_time = timestamp

            if np.random.rand() < self.backchannel_intensity:
                return

            self.ten_env.log_info(f"[Backchannel opportunity] Outputting backchannel of type {self.latest_bc_class} with utterance buffer: '{self.utterance_buffer}'")

            self.flush_utterance_buffer()

            # Create new task for backchannel audio outputting
            self.send_backchannel_task = asyncio.create_task(
                self.send_backchannel(self.latest_bc_class)
            )

            # Set backchannel opportunity to false and reset latest bc class to avoid multiple backchannels in a row without new pitch variation or new utterance
            self.backchannel_opportunity = False
            self.latest_bc_class = None

            return

        pitch_condition_met = self.detect_pitch_variation(samples)

        if pitch_condition_met:

            self.ten_env.log_debug("Pitch variation detected! Now detecting silence")

            talking_time = self.get_latest_speech_time(timestamp)

            time_since_bc = self.get_time_since_latest_bc(timestamp)

            if talking_time >= self.speech_req_ms and time_since_bc >= self.bc_cooldown_ms:

                self.ten_env.log_debug("[Backchannel opportunity] now waiting 400 ms")

                # Even though this is not yet a backchannel opportunity, we already set the time since bop to avoid multiple detections of the same pitch variation and to start counting the 400ms after which we can output a backchannel if silence conditions are met.
                # This will decrease the amount of OpenAI calls...
                self.latest_bc_time = timestamp

                # Currently we are in a different state: backchannel opportunity -> which means that we need to wait 400ms
                # So we need to wait 400ms after pich fall or rising and then detect whether not in talking stage.
                # If not in talking stage we can output backchannel

                self.backchannel_opportunity = True

                self.time_since_bop = timestamp
                if self.classify_task is None or self.classify_task.done():
                    self.classify_task = asyncio.create_task(
                        self.get_backchannel_class(
                            self.utterance_buffer.strip(),
                            timestamp + 400,
                        )
                    )

    async def stop(self) -> None:
        if self.classify_task is not None:
            self.classify_task.cancel()
            try:
                await self.classify_task
            except asyncio.CancelledError:
                pass
            self.classify_task = None

        if self.send_backchannel_task is not None:
            self.send_backchannel_task.cancel()
            try:
                await self.send_backchannel_task
            except asyncio.CancelledError:
                pass
            self.send_backchannel_task = None

    def set_language(self, language: str) -> None:
        """
        Set the language for the backchannel predictor, which can be used to adapt the backchannel prediction model to the user's language
        Used to dynamically update the language of the backchannels in the future.

        Args:
            language (str): Language code, e.g. "en" for English, "nl" for Dutch, etc.
        """
        self.ten_env.log_info(f"Setting backchannel predictor language to: {language}")
        self.language = language
