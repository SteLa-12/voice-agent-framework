from pydantic import BaseModel, Field
from typing import Dict, Any

class BackchannelConfig(BaseModel):
    """_summary_

    Args:
        backchannel_intensity (float): intensity of the backchannel when a backchannel opportunity is detected, between 0 and 1
        pitch_fall_threshold_hz (float): threshold for pitch fall to trigger backchannel generation
        frame_rate (int): amount of frames per second
        chunk_size (int): amount of bytes per frame
        silence_threshold (float): value below which audio will be considered silent
        pause_req_ms (int): amount of speechless ms after pitch fall before backchannel opportunity
        speech_req_ms (int): amount of ms with speech before pitch fall or rising
        pitch_window_ms (int): amount of ms in which a pitch fall or rising is being considered
        bc_cooldown_ms (int): amount of ms till new output of backchannel
        volume_factor (float): factor with which the backchannel audio will be multiplied before being sent to the client, between 0 and 1
        multiclass_prediction (bool): whether to use multiclass backchannel prediction or binary continuer/assessment prediction will be used
        pepper_connected (bool): whether pepper is connected, if true backchannels will be sent to pepper instead.
    """
    backchannel_intensity: float = 0.5
    pitch_fall_threshold_hz: float = 30.0
    frame_rate: int = 16000
    chunk_size: int = 160
    silence_threshold: float = 0.015
    pause_req_ms: int = 400
    speech_req_ms: int = 1000
    pitch_window_ms: int = 100
    pitch_shift_hz: float = 30.0
    bc_cooldown_ms: int = 1400
    volume_factor: float = 0.5
    multiclass_prediction: bool = False
    pepper_connected: bool = False
    
    params: Dict[str, Any] = Field(default_factory=dict)

    def update(self, params: Dict[str, Any]) -> None:
        """Update configuration with additional parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)