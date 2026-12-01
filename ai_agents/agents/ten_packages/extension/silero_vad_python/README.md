# silero_vad_python

A streaming voice activity detector using the bundled Silero VAD model. It
forwards each input `pcm_frame` unchanged and sends `start_of_sentence` and
`end_of_sentence` commands to connected extensions. The end event represents
acoustic silence, not a semantic prediction that the user has completed a turn.

Input must be signed 16-bit little-endian PCM, mono, at 16 kHz. Incoming frame
sizes may vary. Silero processes 512-sample (32 ms) windows, so the extension
buffers incomplete windows and rounds detection durations up to whole windows.
Incomplete audio is discarded on stop; no end event is synthesized on stop.
Each instance has its own model state and is intended for one audio stream.
Audio arriving before model readiness waits for startup instead of failing.
Shutdown releases waiting frames and ignores late audio. Model loading failures
are logged and re-raised. Lifecycle, model load time, first-frame format, and
speech transitions are logged at info level; per-window probabilities and
shutdown buffer details are available at debug level.

| Property | Default | Description |
| --- | --- | --- |
| `prefix_padding_ms` | 120 | Consecutive speech duration required for a start event. This does not delay or pad forwarded audio. |
| `silence_duration_ms` | 1000 | Consecutive silence duration required for an end event. |
| `vad_threshold` | 0.5 | Probability at or above which a window is speech. |
| `hop_size_ms` | 32 | Fixed Silero window size; other values are rejected. |
| `dump` | false | Write incoming and forwarded PCM to files. |
| `dump_path` | `""` | Existing directory for PCM dumps, or the working directory when empty. |

Durations must be non-negative; zero triggers on the first matching window.
The model is loaded from the installed `silero-vad` package, without a network
download at runtime. Install the Python dependencies from `pyproject.toml` (or
`requirements.txt`) using the application's normal TEN installation workflow.

In the graph, replace the `ten_vad_python` addon with `silero_vad_python`, feed
it `pcm_frame` audio, connect its `pcm_frame` output to the audio consumer, and
route both commands to the main extension. Adjust any existing `hop_size_ms`
override to 32. See
[the TEN VAD example graph](../../../examples/voice-assistant-with-ten-vad/tenapp/property.json)
for the corresponding connections.
