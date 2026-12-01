import os
import wave
from pathlib import Path

from elevenlabs.client import ElevenLabs

from .backchannel_type import BackchannelType

def generate_backchannels(api_key: str | None, voice_id: str | None, language_code: str) -> None:
    """Generate predetermined backchannel type audio files. 

    Args:
        api_key (str | None): Api key for Elevenlabs
        voice_id (str | None): Voice ID used for the backchannel generation
        language_code (str): Language code for the backchannel generation

    Raises:
        RuntimeError: When the API key is missing or invalid, or when there is an error during audio generation
    """
    if not api_key or api_key.strip() == "":
        api_key = os.getenv("ELEVENLABS_API_KEY") or os.getenv("ELEVENLABS_TTS_KEY")
        if not api_key or api_key.strip() == "":
            # Raise error if API key is still missing after checking environment variables
            raise RuntimeError(
                "Missing ELEVENLABS_API_KEY (or ELEVENLABS_TTS_KEY) in environment"
            )

    if voice_id is None or voice_id.strip() == "":
        voice_id = "ANHrhmaFeVN0QJaa0PhL"

    model_id = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")

    BackchannelTypeList = list(BackchannelType)

    output_folder = Path(__file__).resolve().parent / f"backchannel_audio_{language_code}_{voice_id}"
    output_folder.mkdir(parents=True, exist_ok=True)

    client = ElevenLabs(api_key=api_key)

    print(
        f"Generating {len(BackchannelType)} files with ElevenLabs voice_id='{voice_id}', model_id='{model_id}'"
    )

    for backchannel in BackchannelTypeList:
        text = backchannel.translate(language_code)
        filename = f"{backchannel.value}.wav"
        file_path = output_folder / filename
        print(f"Generating: '{text}' -> {file_path}")

        try:
            audio_stream = client.text_to_speech.convert(
                voice_id=voice_id,
                model_id=model_id,
                text=text,
                output_format="pcm_16000",
                language_code=language_code,
            )

            pcm_data = bytearray()
            for chunk in audio_stream:
                if chunk:
                    pcm_data.extend(chunk)

            # ElevenLabs returns raw PCM for pcm_16000. Wrap it as mono 16-bit WAV.
            with wave.open(str(file_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(bytes(pcm_data))
        except Exception as exc:
            print(f"Error generating '{text}': {exc}")

    print("\nDone! All files generated.")
