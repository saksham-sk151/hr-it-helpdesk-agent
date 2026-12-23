"""Download the local models once, while the Docker image is built."""

import subprocess
import sys

from app import config


def main() -> None:
    from fastembed import TextEmbedding
    from faster_whisper import WhisperModel

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.MODELS_DIR / "embed"))
    WhisperModel(
        config.WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
        download_root=str(config.MODELS_DIR / "whisper"),
    )
    voice_dir = config.MODELS_DIR / "piper"
    voice_dir.mkdir(exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "piper_tts.download_voices", "--download-dir", str(voice_dir), config.PIPER_VOICE],
        check=True,
    )


if __name__ == "__main__":
    main()
