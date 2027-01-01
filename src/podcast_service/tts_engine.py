"""Text-to-speech engine for the daily crypto podcast.

Uses Microsoft Edge TTS (free, no API key) to synthesize a two-speaker
dialog between "Madina" (female) and "Sardor" (male) using the Uzbek
neural voices ``uz-UZ-MadinaNeural`` and ``uz-UZ-SardorNeural``.

Each dialog line is rendered to a separate mp3, then concatenated with a
short pause using ``ffmpeg`` (available in the Docker image).
"""

import logging
import os
import shutil
import subprocess
import tempfile

try:
    import edge_tts
except ImportError:  # pragma: no cover - dependency missing at import time
    edge_tts = None

logger = logging.getLogger(__name__)

VOICE = "uz-UZ-MadinaNeural"

# speaker name → (voice id, rate, pitch)
SPEAKERS: dict[str, tuple[str, str, str]] = {
    "Madina": ("uz-UZ-MadinaNeural", "+12%", "+3Hz"),
    "Sardor": ("uz-UZ-SardorNeural", "+8%", "-2Hz"),
}

PAUSE_SECONDS = 0.35


async def generate_audio(text: str, output_file: str) -> bool:
    """Generate a single-voice audio file from text using edge-tts."""
    if edge_tts is None:
        logger.error("edge-tts library not installed.")
        return False
    try:
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(output_file)
        logger.info("Podcast audio saved to %s", output_file)
        return True
    except Exception as e:
        logger.error("Failed to generate podcast audio: %s", e)
        return False


async def generate_dialog_audio(
    lines: list[tuple[str, str]], output_file: str
) -> bool:
    """Render a multi-speaker dialog and merge it into one mp3 file.

    Args:
        lines: list of ``(speaker, text)`` where speaker is a key of
            :data:`SPEAKERS` ("Madina" or "Sardor").
        output_file: destination mp3 path.

    Returns True on success.
    """
    if edge_tts is None:
        logger.error("edge-tts library not installed.")
        return False
    if not lines:
        logger.warning("No dialog lines to synthesize")
        return False
    if not shutil.which("ffmpeg"):
        logger.error("ffmpeg not found — cannot merge dialog audio")
        return False

    tmpdir = tempfile.mkdtemp(prefix="podcast_")
    try:
        part_files: list[str] = []
        for idx, (speaker, text) in enumerate(lines):
            text = (text or "").strip()
            if not text:
                continue
            voice, rate, pitch = SPEAKERS.get(speaker, SPEAKERS["Madina"])
            part_path = os.path.join(tmpdir, f"part_{idx:03d}.mp3")
            communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
            await communicate.save(part_path)
            part_files.append(part_path)

        if not part_files:
            logger.warning("All dialog lines were empty")
            return False

        silence = os.path.join(tmpdir, "silence.mp3")
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                "-t", str(PAUSE_SECONDS), "-c:a", "libmp3lame", "-b:a", "48k", silence,
            ],
            check=True, capture_output=True,
        )

        concat_list = os.path.join(tmpdir, "list.txt")
        with open(concat_list, "w") as fh:
            for i, part in enumerate(part_files):
                fh.write(f"file '{part}'\n")
                if i < len(part_files) - 1:
                    fh.write(f"file '{silence}'\n")

        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
                "-c:a", "libmp3lame", "-b:a", "64k", output_file,
            ],
            check=True, capture_output=True,
        )
        logger.info(
            "Podcast dialog saved to %s (%d lines)", output_file, len(part_files)
        )
        return True
    except Exception as e:
        logger.error("Failed to generate podcast dialog: %s", e)
        return False
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
