import edge_tts
import logging
import asyncio
import os

logger = logging.getLogger(__name__)

VOICE = "uz-UZ-MadinaNeural"

async def generate_audio(text: str, output_file: str) -> bool:
    """Generates an audio file from text using edge-tts."""
    try:
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(output_file)
        logger.info("Podcast audio saved to %s", output_file)
        return True
    except Exception as e:
        logger.error("Failed to generate podcast audio: %s", e)
        return False
