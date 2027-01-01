try:
    import edge_tts
except ImportError:
    edge_tts = None

logger = logging.getLogger(__name__)

VOICE = "uz-UZ-MadinaNeural"

async def generate_audio(text: str, output_file: str) -> bool:
    """Generates an audio file from text using edge-tts."""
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
