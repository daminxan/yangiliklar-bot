import torch
from transformers import VitsModel, AutoTokenizer
import scipy.io.wavfile as wavfile
import numpy as np
import logging
import os

logger = logging.getLogger(__name__)

# Model nomi (MMS-TTS Uzbek)
MODEL_ID = "MuzaffarSharofitdinov/mms-tts-uzbek"

class TTSEngine:
    def __init__(self):
        logger.info("Loading MMS-TTS model...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = VitsModel.from_pretrained(MODEL_ID)
        logger.info("MMS-TTS loaded successfully.")

    def generate(self, text: str, output_file: str):
        try:
            inputs = self.tokenizer(text, return_tensors="pt")
            with torch.no_grad():
                output = self.model(**inputs).waveform
            
            # Wav faylni saqlash (24kHz odatiy)
            wavfile.write(output_file, rate=24000, data=output[0].numpy())
            logger.info("Audio saved: %s", output_file)
            return True
        except Exception as e:
            logger.error("TTS generation error: %s", e)
            return False

# Boshqaruv uchun singleton
engine = None
def get_engine():
    global engine
    if engine is None:
        engine = TTSEngine()
    return engine
