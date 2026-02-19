from __future__ import annotations

import io
import logging
import re
import gc
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)

class TTSBackend(str, Enum):
    SPEECHT5 = "SpeechT5 (Microsoft)"
    GTTS = "gTTS (Network)"

@dataclass
class TTSConfig:
    backend: TTSBackend = TTSBackend.SPEECHT5
    speecht5_model: str = "microsoft/speecht5_tts"
    speecht5_vocoder: str = "microsoft/speecht5_hifigan"
    speecht5_embeddings_dataset: str = "Matthijs/cmu-arctic-xvectors"
    speaker_id: int = 7306
    sample_rate: int = 16_000
    max_chunk_chars: int = 250  # Kept low for CPU stability

class TTSEngine:
    def __init__(self, config: Optional[TTSConfig] = None) -> None:
        self.config = config or TTSConfig()
        self._st5_pipe = None
        self._speaker_embedding = None

    def synthesize(self, script: str) -> bytes:
        script = script.strip()
        if not script:
            raise ValueError("Cannot synthesize an empty script.")
        
        # inference_mode() is critical for CPU: it stops Torch from tracking 
        # "gradients" which are only needed for training, saving massive RAM.
        with torch.inference_mode():
            if self.config.backend == TTSBackend.SPEECHT5:
                return self._synthesize_speecht5(script)
            else:
                return self._synthesize_gtts(script)

    def _synthesize_speecht5(self, script: str) -> bytes:
        pipe, speaker_emb = self._get_speecht5_components()
        chunks = self._split_into_chunks(script, self.config.max_chunk_chars)
        
        all_audio: list[np.ndarray] = []
        
        for i, chunk in enumerate(chunks, start=1):
            chunk = chunk.strip()
            if not chunk:
                continue
            try:
                # Running the pipeline
                result = pipe(
                    chunk, 
                    forward_params={"speaker_embeddings": speaker_emb}
                )
                
                audio_np = np.array(result["audio"], dtype=np.float32)
                if audio_np.ndim > 1:
                    audio_np = audio_np.squeeze()
                
                all_audio.append(audio_np)
                
                # 200ms silence to buffer between segments
                silence = np.zeros(int(self.config.sample_rate * 0.2), dtype=np.float32)
                all_audio.append(silence)
                
                # FORCED CLEANUP: This prevents the Chunk 6+ "accumulation" error.
                del result
                gc.collect() 

            except Exception as exc:
                logger.error("Chunk %d failed: %s", i, exc)
                # If a chunk fails, we clear memory again just in case
                gc.collect()
                continue

        if not all_audio:
            raise RuntimeError("SpeechT5 produced no audio output.")
            
        return self._numpy_to_wav_bytes(np.concatenate(all_audio), self.config.sample_rate)

    def _get_speecht5_components(self):
        """Loads or returns the cached model components."""
        if self._st5_pipe is not None:
            return self._st5_pipe, self._speaker_embedding
        
        from transformers import pipeline, SpeechT5HifiGan
        from datasets import load_dataset

        # Load Vocoder
        vocoder = SpeechT5HifiGan.from_pretrained(self.config.speecht5_vocoder)

        # Initialize pipeline with the vocoder included at the start
        # device=-1 ensures we stay on CPU
        self._st5_pipe = pipeline(
            "text-to-speech", 
            model=self.config.speecht5_model, 
            vocoder=vocoder, 
            device=-1
        )

        # Load speaker embedding (the "xvector")
        ds = load_dataset(self.config.speecht5_embeddings_dataset, split="validation")
        raw_xvector = ds[self.config.speaker_id]["xvector"]
        
        # Ensure embedding is (1, 512) and float32
        # This prevents the "tensor a must match tensor b" error on the feature dimension
        self._speaker_embedding = torch.tensor(raw_xvector, dtype=torch.float32).view(1, -1)

        return self._st5_pipe, self._speaker_embedding

    @staticmethod
    def _synthesize_gtts(script: str) -> bytes:
        from gtts import gTTS
        tts = gTTS(text=script, lang="en", slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()

    @staticmethod
    def _numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
        # Normalize to prevent audio clipping/distortion
        max_val = np.abs(audio).max()
        if max_val > 1e-6:
            audio = audio / max_val * 0.95
            
        buf = io.BytesIO()
        sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return buf.read()

    @staticmethod
    def _split_into_chunks(text: str, max_chars: int) -> list[str]:
        # Split by sentence to keep the speech sounding natural
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks, current = [], ""
        
        for sentence in sentences:
            if not sentence.strip():
                continue
            # If adding the next sentence exceeds max_chars, start a new chunk
            if len(current) + len(sentence) + 1 > max_chars and current:
                chunks.append(current.strip())
                current = sentence
            else:
                current = f"{current} {sentence}".strip() if current else sentence
        
        if current.strip():
            chunks.append(current.strip())
        return chunks