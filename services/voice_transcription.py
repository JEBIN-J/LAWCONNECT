# """
# LawConnect - Voice Transcription Service

# Uses faster-whisper for speech-to-text transcription.
# """

# import os
# import tempfile
# from typing import Optional, Tuple

# # Lazy import to avoid loading model on import
# _whisper_model = None


# def get_whisper_model():
#     """Get or initialize the Whisper model (lazy loading)."""
#     global _whisper_model

#     if _whisper_model is None:
#         try:
#             from faster_whisper import WhisperModel
            
#             # Use the small model for a balance of speed and accuracy
#             # Options: tiny, base, small, medium, large-v2, large-v3
#             model_size = os.getenv('WHISPER_MODEL_SIZE', 'base')
            
#             # Use CPU if CUDA not available or specified
#             device = "cuda" if os.getenv('WHISPER_USE_GPU', 'false').lower() == 'true' else "cpu"
#             compute_type = "float16" if device == "cuda" else "int8"
            
#             print(f"Loading Whisper model: {model_size} on {device}...")
#             _whisper_model = WhisperModel(
#                 model_size,
#                 device=device,
#                 compute_type=compute_type
#             )
#             print("Whisper model loaded successfully!")
            
#         except Exception as e:
#             print(f"Failed to load Whisper model: {e}")
#             raise
    
#     return _whisper_model


# def transcribe_audio(audio_file) -> Tuple[str, float]:
#     """
#     Transcribe an audio file to text.
    
#     Args:
#         audio_file: File object from Flask request.files
    
#     Returns:
#         Tuple of (transcribed_text, confidence_score)
#     """
#     # Save the uploaded file to a temp location
#     temp_path = None
#     try:
#         # Create a temp file with the correct extension
#         suffix = os.path.splitext(audio_file.filename)[1] if audio_file.filename else '.m4a'
        
#         with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
#             temp_path = temp_file.name
#             audio_file.save(temp_path)
        
#         # Get the model
#         model = get_whisper_model()
        
#         # Transcribe
#         segments, info = model.transcribe(
#             temp_path,
#             language="en",  # Force English for legal context
#             beam_size=5,
#             vad_filter=True,  # Voice activity detection
#             vad_parameters=dict(min_silence_duration_ms=500)
#         )
        
#         # Combine all segments into one text
#         transcribed_text = " ".join([segment.text.strip() for segment in segments])
        
#         # Calculate average confidence
#         confidence = 0.8  # Default confidence
#         if info.language_probability:
#             confidence = info.language_probability
        
#         return transcribed_text.strip(), confidence
        
#     except Exception as e:
#         print(f"Transcription error: {e}")
#         raise
        
#     finally:
#         # Clean up temp file
#         if temp_path and os.path.exists(temp_path):
#             try:
#                 os.unlink(temp_path)
#             except:
#                 pass


# def is_whisper_available() -> bool:
#     """Check if Whisper can be loaded."""
#     try:
#         from faster_whisper import WhisperModel
#         return True
#     except ImportError:
#         return False



"""
LawConnect - Voice Transcription Service
Uses macOS native tools (afconvert) to bypass FFmpeg requirement.
Includes VOLUME CHECK to detect silent recordings.
"""

import os
import tempfile
import subprocess
import numpy as np
import wave
from typing import Optional, Tuple

# Global variable for the model
_whisper_model = None

def get_whisper_model():
    """Get or initialize the Whisper model (lazy loading)."""
    global _whisper_model
    
    if _whisper_model is None:
        try:
            import whisper
            # Change 'base' to 'small' (better) or 'medium' (best, but slower)
            model_size = os.getenv('WHISPER_MODEL_SIZE', 'small')
            print(f"Loading standard Whisper model: {model_size}...")
            _whisper_model = whisper.load_model(model_size)
            print("Standard Whisper model loaded successfully!")
        except Exception as e:
            print(f"Failed to load Whisper model: {e}")
            raise
    
    return _whisper_model

def convert_audio_macos(input_path, output_path):
    """
    Uses macOS built-in 'afconvert' tool to convert audio to 16kHz Mono WAV.
    """
    try:
        # Convert to 16-bit Little Endian, 16000Hz, Mono
        subprocess.run([
            'afconvert', 
            '-f', 'WAVE', 
            '-d', 'LEI16@16000', 
            '-c', '1',
            input_path, 
            output_path
        ], check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"afconvert failed: {e}")
        return False

def transcribe_audio(audio_file) -> Tuple[str, float]:
    """Transcribe an audio file to text."""
    m4a_path = None
    wav_path = None
    
    try:
        # 1. Save Original File
        suffix = os.path.splitext(audio_file.filename)[1] if audio_file.filename else '.m4a'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            m4a_path = temp_file.name
            audio_file.save(m4a_path)
            
        # 2. Convert to WAV
        wav_path = m4a_path + ".wav"
        if not convert_audio_macos(m4a_path, wav_path):
            return "", 0.0
            
        # 3. Read WAV & Check Volume
        with wave.open(wav_path, 'rb') as w:
            frames = w.getnframes()
            buffer = w.readframes(frames)
            # Convert to float32 (standard for AI)
            audio_data = np.frombuffer(buffer, dtype=np.int16).flatten().astype(np.float32) / 32768.0
            
        # --- VOLUME CHECK (CRITICAL DEBUGGING) ---
        max_amplitude = np.max(np.abs(audio_data))
        print(f"DEBUG: Audio Amplitude (Volume): {max_amplitude:.4f}")
        
        if max_amplitude < 0.01:
            print("ERROR: Audio is SILENT. Check Emulator Microphone settings.")
            return "", 0.0
        # -----------------------------------------

        # 4. Transcribe with relaxed settings
        model = get_whisper_model()
        
        result = model.transcribe(
            audio_data, 
            fp16=False,
            language='en',
            # These settings force the model to output text even if confidence is low
            no_speech_threshold=None,
            logprob_threshold=None,
            compression_ratio_threshold=None,
            condition_on_previous_text=False
        )
        
        text = result.get("text", "").strip()
        print(f"Transcription result: '{text}'")
        
        return text, 0.8
        
    except Exception as e:
        print(f"Transcription error: {e}")
        return "", 0.0
        
    finally:
        # Cleanup
        for path in [m4a_path, wav_path]:
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                except:
                    pass

def is_whisper_available() -> bool:
    try:
        import whisper
        return True
    except ImportError:
        return False