from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import torch
from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor
from typing import Union
import uvicorn
import io
from pydub import AudioSegment
import numpy as np

app = FastAPI()

class WhisperASRHindi:
    def __init__(self, model_id="openai/whisper-small", device="cuda", torch_dtype=torch.float16):
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype

        # Load the model and processor
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=self.torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_id)

        # Initialize ASR pipeline
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=self.torch_dtype,
            device=0 if self.device == "cuda" else -1,
        )

    def transcribe(self, audio_input):
        return self.pipe(audio_input, generate_kwargs={"language": "En"})

# Initialize the ASR model
asr_model = WhisperASRHindi()

# Endpoint to upload audio and get transcription
def read_audio_file(file: UploadFile):
    try:
        # Read the uploaded audio file
        audio_bytes = file.file.read()

        # Use pydub to load the audio file into an AudioSegment object
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes))

        # Convert the audio into the required format (mono, 16-bit samples, sample rate 16000)
        audio = audio.set_frame_rate(16000).set_channels(1)

        # Export the audio as raw data (PCM) and convert to NumPy array
        samples = np.array(audio.get_array_of_samples()).astype(np.float32) / 32768.0  # Normalize to [-1, 1]

        return samples
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing audio file: {e}")

# Endpoint to upload audio and get transcription
@app.post("/transcribe/")
async def transcribe_audio(file: UploadFile = File(...)):
    try:
        # Read and process the audio file
        audio_data = read_audio_file(file)

        # Use the ASR model to transcribe the audio
        transcription = asr_model.transcribe(audio_data)

        # Return the transcription result
        return JSONResponse(content={"transcription": transcription['text']})
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Run the FastAPI app on localhost:8000
    uvicorn.run(app, port=8001)