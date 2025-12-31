from fastapi import FastAPI, Form
from fastapi.responses import StreamingResponse, FileResponse
from gtts import gTTS
import os
from io import BytesIO
import aiofiles

app = FastAPI()

async def iterfile(file_path: str):
    async with aiofiles.open(file_path, mode='rb') as file:
        chunk_size = 1024  # Adjust chunk size for performance
        while content := await file.read(chunk_size):
            yield content

@app.post("/text-to-speech/stream/")
async def stream_text_to_speech(text: str = Form(...)):
    # Convert text to speech
    tts = gTTS(text)
    
    # Save to a temporary audio file
    audio_file = "speech_output.mp3"
    tts.save(audio_file)

    # Stream the audio file in chunks
    return StreamingResponse(iterfile(audio_file), media_type="audio/mpeg")

@app.post("/text-to-speech/download/")
async def download_text_to_speech(text: str = Form(...)):
    # Convert text to speech
    tts = gTTS(text)
    
    # Save the audio file
    audio_file = "speech_output.mp3"
    tts.save(audio_file)

    # Return the file as a downloadable response
    return FileResponse(audio_file, media_type="audio/mpeg", filename="speech_output.mp3")
    
# Run the application with: uvicorn filename:app --reload
if __name__ == "__main__":
    import uvicorn
    # Run the FastAPI app on localhost:8000
    uvicorn.run(app, port=8003)
