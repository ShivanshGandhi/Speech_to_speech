from fastapi import FastAPI, HTTPException, Form
from fastapi.responses import StreamingResponse
from gtts import gTTS
import os
from datetime import datetime

app = FastAPI()

# Directory to store generated audio files
AUDIO_DIRECTORY = "./generated_audios/"
if not os.path.exists(AUDIO_DIRECTORY):
    os.makedirs(AUDIO_DIRECTORY)

# Variable to store the latest file
LATEST_FILE = None

@app.post("/text-to-speech/")
async def text_to_speech(text: str = Form(...)):
    global LATEST_FILE

    # Get current date and time for unique file naming
    current_time = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    
    # Create a filename with the current date and time
    filename = f"speech_{current_time}.mp3"
    file_path = os.path.join(AUDIO_DIRECTORY, filename)

    # Convert text to speech and save the audio file
    tts = gTTS(text)
    tts.save(file_path)

    # Update the latest file
    LATEST_FILE = filename

    return {"message": "Text converted to speech successfully", "filename": filename}

@app.get("/stream-latest-audio/")
async def stream_audio():
    global LATEST_FILE

    if LATEST_FILE is None:
        raise HTTPException(status_code=404, detail="No audio file has been generated yet.")

    file_path = os.path.join(AUDIO_DIRECTORY, LATEST_FILE)

    # Stream the latest generated audio file
    def iterfile():
        with open(file_path, mode="rb") as file:
            yield from file

    return StreamingResponse(iterfile(), media_type="audio/mpeg")

# To run the app, use: uvicorn filename:app --reload
