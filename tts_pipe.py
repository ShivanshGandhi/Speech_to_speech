from fastapi import FastAPI, File, UploadFile
from fastapi.responses import StreamingResponse
from pydub import AudioSegment
import io
import aiofiles

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow requests from the HTML page (e.g., localhost in this case)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can specify allowed origins (like "http://localhost")
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.post("/upload-audio/")
async def upload_audio(file: UploadFile = File(...)):
    # Check if the file is of type mp3 or wav
    if file.content_type not in ["audio/mpeg", "audio/wav"]:
        return {"error": "Invalid file format. Please upload MP3 or WAV files only."}

    # Read the uploaded file into memory
    async with aiofiles.open(file.filename, 'wb') as out_file:
        content = await file.read()
        await out_file.write(content)

    # Load audio using pydub
    audio_data = None
    if file.content_type == "audio/mpeg":
        audio_data = AudioSegment.from_mp3(io.BytesIO(content))
    elif file.content_type == "audio/wav":
        audio_data = AudioSegment.from_wav(io.BytesIO(content))

    # Convert audio to a format suitable for streaming
    def audio_streamer():
        buffer = io.BytesIO()
        audio_data.export(buffer, format="wav")  # Change format if needed
        buffer.seek(0)
        yield from buffer

    return StreamingResponse(audio_streamer(), media_type="audio/wav")


