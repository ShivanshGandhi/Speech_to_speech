from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
import httpx
import aiofiles
from llama_api import LLaMA2Model, PromptInput  # Import the existing LLaMA2 model and prompt input
from gtts import gTTS  # Import Google Text-to-Speech library
import os
from datetime import datetime
app = FastAPI()

# URLs of the existing APIs
ASR_API_URL = "http://localhost:8001/transcribe/"  # ASR service URL
LLAMA_API_URL = "http://localhost:8002/generate"  # LLaMA model service URL
OPENVOICE_API_URL = "http://localhost:8003/generate-audio/"  # OpenVoice API POST endpoint

# Directory to store generated audio files
AUDIO_DIRECTORY = "./generated_audios/"
if not os.path.exists(AUDIO_DIRECTORY):
    os.makedirs(AUDIO_DIRECTORY)

# To store the latest file name for streaming
latest_audio_file = None

@app.post("/process-audio/")
async def process_audio(
    file: UploadFile,
    reference_audio: UploadFile,
):
    global latest_audio_file

    try:
        # Step 1: Call the ASR API to transcribe the audio
        async with httpx.AsyncClient() as client:
            files = {'file': (file.filename, await file.read(), file.content_type)}
            asr_response = await client.post(ASR_API_URL, files=files)

            if asr_response.status_code != 200:
                raise HTTPException(status_code=asr_response.status_code, detail="Error during transcription")

            transcription = asr_response.json().get("transcription")
        
        if not transcription:
            raise HTTPException(status_code=400, detail="No transcription found in response")

        # Step 2: Call the LLaMA model API to generate text from the transcription
        prompt_input = PromptInput(instruction=transcription)

        async with httpx.AsyncClient() as client:
            llama_response = await client.post(LLAMA_API_URL, json=prompt_input.dict())

            if llama_response.status_code != 200:
                raise HTTPException(status_code=llama_response.status_code, detail="Error during LLaMA text generation")

            generated_text = llama_response.json().get("generated_text")

        if not generated_text:
            raise HTTPException(status_code=400, detail="No generated text found in response")

        # Step 4: Call OpenVoice API's POST method to generate the modified audio
        async with httpx.AsyncClient(follow_redirects=True) as client:  # Enable follow_redirects
            files = {
                "input_text": (None, generated_text),
                "reference_speaker": (reference_audio.filename, await reference_audio.read(), reference_audio.content_type),
            }
            openvoice_response = await client.post(OPENVOICE_API_URL, files=files)

            if openvoice_response.status_code != 200:
                raise HTTPException(
                    status_code=openvoice_response.status_code,
                    detail=f"Error during OpenVoice audio conversion: {openvoice_response.text}"
                )


            # Save the OpenVoice converted audio
            current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            converted_audio_file = f"{AUDIO_DIRECTORY}/speech_{current_time}_converted.mp3"

            async with aiofiles.open(converted_audio_file, mode="wb") as f:
                await f.write(openvoice_response.content)

        # Store the latest file for GET requests
        latest_audio_file = converted_audio_file

        # Return the converted audio as FileResponse
        return FileResponse(
            path=converted_audio_file,
            media_type="audio/mpeg",
            filename=f"speech_{current_time}_converted.mp3"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/get-latest-audio/")
async def get_latest_audio():
    global latest_audio_file

    if not latest_audio_file or not os.path.exists(latest_audio_file):
        raise HTTPException(status_code=404, detail="No audio file available")

    # Stream the latest generated audio file
    def iterfile():
        with open(latest_audio_file, mode="rb") as file:
            yield from file

    return StreamingResponse(iterfile(), media_type="audio/mpeg")
