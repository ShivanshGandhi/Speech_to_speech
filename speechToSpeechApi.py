from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse
import httpx
import aiofiles
from llama_api import LLaMA2Model, PromptInput  # Import the existing LLaMA2 model and prompt input
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

# URLs of the existing APIs
ASR_API_URL = "http://localhost:8001/transcribe/"  # ASR service URL
LLAMA_API_URL = "http://localhost:8002/generate"  # LLaMA model service URL
TTS_API_URL = "http://localhost:8003/text-to-speech/download/"  # gTTS service URL

llama2model = LLaMA2Model(api_token=None)  # Initialize without token for internal calls

@app.post("/process-audio/")
async def process_audio(file: UploadFile):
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
        # Here we use the transcription as the instruction
        prompt_input = PromptInput(instruction=transcription)

        async with httpx.AsyncClient() as client:
            llama_response = await client.post(LLAMA_API_URL, json=prompt_input.dict())

            if llama_response.status_code != 200:
                raise HTTPException(status_code=llama_response.status_code, detail="Error during LLaMA text generation")

            generated_text = llama_response.json().get("generated_text")

        if not generated_text:
            raise HTTPException(status_code=400, detail="No generated text found in response")

        # Step 3: Call the gTTS API to convert the generated text into speech
        async with httpx.AsyncClient() as client:
            tts_response = await client.post(TTS_API_URL, data={"text": generated_text})
            
            if tts_response.status_code != 200:
                raise HTTPException(status_code=tts_response.status_code, detail="Error during text-to-speech conversion")

            # Save the audio response to a file
            audio_file = "generated_speech.mp3"
            async with aiofiles.open(audio_file, 'wb') as f:
                await f.write(tts_response.content)

        # Step 4: Return the generated speech as a downloadable file
        return FileResponse(audio_file, media_type="audio/mpeg", filename="generated_speech.mp3")
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Run the FastAPI app on localhost:8000
    uvicorn.run(app, port=8000,reload=True)
