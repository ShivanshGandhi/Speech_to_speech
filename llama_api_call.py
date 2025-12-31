from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# URL of the LLaMA model API
LLAMA_API_URL = "http://localhost:8002/generate"  # Ensure this is the correct URL

# Get the token (either from environment variable or define directly)
LLAMA_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")

# Define the input model for the API
class PromptInput(BaseModel):
    prompt: str

@app.post("/generate-text/")
async def generate_text(prompt_input: PromptInput):
    prompt = prompt_input.prompt
    logger.info(f"Received prompt: {prompt}")
    
    try:
        # Step 1: Call the LLaMA model API to generate text
        headers = {
            "Authorization": f"Token {LLAMA_API_TOKEN}"  # Add token to the request header
        }

        async with httpx.AsyncClient() as client:
            llama_response = await client.post(LLAMA_API_URL, json={"prompt": prompt}, headers=headers)

            # Log the response status
            logger.info(f"LLaMA API response status: {llama_response.status_code}")

            if llama_response.status_code != 200:
                logger.error(f"LLaMA API returned an error: {llama_response.status_code}")
                raise HTTPException(status_code=llama_response.status_code, detail="Error during text generation")

            # Get the generated text from the response
            generated_text = llama_response.json().get("generated_text")
            logger.info(f"Generated text: {generated_text}")

        if not generated_text:
            logger.error("No generated text found in LLaMA response")
            raise HTTPException(status_code=400, detail="No generated text found in response")

        # Step 2: Return the generated text as JSON
        return {"generated_text": generated_text}
    
    except Exception as e:
        logger.error(f"Internal Server Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    # Run the FastAPI app with reload enabled
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
