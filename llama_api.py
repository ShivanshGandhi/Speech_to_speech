from fastapi import FastAPI, Request
from pydantic import BaseModel
from replicate.client import Client
import os
import os
import replicate
import re
import emoji
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()



DEFAULT_SYSTEM_PROMPT = "This is a default system prompt."  # Placeholder for your system prompt

class LLaMA2Model:
    def __init__(self, api_token=None):
        # Initialize the Replicate Client with the API Token
        self.api_token = api_token or os.getenv("REPLICATE_API_TOKEN")
        self.client = replicate.Client(api_token=self.api_token)

        # Set default parameters for the model
        self.model_version = "meta/llama-2-7b-chat"  # Replace with correct model version for Replicate if needed
        self.default_top_k = 128
        self.default_temperature = 0.95
        self.default_max_new_tokens = 128
        self.default_min_new_tokens = -1

    def get_prompt(self, instruction, new_system_prompt=DEFAULT_SYSTEM_PROMPT):
    # Format the system prompt and instruction into the desired format
        SYSTEM_PROMPT = f"<<SYS>>\n{new_system_prompt}\n<</SYS>>"
        prompt_template = f"<s>[INST]{SYSTEM_PROMPT}\n\n{instruction}[/INST]"
        return prompt_template

    def cut_off_text(self, text, prompt):
        cutoff_phrase = prompt
        index = text.find(cutoff_phrase)
        if index != -1:
            return text[:index]
        else:
            return text
    def clean_response(self,response):
        if len(response) > 1:
            # Extract the response part

            # Remove expressions enclosed in asterisks (**)
            response = re.sub(r'\*.*?\*', '', response)

            # Remove emojis using a regex pattern that matches Unicode emoji characters
            response = emoji.replace_emoji(response, replace='')

            # Remove backslashes before apostrophes (e.g., \')
            response = response.replace(r"\'", "'")

            # Remove any new line characters (\n)
            response = response.replace('\n', ' ')

            # Remove extra spaces caused by removed content
            response = ' '.join(response.split())

            return response
        else:
            return "No response found."
    

    def run(self, prompt, top_k=None, temperature=None, max_new_tokens=None, min_new_tokens=None):
        # Set default parameters if not provided
        top_k = top_k or self.default_top_k
        temperature = temperature or self.default_temperature
        max_new_tokens = max_new_tokens or self.default_max_new_tokens
        min_new_tokens = min_new_tokens or self.default_min_new_tokens

        # Input data for the LLaMA 2 model
        input_data = {
            "top_k": top_k,
            "prompt": prompt,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "min_new_tokens": min_new_tokens
        }

        try:
            output_text = ""
            # Run the model on Replicate, gathering response events
            for event in self.client.run(self.model_version, input=input_data):
                output_text += event  # Concatenate the events into a full response
            return output_text
        except Exception as e:
            return f"An error occurred: {e}"


# Instantiate the model once during app initialization
llama2_model = LLaMA2Model()  

# Define the input model for the API
class PromptInput(BaseModel):
    instruction: str
    system_prompt: str = '''impersonate an Indian person ,chatting with the user, respond in a casual and friendly tone as if you're having a real conversation. Keep responses short and conversational. Keep the tone light and responsive, but do not use expressions enclosed in asterisks (**) or emojis. Keep the conversation straightforward without emojis or overly expressive symbols. Complete the text within maximum of 30 words'''  # Optional system prompt

@app.post("/generate")
async def generate_text(prompt_input: PromptInput):
    # Extract the instruction and system prompt from the request body
    instruction = prompt_input.instruction
    system_prompt = prompt_input.system_prompt

    # Use the LLaMA2Model's get_prompt function to create the prompt
    llama2_model = LLaMA2Model()  # Assuming the model is already initialized
    final_prompt = llama2_model.get_prompt(instruction, system_prompt)

    # Generate the text using LLaMA2 model
    generated_text = llama2_model.run(final_prompt)
    generated_text = llama2_model.clean_response(generated_text)
    # Return the generated text as JSON
    return {"generated_text": generated_text}

if __name__ == "__main__":
    import uvicorn
    # Run the FastAPI app on localhost:8000
    uvicorn.run(app, port=8002)
