from fastapi import FastAPI, Request
import httpx
import os
from dotenv import load_dotenv

load_dotenv()  # Load API key from .env

app = FastAPI()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

@app.post("/ask-ai")
async def ask_ai(request: Request):
    data = await request.json()
    messages = data.get("messages", [])

    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini",
                "messages": messages,
            },
        )

    return response.json()
