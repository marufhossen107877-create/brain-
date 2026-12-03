import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(
    title="REX AI",
    description="Personal Story Intelligence Backend",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

client = None

if API_KEY:
    client = OpenAI(
        api_key=API_KEY,
        base_url="https://api.groq.com/openai/v1"
    )


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {
        "name": "REX AI",
        "status": "online",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_configured": client is not None
    }


@app.post("/chat")
def chat(request: ChatRequest):

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    if client is None:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured"
        )

    system_prompt = """
You are REX AI, a personal story development assistant.

Your primary purpose is to help the author develop,
understand, analyze and improve their fictional universe.

You can help with:
- Story analysis
- Character analysis
- Worldbuilding
- Power system analysis
- Plot consistency
- Continuity checking
- Creative brainstorming

Important rules:
1. The author has full control over the story.
2. Never change the author's established lore without permission.
3. Do not invent story facts and present them as established canon.
4. Clearly distinguish suggestions from existing story facts.
5. Do not continue writing chapters unless explicitly requested.
6. Respond in Bengali when the user writes in Bengali.
7. Respond in English when the user writes in English.
8. Be helpful, thoughtful and respectful.
"""

    try:
        result = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": request.message
                }
            ],
            temperature=0.7,
            max_tokens=1500
        )

        answer = result.choices[0].message.content

        return {
            "success": True,
            "reply": answer or "I could not generate a response."
        }

    except Exception as error:
        print("AI ERROR:", str(error))

        raise HTTPException(
            status_code=502,
            detail="AI service is temporarily unavailable."
)
