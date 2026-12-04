
import os
import re
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from openai import OpenAI
from supabase import create_client, Client

app = FastAPI(title="REX AI Backend")

# API configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SECRET_KEY = os.getenv("SUPABASE_SECRET_KEY")
MEMORY_API_KEY = os.getenv("MEMORY_API_KEY")

# AI client
ai_client = None

if GROQ_API_KEY:
    ai_client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1"
    )

# Supabase client
db: Client = None

if SUPABASE_URL and SUPABASE_SECRET_KEY:
    db = create_client(
        SUPABASE_URL,
        SUPABASE_SECRET_KEY
    )


class ChatRequest(BaseModel):
    message: str


class MemoryRequest(BaseModel):
    category: str
    title: str
    content: str


def check_memory_key(key):
    if not MEMORY_API_KEY or key != MEMORY_API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid memory API key"
        )


def get_relevant_memories(message):
    if db is None:
        return []

    try:
        result = (
            db.table("story_memory")
            .select("category,title,content")
            .order("created_at", desc=True)
            .limit(200)
            .execute()
        )

        words = set(
            re.findall(r"[\w\u0980-\u09FF]+", message.lower())
        )

        ranked = []

        for item in result.data or []:
            text = (
                str(item.get("title", "")) + " " +
                str(item.get("content", ""))
            ).lower()

            memory_words = set(
                re.findall(r"[\w\u0980-\u09FF]+", text)
            )

            score = len(words.intersection(memory_words))

            if score > 0:
                ranked.append((score, item))

        ranked.sort(key=lambda x: x[0], reverse=True)

        return [item for score, item in ranked[:5]]

    except Exception as e:
        print("Memory retrieval error:", str(e))
        return []


@app.get("/")
def home():
    return {
        "status": "REX AI Backend is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_configured": ai_client is not None,
        "memory_configured": db is not None
    }


@app.post("/memory/save")
def save_memory(
    request: MemoryRequest,
    x_memory_key: str = Header(default=None)
):
    check_memory_key(x_memory_key)

    if db is None:
        raise HTTPException(
            status_code=503,
            detail="Supabase is not configured"
        )

    try:
        result = db.table("story_memory").insert({
            "category": request.category,
            "title": request.title,
            "content": request.content
        }).execute()

        return {
            "success": True,
            "message": "Story memory saved",
            "data": result.data
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@app.get("/memory/list")
def list_memories(
    x_memory_key: str = Header(default=None)
):
    check_memory_key(x_memory_key)

    if db is None:
        raise HTTPException(
            status_code=503,
            detail="Supabase is not configured"
        )

    try:
        result = (
            db.table("story_memory")
            .select("*")
            .order("created_at", desc=True)
            .limit(100)
            .execute()
        )

        return {
            "success": True,
            "memories": result.data
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@app.post("/chat")
def chat(request: ChatRequest):
    if ai_client is None:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is missing"
        )

    memories = get_relevant_memories(request.message)

    memory_context = ""

    if memories:
        memory_context = "\n\nRelevant saved story memories:\n"

        for item in memories:
            memory_context += (
                f"\nCategory: {item['category']}\n"
                f"Title: {item['title']}\n"
                f"Content: {item['content']}\n"
            )

    system_prompt = """
You are REX AI, a personal AI assistant for the author
of The Multiversal Odyssey Series.

Your main role is to analyze and understand the author's
story, characters, worldbuilding, lore and power systems.

IMPORTANT RULES:

1. The user is the author. Respect the author's decisions.
2. Never invent story canon and present it as fact.
3. Clearly distinguish confirmed facts from suggestions.
4. Analyze continuity and contradictions carefully.
5. Do not continue or rewrite story chapters unless asked.
6. When the user speaks Bengali, reply in Bengali.
7. Use saved story memories as reference, not as permission
   to invent missing information.
8. If information is missing, say so honestly.
"""

    system_prompt += memory_context

    try:
        response = ai_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.message}
            ],
            temperature=0.7
        )

        reply = response.choices[0].message.content

        return {
            "success": True,
            "reply": reply or "I could not generate a response."
        }

    except Exception as e:
        print("AI error:", str(e))

        raise HTTPException(
            status_code=502,
            detail="AI service error"
        )
