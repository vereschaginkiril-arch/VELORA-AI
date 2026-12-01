import os, re, json, httpx
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="VELORA AI", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

API_KEY = os.getenv("AI_API_KEY", "").strip()
BASE_URL = os.getenv("AI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
CHAT_MODEL = os.getenv("AI_CHAT_MODEL", "gpt-4.1-mini")
IMAGE_MODEL = os.getenv("AI_IMAGE_MODEL", "gpt-image-1")
TIMEOUT = float(os.getenv("AI_TIMEOUT", "120"))

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    history: list[dict] = Field(default_factory=list)

class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    size: str = "1024x1024"

class CodeRequest(BaseModel):
    task: str = Field(min_length=1, max_length=20000)
    language: str = "JavaScript"
    context: Optional[str] = ""

class GameRequest(BaseModel):
    idea: str = Field(min_length=1, max_length=10000)

def require_key():
    if not API_KEY:
        raise HTTPException(503, "AI ще не налаштований. Додай AI_API_KEY у змінні середовища Render.")

async def chat_completion(messages, model=None, temperature=0.7):
    require_key()
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": model or CHAT_MODEL, "messages": messages, "temperature": temperature}
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            response = await client.post(f"{BASE_URL}/chat/completions", headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:1200]
            raise HTTPException(502, f"AI-провайдер повернув помилку: {detail}")
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise HTTPException(502, f"Не вдалося отримати відповідь AI: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def home():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

@app.get("/health")
async def health():
    return {"status": "ok", "service": "VELORA AI"}

@app.get("/api/status")
async def status():
    return {"configured": bool(API_KEY), "chat_model": CHAT_MODEL, "image_model": IMAGE_MODEL}

@app.post("/api/chat")
async def chat(req: ChatRequest):
    history = []
    for item in req.history[-16:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            history.append({"role": role, "content": content[:12000]})
    messages = [
        {"role": "system", "content": "Ти VELORA AI — корисний, точний AI-помічник. Відповідай мовою користувача. Для коду давай повні робочі приклади, пояснюй важливі рішення та не вигадуй результати виконання."},
        *history,
        {"role": "user", "content": req.message}
    ]
    return {"reply": await chat_completion(messages)}

@app.post("/api/code")
async def code(req: CodeRequest):
    prompt = (
        f"Ти досвідчений програміст. Мова/технологія: {req.language}.\n"
        f"Завдання: {req.task}\n"
        f"Контекст або наявний код:\n{req.context or '(не надано)'}\n\n"
        "Поверни готове рішення. Якщо це великий проєкт, спочатку коротко поясни структуру, "
        "потім надай код із назвами файлів. Не стверджуй, що код протестовано, якщо ти його не запускав."
    )
    reply = await chat_completion([
        {"role": "system", "content": "Ти VELORA Code — уважний senior software engineer."},
        {"role": "user", "content": prompt}
    ], temperature=0.25)
    return {"reply": reply}

@app.post("/api/game")
async def game(req: GameRequest):
    prompt = (
        "Створи самодостатню браузерну гру в одному HTML-файлі з HTML/CSS/JavaScript. "
        "Вона має реально запускатися, мати зрозуміле керування, стан перемоги/поразки та привабливий інтерфейс. "
        "Поверни лише повний HTML у блоці ```html ... ``` без зовнішніх залежностей. "
        f"Ідея гри: {req.idea}"
    )
    reply = await chat_completion([
        {"role": "system", "content": "Ти VELORA Game Studio — розробник браузерних ігор."},
        {"role": "user", "content": prompt}
    ], temperature=0.45)
    match = re.search(r"```(?:html)?\s*(.*?)```", reply, re.S | re.I)
    html = match.group(1).strip() if match else reply.strip()
    return {"html": html}

@app.post("/api/image")
async def image(req: ImageRequest):
    require_key()
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": IMAGE_MODEL, "prompt": req.prompt, "size": req.size}
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            response = await client.post(f"{BASE_URL}/images/generations", headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            item = data["data"][0]
            return {"url": item.get("url"), "b64_json": item.get("b64_json")}
        except httpx.HTTPStatusError as e:
            raise HTTPException(502, f"Помилка генерації зображення: {e.response.text[:1200]}")
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise HTTPException(502, f"Не вдалося згенерувати зображення: {str(e)}")
