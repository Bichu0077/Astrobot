# app/main.py
from collections import OrderedDict
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.llm_engine import init_chain, ask_with_history

app = FastAPI(
    title="Astrobot Chatbot",
    docs_url="/docs",
    openapi_url="/openapi.json"
)
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


# Conversations are kept in memory, one per browser session, and are lost on
# restart. Move them to Redis to run more than one server process.
MAX_SESSIONS = 1000
MAX_TURNS = 6
sessions: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()


def get_history(session_id: str) -> list[tuple[str, str]]:
    history = sessions.setdefault(session_id, [])
    sessions.move_to_end(session_id)
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return history

@app.on_event("startup")
def init():
    try:
        init_chain()
    except Exception as exc:
        print(f"Warning: Groq model initialization failed at startup: {exc}")

@app.get("/", response_class=HTMLResponse)
def chat_ui(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(req: ChatRequest, request: Request, response: Response):
    session_id = request.cookies.get("session_id")
    if not session_id:
        session_id = uuid4().hex
        response.set_cookie("session_id", session_id, httponly=True, samesite="lax")

    history = get_history(session_id)
    answer = ask_with_history(req.message, history)
    history.append((req.message, answer))
    del history[:-MAX_TURNS]
    return {"response": answer}

if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
