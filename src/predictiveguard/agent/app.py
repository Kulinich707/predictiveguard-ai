import asyncio
import logging
from collections import OrderedDict
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import aiohttp
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import ValidationError
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from predictiveguard.agent.core import (
    AgentError,
    AgentSettings,
    ChatRequest,
    Engineer,
    Gateway,
    Tools,
)
from predictiveguard.agent.manual import MAX_UPLOAD_BYTES, ManualError, read_manual
from predictiveguard.agent.rag import E5Encoder, EmbeddingError, IndexedManual

logger = logging.getLogger(__name__)
MAX_INDEXED_MANUALS = 4


@asynccontextmanager
async def lifespan(app):
    config = AgentSettings()
    app.state.upload_lock = asyncio.Lock()
    app.state.documents = OrderedDict()
    app.state.encoder = E5Encoder(config.agent_embedding_model_dir, config.agent_embedding_threads)
    async with aiohttp.ClientSession() as session:
        app.state.engineer = Engineer(Gateway(config, session), Tools(config, session))
        yield


app = FastAPI(title="PredictiveGuard · инженер оборудования", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


@app.get("/healthz")
async def health():
    return {"status": "ok"}


async def run_chat(payload, *, manual=None):
    try:
        result = await app.state.engineer.chat(payload, manual=manual)
    except AgentError as exc:
        raise HTTPException(503, str(exc)) from None
    except EmbeddingError:
        logger.exception("Document retrieval failed")
        raise HTTPException(503, "Поиск по документу временно недоступен.") from None
    logger.info(
        "Engineer completed request %s: %s tools, %s LLM calls",
        payload.request_id,
        len(result["evidence"]),
        result["llm_calls"],
    )
    return result


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    entry = None
    if payload.document_id is not None:
        entry = app.state.documents.get(payload.document_id)
        if entry is None:
            raise HTTPException(404, "Руководство нужно загрузить заново.")
        app.state.documents.move_to_end(payload.document_id)
    if payload.action == "document" and entry is None:
        raise HTTPException(422, "Прикрепите руководство в PDF или DOCX.")
    return await run_chat(payload, manual=entry[1] if entry else None)


async def bounded_upload(request):
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES + 64 * 1024:
            raise HTTPException(413, "Файл превышает 24 МБ.")
        yield chunk


@asynccontextmanager
async def document_form(request: Request):
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "multipart/form-data":
        raise HTTPException(415, "Прикрепите документ в формате PDF или DOCX.")
    if app.state.upload_lock.locked():
        raise HTTPException(503, "Дождитесь окончания обработки предыдущего документа.")

    async with app.state.upload_lock:
        try:
            form = await MultiPartParser(
                request.headers,
                bounded_upload(request),
                max_files=1,
                max_fields=1,
                max_part_size=32 * 1024,
            ).parse()
        except (MultiPartException, MultipartParseError, ClientDisconnect):
            raise HTTPException(400, "Не удалось принять файл. Выберите один документ.") from None
        try:
            yield form
        finally:
            await form.close()


def build_index(filename, data, encoder):
    return IndexedManual(read_manual(filename, data), encoder)


async def index_document(file):
    if not isinstance(file, UploadFile) or not file.filename:
        raise HTTPException(422, "Прикрепите руководство в PDF или DOCX.")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Файл превышает 24 МБ.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Файл превышает 24 МБ.")

    key = (file.filename, sha256(data).digest())
    documents = app.state.documents
    for document_id, (cached_key, manual) in documents.items():
        if cached_key == key:
            documents.move_to_end(document_id)
            return document_id, manual
    try:
        manual = await asyncio.to_thread(build_index, file.filename, data, app.state.encoder)
    except ManualError as exc:
        raise HTTPException(422, str(exc)) from None
    except EmbeddingError:
        logger.exception("Document indexing failed")
        raise HTTPException(
            503, "Не удалось подготовить документ к поиску. Повторите загрузку."
        ) from None

    document_id = uuid4()
    documents[document_id] = (key, manual)
    if len(documents) > MAX_INDEXED_MANUALS:
        documents.popitem(last=False)
    return document_id, manual


@app.post("/api/manuals")
async def upload_manual(request: Request):
    async with document_form(request) as form:
        document_id, manual = await index_document(form.get("document"))
    return {"document_id": document_id, "filename": manual.filename}


@app.post("/api/chat/document")
async def chat_with_document(request: Request):
    async with document_form(request) as form:
        file = form.get("document")
        raw_payload = form.get("payload")
        if not isinstance(file, UploadFile) or not isinstance(raw_payload, str):
            raise HTTPException(422, "Передайте документ и данные запроса.")
        try:
            payload = ChatRequest.model_validate_json(raw_payload)
        except ValidationError:
            raise HTTPException(
                422, "Проверьте вопрос, показания датчиков и номер задачи."
            ) from None
        _, manual = await index_document(file)
    return await run_chat(payload, manual=manual)
