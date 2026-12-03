import json
from io import BytesIO
from unittest.mock import AsyncMock
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from predictiveguard.agent.app import app, lifespan
from predictiveguard.agent.core import (
    MAX_CONTEXT_BYTES,
    ChatRequest,
    Engineer,
    context_size,
)
from predictiveguard.agent.manual import Manual, ManualError, Passage, read_manual
from predictiveguard.agent.rag import EmbeddingError

DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PREVENTION = "Профилактика. Проверяйте наработку инструмента по журналу обслуживания."
DIAGNOSTICS = "Перегрев. Проверьте тревоги привода и нагрузку шпинделя."


@pytest.fixture(autouse=True)
def isolated_app_encoder(monkeypatch):
    def encode(self, texts, *, query=False):
        vector = [0.0, 1.0] if query else [1.0, 0.0]
        return np.tile(vector, (len(texts), 1))

    monkeypatch.setattr("predictiveguard.agent.rag.E5Encoder.encode", encode)


def pdf_bytes(text=None):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text:
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Font"),
                                NameObject("/Subtype"): NameObject("/Type1"),
                                NameObject("/BaseFont"): NameObject("/Helvetica"),
                            }
                        ),
                    }
                ),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 36 740 Td ({text}) Tj ET".encode())
        page.replace_contents(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def docx_bytes():
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.'
            'wordprocessingml.document.main+xml"/></Types>',
        )
        archive.writestr(
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="word/document.xml" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument"/></Relationships>',
        )
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body><w:p><w:r><w:t>{PREVENTION}</w:t></w:r></w:p>"
            f"<w:tbl><w:tr><w:tc><w:p><w:r><w:t>{DIAGNOSTICS}</w:t></w:r>"
            "</w:p></w:tc></w:tr></w:tbl></w:body></w:document>",
        )
    return buffer.getvalue()


def test_pdf_search_connects_russian_question_with_english_manual():
    manual = read_manual("operator.pdf", pdf_bytes("Tool life is tracked by feed time."))
    sources = manual.search("Как проверить износ инструмента?")
    assert [(item["location"], item["text"]) for item in sources] == [
        ("стр. PDF 1", "Tool life is tracked by feed time."),
    ]
    assert manual.search("Где живут пингвины?") == []


def test_docx_search_reads_paragraphs_and_tables():
    manual = read_manual("operator.docx", docx_bytes())
    assert manual.search("Профилактика")[0]["text"] == PREVENTION
    assert manual.search("Перегрев")[0]["location"] == "таблица 1"


@pytest.mark.parametrize(
    ("file", "data", "message"),
    [
        ("manual.doc", b"unsupported", "PDF или DOCX"),
        ("manual.docx", b"broken", "Не удалось прочитать"),
        ("manual.pdf", pdf_bytes(), "OCR"),
    ],
)
def test_unreadable_documents_are_reported(file, data, message):
    with pytest.raises(ManualError, match=message):
        read_manual(file, data)


@pytest.mark.parametrize(
    ("prediction", "expected_excerpt"),
    [("failure", DIAGNOSTICS), ("no_failure", PREVENTION)],
)
async def test_scoring_guides_retrieval(task, prediction, expected_excerpt):
    payload = ChatRequest(
        message="Оцени показания.",
        features=task.features,
        allow_scoring=True,
        request_id=uuid4(),
    )
    prompt_snapshots = []

    async def complete(messages):
        contents = [json.loads(item["content"]) for item in messages[1:]]
        prompt_snapshots.append(contents)
        if len(prompt_snapshots) == 1:
            return '{"tool":"score_equipment","arguments":{}}'
        return '{"answer":"Рекомендация по руководству [1]."}'

    tools = AsyncMock()
    tools.execute.return_value = {
        "task_id": str(payload.request_id),
        "status": "SUCCEEDED",
        "result": {"prediction": prediction, "failure_probability": 0.5},
    }
    engineer = Engineer(AsyncMock(complete=complete), tools)
    result = await engineer.chat(payload, read_manual("operator.docx", docx_bytes()))
    assert "manual_excerpts" not in prompt_snapshots[0][0]
    assert {item["id"]: item["text"] for item in prompt_snapshots[1][-1]["manual_excerpts"]}[
        1
    ] == expected_excerpt
    assert result["sources"][0]["text"] == expected_excerpt
    assert result["manual"]["matched"]
    assert result["evidence"][0]["result"]["status"] == "SUCCEEDED"
    tools.execute.assert_awaited_once()


@pytest.mark.parametrize(
    "decision",
    [
        {"answer": "Вымышленный источник [99]."},
        {"tool": "score_equipment", "arguments": {}},
    ],
)
async def test_invalid_grounded_answer_does_not_run_tools_or_return_fake_references(decision):
    payload = ChatRequest(message="Что сказано про перегрев?", request_id=uuid4())
    tools = AsyncMock()
    gateway = AsyncMock(complete=AsyncMock(return_value=json.dumps(decision)))
    response = await Engineer(gateway, tools).chat(
        payload, read_manual("operator.docx", docx_bytes())
    )
    assert "Вымышленный" not in response["answer"]
    assert response["sources"][0]["location"] == "таблица 1"
    tools.execute.assert_not_awaited()


async def test_document_route_and_plain_chat():
    async with lifespan(app):
        gateway = AsyncMock()
        gateway.complete.side_effect = [
            '{"answer":"Общий ответ."}',
            '{"answer":"Сверьте тревоги [1]."}',
        ]
        app.state.engineer.gateway = gateway
        payload = ChatRequest(message="Что проверить при перегреве?", request_id=uuid4())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            plain = await client.post("/api/chat", json=payload.model_dump(mode="json"))
            documented = await client.post(
                "/api/chat/document",
                data={"payload": payload.model_dump_json()},
                files={"document": ("operator.docx", docx_bytes(), DOCX_TYPE)},
            )
            broken = await client.post(
                "/api/chat/document",
                data={"payload": payload.model_dump_json()},
                files={"document": ("operator.docx", b"broken", DOCX_TYPE)},
            )

    assert plain.status_code == 200 and plain.json()["answer"] == "Общий ответ."
    assert documented.status_code == 200, documented.text
    assert documented.json()["sources"][0]["text"] == DIAGNOSTICS
    assert broken.status_code == 422
    assert gateway.complete.await_count == 2


def test_encrypted_pdf_requires_an_unlocked_copy():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("test-password")
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(ManualError, match="пароль"):
        read_manual("protected.pdf", buffer.getvalue())


async def test_document_upload_rejects_invalid_requests_before_chat(monkeypatch):
    monkeypatch.setattr("predictiveguard.agent.app.MAX_UPLOAD_BYTES", 1024)
    payload = ChatRequest(message="Что проверить?", request_id=uuid4())
    data = {"payload": payload.model_dump_json()}
    async with lifespan(app):
        chat = AsyncMock()
        app.state.engineer.chat = chat
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            invalid_type = await client.post("/api/chat/document", json={})
            assert invalid_type.status_code == 415

            missing_part = await client.post(
                "/api/chat/document",
                files={"document": ("manual.pdf", b"test", "application/pdf")},
            )
            assert missing_part.status_code == 422

            invalid_payload = await client.post(
                "/api/chat/document",
                data={"payload": "{"},
                files={"document": ("manual.pdf", b"test", "application/pdf")},
            )
            assert invalid_payload.status_code == 422

            for size in (1025, 70 * 1024):
                oversized = await client.post(
                    "/api/chat/document",
                    data=data,
                    files={"document": ("manual.pdf", b"x" * size, "application/pdf")},
                )
                assert oversized.status_code == 413

    chat.assert_not_awaited()


@pytest.mark.parametrize(
    ("action", "tool"),
    [("score", "score_equipment"), ("lookup", "get_task")],
)
async def test_explicit_form_action_precedes_language_model(task, action, tool):
    payload = ChatRequest(
        message="Что мне проверить?",
        request_id=uuid4(),
        task_id=uuid4() if action == "lookup" else None,
        allow_scoring=action == "score",
        features=task.features,
        action=action,
    )
    tools = AsyncMock()
    tools.execute.return_value = {
        "task_id": str(payload.task_id or payload.request_id),
        "status": "SUCCEEDED",
        "result": {"prediction": "failure"},
    }

    async def complete(messages):
        tools.execute.assert_awaited_once()
        assert tools.execute.call_args.args[0] == tool
        summary = json.loads(messages[-2]["content"])["tool_result"]
        assert summary == {"status": "SUCCEEDED", "prediction": "failure"}
        return '{"answer":"Проверьте журнал тревог [1]."}'

    result = await Engineer(AsyncMock(complete=complete), tools).chat(
        payload, read_manual("operator.docx", docx_bytes())
    )
    assert result["llm_calls"] == 1
    assert result["evidence"][0]["tool"] == tool
    assert result["sources"][0]["text"] == DIAGNOSTICS


async def test_document_mode_uses_previous_question_for_follow_up_and_never_scores():
    manual = read_manual("operator.docx", docx_bytes())
    payload = ChatRequest(
        message="А как часто?",
        action="document",
        allow_scoring=True,
        request_id=uuid4(),
        history=[{"question": "О чём говорится при перегреве?", "answer": "О тревогах [1]."}],
    )

    async def complete(messages):
        assert "manual_excerpts" in messages[-1]["content"]
        assert DIAGNOSTICS in json.loads(messages[-1]["content"])["manual_excerpts"][0]["text"]
        assert "allow_scoring" not in json.loads(messages[1]["content"])
        assert "О тревогах" in json.loads(messages[1]["content"])["history"][0]["answer"]
        return '{"answer":"Периодичность не указана [1]."}'

    tools = AsyncMock()
    result = await Engineer(AsyncMock(complete=complete), tools).chat(payload, manual)
    assert result["sources"][0]["location"] == "таблица 1"
    tools.execute.assert_not_awaited()


async def test_document_mode_does_not_invent_an_answer_without_matches():
    manual = read_manual("operator.docx", docx_bytes())
    payload = ChatRequest(message="Где живут пингвины?", action="document", request_id=uuid4())
    gateway = AsyncMock()
    result = await Engineer(gateway, AsyncMock()).chat(payload, manual)
    assert result["llm_calls"] == 0
    assert result["sources"] == []
    assert "не нашлось" in result["answer"]
    gateway.complete.assert_not_awaited()


async def test_long_history_leaves_room_for_retrieved_excerpt():
    manual = Manual("operator.pdf", (Passage("стр. PDF 1", "перегрев " * 65),))
    payload = ChatRequest(
        message="перегрев " * 110,
        action="document",
        request_id=uuid4(),
        history=[{"question": str(index) + "в" * 239, "answer": "а" * 360} for index in range(3)],
    )

    async def complete(messages):
        assert context_size(messages) <= MAX_CONTEXT_BYTES
        assert json.loads(messages[1]["content"])["history"][-1] == payload.history[-1].model_dump()
        assert len(json.loads(messages[1]["content"])["history"]) < len(payload.history)
        excerpt = json.loads(messages[-1]["content"])["manual_excerpts"][0]
        assert excerpt["text"] == manual.passages[0].text
        return '{"answer":"Сведения о перегреве [1]."}'

    result = await Engineer(AsyncMock(complete=complete), AsyncMock()).chat(payload, manual)
    assert result["sources"][0]["location"] == "стр. PDF 1"
    assert result["llm_calls"] == 1


async def test_retrieval_error_preserves_successful_score_in_http_response(task, monkeypatch):
    from unittest.mock import Mock

    task_id, document_id = uuid4(), uuid4()
    prediction = {"prediction": "failure", "failure_probability": 0.8}
    manual = Mock(filename="operator.pdf")
    manual.search.side_effect = EmbeddingError("ONNX unavailable")
    async with lifespan(app):
        app.state.documents[document_id] = (None, manual)
        execute = AsyncMock(
            return_value={
                "status": "SUCCEEDED",
                "task_id": str(task_id),
                "result": prediction,
            }
        )
        monkeypatch.setattr(app.state.engineer.tools, "execute", execute)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/chat",
                json={
                    "action": "score",
                    "message": "Дай рекомендации.",
                    "features": task.features.model_dump(),
                    "allow_scoring": True,
                    "request_id": str(task_id),
                    "document_id": str(document_id),
                },
            )
    assert response.status_code == 200
    result = response.json()
    assert result["evidence"][0]["result"]["result"] == prediction
    assert result["manual"]["searched"] is False
    assert result["retryable"] is True
    assert "Оценка готова" in result["answer"]
    assert result["llm_calls"] == 0
    execute.assert_awaited_once()


async def test_document_upload_reuses_parsed_manual_and_requires_a_file(monkeypatch):
    parsed = read_manual("operator.docx", docx_bytes())
    from unittest.mock import Mock

    parser = Mock(return_value=parsed)
    monkeypatch.setattr("predictiveguard.agent.app.read_manual", parser)
    async with lifespan(app):
        app.state.engineer.gateway = AsyncMock(
            complete=AsyncMock(return_value='{"not_found":true}')
        )
        payload = ChatRequest(
            message="Какой допуск при перегреве?", action="document", request_id=uuid4()
        )
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            assert (
                await client.post("/api/chat", json=payload.model_dump(mode="json"))
            ).status_code == 422
            for _ in range(2):
                response = await client.post(
                    "/api/chat/document",
                    data={"payload": payload.model_dump_json()},
                    files={"document": ("operator.docx", docx_bytes(), DOCX_TYPE)},
                )
                assert response.status_code == 200
                assert "не нашлось ответа" in response.json()["answer"]
                assert response.json()["sources"][0]["location"] == "таблица 1"
    parser.assert_called_once()


@pytest.mark.parametrize(
    ("question", "location"),
    [
        ("как чинить поломку вращающейся головки", "стр. PDF 58"),
        ("какие детали есть в инструменте", "стр. PDF 196"),
    ],
)
def test_manual_search_understands_colloquial_equipment_parts(question, location):
    manual = Manual(
        "operator.pdf",
        (
            Passage(
                "стр. PDF 193",
                "Tool life, feed time and total time are displayed in the tool table.",
            ),
            Passage("стр. PDF 58", "Spindle Assembly. Vertical Mill. Spindle Head Assembly."),
            Passage("стр. PDF 196", "Tool Holder Assembly: [1] Pull Stud, [2] Tool (Endmill)."),
        ),
    )
    assert manual.search(question)[0]["location"] == location


@pytest.mark.parametrize(
    "raw",
    [
        "Для крепления держателя применяется штревель [1].",
        "отклик",
        '```json {"answer":"Для крепления держателя применяется штревель.","sources":[1]}```',
    ],
)
async def test_document_accepts_referenced_outputs_or_explains_missing_grounding(raw):
    manual = Manual(
        "operator.pdf",
        (Passage("стр. PDF 196", "Tool Holder Assembly [1] Pull Stud."),),
    )
    payload = ChatRequest(
        message="Из чего состоит держатель инструмента?",
        action="document",
        request_id=uuid4(),
    )

    async def complete(messages):
        excerpt = next(
            json.loads(msg["content"])["manual_excerpts"][0]["text"]
            for msg in messages
            if '"manual_excerpts":' in msg["content"]
        )
        assert "(№ 1)" in excerpt
        return raw

    result = await Engineer(AsyncMock(complete=complete), AsyncMock()).chat(payload, manual)
    assert not result.get("retryable")
    assert result["sources"][0]["location"] == "стр. PDF 196"
    if raw == "отклик":
        assert result["llm_calls"] == 2
        assert "не удалось подтвердить" in result["answer"]
    else:
        assert result["llm_calls"] == 1
        assert "[1]" in result["answer"]
