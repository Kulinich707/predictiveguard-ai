from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from predictiveguard.agent.app import app, lifespan
from predictiveguard.agent.manual import Manual, Passage
from predictiveguard.agent.rag import IndexedManual

MANUAL = Manual(
    "manual.pdf",
    (
        Passage("стр. PDF 1", "A refractometer verifies coolant concentration."),
        Passage("стр. PDF 2", "The monthly inspection includes cleaning air vents."),
        Passage("стр. PDF 3", "Alarm AL123 identifies a blocked lubrication line."),
    ),
)
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_semantic_search_retrieves_a_paraphrase_without_matching_words():
    encoder = Mock()
    encoder.encode.return_value = np.eye(3, dtype=np.float32)
    indexed = IndexedManual(MANUAL, encoder)
    question = "Чем определяют долю добавки в растворе?"
    assert not MANUAL.keyword_scores(question)

    encoder.encode.return_value = np.array([[1, 0, 0]], dtype=np.float32)
    assert indexed.search(question)[0]["location"] == "стр. PDF 1"
    encoder.encode.assert_called_with([question], query=True)

    encoder.encode.return_value = np.array([[0, 0, 0]], dtype=np.float32)
    assert indexed.search("Где зимуют птицы?") == []
    assert indexed.search("AL123")[0]["location"] == "стр. PDF 3"


@pytest.mark.parametrize(
    ("previous_question", "question"),
    [
        ("Как проверить концентрацию?", "А чем это проверять?"),
        ("Что сказано о тяговых стержнях?", "А в какую сторону вставляют оправку?"),
    ],
)
def test_semantic_follow_up_uses_the_previous_question(previous_question, question):
    encoder = Mock()
    encoder.encode.side_effect = [np.eye(3), np.array([[1, 0, 0], [1, 0, 0]])]
    indexed = IndexedManual(MANUAL, encoder)
    assert indexed.search(question, previous_question=previous_question)
    encoder.encode.assert_called_with(
        [f"{previous_question}\n{question}", previous_question], query=True
    )


async def test_upload_once_reuses_index_and_questions_use_only_selected_document(monkeypatch):
    encoder = Mock()
    encoder.encode.return_value = np.array([[1, 0, 0]], dtype=np.float32)
    first = IndexedManual(Manual("first.pdf", MANUAL.passages[:1]), encoder)
    second = IndexedManual(Manual("second.pdf", MANUAL.passages[1:2]), encoder)
    build = Mock(side_effect=[first, second])
    monkeypatch.setattr("predictiveguard.agent.app.build_index", build)
    monkeypatch.setattr("predictiveguard.agent.app.MAX_INDEXED_MANUALS", 1)

    async with lifespan(app):
        app.state.engineer.gateway.complete = AsyncMock(return_value='{"answer":"См. раздел [1]."}')
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:

            async def upload(content):
                response = await client.post(
                    "/api/manuals",
                    files={"document": ("example.pdf", content, "application/pdf")},
                )
                assert response.status_code == 200
                return response.json()["document_id"]

            async def ask(document_id):
                return await client.post(
                    "/api/chat",
                    json={
                        "action": "document",
                        "message": "Что рекомендует руководство?",
                        "request_id": str(uuid4()),
                        "document_id": document_id,
                    },
                )

            first_id = await upload(b"one")
            assert await upload(b"one") == first_id
            assert build.call_count == 1
            for _ in range(2):
                response = await ask(first_id)
                assert response.json()["sources"][0]["filename"] == "first.pdf"
            assert build.call_count == 1
            second_id = await upload(b"two")
            assert second_id != first_id
            assert (await ask(first_id)).status_code == 404
            assert (await ask(second_id)).json()["sources"][0]["filename"] == "second.pdf"
            assert build.call_count == 2


def test_e5_encoder_pools_and_normalizes_batched_outputs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from predictiveguard.agent.rag import E5Encoder

    token = SimpleNamespace(ids=[4, 1], attention_mask=[1, 0], type_ids=[0, 0])
    tokenizer = Mock()
    tokenizer.token_to_id.return_value = 1
    tokenizer.encode_batch.side_effect = lambda batch: [token] * len(batch)
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name=name) for name in ("input_ids", "attention_mask", "token_type_ids")
    ]

    def run(outputs, inputs):
        assert outputs == ["last_hidden_state"]
        assert inputs["token_type_ids"].dtype == np.int64
        hidden = np.array([[3, 4], [1000, 1000]], dtype=np.float32)
        return [np.tile(hidden, (len(inputs["input_ids"]), 1, 1))]

    session.run.side_effect = run
    create_session = Mock(return_value=session)
    monkeypatch.setattr(
        "tokenizers.Tokenizer", SimpleNamespace(from_file=Mock(return_value=tokenizer))
    )
    monkeypatch.setattr("onnxruntime.InferenceSession", create_session)
    encoder = E5Encoder(tmp_path, 2)

    np.testing.assert_allclose(encoder.encode(["a", "b"]), [[0.6, 0.8], [0.6, 0.8]])
    tokenizer.encode_batch.assert_called_with(["passage: a", "passage: b"])
    np.testing.assert_allclose(encoder.encode(["с"], query=True), [[0.6, 0.8]])
    tokenizer.encode_batch.assert_called_with(["query: с"])
    create_session.assert_called_once()
