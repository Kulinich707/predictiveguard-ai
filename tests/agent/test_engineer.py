import asyncio
import json
from unittest.mock import AsyncMock
from uuid import uuid4

import aiohttp
import pytest
from aiohttp import web
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from predictiveguard.agent.app import app
from predictiveguard.agent.core import (
    GUIDE,
    AgentError,
    AgentSettings,
    ChatRequest,
    Engineer,
    Gateway,
    TemporaryGatewayError,
    Tools,
)


def request(**kwargs):
    return ChatRequest(message="Оцени риск и предложи проверки", request_id=uuid4(), **kwargs)


def gateway(*decisions):
    return AsyncMock(complete=AsyncMock(side_effect=[json.dumps(d) for d in decisions]))


async def test_model_selects_tools_and_receives_actual_result(task):
    llm = gateway(
        {"tool": "score_equipment", "arguments": {}},
        {"tool": "maintenance_guide", "arguments": {}},
        {"answer": "Нужна проверка инструмента; это гипотеза."},
    )
    tools = AsyncMock()
    tools.execute.side_effect = [
        {"status": "SUCCEEDED", "result": {"failure_probability": 0.8}},
        GUIDE,
    ]
    result = await Engineer(llm, tools).chat(request(features=task.features, allow_scoring=True))
    assert result["llm_calls"] == 3
    assert result["evidence"][0]["result"]["result"]["failure_probability"] == 0.8
    assert "tool_result" in llm.complete.call_args.args[0][3]["content"]


@pytest.mark.parametrize(
    "decision",
    [
        {"tool": "shell", "arguments": {}},
        {"tool": "score_equipment", "arguments": {"url": "http://evil"}},
        {"tool": "get_task", "arguments": {}, "extra": True},
        ["not an object"],
    ],
)
async def test_no_arbitrary_execution(decision):
    tools = AsyncMock()
    with pytest.raises(AgentError):
        await Engineer(gateway(decision, decision), tools).chat(request())
    tools.execute.assert_not_called()


async def test_malformed_json_stops_without_tools():
    tools = AsyncMock()
    llm = AsyncMock(complete=AsyncMock(return_value="run shell commands"))
    with pytest.raises(AgentError):
        await Engineer(llm, tools).chat(request())
    tools.execute.assert_not_called()


async def test_repeated_action_is_not_executed():
    llm = gateway(*[{"tool": "score_equipment", "arguments": {}}] * 3, {"answer": "Готово"})
    tools = AsyncMock()
    tools.execute.return_value = {"status": "PENDING"}
    result = await Engineer(llm, tools).chat(request())
    assert result["llm_calls"] == 4
    tools.execute.assert_awaited_once()


async def test_step_budget_stops_model():
    llm = gateway(*[{"tool": "get_task", "arguments": {}}] * 4)
    tools = AsyncMock()
    tools.execute.return_value = {"status": "PENDING"}
    result = await Engineer(llm, tools).chat(request())
    assert result["evidence"]
    assert llm.complete.await_count == 4


async def test_completed_action_survives_gateway_failure():
    llm = gateway({"tool": "score_equipment", "arguments": {}})
    llm.complete.side_effect = [
        json.dumps({"tool": "score_equipment", "arguments": {}}),
        AgentError("HTTP 429"),
    ]
    tools = AsyncMock()
    tools.execute.return_value = {
        "status": "PENDING",
        "task_id": "00000000-0000-0000-0000-000000000001",
    }
    engineer = Engineer(llm, tools)
    result = await engineer.chat(request())
    assert result["evidence"][0]["result"]["task_id"] == "00000000-0000-0000-0000-000000000001"
    assert not engineer.busy


async def test_concurrent_chat_rejected():
    entered, release = asyncio.Event(), asyncio.Event()

    async def complete(messages):
        entered.set()
        await release.wait()
        return '{"answer":"ok"}'

    engineer = Engineer(AsyncMock(complete=complete), AsyncMock())
    first = asyncio.create_task(engineer.chat(request()))
    await entered.wait()
    with pytest.raises(AgentError, match="занят"):
        await engineer.chat(request())
    release.set()
    await first


async def test_permission_and_required_inputs(task):
    tools = Tools(AgentSettings(_env_file=None), AsyncMock())
    tools.api = AsyncMock()
    assert "error" in await tools.execute("score_equipment", request(features=task.features))
    assert "error" in await tools.execute("score_equipment", request(allow_scoring=True))
    assert "error" in await tools.execute("get_task", request())
    assert "error" in await tools.execute("unknown", request())
    assert await tools.execute("maintenance_guide", request()) == GUIDE
    tools.api.assert_not_called()


async def test_score_uses_api_and_stable_idempotency_key(task):
    tools = Tools(AgentSettings(_env_file=None, agent_poll_seconds=0), AsyncMock())
    tools.api = AsyncMock(return_value={"status": "PENDING"})
    payload = request(features=task.features, allow_scoring=True)
    first = await tools.execute("score_equipment", payload)
    second = await tools.execute("score_equipment", payload)
    assert first == second
    assert tools.api.call_args.kwargs["headers"]["Idempotency-Key"] == str(payload.request_id)


async def test_pending_is_polled_and_failure_preserved(task):
    tools = Tools(AgentSettings(_env_file=None, agent_poll_seconds=1), AsyncMock())
    tools.api = AsyncMock(side_effect=[{"status": "PENDING"}, {"status": "FAILED"}])
    result = await tools.execute(
        "score_equipment", request(features=task.features, allow_scoring=True)
    )
    assert result["status"] == "FAILED"


async def test_uncertain_submission_exposes_retry_id(task):
    tools = Tools(AgentSettings(_env_file=None), AsyncMock())
    tools.api = AsyncMock(return_value={"error": "HTTP 503", "completed": False})
    payload = request(features=task.features, allow_scoring=True)
    result = await tools.execute("score_equipment", payload)
    assert result["task_id"] == str(payload.request_id)
    assert result["retry_with_same_request_id"]


@pytest.mark.parametrize("kwargs", [{"task_id": "invalid"}, {"message": "x" * 3001}, {"extra": 1}])
def test_invalid_request(kwargs):
    data = {"message": "hello", "request_id": str(uuid4()), **kwargs}
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(data)


async def test_gateway_has_no_key_or_oversized_context():
    config = AgentSettings(_env_file=None, llm_api_key="")
    with pytest.raises(AgentError, match="не настроен"):
        await Gateway(config, AsyncMock()).complete([])
    config = AgentSettings(_env_file=None, llm_api_key="test")
    with pytest.raises(AgentError, match="Контекст"):
        await Gateway(config, AsyncMock()).complete([{"content": "я" * 5000}])


async def test_http_gateway_and_tools_over_real_socket(unused_tcp_port):
    seen = []

    async def completion(req):
        seen.append(await req.json())
        assert req.headers["Authorization"] == "Bearer test"
        return web.json_response({"choices": [{"message": {"content": '{"answer":"ok"}'}}]})

    async def score(req):
        assert req.headers["Idempotency-Key"]
        return web.json_response(
            {"status": "PENDING", "task_id": req.headers["Idempotency-Key"]}, status=202
        )

    async def get_task(req):
        return web.json_response(
            {
                "status": "SUCCEEDED",
                "payload": {"secret": "filtered"},
                "result": {"failure_probability": 0.2},
            }
        )

    server = web.Application()
    server.router.add_post("/chat/completions", completion)
    server.router.add_post("/api/v1/tasks", score)
    server.router.add_get("/api/v1/tasks/{task_id}", get_task)
    runner = web.AppRunner(server)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    url = f"http://127.0.0.1:{unused_tcp_port}"
    try:
        async with aiohttp.ClientSession() as session:
            config = AgentSettings(
                _env_file=None, llm_api_key="test", llm_base_url=url, agent_api_url=url
            )
            assert await Gateway(config, session).complete([]) == '{"answer":"ok"}'
            tools = Tools(config, session)
            data = await tools.execute("get_task", request(task_id=uuid4()))
            assert "payload" not in data
            assert data["result"]["failure_probability"] == 0.2
        assert seen[0]["model"] == "bonsai2-27b"
    finally:
        await runner.cleanup()


async def test_http_ui_validation_and_service_error(monkeypatch):
    engineer = AsyncMock()
    monkeypatch.setattr(app.state, "engineer", engineer, raising=False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/healthz")).json() == {"status": "ok"}
        assert "Инженер оборудования" in (await client.get("/")).text
        assert (await client.post("/api/chat", json={"message": "hello"})).status_code == 422
        engineer.chat.side_effect = AgentError("Шлюз недоступен")
        response = await client.post("/api/chat", json=request().model_dump(mode="json"))
        assert response.status_code == 503
        assert response.json()["detail"] == "Шлюз недоступен"


async def test_task_lookup_can_only_use_user_or_created_id(task):
    task_id = uuid4()
    tools = AsyncMock()
    tools.execute.side_effect = [
        {"status": "PENDING", "task_id": str(task_id)},
        {"status": "SUCCEEDED", "task_id": str(task_id)},
    ]
    llm = gateway(
        {"tool": "score_equipment", "arguments": {}},
        {"tool": "get_task", "arguments": {"task_id": str(task_id)}},
        {"answer": "Готово"},
    )
    result = await Engineer(llm, tools).chat(request(features=task.features, allow_scoring=True))
    assert result["evidence"][1]["result"]["status"] == "SUCCEEDED"
    assert tools.execute.call_args.args[1].task_id == task_id
    tools.reset_mock()
    with pytest.raises(AgentError):
        await Engineer(
            gateway({"tool": "get_task", "arguments": {"task_id": str(uuid4())}}), tools
        ).chat(request(task_id=task_id))
    tools.execute.assert_not_called()


async def test_malformed_final_preserves_action_evidence():
    llm = AsyncMock(
        complete=AsyncMock(
            side_effect=['{"tool":"maintenance_guide","arguments":{}}', "not json", "not json"]
        )
    )
    tools = AsyncMock(execute=AsyncMock(return_value=GUIDE))
    result = await Engineer(llm, tools).chat(request())
    assert result["evidence"][0]["result"] == GUIDE
    assert result["retryable"] and "Попробуйте ещё раз" in result["answer"]


@pytest.mark.parametrize(
    "status,body",
    [
        (429, {}),
        (401, {}),
        (200, {}),
        (200, {"choices": [{"message": {"content": None}}]}),
    ],
)
async def test_gateway_errors_are_sanitized(unused_tcp_port, status, body):
    async def handler(req):
        return web.json_response(body, status=status)

    server = web.Application()
    server.router.add_post("/chat/completions", handler)
    runner = web.AppRunner(server)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    try:
        async with aiohttp.ClientSession() as session:
            config = AgentSettings(
                _env_file=None,
                llm_api_key="secret-test-value",
                llm_base_url=f"http://127.0.0.1:{unused_tcp_port}",
            )
            with pytest.raises(AgentError) as exc:
                await Gateway(config, session).complete([])
            assert "secret-test-value" not in str(exc.value)
    finally:
        await runner.cleanup()


async def test_api_unavailability_is_data_not_success(unused_tcp_port):
    async with aiohttp.ClientSession() as session:
        config = AgentSettings(_env_file=None, agent_api_url=f"http://127.0.0.1:{unused_tcp_port}")
        result = await Tools(config, session).api("GET", "/api/v1/tasks/" + str(uuid4()))
        assert result["completed"] is False
        assert "error" in result


async def test_app_lifecycle_and_success():
    from predictiveguard.agent.app import lifespan

    async with lifespan(app):
        app.state.engineer.gateway = gateway({"answer": "Ответ инженера"})
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/chat", json=request().model_dump(mode="json"))
            assert response.status_code == 200
            assert response.json()["answer"] == "Ответ инженера"


async def test_rate_spacing_without_actual_wait(monkeypatch):
    config = AgentSettings(_env_file=None, llm_api_key="test")
    client = AsyncMock()
    gateway_client = Gateway(config, client)
    gateway_client.last_call = 99
    monkeypatch.setattr("predictiveguard.agent.core.time.monotonic", lambda: 100)
    sleeper = AsyncMock()
    monkeypatch.setattr("predictiveguard.agent.core.asyncio.sleep", sleeper)

    class Context:
        async def __aenter__(self):
            return type(
                "Response",
                (),
                {
                    "status": 200,
                    "json": AsyncMock(return_value={"choices": [{"message": {"content": "{}"}}]}),
                },
            )()

        async def __aexit__(self, *args):
            return False

    from unittest.mock import Mock

    client.post = Mock(return_value=Context())
    await gateway_client.complete([])
    sleeper.assert_awaited_once_with(5)


async def test_replayed_completed_score_loads_results(task):
    tools = Tools(AgentSettings(_env_file=None, agent_poll_seconds=0), AsyncMock())
    payload = request(features=task.features, allow_scoring=True)
    prediction = {"prediction": "no_failure", "failure_probability": 0.2}
    tools.api = AsyncMock(
        side_effect=[
            {"status": "SUCCEEDED"},
            {"status": "SUCCEEDED", "result": prediction},
        ]
    )
    result = await tools.execute("score_equipment", payload)
    assert result["result"] == prediction
    tools.api.assert_awaited_with("GET", f"/api/v1/tasks/{payload.request_id}")


@pytest.mark.parametrize("first_reply", ["Сломанный JSON", TemporaryGatewayError("Недоступно")])
async def test_explicit_score_retries_only_answer(task, first_reply):
    payload = request(features=task.features, allow_scoring=True, action="score")
    tools = AsyncMock()
    tools.execute.return_value = {
        "task_id": str(payload.request_id),
        "status": "SUCCEEDED",
        "result": {"prediction": "no_failure", "failure_probability": 0.2},
    }
    llm = AsyncMock()
    llm.complete.side_effect = [first_reply, '{"answer":"Проверьте состояние инструмента."}']
    result = await Engineer(llm, tools).chat(payload)
    assert result["answer"] == "Проверьте состояние инструмента."
    assert result["llm_calls"] == 2
    tools.execute.assert_awaited_once()


@pytest.mark.parametrize(
    "answer",
    [
        "Остановите станок и снизьте нагрузку.",
        "Значение 143 указывает на критический износ инструмента.",
        "Температура и износ в первую очередь влияют на текущий риск.",
    ],
)
async def test_scoring_retries_unsafe_or_unsupported_recommendations(task, answer):
    payload = request(features=task.features, allow_scoring=True, action="score")
    tools = AsyncMock()
    tools.execute.return_value = {
        "task_id": str(payload.request_id),
        "status": "SUCCEEDED",
        "result": {"prediction": "failure", "failure_probability": 0.98},
    }
    llm = gateway(
        {"answer": answer},
        {"answer": "Сверьте показания нагрузки с журналом тревог."},
    )
    result = await Engineer(llm, tools).chat(payload)
    assert result["answer"] == "Сверьте показания нагрузки с журналом тревог."
    assert result["llm_calls"] == 2
    tools.execute.assert_awaited_once()
