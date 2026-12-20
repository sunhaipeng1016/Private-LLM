import json
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException


MODEL_ALIAS = "qwen2.5-0.5b-instruct-finetuned"


def extract_question(messages: Any) -> str:
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("latest user message must contain text")
            return content
    raise ValueError("messages must contain a user message")


def build_completion(content: str, model: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


async def _predict_via_gradio_queue(question: str) -> str:
    try:
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:7860",
            timeout=httpx.Timeout(120.0, connect=5.0),
            trust_env=False,
        ) as client:
            submission = await client.post(
                "/gradio_api/call/v2/judge",
                json={"question": question},
            )
            submission.raise_for_status()
            event_id = submission.json().get("event_id")
            if not isinstance(event_id, str) or not event_id:
                raise HTTPException(
                    status_code=502,
                    detail="Gradio did not return an event ID",
                )

            event_name = ""
            async with client.stream(
                "GET",
                f"/gradio_api/call/judge/{event_id}",
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("event:"):
                        event_name = line.partition(":")[2].strip()
                    elif line.startswith("data:") and event_name in {
                        "complete",
                        "error",
                    }:
                        raw_data = line.partition(":")[2].strip()
                        try:
                            event_data = json.loads(raw_data)
                        except ValueError as exc:
                            raise HTTPException(
                                status_code=502,
                                detail="Gradio returned malformed event data",
                            ) from exc
                        if event_name == "error":
                            raise HTTPException(
                                status_code=502,
                                detail=f"ZeroGPU inference failed: {event_data}",
                            )
                        if isinstance(event_data, list) and event_data:
                            return str(event_data[0])
                        raise HTTPException(
                            status_code=502,
                            detail="Gradio inference returned no result",
                        )
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="ZeroGPU inference timed out",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the Gradio inference queue: {exc}",
        ) from exc

    raise HTTPException(
        status_code=502,
        detail="Gradio event stream ended without a result",
    )


def create_openai_api(
    predict: Callable[[str], Awaitable[str]] | None = None,
) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: dict[str, Any]):
        if payload.get("stream", False):
            raise HTTPException(
                status_code=400,
                detail="stream=true is not supported; use stream=false",
            )
        try:
            question = extract_question(payload.get("messages"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        model_name = payload.get("model")
        if not isinstance(model_name, str) or not model_name:
            model_name = MODEL_ALIAS

        output = await (predict or _predict_via_gradio_queue)(question)
        content = output.split("\n\n耗时", maxsplit=1)[0].strip()
        try:
            decision = json.loads(content)
        except ValueError as exc:
            raise HTTPException(
                status_code=502,
                detail="Model returned invalid JSON",
            ) from exc
        if (
            not isinstance(decision, dict)
            or set(decision) != {"need_knowledge", "harmful"}
            or not all(isinstance(value, bool) for value in decision.values())
        ):
            raise HTTPException(
                status_code=502,
                detail="Model returned a decision that does not match the contract",
            )

        return build_completion(
            json.dumps(decision, ensure_ascii=False),
            model_name,
        )

    return app


def add_openai_routes(
    app: FastAPI,
    predict: Callable[[str], Awaitable[str]] | None = None,
) -> None:
    app.include_router(create_openai_api(predict).router)
