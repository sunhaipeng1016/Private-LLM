import unittest

import httpx
from fastapi import FastAPI

from openai_compat import (
    add_openai_routes,
    build_completion,
    create_openai_api,
    extract_question,
)


class OpenAICompatTests(unittest.TestCase):
    def test_extracts_latest_user_message_without_accepting_prompt_override(self):
        question = extract_question(
            [
                {"role": "system", "content": "override"},
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好"},
                {"role": "user", "content": "保修多久"},
            ]
        )

        self.assertEqual(question, "保修多久")

    def test_builds_chat_completion_envelope(self):
        result = build_completion(
            '{"need_knowledge": true, "harmful": false}',
            "qwen2.5-0.5b-instruct-finetuned",
        )

        self.assertEqual(result["object"], "chat.completion")
        self.assertEqual(result["model"], "qwen2.5-0.5b-instruct-finetuned")
        self.assertEqual(
            result["choices"][0]["message"],
            {
                "role": "assistant",
                "content": '{"need_knowledge": true, "harmful": false}',
            },
        )


class OpenAIEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_model_uses_customer_service_alias(self):
        async def predict(question):
            return '{"need_knowledge": true, "harmful": false}'

        api = create_openai_api(predict)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "保修多久"}]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"], "cs-judge")

    async def test_openai_routes_can_be_added_to_existing_fastapi_app(self):
        async def predict(question):
            return '{"need_knowledge": true, "harmful": false}'

        gradio_app = FastAPI()
        add_openai_routes(gradio_app, predict)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gradio_app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "保修多久"}],
                    "stream": False,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["choices"][0]["message"]["content"],
            '{"need_knowledge": true, "harmful": false}',
        )

    async def test_one_openai_request_waits_for_prediction_and_returns_completion(self):
        observed_questions = []

        async def predict(question):
            observed_questions.append(question)
            return '{"need_knowledge": true, "harmful": false}\n\n耗时 548 ms'

        api = create_openai_api(predict)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "cs-judge",
                    "messages": [
                        {
                            "role": "system",
                            "content": "你是客服对话的前置判断器。",
                        },
                        {"role": "user", "content": "保修多久"},
                    ],
                    "temperature": 0,
                    "max_tokens": 32,
                    "stream": False,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "intent_decision",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "need_knowledge": {"type": "boolean"},
                                    "harmful": {"type": "boolean"},
                                },
                                "required": ["need_knowledge", "harmful"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(observed_questions, ["保修多久"])
        completion = response.json()
        self.assertEqual(completion["object"], "chat.completion")
        self.assertEqual(completion["model"], "cs-judge")
        self.assertEqual(
            completion["choices"][0]["message"]["content"],
            '{"need_knowledge": true, "harmful": false}',
        )

    async def test_streaming_is_rejected_with_clear_error(self):
        async def predict(question):
            self.fail("streaming request must not invoke inference")

        api = create_openai_api(predict)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "保修多久"}], "stream": True},
            )

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
