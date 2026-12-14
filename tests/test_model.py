import json

import httpx
import pytest


@pytest.mark.parametrize("backend", ["ollama", "openai"])
def test_formats_and_retry(backend):
    from slice_sql.model import Model, extract_sql

    calls = []

    def serve(req):
        calls.append(json.loads(req.content))
        if len(calls) == 1:
            return httpx.Response(503)
        msg = {"content": "Here:\n```sql\nSELECT 'A'\n```"}
        if req.url.path == "/api/chat":
            return httpx.Response(
                200, json={"message": msg, "prompt_eval_count": 12, "eval_count": 4}
            )
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg, "logprobs": {"content": [{"logprob": -0.5}]}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(serve)) as http:
        model = Model(http, backend, "http://localhost:9000", "qwen")
        result = model.ask("question", temperature=0.7, seed=42)
    assert extract_sql(result.text) == "SELECT 'A'"
    assert result.input_tokens == 12 and result.output_tokens == 4
    assert calls[1].get("options", calls[1])["temperature"] == 0.7
    if backend == "openai":
        assert result.logprob == -0.5


def test_no_implicit_model_or_network_fallback():
    from slice_sql.model import Model

    def serve(req):
        return httpx.Response(401)

    with (
        httpx.Client(transport=httpx.MockTransport(serve)) as http,
        pytest.raises(httpx.HTTPStatusError),
    ):
        Model(http, "openai", "http://localhost", "m").ask("question")
