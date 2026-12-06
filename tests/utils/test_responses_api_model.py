import json
import os
import threading
from http.server import HTTPServer
from unittest.mock import patch

from data_juicer.utils.model_utils import prepare_api_model
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from tests.utils.test_model_utils import LocalAPIHandler


def _reasoning_response():
    return {
        "id": "resp_local",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4o-mini",
        "status": "completed",
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {"id": "rs_local", "type": "reasoning", "summary": [{"type": "summary_text", "text": "summary"}]},
            {
                "id": "fc_local",
                "type": "function_call",
                "call_id": "call_local",
                "name": "calculator",
                "arguments": "{}",
                "status": "completed",
            },
            {
                "id": "msg_local1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "first", "annotations": []},
                    {"type": "refusal", "refusal": "not text"},
                    {"type": "output_text", "text": " second", "annotations": []},
                ],
            },
            {
                "id": "msg_local2",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": " third", "annotations": []}],
            },
        ],
    }


class ResponsesHandler(LocalAPIHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        response = _reasoning_response()
        if body["input"] == "legacy":
            response = {"output": [{"content": [{"text": "legacy text"}]}]}
        elif body["input"] == "no text":
            response["output"] = response["output"][:2]
        self._send_json(response)


class ResponsesAPIModelTest(DataJuicerTestCaseBase):
    @patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True"})
    def test_aggregate_text_after_reasoning(self):
        server = HTTPServer(("127.0.0.1", 0), ResponsesHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base_url = f"http://127.0.0.1:{server.server_port}"

        for backend, model_name in (
            ("openai_compatible", "local-response"),
            ("litellm", "openai/gpt-4o-mini"),
        ):
            with self.subTest(backend=backend):
                params = dict(
                    endpoint="/responses",
                    api_backend=backend,
                    raise_on_error=True,
                    api_key="loopback-token",  # noqa: S106
                    base_url=base_url,
                )
                model = prepare_api_model(model_name, **params)
                self.assertEqual(model("reasoning"), "first second third")
                self.assertEqual(model("no text"), "")
                custom = prepare_api_model(model_name, response_path="output.0.summary.0.text", **params)
                self.assertEqual(custom("reasoning"), "summary")
        self.assertEqual(
            prepare_api_model("local-response", endpoint="/responses", base_url=base_url, api_key="loopback-token")(
                "legacy"
            ),
            "legacy text",
        )
