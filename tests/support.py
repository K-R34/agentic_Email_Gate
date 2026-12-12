from urllib.parse import urlsplit

from email_action_agent.errors import ApiError


class ScriptedTransport:
    """Plays back scripted model replies and applies tool calls to in-memory cases."""

    def __init__(self, chat_replies, tool_errors=None):
        self.chat_replies = list(chat_replies)
        self.tool_errors = dict(tool_errors or {})
        self.chat_payloads = []
        self.tool_calls = []
        self.cases = {
            123: {"id": 123, "name": "Project Important", "fees": 100000},
            456: {"id": 456, "name": "Project Boring", "fees": 10000},
        }

    def post_json(self, url, payload, timeout, headers=None):
        if url.endswith("/chat"):
            self.chat_payloads.append(payload)
            return self.chat_replies.pop(0)
        self.tool_calls.append(payload)
        if payload["id"] in self.tool_errors:
            raise self.tool_errors[payload["id"]]
        case = self.cases[payload["id"]]
        case["fees"] = int(case["fees"] * payload["percentage"])
        return dict(case)


def model_calls(*pairs, response=""):
    return {
        "function_calls": [
            {"function": "change_case_fees", "params": {"id": case_id, "percentage": multiplier}}
            for case_id, multiplier in pairs
        ],
        "response": response,
    }


class FlaskTestTransport:
    def __init__(self, app):
        self.client = app.test_client()
        self.headers_seen = []

    def post_json(self, url, payload, timeout, headers=None):
        if timeout <= 0:
            raise ValueError("test transport requires a positive timeout")
        self.headers_seen.append(dict(headers or {}))
        response = self.client.post(urlsplit(url).path, json=payload)
        if response.status_code >= 400:
            data = response.get_json(silent=True) or {}
            raise ApiError(
                response.status_code,
                data.get("error", f"HTTP {response.status_code}"),
            )
        return response.get_json()
