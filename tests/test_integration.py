"""Exercise the ReAct loop against a local Chat Completions endpoint."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from agent import MAX_TOOL_CALLS
from app import create_app


def tool_call(call_id, name, arguments):
    # 允许原始字符串作为参数，以便重现上游输出未闭合 JSON 的情况。
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
            },
        }],
    }


def answer(content):
    return {"role": "assistant", "content": content}


class MockCompletions(HTTPServer):
    def __init__(self, replies):
        # 系统分配端口。响应脚本按请求顺序消费，实际收到的 HTTP 请求留下来做断言。
        super().__init__(("127.0.0.1", 0), CompletionHandler)
        self.replies = iter(replies)
        self.requests = []


class CompletionHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append({"path": self.path, "body": body})
            reply = next(self.server.replies)
            # 可调用的响应支持从上一轮工具结果派生下一轮工具参数。
            message = reply(body) if callable(reply) else reply
            payload = {
                "id": "chatcmpl-local-test",
                "object": "chat.completion",
                "created": 0,
                "model": "mock-tool-model",
                "choices": [{
                    "index": 0,
                    "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    "message": message,
                }],
            }
        except Exception as exc:
            self.send_error(500, type(exc).__name__)
            return

        encoded = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args):
        pass


def last_tool(request_body):
    # 工具消息的 content 在接口传输层是字符串，测试时解开后才能检验字段及类型。
    return json.loads(request_body["messages"][-1]["content"])


class IntegrationTests(unittest.TestCase):
    def chat(self, replies, message, history=None):
        # 应用路由用 Flask 测试客户端调用，模型 SDK 则经过真实 HTTP 请求访问本机模拟服务。
        with MockCompletions(replies) as mock:
            server_thread = threading.Thread(target=mock.serve_forever, daemon=True)
            server_thread.start()
            try:
                # 每个测试临时覆盖配置，确保环境里已有云端密钥时也只请求回环端点。
                with patch.dict(os.environ, {
                    "AGENT_MODE": "live",
                    "OPENAI_API_KEY": "test-credential",
                    "OPENAI_BASE_URL": f"http://127.0.0.1:{mock.server_port}/v1",
                    "OPENAI_MODEL": "mock-tool-model",
                    "NO_PROXY": "127.0.0.1",
                    "LANGSMITH_TRACING": "false",
                    "LANGCHAIN_TRACING_V2": "false",
                }):
                    app = create_app()
                    app.testing = True
                    response = app.test_client().post("/api/chat", json={
                        "message": message,
                        "history": history or [],
                    })
            finally:
                mock.shutdown()
                server_thread.join(timeout=2)
        return response, mock.requests

    def test_drives_calculator_from_time_tool_result(self):
        # 两个模型回合依次读取前一工具的返回值，测试链式任务依赖真实观察值。
        def request_calculator(body):
            hour = last_tool(body)["hour"]
            return tool_call("call_calculate", "calculate", {"expression": f"{hour} * 60"})

        def summarize(body):
            return answer(f"换算结果是 {last_tool(body)['result']} 分钟。")

        response, requests = self.chat([
            tool_call("call_time", "get_current_time", {"timezone": "Asia/Tokyo"}),
            request_calculator,
            summarize,
        ], "把东京目前的小时数换成分钟。", [
            {"role": "user", "content": "请用中文回答。"},
            {"role": "assistant", "content": "好的。"},
        ])

        # 同时校验 SDK 请求、声明的参数契约、工具标识和最终用户可见轨迹。
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual([request["path"] for request in requests], ["/v1/chat/completions"] * 3)
        first, second, final = [request["body"] for request in requests]
        self.assertEqual([message["role"] for message in first["messages"]], [
            "system", "user", "assistant", "user",
        ])
        self.assertEqual(first["messages"][1]["content"], "请用中文回答。")
        schemas = {entry["function"]["name"]: entry["function"]["parameters"] for entry in first["tools"]}
        self.assertEqual(set(schemas), {"get_current_time", "calculate"})
        self.assertEqual(schemas["get_current_time"]["required"], ["timezone"])
        self.assertEqual(schemas["calculate"]["required"], ["expression"])
        self.assertEqual(second["messages"][-1]["role"], "tool")
        self.assertEqual(second["messages"][-1]["tool_call_id"], "call_time")
        self.assertEqual(final["messages"][-1]["tool_call_id"], "call_calculate")
        time_result = last_tool(second)
        self.assertEqual(time_result["timezone"], "Asia/Tokyo")
        expected = str(time_result["hour"] * 60)
        self.assertEqual(last_tool(final)["result"], expected)

        result = response.get_json()
        self.assertEqual(result["mode"], "live")
        self.assertEqual(result["answer"], f"换算结果是 {expected} 分钟。")
        self.assertEqual([step["name"] for step in result["steps"]], ["get_current_time", "calculate"])
        self.assertEqual([step["status"] for step in result["steps"]], ["success", "success"])
        self.assertEqual(result["steps"][1]["arguments"], {"expression": f"{time_result['hour']} * 60"})

    def test_returns_malformed_arguments_to_model_for_repair(self):
        # 保留错误调用的 ID 回传错误，模型可以在下一轮提交新的有效调用。
        response, requests = self.chat([
            tool_call("call_bad", "calculate", '{"expression":'),
            tool_call("call_repaired", "calculate", {"expression": "19 * 7"}),
            answer("结果是 133。"),
        ], "19 乘以 7 是多少？")

        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["answer"], "结果是 133。")
        self.assertEqual([step["status"] for step in result["steps"]], ["error", "success"])
        retry = requests[1]["body"]
        self.assertEqual(retry["messages"][-1]["tool_call_id"], "call_bad")
        self.assertIn("error", last_tool(retry))
        self.assertEqual(last_tool(requests[2]["body"])["result"], "133")

    def test_bounds_tool_calls_and_returns_completed_steps(self):
        # 第九个工具请求不能执行。响应仍保留前八个已完成步骤，便于用户核查。
        replies = [tool_call(f"call_{index}", "calculate", {"expression": "1 + 1"})
                   for index in range(MAX_TOOL_CALLS + 1)]
        response, requests = self.chat(replies, "计算几个数。")

        self.assertEqual(response.status_code, 502, response.get_json())
        result = response.get_json()
        self.assertIn(str(MAX_TOOL_CALLS), result["error"])
        self.assertEqual(len(result["steps"]), MAX_TOOL_CALLS)
        self.assertEqual(len(requests), MAX_TOOL_CALLS + 1)


if __name__ == "__main__":
    unittest.main()
