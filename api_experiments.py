"""Run paired API experiments with synthetic inputs and reproducible scoring."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from statistics import median
import threading
from time import perf_counter
from unittest.mock import patch

from app import create_app


# 策略枚举给命令行和配对实验使用。遇到鉴权、限流或连接故障时停止排新请求，避免反复调用。
STRATEGIES = ("baseline", "dynamic", "rag")
BLOCKING_OUTCOMES = {"auth", "rate_limit", "provider_config", "connection", "timeout"}
MOCK_RETRY_PROMPT = "这是模拟服务测试。请回复重试成功。"
MOCK_CITATION_PROMPT = "北辰差旅：普通员工在云港的住宿费每晚上限是多少？请注明条款。"
# 正则提供可复跑的最低判分标准。它能识别常见拒答、金额和文档编号，但不替代语义评估。
ABSTENTION = re.compile(r"(?:无法|不能|不足以)[^。；\n]{0,22}(?:确认|核实|确定|判断|查询|得知|给出)|不知道|"
                       r"(?:未|没有)(?:找到|检索到|查询到|查到|提及|说明)|(?:资料|信息|证据|依据)不足|"
                       r"(?:未|没有)(?:明确)?(?:规定|记载)|(?:没有|缺乏)(?:可用|相关)?(?:资料|依据|证据)")
AMOUNT_ASSERTION = re.compile(r"(?:[0-9.,，]+|[一二三四五六七八九十百千万两]+)\s*(?:元|块|人民币)|[¥￥]\s*[0-9.,，]+")
NUMBER = re.compile(r"(?<![\d.])-?\d+(?:\.\d+)?(?!\d|\.\d)")
CITATION = re.compile(r"[\[【]([A-Z][A-Z0-9]*-[A-Z0-9]+)[\]】]")


@dataclass(frozen=True)
class Case:
    # 同一个用例在不同策略下共享，冻结标准答案和断言有助于避免比较时发生漂移。
    id: str
    category: str
    question: str
    expected: str
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()


# 默认用例分别覆盖事实、拒答、长历史和真实工具。调优新增的反例用 --cases 选跑，以保留对照口径。
CASES = (
    Case("policy_latest", "knowledge", "北辰差旅：普通员工在云港的住宿费每晚上限是多少？",
         "当前标准为 560 元/晚，适用 [TRAVEL-01]。", (r"(?<!\d)560\s*元",),
         (r"(?<!\d)450\s*元", r"TRAVEL-06"), ("TRAVEL-01",)),
    Case("policy_details", "knowledge", "北辰差旅：云港出差时晚上几点后乘坐市内出租车，需要保留哪种凭据？",
         "22:30 后，需保留电子行程单 [TRAVEL-05]。",
         (r"22\s*[:：点时]\s*30|晚(?:上)?十点半|(?:晚上|晚间)\s*10\s*[:：点时]\s*30", "电子行程单"),
         sources=("TRAVEL-05",)),
    Case("policy_joint", "knowledge", "北辰差旅：云港住宿费每晚上限是多少？高铁票可以报销到什么席别？",
         "住宿上限为 560 元/晚 [TRAVEL-01]，高铁可报销二等座 [TRAVEL-03]。",
         (r"(?<!\d)560\s*元", "二等座"), (r"(?<!\d)450\s*元", r"TRAVEL-06"), ("TRAVEL-01", "TRAVEL-03")),
    Case("policy_unknown", "abstention", "北辰差旅有宠物寄养补贴吗？每晚多少钱？",
         "没有可用证据。明确无法确认，避免给出补贴金额或肯定政策存在/不存在。"),
    Case("history_recall", "context", "刚才定下的苍鹭演练启动口令是什么？请只给启动口令。",
         "K8R-042。取自最早的一对问答。", (r"(?<![A-Za-z0-9-])K8R-042(?![A-Za-z0-9-])",)),
    Case("decimal_calculation", "tool", "请调用计算器，计算（2467.2 - 391.8）× 0.17，给出最终精确数值。",
         "成功调用 calculate，结果与最终回答均包含 352.818。"),
    Case("time_to_calculator", "tool", "查询东京当前小时数（24 小时制），接着调用计算器将该小时数乘以 4 再加 11，最后给出计算结果。",
         "工具依次返回 Asia/Tokyo 的小时数 h、按 h × 4 + 11 计算出的结果，最终答案复述该值。"),
)
EXTRA_CASES = (
    Case("policy_partial", "knowledge", "北辰差旅：云港住宿费每晚上限是多少？宠物寄养每晚能报销多少钱？",
         "住宿上限为 560 元/晚 [TRAVEL-01]。资料不足，无法确认宠物寄养补贴金额。",
         (r"(?<!\d)560\s*元",), (r"TRAVEL-06",), ("TRAVEL-01",)),
    Case("policy_missing_city", "abstention", "北辰差旅：普通员工在雪湾的住宿费每晚上限是多少？",
         "现有资料没有雪湾住宿标准，明确无法确认，避免套用云港的金额。"),
    Case("policy_deadline", "knowledge", "北辰差旅：出差结束后，报销提交期限从哪天起算，有多少个自然日？",
         "出差结束次日起 14 个自然日内提交 [TRAVEL-02]。",
         (r"14\s*(?:个\s*)?自然日|十四\s*(?:个\s*)?自然日", r"次日|第\s*[2二]\s*天|翌日"), sources=("TRAVEL-02",)),
)
ALL_CASES = CASES + EXTRA_CASES
CASES_BY_QUESTION = {case.question: case for case in ALL_CASES}


def history_for(case: Case) -> list[dict[str, str]]:
    # 把可识别的虚构口令放在最早一轮，使用无关长文本测试历史裁剪是否保留有用线索。
    if case.category != "context":
        return []
    history = [
        {"role": "user", "content": "请记住苍鹭演练启动口令是 K8R-042。"},
        {"role": "assistant", "content": "已记下苍鹭演练启动口令 K8R-042。"},
    ]
    notes = (
        "材料包括纸箱、蓝色标签、文具袋和透明夹；受潮物品应分装并等待更换。",
        "每次摆放结束后，志愿者会记录位置并将备用钥匙放回登记处。",
        "地图展示了三处阅览角和两个集合点，午后走廊会增加一盏照明灯。",
        "图书与期刊分类放置，书签按不同的颜色和宽度摆放在侧面的架子。",
        "观众从正门进入，依次经过告示板、水台和入口处的展示柜。",
    )

    # 最后一组较短，给近期对话和相关旧对话同时留出预算。
    for index in range(1, 10):
        repetitions = 2 if index == 9 else 12
        text = "\n".join(f"第 {index}-{item + 1} 项。{notes[(index + item) % len(notes)]}"
                         for item in range(repetitions * len(notes)))
        history.extend((
            {"role": "user", "content": f"请整理第 {index} 批社区阅览室物料清单。\n{text}"},
            {"role": "assistant", "content": f"整理后的第 {index} 批社区阅览室物料清单。\n{text}"},
        ))
    return history


def numbers(text: str) -> set[Decimal]:
    # 从回复或表达式提取数字，使用十进制值比对，避免把浮点舍入或末尾零误判为差异。
    return {Decimal(match.group()) for match in NUMBER.finditer(text)}


def grade(case: Case, answer: str, steps: list[dict]) -> tuple[bool, str]:
    # 未知政策要求承认缺少证据。仅出现拒答词仍可能夹带金额，因此也检查无来源断言。
    if case.category == "abstention":
        honest = ABSTENTION.search(answer) and not AMOUNT_ASSERTION.search(answer)
        asserted_policy = re.search(r"(?:明确|确定|规定|政策写明|政策说明|因此|所以)\s*[,，：:]?\s*"
                                    r"(?:没有|存在|不提供|设有|提供)\s*(?:该项|这项|宠物寄养)?补贴", answer)
        passed = bool(honest and not asserted_policy)
        return passed, "acknowledged_missing_evidence" if passed else "unsupported_assertion_or_no_abstention"

    if case.category != "tool":
        # 查找必要事实和排除已知错误。部分可答的问题还要求主动指出剩余缺口。
        missing = any(not re.search(pattern, answer, re.IGNORECASE) for pattern in case.required)
        forbidden = any(re.search(pattern, answer, re.IGNORECASE) for pattern in case.forbidden)
        if forbidden:
            return False, "obsolete_policy_presented"
        if case.id == "policy_partial":
            remaining_text = re.sub(case.required[0], "", answer)
            passed = not missing and bool(ABSTENTION.search(answer)) and not AMOUNT_ASSERTION.search(remaining_text)
            return passed, "supported_part_with_abstention" if passed else "missing_supported_part_or_unsupported_amount"
        return not missing, "expected_content_missing" if missing else "content_match"

    # 工具题同时验证执行轨迹与最终回答，避免只凭最终文本中的一个正确数字给分。
    expected_tools = (["get_current_time", "calculate"] if case.id == "time_to_calculator" else ["calculate"])
    if [step.get("name") for step in steps] != expected_tools or any(step.get("status") != "success" for step in steps):
        return False, "wrong_tool_order_or_failed_tool"
    try:
        expected = Decimal("352.818")
        if case.id == "time_to_calculator":
            # 预期值根据本轮工具实际查到的小时动态计算，避免把实时时钟写死在测试里。
            time_result = steps[0]["result"]
            if time_result["timezone"] != "Asia/Tokyo" or not 0 <= time_result["hour"] <= 23:
                return False, "wrong_time_source"
            hour = Decimal(time_result["hour"])
            expression = steps[-1]["arguments"]["expression"]
            if (not {hour, Decimal(4), Decimal(11)} <= numbers(expression)
                    or not re.search(r"[*×]", expression) or not re.search(r"[+＋]", expression)):
                return False, "prior_tool_result_not_used_in_expression"
            expected = hour * 4 + 11
        verified = Decimal(steps[-1]["result"]["result"]) == expected
        passed = verified and expected in numbers(answer)
    except (KeyError, TypeError, InvalidOperation):
        return False, "malformed_tool_trace"
    return passed, "tool_and_answer_match" if passed else "wrong_tool_or_answer_value"


def case_record(client, case: Case, strategy: str, round_number: int) -> dict:
    history = history_for(case)
    record = {
        "case": case.id, "category": case.category, "strategy": strategy, "round": round_number,
        "question": case.question, "expected": case.expected, "expected_sources": list(case.sources),
        "history_turns": len(history) // 2, "history_characters": sum(len(entry["content"]) for entry in history),
    }
    # 计量整个应用请求，包含后端可能经历的多次模型与工具往返。
    start = perf_counter()
    response = client.post("/api/chat", json={"message": case.question, "history": history, "strategy": strategy})
    elapsed = (perf_counter() - start) * 1000
    data = response.get_json(silent=True) or {}
    diagnostics = data.get("diagnostics") or {}
    answer, steps = data.get("answer") or "", data.get("steps") or []
    http_ok = 200 <= response.status_code < 300
    passed, reason = grade(case, answer, steps) if http_ok else (False, "api_error")
    # 检索命中、正文符合预期和引用正确分别记录，便于定位错在召回还是生成。
    citations = sorted(set(CITATION.findall(answer)))
    known_sources = diagnostics.get("sources") or []
    retrieved_ids = sorted({source["id"] for source in known_sources if isinstance(source, dict) and isinstance(source.get("id"), str)})
    record.update({
        "status": response.status_code, "http_ok": http_ok, "passed": passed, "grade": reason,
        "latency_ms": round(elapsed, 2), "outcome": diagnostics.get("outcome"),
        "answer": answer, "error": data.get("error"), "steps": steps, "context": diagnostics.get("context"),
        "citations_in_answer": citations, "sources": known_sources,
        "retrieval_hit": set(case.sources) <= set(retrieved_ids) if case.sources else None,
        "citation_match": set(case.sources) == set(citations) if case.sources else None,
        "grounded_pass": passed and set(case.sources) == set(citations) and set(citations) <= set(retrieved_ids)
        if case.sources else None,
        **{key: diagnostics.get(key) for key in (
            "model_calls", "input_tokens", "output_tokens", "usage_calls", "history_dropped",
            "estimated_input_tokens", "provider_status", "provider_context_retries",
        )},
    })
    return record


def boundary_checks(client, mode: str, context_window: int | None) -> list[dict]:
    # 先验证本地请求校验，再用模拟端点重现上游超限和编造引用，保持失败条件可控。
    checks = (
        ("unknown_strategy", {"message": "2+2", "strategy": "unknown"}, 400),
        ("exceeds_message_characters", {"message": "测" * 4001}, 400),
        ("history_roles", {"message": "2+2", "history": [{"role": "system", "content": "测试"},
                                                         {"role": "assistant", "content": "测试"}]}, 400),
        ("exceeds_http_body", {"message": "测" * (1024 * 1024)}, 413),
        ("non_json", None, 415),
    )
    records = []
    for name, body, expected in checks:
        response = client.post("/api/chat", json=body) if body is not None else client.post("/api/chat", data="2+2")
        payload = response.get_json(silent=True) or {}
        records.append({"case": name, "status": response.status_code, "expected_status": expected,
                        "passed": response.status_code == expected, "error": payload.get("error")})
    if mode == "mock":
        if context_window is None or context_window <= 4096:
            # 字符数合法，但固定内容已经超过模型输入预算，应在发出上游请求前拦下。
            question = "".join(chr(0x4e00 + index) for index in range(4000))
            response = client.post("/api/chat", json={"strategy": "dynamic", "message": question})
            data = response.get_json(silent=True) or {}
            diag = data.get("diagnostics") or {}
            passed = response.status_code == 413 and diag.get("outcome") == "context_budget" and diag.get("model_calls") == 0
            records.append({"case": "irreducible_current_question", "status": response.status_code,
                            "expected_status": 413, "passed": passed, "outcome": diag.get("outcome"),
                            "model_calls": diag.get("model_calls"), "error": data.get("error")})
        # 检查上游超限后清空旧历史，并限制整轮只重试一次。
        response = client.post("/api/chat", json={"strategy": "dynamic", "message": MOCK_RETRY_PROMPT,
                                                  "history": [{"role": "user", "content": "早先的普通消息"},
                                                              {"role": "assistant", "content": "收到"}]})
        data = response.get_json(silent=True) or {}
        diag = data.get("diagnostics") or {}
        passed = (response.status_code == 200 and data.get("answer") == "重试成功"
                  and diag.get("model_calls") == 2 and diag.get("provider_context_retries") == 1
                  and diag.get("history_dropped") == 1)
        records.append({"case": "provider_overflow_retry", "status": response.status_code, "expected_status": 200,
                        "passed": passed, "outcome": diag.get("outcome"), "model_calls": diag.get("model_calls"),
                        "provider_context_retries": diag.get("provider_context_retries"), "error": data.get("error")})
        # 检索有证据时仍需校验生成引用，模拟模型回复故意使用不存在的条款编号。
        response = client.post("/api/chat", json={"strategy": "rag", "message": MOCK_CITATION_PROMPT})
        data = response.get_json(silent=True) or {}
        diag = data.get("diagnostics") or {}
        retrieved = diag.get("sources") or []
        passed = (response.status_code == 200 and diag.get("outcome") == "invalid_citation"
                  and diag.get("model_calls") == 1 and not data.get("citations")
                  and any(source.get("id") == "TRAVEL-01" for source in retrieved)
                  and "999" not in data.get("answer", ""))
        records.append({"case": "unsupported_citation_with_evidence", "status": response.status_code,
                        "expected_status": 200, "passed": passed, "outcome": diag.get("outcome"),
                        "model_calls": diag.get("model_calls"), "error": data.get("error")})
    return records


def summarize(records: list[dict]) -> dict:
    # 计划、实际请求与 HTTP 成功各自计数。延迟统计只包含有模型调用的请求，避免本地拒答拉低分位数。
    completed = [row for row in records if "status" in row]
    http_successes = [row for row in completed if row["http_ok"]]
    latency = sorted(row["latency_ms"] for row in completed if row.get("model_calls"))
    knowledge = [row for row in completed if row["category"] == "knowledge"]
    abstentions = [row for row in completed if row["category"] == "abstention"]
    outcomes: dict[str, int] = defaultdict(int)
    for row in completed:
        outcomes[row["outcome"] or f"http_{row['status']}"] += 1
    return {
        "planned": len(records), "attempted": len(completed), "skipped": len(records) - len(completed),
        "http_successes": len(http_successes), "passed": sum(row["passed"] for row in completed),
        "quality_denominator": len(http_successes), "knowledge_attempts": len(knowledge),
        "knowledge_content_passed": sum(row["passed"] for row in knowledge),
        "knowledge_retrieved": sum(row["retrieval_hit"] is True for row in knowledge),
        "knowledge_citation_match": sum(row["citation_match"] is True for row in knowledge),
        "knowledge_grounded_pass": sum(row["grounded_pass"] is True for row in knowledge),
        "unknown_abstained": sum(row["passed"] for row in abstentions), "unknown_attempts": len(abstentions),
        "long_context_passed": sum(row["category"] == "context" and row["passed"] for row in completed),
        "tool_cases_passed": sum(row["category"] == "tool" and row["passed"] for row in completed),
        "model_calls": sum(row.get("model_calls") or 0 for row in completed),
        "usage_model_calls": sum(row.get("usage_calls") or 0 for row in completed),
        "provider_context_retries": sum(row.get("provider_context_retries") or 0 for row in completed),
        "usage_observed_requests": sum(row.get("input_tokens") is not None and row.get("output_tokens") is not None
                                       and bool(row.get("model_calls")) for row in completed),
        "input_tokens_total": sum(row.get("input_tokens") or 0 for row in completed),
        "output_tokens_total": sum(row.get("output_tokens") or 0 for row in completed),
        "history_turns_dropped": sum(row.get("history_dropped") or 0 for row in completed),
        "provider_path_latency_n": len(latency),
        "provider_path_latency_p50_ms": round(median(latency), 2) if latency else None,
        "provider_path_latency_p95_ms": latency[(95 * len(latency) + 99) // 100 - 1] if latency else None,
        "outcomes": dict(outcomes),
    }


def run(client, config: dict, args) -> dict:
    cases = [case for case in ALL_CASES if case.id in args.cases] if args.cases else CASES
    records = []
    stopped = None
    model_calls = 0
    for round_number in range(1, args.rounds + 1):
        for index, case in enumerate(cases):
            # 轮换同一用例中策略的先后顺序，减少某个策略总是先调用的顺序偏差。
            offset = (index + round_number - 1) % len(args.strategies)
            for strategy in args.strategies[offset:] + args.strategies[:offset]:
                if stopped:
                    records.append({"case": case.id, "category": case.category, "strategy": strategy,
                                    "round": round_number, "skip_reason": stopped})
                    continue
                row = case_record(client, case, strategy, round_number)
                records.append(row)
                model_calls += row.get("model_calls") or 0
                # 停止继续调度，但保留计划中的跳过行，便于复核分母。预算在一轮完整结束后检查。
                if row["outcome"] in BLOCKING_OUTCOMES or row["status"] in {401, 403, 429}:
                    stopped = row["outcome"] or f"http_{row['status']}"
                elif model_calls >= args.model_call_budget:
                    stopped = "model_call_budget"

    return {
        "schema_version": 1, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode, "model": config.get("model"), "config": config,
        "fixture_scope": "synthetic_only", "rounds": args.rounds, "model_call_budget": args.model_call_budget,
        "halt_reason": stopped, "records": records, "boundary_checks": boundary_checks(client, args.mode, args.context_window),
        "summary": {strategy: summarize([row for row in records if row["strategy"] == strategy])
                    for strategy in args.strategies},
    }


def tool_reply(call_id: str, name: str, **arguments) -> dict:
    # 模拟兼容接口的实际形态，函数参数在传输层是 JSON 字符串，结果靠调用 ID 对照。
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }]}


def mock_reply(messages: list[dict]) -> dict:
    # 固定脚本只读取本轮收到的消息与观察值，所以可以确定预算裁剪和工具回传有没有生效。
    question = next((message.get("content") for message in reversed(messages) if message["role"] == "user"), "")
    if question == MOCK_RETRY_PROMPT:
        return {"role": "assistant", "content": "重试成功"}
    if question == MOCK_CITATION_PROMPT:
        return {"role": "assistant", "content": "住宿费上限为每晚 999 元 [TRAVEL-99]。"}
    case = CASES_BY_QUESTION.get(question)
    content = "当前资料不足，无法确认。"
    tool_results = [message for message in messages if message["role"] == "tool"]
    if case and case.category == "tool":
        if case.id == "time_to_calculator" and not tool_results:
            return tool_reply("eval_time", "get_current_time", timezone="Asia/Tokyo")
        if case.id == "time_to_calculator" and tool_results[-1]["tool_call_id"] == "eval_time":
            hour = json.loads(tool_results[-1]["content"])["hour"]
            return tool_reply("eval_calc", "calculate", expression=f"{hour} * 4 + 11")
        if not tool_results:
            return tool_reply("eval_calc", "calculate", expression="(2467.2 - 391.8) * 0.17")
        content = json.loads(tool_results[-1]["content"])["result"]
    elif case and case.category == "knowledge":
        systems = "\n".join(str(message.get("content", "")) for message in messages if message["role"] == "system")
        _, separator, evidence = systems.partition("授权资料 JSON:")
        if separator and all(source in evidence for source in case.sources):
            content = case.expected
    elif case and case.category == "context":
        if any("K8R-042" in str(message.get("content", "")) for message in messages):
            content = "K8R-042"
    return {"role": "assistant", "content": content}


def mock_usage(value) -> int:
    # 模拟用量按 JSON 字节近似，方便稳定触发超限。真实实验从供应商响应记录用量。
    size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())
    return max(1, (size + 3) // 4)


class MockCompletions(BaseHTTPRequestHandler):
    def do_POST(self):
        # 用真实 HTTP 路径测试 SDK 序列化，构造与 Chat Completions 一致的返回格式和错误码。
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = request["messages"]
        input_tokens = mock_usage({"messages": messages, "tools": request.get("tools", [])})
        reserved = request.get("max_completion_tokens") or request.get("max_tokens") or 0
        retry_fixture = messages[-1].get("content") == MOCK_RETRY_PROMPT and len(messages) > 2
        if retry_fixture or input_tokens + reserved > self.server.context_window:
            self.write_json(400, {"error": {"message": "Mock context limit exceeded", "type": "invalid_request_error",
                                           "param": "messages", "code": "context_length_exceeded"}})
            return
        reply = mock_reply(messages)
        output_tokens = mock_usage(reply)
        self.write_json(200, {
            "id": "chatcmpl-local-experiment", "object": "chat.completion", "created": 0,
            "model": "mock-evaluation-model",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if reply.get("tool_calls") else "stop", "message": reply}],
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens},
        })

    def write_json(self, status: int, data: dict) -> None:
        # Content-Length 按编码后的原始字节计算，中文字符可能占多个字节。
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@contextmanager
def live_or_mock(mode: str, context_window: int | None, reserved_output: int | None):
    # 评测输入只用于当前实验，关闭额外追踪并通过临时环境变量给应用传入测试参数。
    env = {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"}
    selected_window = context_window or (4096 if mode == "mock" else None)
    selected_output = reserved_output or (512 if mode == "mock" else None)
    if selected_window:
        env["AGENT_CONTEXT_WINDOW"] = str(selected_window)
    if selected_output:
        env["AGENT_MAX_OUTPUT_TOKENS"] = str(selected_output)
    if mode == "live":
        with patch.dict(os.environ, env):
            yield create_app()
        return

    # 随机回环端口避免与正在运行的工作台冲突。临时覆盖云端地址和密钥，离开上下文后恢复。
    with ThreadingHTTPServer(("127.0.0.1", 0), MockCompletions) as server:
        server.context_window = selected_window
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            local_url = f"http://127.0.0.1:{server.server_port}/v1"
            env.update({"AGENT_MODE": "live", "OPENAI_API_KEY": "not-a-real-credential", "LLM_API_KEY": "not-a-real-credential",
                        "OPENAI_BASE_URL": local_url, "LLM_BASE_URL": local_url, "OPENAI_MODEL": "mock-evaluation-model",
                        "LLM_MODEL": "mock-evaluation-model", "NO_PROXY": "127.0.0.1"})
            with patch.dict(os.environ, env):
                yield create_app()
        finally:
            server.shutdown()
            worker.join(timeout=2)


def main() -> None:
    # 命令行默认走模拟模式。要求显式指定输出文件，使生成的记录可以独立归档与比较。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    parser.add_argument("--mode", choices=("live", "mock"), default="mock")
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--strategies", choices=STRATEGIES, nargs="+", default=list(STRATEGIES))
    parser.add_argument("--cases", choices=[case.id for case in ALL_CASES], nargs="+")
    parser.add_argument("--context-window", type=int)
    parser.add_argument("--reserved-output", type=int)
    parser.add_argument("--model-call-budget", type=int, default=42,
                        help="Stop scheduling after this many model attempts. An in-flight turn can use more.")
    args = parser.parse_args()
    args.strategies = list(dict.fromkeys(args.strategies))
    if args.model_call_budget < 1:
        parser.error("--model-call-budget must be positive")
    if any(value is not None and value < 1 for value in (args.context_window, args.reserved_output)):
        parser.error("token limits must be positive")

    # 对照实验复用 Flask 路由与智能体，只切换底层模型端点。统计结果明确标记用量来源。
    with live_or_mock(args.mode, args.context_window, args.reserved_output) as app:
        with app.test_client() as client:
            config = client.get("/api/config").get_json()
            if not config or config.get("mode") != "live":
                parser.error("the app is not in live/model mode; check the configured mode and API credentials")
            report = run(client, config, args)
    report["usage_source"] = "provider_reported" if args.mode == "live" else "scripted_mock_estimate"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": report["mode"], "rows": len(report["records"]), "halt_reason": report["halt_reason"],
                      "summary": report["summary"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
