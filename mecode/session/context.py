"""计算请求预算并沿协议安全边界压缩历史。"""

import json


def estimate(value) -> int:
    """以 UTF-8 字节数估算，包含工具定义与 JSON 开销，实际费用只用 SDK 数据。"""
    return len(json.dumps(value, ensure_ascii=False).encode()) // 2 + 8


def compact(messages: list[dict], *, keep=2, limit=1600) -> list[dict]:
    """只在普通用户问题或完整工具批次的边界切分，摘要不复制签名或思考。"""
    starts = [
        i
        for i, m in enumerate(messages)
        if m["role"] == "user"
        and isinstance(m["content"], str)
        and not m["content"].startswith("[历史摘要]\n")
    ]
    if len(starts) > keep:
        cut = starts[-keep]
    elif keep == 1:
        # 超长单轮内保留本轮目标及最后一个完整工具批次。
        batches = [
            i
            for i, m in enumerate(messages)
            if m["role"] == "assistant"
            and (
                m.get("tool_calls")
                or isinstance(m["content"], list)
                and any(b["type"] == "tool_use" for b in m["content"])
            )
        ]
        if len(batches) < 2:
            return messages
        cut = batches[-1]
    else:
        return messages
    lines = []
    for m in messages[:cut]:
        body = m["content"] or ""
        if isinstance(body, list):
            body = " ".join(
                str(b.get("text") or b.get("name") or b.get("content", ""))[:180]
                for b in body
                if b["type"] in ("text", "tool_use", "tool_result")
            )
        for call in m.get("tool_calls", []):
            body += " " + call["function"]["name"]
        lines.append(m["role"] + " " + body.removeprefix("[历史摘要]\n")[:480])
    summary = "\n".join(lines)
    if len(summary) > limit:
        summary = summary[: limit // 3] + "\n…\n" + summary[-limit * 2 // 3 :]
    if starts and cut > starts[-1]:
        summary += "\n当前目标 " + messages[starts[-1]]["content"][:500]
    return [{"role": "user", "content": "[历史摘要]\n" + summary}, *messages[cut:]]


def fit_messages(
    messages: list[dict], overhead: int, budget: int, *, manual: bool, before_compact=None
) -> tuple[list[dict], int]:
    """返回可用历史及估计用量，预算不足时不改动原消息。"""
    used = overhead + estimate(messages)
    if not manual and used <= budget:
        return messages, used
    if before_compact:
        before_compact()
    limit = min(1600, max(256, budget // 5))
    # 先保留两轮，再保留一轮。最后一次处理单轮中的多个工具批次。
    for keep in (2, 1, 1):
        candidate = compact(messages, keep=keep, limit=limit)
        used = overhead + estimate(candidate)
        if used <= budget:
            return candidate, used
        messages = candidate
    raise ValueError("上下文不足，历史已保留。请缩短问题、减少工具或增加窗口")
