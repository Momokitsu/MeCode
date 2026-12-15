"""驱动与协议无关的串行 Agent 循环。"""

from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field, replace

from mecode.config import (
    MAX_CONSECUTIVE_UNKNOWN,
    MAX_ITERATIONS,
    MAX_TOOL_WORKERS,
    PROJECT_ROOT,
)
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.conversation import (
    AgentEvent,
    AgentMode,
    Conversation,
    IterationStarted,
    LLMResponse,
    LoopComplete,
    RequestUsageTracker,
    ToolBatch,
    ToolCall,
    ToolExecuted,
    ToolResult,
    ToolStarted,
    UsageAccumulator,
    UsageUpdated,
)
from mecode.core.prompts import (
    ModeState,
    assemble_prompt_payload,
    build_mode_reminder,
    build_stable_system_prompt,
    detect_environment,
    render_environment_context,
)
from mecode.models.adapters import AnthropicAdapter, OpenAIAdapter
from mecode.models.client import LLMError
from mecode.models.connection import ModelConnection
from mecode.permissions import ApprovalCallback
from mecode.security import clean
from mecode.session.context import estimate
from mecode.session.history import Session
from mecode.tools.executor import execute_concurrent_batch
from mecode.tools.registry import ToolRegistry, execute_tool_call, is_tool_concurrency_safe


class AgentError(Exception):
    """Agent 调度失败，本轮已经停止。"""


def stream_agent_turn(
    adapter: OpenAIAdapter | AnthropicAdapter | ModelConnection,
    conversation: Conversation,
    user_text: str,
    *,
    tools: list[dict] | Callable[[], list[dict]],
    registry: ToolRegistry | None = None,
    session_context: tuple[str, ...],
    max_iterations: int = MAX_ITERATIONS,
    max_consecutive_unknown: int = MAX_CONSECUTIVE_UNKNOWN,
    cancel_token: CancellationToken | None = None,
    max_tool_workers: int = MAX_TOOL_WORKERS,
    mode_state: ModeState,
    system_extra: str = "",
    reserve_request=None,
    request_approval: ApprovalCallback | None = None,
) -> Iterator[AgentEvent]:
    """处理一轮用户输入，持续产生过程事件。"""
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations 必须为正整数")
    if type(max_consecutive_unknown) is not int or max_consecutive_unknown < 1:
        raise ValueError("max_consecutive_unknown 必须为正整数")
    if type(max_tool_workers) is not int or max_tool_workers < 1:
        raise ValueError("max_tool_workers 必须为正整数")

    mode = mode_state.mode
    system_prompt = build_stable_system_prompt() + system_extra

    if cancel_token is None:
        cancel_token = CancellationToken()
    requests_started = 0  # 用于取消事件：尚未发起请求时应为 0。

    persistent = isinstance(conversation, Session)
    if persistent:
        user_text = clean(user_text)
    messages = conversation.messages_for(user_text)
    has_reply = False
    total_calls = 0
    usage = UsageAccumulator()

    pending: ToolRound | None = None
    consecutive_unknown = 0

    def account_request(tracker: RequestUsageTracker):
        # 只对模型请求记账，后面的审批中断不能重复报告本次用量。
        snapshot = tracker.snapshot()
        if persistent:
            conversation.account(snapshot, tracker.final_received)
        return usage.add(snapshot, final=tracker.final_received)

    def checkpoint() -> None:
        if persistent and pending:
            conversation.save([*messages, *pending.messages(adapter)], pending=True)

    try:
        cancel_token.raise_if_cancelled()
        environment = detect_environment(
            registry.root if registry and registry.root else PROJECT_ROOT
        )
        request_context = (render_environment_context(environment),)

        for iteration in range(1, max_iterations + 1):
            cancel_token.raise_if_cancelled()  # 已取消就不开始下一次请求
            yield IterationStarted(iteration, max_iterations)
            cancel_token.raise_if_cancelled()  # 消费者收到事件后可能立即取消
            usage_tracker = RequestUsageTracker()

            mode_request = mode_state.prepare_request()
            # 连接可能在同一轮中断开，每次请求都重新获取可用工具。
            definitions = tools() if callable(tools) else tools
            reminders = (*request_context, build_mode_reminder(mode_request))
            if persistent:
                fixed = assemble_prompt_payload(
                    system_prompt=system_prompt,
                    messages=[],
                    tools=definitions,
                    session_context=session_context,
                    request_context=reminders,
                )
                messages = conversation.fit(messages, estimate(vars(fixed)), cancel_token)
            payload = assemble_prompt_payload(
                system_prompt=system_prompt,
                messages=messages,
                tools=definitions,
                session_context=session_context,
                request_context=reminders,
            )

            cancel_token.raise_if_cancelled()

            if persistent:
                payload = replace(
                    payload, messages=clean(payload.messages), tools=clean(payload.tools)
                )
                # 预算不足或准备阶段取消时，不把尚未发出的请求写成未完成会话。
                if reserve_request:
                    reserve_request(conversation.current + conversation.cfg.reserve)
                cancel_token.raise_if_cancelled()
                conversation.save(messages, pending=True)
            mode_state.mark_request_started(mode_request)
            requests_started += 1
            try:
                response = yield from adapter.stream_response(
                    payload.messages,
                    tools=payload.tools,
                    system_prompt=payload.system_prompt,
                    cancel_token=cancel_token,
                    usage_tracker=usage_tracker,
                )
            except (LLMError, KeyboardInterrupt):
                yield UsageUpdated(account_request(usage_tracker))
                raise
            except BaseException:
                account_request(usage_tracker)
                raise
            report = account_request(usage_tracker)
            if len({c.call_id for c in response.tool_calls}) != len(response.tool_calls):
                raise LLMError("同一批次出现重复调用 ID，已拒绝执行")
            mode_state.confirm_response(mode_request)

            has_reply = True
            if response.tool_calls:
                total_calls += len(response.tool_calls)
                pending = ToolRound(response)
                checkpoint()
            else:
                messages.append(response.assistant_message)

            yield UsageUpdated(report)
            cancel_token.raise_if_cancelled()  # 完整响应已登记，工具尚未执行

            if pending is None:
                yield LoopComplete(
                    iterations=iteration,
                    reason="completed",
                    usage=usage.snapshot(),
                )
                return

            if total_calls > 200:
                raise AgentError("本轮超过 200 次工具调用，剩余调用未执行")
            consecutive_unknown = yield from _execute_round(
                pending,
                registry=registry,
                mode=mode,
                cancel_token=cancel_token,
                max_tool_workers=max_tool_workers,
                request_approval=request_approval,
                checkpoint=checkpoint,
                consecutive_unknown=consecutive_unknown,
                max_consecutive_unknown=max_consecutive_unknown,
            )
            messages.extend(pending.messages(adapter))
            pending = None

            if consecutive_unknown >= max_consecutive_unknown:
                yield LoopComplete(
                    iterations=iteration,
                    reason="unknown_tool_limit",
                    usage=usage.snapshot(),
                )
                return

        yield LoopComplete(
            iterations=max_iterations,
            reason="max_iterations",
            usage=usage.snapshot(),
        )
    except AgentCancelled:
        yield LoopComplete(
            iterations=requests_started,
            reason="cancelled",
            usage=usage.snapshot(),
        )

    finally:
        if pending:
            messages.extend(pending.messages(adapter))
        if has_reply:
            conversation.replace_history(messages)
        elif persistent and requests_started:
            # 只撤掉本轮占位的问题，不丢失已收到的用量。
            conversation.save()


@dataclass
class ToolRound:
    """单次模型回复的执行进度。普通结束、检查点和异常收尾共用同一配对逻辑。"""

    response: LLMResponse
    executions: list[ToolExecuted] = field(default_factory=list)
    active_id: str | None = None

    def messages(self, adapter) -> list[dict]:
        known = {item.call.call_id: item for item in self.executions}
        ordered = []
        for call in self.response.tool_calls:
            execution = known.get(call.call_id)
            if execution is None:
                reason = (
                    "工具执行被中断，执行状态未知，禁止自动重试"
                    if call.call_id == self.active_id
                    else "本轮已停止，工具未执行"
                )
                execution = ToolExecuted(call, ToolResult(reason, is_error=True))
            ordered.append(execution)
        return [self.response.assistant_message, *adapter.build_result_messages(ordered)]


def _execute_round(
    pending: ToolRound,
    *,
    registry: ToolRegistry | None,
    mode: AgentMode,
    cancel_token: CancellationToken,
    max_tool_workers: int,
    request_approval: ApprovalCallback | None,
    checkpoint: Callable[[], None],
    consecutive_unknown: int,
    max_consecutive_unknown: int,
) -> Generator[AgentEvent, None, int]:
    """按批次执行并转发事件，返回连续未知工具次数。已取得结果先登记，后通知 UI。"""

    def hook(event, call, **details):
        if registry and registry.hook:
            registry.hook(event, call.name, cancel_token, **details)

    batches = partition_tool_calls(pending.response.tool_calls, registry=registry)

    for batch in batches:
        cancel_token.raise_if_cancelled()
        if consecutive_unknown >= max_consecutive_unknown:
            for call in batch.calls:
                result = ToolResult(
                    content="连续未知工具调用次数已达上限，本工具未执行", is_error=True
                )
                execution = ToolExecuted(call=call, result=result)
                pending.executions.append(execution)
                yield execution
            continue

        if batch.concurrent and len(batch.calls) > 1:
            for call in batch.calls:
                hook("PreToolUse", call, arguments=call.arguments_json)
                yield ToolStarted(call=call)
                cancel_token.raise_if_cancelled()  # 收到开始事件后取消，工具仍视为未执行
            outcome = execute_concurrent_batch(
                batch,
                cancel_token=cancel_token,
                max_workers=max_tool_workers,
                mode=mode,
                registry=registry,
            )
            pending.executions.extend(outcome.executions)
            checkpoint()
            pending.active_id = None
            for execution in outcome.executions:
                hook(
                    "PostToolUseFailure" if execution.result.is_error else "PostToolUse",
                    execution.call,
                    result=execution.result.content,
                )
                yield execution
            if outcome.interrupted:
                raise KeyboardInterrupt()
            if outcome.error is not None:
                raise AgentError(f"工具并发调度失败：{outcome.error}") from outcome.error

            cancel_token.raise_if_cancelled()

            # 正常完成的并发批次只包含已注册的读工具。
            consecutive_unknown = 0
        else:
            call = batch.calls[0]
            hook("PreToolUse", call, arguments=call.arguments_json)
            yield ToolStarted(call=call)
            cancel_token.raise_if_cancelled()  # 收到开始事件后取消，工具仍视为未执行

            def mark_execution_started() -> None:
                # 审批阶段还未执行，只有进入工具函数前才登记。
                pending.active_id = call.call_id
                checkpoint()

            result = execute_tool_call(
                call,
                cancel_token=cancel_token,
                mode=mode,
                request_approval=request_approval,
                on_execute=mark_execution_started,
                registry=registry,
            )
            if result.error_kind == "unknown_tool":
                consecutive_unknown += 1
            else:
                consecutive_unknown = 0

            execution = ToolExecuted(call=call, result=result)
            pending.executions.append(execution)
            pending.active_id = None
            checkpoint()
            hook(
                "PostToolUseFailure" if result.is_error else "PostToolUse",
                call,
                result=result.content,
            )
            yield execution
            cancel_token.raise_if_cancelled()  # 保留真实结果，阻止后续操作

    return consecutive_unknown


def partition_tool_calls(
    tool_calls: list[ToolCall],
    *,
    registry: ToolRegistry | None = None,
) -> list[ToolBatch]:
    """按原顺序分批，连续的并发安全调用合并为一批。"""
    batches: list[ToolBatch] = []

    for call in tool_calls:
        safe = is_tool_concurrency_safe(call.name, registry=registry)

        if safe and batches and batches[-1].concurrent:
            batches[-1].calls.append(call)
        else:
            batches.append(ToolBatch(concurrent=safe, calls=[call]))

    return batches
