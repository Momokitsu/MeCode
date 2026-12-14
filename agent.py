"""驱动与协议无关的串行 Agent 循环。"""


from dataclasses import replace
from collections.abc import Callable, Iterator

from cancellation import AgentCancelled, CancellationToken
from config import (
    MAX_CONSECUTIVE_UNKNOWN,
    MAX_ITERATIONS,
    MAX_TOOL_WORKERS,
    PROJECT_ROOT,
)
from conversation import (
    AgentEvent,
    Conversation,
    IterationStarted,
    LLMResponse,
    LoopComplete,
    ToolExecuted,
    ToolResult,
    ToolStarted,
    UsageAccumulator,
    UsageUpdated,
    ToolBatch,
    ToolCall,
    RequestUsageTracker
)
from llm import LLMError
from sessions import Session, clean, estimate
from permissions import ApprovalCallback
from prompts import (
    ModeState,
    assemble_prompt_payload,
    build_mode_reminder,
    build_stable_system_prompt,
    detect_environment,
    render_environment_context,
)
from protocol_adapters import AnthropicAdapter, OpenAIAdapter
from tool_executor import execute_concurrent_batch
from tools.registry import ToolRegistry, execute_tool_call, is_tool_concurrency_safe


class AgentError(Exception):
    """Agent 调度失败，本轮已经停止。"""


def stream_agent_turn(
    adapter: OpenAIAdapter | AnthropicAdapter,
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
    request_approval: ApprovalCallback | None = None
) -> Iterator[AgentEvent]:
    """处理一轮用户输入，持续产生过程事件。"""
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations 必须为正整数")
    if (
        type(max_consecutive_unknown) is not int
        or max_consecutive_unknown < 1
    ):
        raise ValueError("max_consecutive_unknown 必须为正整数")
    if (
        type(max_tool_workers) is not int
        or max_tool_workers < 1
    ):
        raise ValueError("max_tool_workers 必须为正整数")

    mode = mode_state.mode
    system_prompt = build_stable_system_prompt() + system_extra

    if cancel_token is None:
        cancel_token = CancellationToken()
    requests_started = 0 # 用于取消事件：尚未发起请求时应为 0。
    request_in_progress = False

    persistent = isinstance(conversation, Session)
    if persistent:
        user_text = clean(user_text)
    messages = conversation.messages_for(user_text)
    reply_messages: list[dict] = []
    total_calls = 0
    usage = UsageAccumulator()

    # 区分已完成、执行中断和尚未执行的工具调用，并在异常退出时维护消息历史的完整性。
    pending_response: LLMResponse | None = None # 原始工具调用计划
    executions: list[ToolExecuted] = [] # 已收集的执行结果
    active_call_id: str | None = None # 当前执行位置
    consecutive_unknown = 0 # 未知工具次数

    def checkpoint():
        # 每个副作用前后都写入配对结果。异常退出不会自动重放未知调用。
        if persistent and pending_response:
            known = {e.call.call_id: e for e in executions}
            batch = [known.get(c.call_id) or ToolExecuted(c, ToolResult(
                "异常退出，执行状态未知，禁止自动重试" if c.call_id == active_call_id else "未执行", True))
                for c in pending_response.tool_calls]
            conversation.save([*messages, pending_response.assistant_message,
                               *adapter.build_result_messages(batch)], pending=True)

    def hook(event, call, **details):
        if registry and registry.hook:
            registry.hook(event, call.name, cancel_token, **details)

    try:
        cancel_token.raise_if_cancelled()
        environment = detect_environment(registry.root if registry and registry.root else PROJECT_ROOT)
        request_context = (
            render_environment_context(environment),
        )

        for iteration in range(1, max_iterations + 1):
            cancel_token.raise_if_cancelled() # 已取消就不开始下一次请求
            yield IterationStarted(iteration, max_iterations)
            cancel_token.raise_if_cancelled() # 消费者收到事件后可能立即取消
            usage_tracker = RequestUsageTracker()

            mode_request = mode_state.prepare_request()
            definitions = tools() if callable(tools) else tools
            if persistent:
                fixed = assemble_prompt_payload(system_prompt=system_prompt, messages=[], tools=definitions,
                    session_context=session_context, request_context=(*request_context, build_mode_reminder(mode_request)))
                messages = conversation.fit(messages, estimate(vars(fixed)), cancel_token)
                conversation.save(messages, pending=True)
                if reserve_request:
                    reserve_request(conversation.current + conversation.cfg.reserve)
            payload = assemble_prompt_payload(
                system_prompt=system_prompt,
                messages=messages,
                # 同一轮中服务也可能断开，每次模型请求都重新查看可用工具。
                tools=definitions,
                session_context=session_context,
                request_context=(
                    *request_context, # 本轮环境正文
                    build_mode_reminder(mode_request),
                )
            )

            cancel_token.raise_if_cancelled()

            if persistent:
                payload = replace(payload, messages=clean(payload.messages), tools=clean(payload.tools))
            mode_state.mark_request_started(mode_request)
            requests_started += 1
            request_in_progress = True
            response = yield from adapter.stream_response(
                payload.messages, tools=payload.tools, system_prompt=payload.system_prompt, cancel_token=cancel_token, usage_tracker=usage_tracker
            )
            request_in_progress = False
            if persistent:
                conversation.account(usage_tracker.snapshot(), usage_tracker.final_received)
            if len({c.call_id for c in response.tool_calls}) != len(response.tool_calls):
                raise LLMError("同一批次出现重复调用 ID，已拒绝执行")
            mode_state.confirm_response(mode_request)

            report = usage.add(usage_tracker.snapshot(), final=usage_tracker.final_received)

            if response.tool_calls: # 登记 pending_response，并清空 executions
                total_calls += len(response.tool_calls)
                pending_response = response
                executions = []
                checkpoint()
            else: # 将完整助手消息加入 reply_messages。
                reply_messages.append(response.assistant_message)
                messages.append(response.assistant_message)

            yield UsageUpdated(report)
            cancel_token.raise_if_cancelled() # 完整响应已登记，工具尚未执行

            if not response.tool_calls:
                yield LoopComplete(
                    iterations=iteration,
                    reason="completed",
                    usage=usage.snapshot(),
                )
                return

            if total_calls > 200:
                raise AgentError("本轮超过 200 次工具调用，剩余调用未执行")
            stop_for_unknown = False
            batches = partition_tool_calls(pending_response.tool_calls, registry=registry)

            for batch in batches:
                cancel_token.raise_if_cancelled()
                if stop_for_unknown:
                    for call in batch.calls:
                        result = ToolResult(
                            content="连续未知工具调用次数已达上限，本工具未执行",
                            is_error=True
                        )
                        execution = ToolExecuted(call=call, result=result)
                        executions.append(execution)
                        yield execution
                    continue

                if batch.concurrent and len(batch.calls) > 1:
                    for call in batch.calls:
                        hook("PreToolUse", call, arguments=call.arguments_json)
                        yield ToolStarted(call=call)
                        cancel_token.raise_if_cancelled()# 收到开始事件后取消，工具仍视为未执行
                    outcome = execute_concurrent_batch(batch, cancel_token=cancel_token,
                                                       max_workers=max_tool_workers, mode=mode, registry=registry)
                    executions.extend(outcome.executions)
                    checkpoint()
                    active_call_id = None
                    for execution in outcome.executions:
                        hook("PostToolUseFailure" if execution.result.is_error else "PostToolUse",
                             execution.call, result=execution.result.content)
                        yield execution
                    if outcome.interrupted:
                        raise KeyboardInterrupt()
                    if outcome.error is not None:
                        raise AgentError(
                            f"工具并发调度失败：{outcome.error}"
                        ) from outcome.error

                    cancel_token.raise_if_cancelled()

                    # 正常完成的并发批次只包含已注册的读工具。
                    consecutive_unknown = 0
                else:
                    call = batch.calls[0]
                    hook("PreToolUse", call, arguments=call.arguments_json)
                    yield ToolStarted(call=call)
                    cancel_token.raise_if_cancelled()# 收到开始事件后取消，工具仍视为未执行
                    def mark_execution_started() -> None:
                        nonlocal active_call_id
                        # 审批阶段还未执行，只有进入工具函数前才登记。
                        active_call_id = call.call_id
                        checkpoint()

                    result = execute_tool_call(
                        call,
                        cancel_token=cancel_token,
                        mode=mode,
                        request_approval=request_approval,
                        on_execute=mark_execution_started,
                        registry=registry,
                    )
                    # 根据 error_kind 更新 consecutive_unknown
                    if result.error_kind=="unknown_tool":
                        consecutive_unknown += 1
                    else:
                        consecutive_unknown=0
                    if consecutive_unknown==max_consecutive_unknown:
                        stop_for_unknown=True

                    execution = ToolExecuted(call=call, result=result)
                    executions.append(execution)
                    active_call_id = None
                    checkpoint()
                    hook("PostToolUseFailure" if result.is_error else "PostToolUse", call, result=result.content)
                    yield execution
                    cancel_token.raise_if_cancelled() # 保留真实结果，阻止后续操作

            # 将这一批完整消息同时加入 messages 和 reply_messages 并清除 pending_response。
            batch_messages = [
                response.assistant_message,
                *adapter.build_result_messages(executions),
            ]
            messages.extend(batch_messages)
            reply_messages.extend(batch_messages)
            pending_response = None

            if stop_for_unknown:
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
        if request_in_progress:
            if persistent:
                conversation.account(usage_tracker.snapshot(), usage_tracker.final_received)
            usage.add(
                usage_tracker.snapshot(),
                final=usage_tracker.final_received,
            )
            request_in_progress = False

        yield LoopComplete(
            iterations=requests_started,
            reason="cancelled",
            usage=usage.snapshot(),
        )

    except (LLMError, KeyboardInterrupt):
        if request_in_progress:
            if persistent:
                conversation.account(usage_tracker.snapshot(), usage_tracker.final_received)
            report = usage.add(
                usage_tracker.snapshot(),
                final=usage_tracker.final_received,
            )
            request_in_progress = False
            yield UsageUpdated(report)

        raise
    finally:
        if pending_response is not None:
            results_by_id = {
                execution.call.call_id: execution
                for execution in executions
            }
            completed_executions: list[ToolExecuted] = []

            for call in pending_response.tool_calls:
                if call.call_id in results_by_id:
                    execution = results_by_id[call.call_id]
                else:
                    content = (
                        "工具执行被中断，执行状态未知"
                        if call.call_id == active_call_id
                        else "本轮已停止，工具未执行"
                    )
                    execution = ToolExecuted(
                        call=call,
                        result=ToolResult(content=content, is_error=True),
                    )
                completed_executions.append(execution)

            messages.extend([pending_response.assistant_message, *adapter.build_result_messages(completed_executions)])
            reply_messages.extend([
                pending_response.assistant_message,
                *adapter.build_result_messages(completed_executions),
            ])

        if persistent:
            if reply_messages:
                conversation._history = messages
            conversation.save()
        elif reply_messages:
            conversation.record_turn_messages(
                user_text, reply_messages
            )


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
