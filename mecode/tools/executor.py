"""执行允许并发的工具批次，不操作 UI 或对话历史。"""

from concurrent.futures import (
    FIRST_COMPLETED,
    CancelledError,
    Future,
    ThreadPoolExecutor,
    wait,
)

from mecode.config import MAX_TOOL_WORKERS, TOOL_POLL_INTERVAL
from mecode.core.cancellation import AgentCancelled, CancellationToken
from mecode.core.conversation import (
    AgentMode,
    BatchExecutionResult,
    ToolBatch,
    ToolCall,
    ToolExecuted,
    ToolResult,
)
from mecode.tools.registry import (
    ToolRegistry,
    execute_tool_call,
    is_tool_concurrency_safe,
)


def _execute_one(
    call: ToolCall,
    cancel_token: CancellationToken,
    mode: AgentMode = AgentMode.DEFAULT,
    registry: ToolRegistry | None = None,
) -> ToolExecuted:
    """在线程中执行一次调用，将普通工具异常转换为反馈。"""
    try:
        result = execute_tool_call(
            call,
            cancel_token=cancel_token,
            mode=mode,
            registry=registry,
        )
    except AgentCancelled:
        result = ToolResult(
            content="工具调用已取消",
            is_error=True,
        )
    except Exception as exc:
        result = ToolResult(
            content=f"工具执行异常：{type(exc).__name__}: {exc}",
            is_error=True,
        )

    return ToolExecuted(call=call, result=result)


def execute_concurrent_batch(
    batch: ToolBatch,
    *,
    cancel_token: CancellationToken,
    max_workers: int = MAX_TOOL_WORKERS,
    mode: AgentMode = AgentMode.DEFAULT,
    registry: ToolRegistry | None = None,
) -> BatchExecutionResult:
    """并发执行一个安全批次，收尾后按调用顺序返回全部结果。"""
    if type(max_workers) is not int or max_workers <= 0:
        raise ValueError("max_workers 必须为正整数")
    if batch.concurrent is not True:
        raise ValueError("batch.concurrent 必须为 True")
    for call in batch.calls:
        if not is_tool_concurrency_safe(call.name, registry=registry):
            raise ValueError(f"工具 {call.name} 不能并行")
    mode = AgentMode(mode)
    calls = batch.calls
    if not calls:
        return BatchExecutionResult(executions=[])

    results: list[ToolExecuted | None] = [None] * len(calls)
    futures: dict[Future[ToolExecuted], int] = {}  # futures 保存“Future → 原调用下标”。
    interrupted = False
    error: Exception | None = None
    executor: ThreadPoolExecutor | None = None

    try:
        cancel_token.raise_if_cancelled()
        # 创建失败也进入统一异常处理；提前取消时不创建线程池。
        executor = ThreadPoolExecutor(max_workers=max_workers)
        for index, call in enumerate(calls):
            cancel_token.raise_if_cancelled()
            future = executor.submit(_execute_one, call, cancel_token, mode, registry)
            futures[future] = index

        pending = set(futures)
        while pending:
            cancel_token.raise_if_cancelled()
            done, pending = wait(pending, timeout=TOOL_POLL_INTERVAL, return_when=FIRST_COMPLETED)

            for future in done:
                index = futures[future]
                if not future.cancelled():
                    results[index] = future.result()
    except AgentCancelled:
        cancel_token.cancel()
    except KeyboardInterrupt:
        interrupted = True
        cancel_token.cancel()
    except Exception as exc:
        error = exc
        cancel_token.cancel()
    finally:
        if executor is not None:
            if cancel_token.is_cancelled:  # 回收线程
                for future in futures:
                    future.cancel()

            # 收尾期间收到 Ctrl+C，也先回收工作线程，再把中断状态交给调用方。
            while True:
                try:
                    executor.shutdown(wait=True, cancel_futures=True)
                    break
                except KeyboardInterrupt:
                    interrupted = True
                    cancel_token.cancel()
                    for future in futures:
                        future.cancel()

        for future, index in futures.items():  # 收集结果
            if results[index] is not None:
                continue
            try:
                results[index] = future.result()
            except CancelledError:
                # 保留 None，随后统一补“未执行”结果。
                pass
            except KeyboardInterrupt:
                interrupted = True
                cancel_token.cancel()
                results[index] = ToolExecuted(
                    call=calls[index],
                    result=ToolResult(
                        content="工具执行被中断，状态未知",
                        is_error=True,
                    ),
                )
            except Exception as exc:
                if error is None:
                    error = exc
                cancel_token.cancel()
                results[index] = ToolExecuted(
                    call=calls[index],
                    result=ToolResult(
                        content=f"工具任务异常：{type(exc).__name__}: {exc}",
                        is_error=True,
                    ),
                )

        # 补齐未执行项
        executions: list[ToolExecuted] = []
        for index, call in enumerate(calls):
            execution = results[index]
            if execution is None:
                execution = ToolExecuted(
                    call=call,
                    result=ToolResult(content="本轮已取消，工具未执行", is_error=True),
                )
            executions.append(execution)

    return BatchExecutionResult(executions, interrupted, error)
