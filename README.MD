# MeCode

从零实现的 Python 编程智能体学习项目。使用 DeepSeek，支持 OpenAI Chat Completions 和 Anthropic Messages 两种兼容协议。

## 功能

- 终端多轮对话、流式输出、思考内容与完整消息历史保存。
- Agent 自动循环调用工具，支持多个工具调用、安全工具并发和累计 Token 用量。
- 提供 `read_file`、`write_file`、`edit_file`、`glob`、`grep`、`bash` 六个工具。
- 支持规划模式、请求次数上限、连续未知工具上限和用户取消。

## 启动

```powershell
conda activate MeCode
cd E:\Dev\MeCode
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
$env:MECODE_PROTOCOL = "openai"  # 可选 openai 或 anthropic
python main.py
```

Python 环境为 3.11，当前模型为 `deepseek-flash`，仅使用流式请求。共用配置在 `config.py`，客户端配置在 `llm.py`，Git Bash 路径在 `tools/bash.py`。

## 操作

- `/plan`：规划模式，仅允许读取和搜索，计划输出到终端。
- `/do`：执行模式，恢复全部工具；切换本身不执行历史计划。
- Esc：请求取消本轮，收尾后继续输入。
- Ctrl+C：中断并退出；`/exit`、`/quit`、`/q` 可在输入阶段退出。
