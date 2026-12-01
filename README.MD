# MeCode

从零实现的 Python 编程智能体学习项目。使用 DeepSeek，支持 OpenAI Chat Completions 和 Anthropic Messages 两种兼容协议。

## 功能

- 终端多轮对话、流式输出、思考内容与完整消息历史保存。
- Agent 自动循环调用工具，支持多个工具调用、安全工具并发和累计 Token 用量。
- 提供 `read_file`、`write_file`、`edit_file`、`glob`、`grep`、`bash` 六个工具。
- 支持规划模式、请求次数上限、连续未知工具上限和用户取消。
- 文件工具受项目路径边界检查；写入、编辑需单次审批，Bash 按危险检测、精确用户规则和审批处理。

## 启动

```powershell
conda activate MeCode
cd E:\Dev\MeCode
python -m pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
$env:MECODE_PROTOCOL = "openai"  # 可选 openai 或 anthropic
python main.py
```

已验证环境为 Python 3.11.18；写入路径检查需要 `os.path.ALLOW_MISSING`。仅使用流式请求，模型名、服务地址和共用配置在 `config.py`，Git Bash 路径在 `tools/bash.py`。依赖版本固定在根目录 `requirements.txt`。

## 操作

- `/plan`：规划模式，仅允许读取和搜索，计划输出到终端。
- `/do`：执行模式，恢复全部工具；切换本身不执行历史计划。
- 审批时 Y 允许一次，N / Enter 拒绝；拒绝只针对当前操作，非交互终端默认拒绝需要审批的操作。
- Esc：请求取消本轮，收尾后继续输入。
- Ctrl+C：中断并退出；`/exit`、`/quit`、`/q` 可在输入阶段退出。

权限根目录和 Bash 用户规则在 `config.py` 配置。当前权限检查属于应用层控制，未实现 OS 级沙箱或会话授权；单次批准不会自动保存为永久规则。

## 测试

```powershell
python -m unittest discover -s tests -v
```


