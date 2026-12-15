# MeCode

使用 Python 自行实现 Agent 循环的 Windows 终端编程助手。支持 DeepSeek 的 OpenAI Chat Completions 和 Anthropic Messages 两种兼容协议，保留流式正文、思考块、工具调用与配对结果。

- 代码阅读、搜索、差异预览、审批写入、文件检查点、安全撤销和 Git Bash。
- 会话恢复、上下文预算、本地摘要、按需读取长输出、项目说明与长期记忆。
- 多个 stdio / Streamable HTTP MCP 服务、按需技能与需授权的 Hook。
- 单层子任务、共享任务板、成员消息、独立 Git Worktree 和经确认的快进集成。

## 安装和启动

使用 Windows、Python 3.11.18、Git for Windows。默认 Git Bash 位于 `C:\Program Files\Git\bin\bash.exe`。在项目根目录运行以下命令。

```powershell
conda activate MeCode
python -m pip install .
mecode -p /help
$env:DEEPSEEK_API_KEY = "<在本机设置密钥>"
$env:MECODE_PROTOCOL = "openai"  # 或 anthropic
mecode -C E:\Dev\MeCode
```

源码运行可使用 `python -m pip install -r requirements.txt`，然后运行 `python main.py` 或 `python -m mecode`。默认工作区为启动目录。`mecode --resume` 恢复最近会话，`mecode -p "问题"` 非交互执行一次。模型请求可能计费。纯本地查询无需密钥。

从旧版升级时，重新运行 `python -m pip install .` 更新命令入口。引用内部模块的脚本需要改用包路径，例如 `from mecode.core.agent import stream_agent_turn`。手动配置过演示服务时，把脚本路径改为 `mecode/MCP/demo_server.py`。

## 源码结构

```text
main.py                 源码启动入口
mecode/
├── cli/                参数、会话切换、斜杠命令、终端界面
├── core/               Agent 循环、消息与事件、提示词、取消
├── models/             模型连接、SDK 客户端和协议适配
├── session/            历史快照、上下文预算、长结果分页
├── tools/              工具注册、执行、搜索、文件变更与撤销
├── MCP/                服务连接、工具适配、演示服务
├── extensions/         记忆、技能、Hook
├── team/               任务调度、子任务执行、Git 工作树
├── config.py           默认常量
├── settings.py         用户、项目、环境变量和命令行配置
├── permissions.py      文件与命令权限
├── security.py         脱敏、子进程环境和端点检查
└── storage.py          原子写入与 JSON 读写
tests/                  离线回归和 MCP 测试夹具
```

从 [cli/app.py](mecode/cli/app.py) 的 `_chat` 开始跟踪一次输入。[commands.execute](mecode/cli/commands.py) 处理本地命令，把需要模型回答的文本交给 [stream_agent_turn](mecode/core/agent.py)。模型发起工具调用后，[ToolRegistry](mecode/tools/registry.py) 负责查找和权限检查。`ToolRound.messages` 按原始调用顺序配对结果，供下一次请求和 [会话恢复](mecode/session/history.py) 使用。

## 配置和交互

用户配置为 `~/.mecode/config.toml`，可通过 MECODE_HOME 指定其他数据目录。项目配置为 `.mecode/config.toml`，项目说明放在根目录 `MECODE.md`。最小用户配置如下。

```toml
protocol = "openai"
model = "deepseek-flash"
base_url = "https://api.deepseek.com"
window = 65536
reserve = 4096
```

`/help` 查看全部命令。`/plan` 仅允许读取和搜索，`/do` 恢复执行。`/context` 查看占用，`/usage` 查看消耗，`/history` 查看会话，`/changes` 查看改动，`/undo` 申请撤销。Enter 提交，Alt+Enter 换行，Tab 补全。Esc 取消本轮，Ctrl+C 或 `/exit` 退出。

MCP 默认关闭。设置 `$env:MECODE_MCP_DEMO = "1"` 后重启可申请启动本地 demo。启动与每次调用分开审批。非交互默认拒绝需要确认的操作。会话和检查点存储为本地明文。应用层权限不能隔离外部程序的文件和网络访问，请只批准可信命令。

## 测试与源码

```powershell
python -B -m unittest discover -s tests -v
python -m pip check
```
