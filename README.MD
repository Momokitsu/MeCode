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

源码运行可使用 `python -m pip install -r requirements.txt` 和 `python main.py`。默认工作区为启动目录。`mecode --resume` 恢复最近会话，`mecode -p "问题"` 非交互执行一次。模型请求可能计费。纯本地查询无需密钥。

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

## 测试与源码学习

```powershell
python -B -m unittest discover -s tests -v
python -m pip check
```

[源码阅读指南](docx/源码阅读指南.md) · [全部命令与配置](docx/启动配置与命令.md) · [测试与验收边界](docx/测试与验收.md) · [开发进度](docx/开发进度.md)
