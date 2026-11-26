# MeCode

从零实现的 Python 编程智能体学习项目，使用 DeepSeek，支持 OpenAI Chat Completions 和 Anthropic Messages 两种兼容协议。

## 当前功能

- 终端多轮对话、流式输出、Token 用量统计和异常处理。
- 六个工具支持参数校验、流式工具参数拼接、本地执行、按调用 ID 回传结果，以及思考内容和完整消息历史保存。
- 每轮支持一次本地工具执行和一次结果回传，最多发送两次模型请求。结果回传后的请求设置工具选择为 `none`，由模型生成最终回复。
- 第一次回复包含多条工具调用时会报告错误，通用 Agent 循环待实现。
- 终端分别显示工具执行结果和模型正文，工具结果预览前 10 行，模型请求使用完整结果。
- 对话历史保存在当前进程内，整轮成功后才写入。工具已执行而后续模型请求失败时，该工具产生的文件改动仍然生效。

## 配置与启动

在当前终端中将环境变量 DEEPSEEK_API_KEY 设置 API key。

```powershell
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
$env:MECODE_PROTOCOL = "openai"
```

在 MeCode Conda 环境启动终端界面。

```powershell
conda activate MeCode
cd E:\Dev\MeCode
python main.py
```

`MECODE_PROTOCOL` 默认是 `openai`，可选值为 `openai` 和 `anthropic`。切换协议后重新启动程序。

```powershell
$env:MECODE_PROTOCOL = "anthropic"
python main.py
```

客户端配置均在 `llm.py` 中，当前模型是 `deepseek-flash`。OpenAI 兼容地址为 `https://api.deepseek.com`，Anthropic 兼容地址为 `https://api.deepseek.com/anthropic`。终端工具回合使用思考模式，流式读取并保存对应协议的思考内容。

Bash 执行路径在 `tools/bash.py` 的 `BASH_EXECUTABLE` 中配置。项目根目录 `PROJECT_ROOT` 和搜索排除目录 `SKIP_DIRS` 在根目录 `config.py` 中配置。

输入 `/exit`、`/quit` 或 `/q` 退出，`Ctrl+C` 也可结束输入。

## 工具

| 工具 | 参数 | 行为 |
| --- | --- | --- |
| `read_file` | 必填 `path`，可选 `offset=0`、`limit=200` | 读取 UTF-8 文本并添加原始行号，`offset` 表示跳过的行数 |
| `write_file` | 必填 `path`、`content` | 完整覆盖写入 UTF-8 内容，自动创建父目录，返回写入字节数，空内容会清空文件 |
| `edit_file` | 必填 `path`、`old_string`、`new_string` | 原文必须非空且唯一匹配，空新文本表示删除，写入后返回附近带行号的内容 |
| `glob` | 必填 `pattern`，可选 `path` | 按文件名模式递归查找，默认项目根目录，按修改时间倒序返回最多 200 个相对路径 |
| `grep` | 必填 `pattern`，可选 `path`、`include="**/*"` | 用正则搜索文件内容，支持单文件或目录，返回路径、行号和匹配内容，合计最多 100 条 |
| `bash` | 必填 `command`，可选 `timeout=30` | 使用 Git Bash 执行命令，合并输出并返回退出码，超时范围为 1～600 秒 |

文件工具的 `path` 使用绝对路径。`glob` 和 `grep` 省略 `path` 时搜索项目根目录，并排除 `.git`、`node_modules`、`.idea`、`vendor`、`__pycache__`、`.venv` 和 `venv` 等目录中的结果。读取、编辑和搜索采用文件前 512 字节是否含 NUL 的方式识别二进制文件，文本以 UTF-8 解码。

`bash` 使用 Bash 命令和路径语法，例如 `pwd` 返回 `/e/Dev/MeCode`。非零退出码会随结果交给模型，超时或启动失败返回工具错误。输出超过 10000 字符时保留前 2000 和后 8000 字符。

## 实际验收

正常启动后逐轮输入，每个请求执行一个工具动作。

```text
调用 glob 查找项目中的所有 Python 文件，pattern 为 **/*.py
调用 grep，在项目 Python 文件中搜索 def main，include 为 **/*.py
调用 write_file，向 E:\Dev\MeCode\note.txt 写入“你好，MeCode”
调用 read_file，读取 E:\Dev\MeCode\note.txt
调用 edit_file，将 E:\Dev\MeCode\note.txt 中的“你好”替换为“欢迎”
调用 bash 执行 pwd
调用 bash 执行 exit 3 并解释结果
调用 bash，command 为 sleep 5，timeout 为 1
```

工具边框显示名称、参数、状态和结果，随后模型继续回答。`exit 3` 的结果应包含退出码 `3`。`sleep 5` 配合 `timeout=1` 应返回超时错误，之后可以继续输入。

工具回合的 Token 用量合计本轮两次请求，任一次缺少用量时，对应合计显示为“未知”。

## 代码结构

```text
MeCode/
├── main.py                 # 输入循环和两种协议的单轮工具回合
├── llm.py                  # DeepSeek 客户端与流解析
├── conversation.py         # 历史消息和内部事件数据类型
├── config.py               # 项目根目录和搜索排除目录
├── terminal_ui.py          # 输入、Markdown 正文和工具结果显示
├── tools/
│   ├── __init__.py         # 汇总注册六个工具
│   ├── registry.py         # 按名称执行、参数 JSON 解析和协议格式转换
│   ├── readfile.py         # 读取工具及其 TOOL 定义
│   ├── writefile.py        # 写入工具及其 TOOL 定义
│   ├── editfile.py         # 编辑工具及其 TOOL 定义
│   ├── globfile.py         # 文件名搜索及其 TOOL 定义
│   ├── grepfile.py         # 内容搜索及其 TOOL 定义
│   └── bash.py             # Git Bash 执行及其 TOOL 定义
├── README.MD
└── .gitignore
```

每个工具模块末尾的 `TOOL` 字典保存 `name`、`description`、`input_schema` 和 `execute`。`execute` 指向该模块的 `_run_…` 包装函数，负责运行时参数校验和错误转换。`tools/__init__.py` 导入这些字典并按名称建立 `TOOLS` 注册表。

共用入口从 `tools.registry` 导入，下面展示了获取工具描述的用法。

```python
from tools.registry import build_tools, execute_tool

definitions = build_tools("openai")
```

`build_tools()` 将同一份定义转换成 OpenAI 的 `function.parameters` 或 Anthropic 的 `input_schema`。增加工具时，在模块内完成本地函数、包装和 `TOOL` 定义，再将定义加入 `tools/__init__.py`。
