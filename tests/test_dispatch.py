"""检查命令表和模型工具结果的分发边界。"""

import unittest
from unittest.mock import Mock

from mecode.cli.commands import ALIASES, COMMANDS, execute, resolve
from mecode.core.agent import ToolRound
from mecode.core.conversation import LLMResponse, ToolCall, ToolExecuted, ToolResult
from mecode.models.adapters import AnthropicAdapter, OpenAIAdapter


class DispatchTests(unittest.TestCase):
    def test_aliases_resolve_to_registered_help(self):
        app = Mock()
        self.assertTrue(set(COMMANDS).isdisjoint(ALIASES))
        self.assertEqual(sum(len(c.aliases) for c in COMMANDS.values()), len(ALIASES))
        for alias, name in ALIASES.items():
            with self.subTest(alias=alias):
                self.assertEqual(resolve("/" + alias), name)
                self.assertIsNone(execute(app, "/? " + alias))
                self.assertTrue(app.ui.show_status.call_args.args[0].startswith("/" + name + " "))
        self.assertEqual(execute(app, "hello"), "hello")

    def test_bad_arguments_show_command_usage(self):
        for line in [
            "/tasks claim 1",
            "/tasks add reader",
            "/tasks send 1",
            "/tasks wait",
            "/team add",
            "/agents remove a b",
        ]:
            app = Mock()
            with self.subTest(line=line), self.assertRaises(ValueError) as error:
                execute(app, line)
            self.assertEqual(str(error.exception), COMMANDS[resolve(line.split()[0])].usage)
            self.assertFalse(app.team.mock_calls)

    def test_interrupted_round_pairs_completed_active_and_pending(self):
        calls = [ToolCall("read_file", "{}", str(i)) for i in range(4)]
        response = LLMResponse({"role": "assistant", "content": ""}, calls)
        progress = ToolRound(
            response,
            [ToolExecuted(calls[i], ToolResult("result" + str(i))) for i in (1, 0)],
            active_id="2",
        )
        for adapter in (OpenAIAdapter(Mock()), AnthropicAdapter(Mock())):
            with self.subTest(adapter=type(adapter).__name__):
                assistant, *results = progress.messages(adapter)
                self.assertEqual(assistant, response.assistant_message)
                if isinstance(adapter, AnthropicAdapter):
                    results = results[0]["content"]
                    self.assertEqual([r["is_error"] for r in results], [False, False, True, True])
                    self.assertEqual([r["tool_use_id"] for r in results], ["0", "1", "2", "3"])
                else:
                    self.assertEqual([r["tool_call_id"] for r in results], ["0", "1", "2", "3"])
                self.assertEqual([r["content"] for r in results[:2]], ["result0", "result1"])
                self.assertIn("状态未知", results[2]["content"])
                self.assertIn("未执行", results[3]["content"])
        self.assertEqual(len(progress.executions), 2)
