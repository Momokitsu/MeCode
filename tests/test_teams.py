"""只在临时 Git 仓库中检查独立任务、预算、审批和回收。"""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mecode.core.cancellation import CancellationToken
from mecode.core.conversation import StreamEnd, TextDelta, TokenUsage, ToolCall
from mecode.models.adapters import OpenAIAdapter
from mecode.settings import Settings
from mecode.team.scheduler import Team
from mecode.team.worktrees import Worktrees, git


class Model:
    def __init__(self, path=None):
        self.path = path
        self.seen = []

    def stream_answer(self, messages, *, usage_tracker, tools, **kwargs):
        self.seen.append((messages, tools))
        usage_tracker.observe(TokenUsage(10, 1, 0, 10), final=True)
        if self.path and len(self.seen) == 1:
            yield ToolCall(
                "write_file", json.dumps({"path": str(self.path), "content": "test"}), "create"
            )
        else:
            yield TextDelta("finished")
        yield StreamEnd(10, 1)


class TeamTests(unittest.TestCase):
    def setUp(self):
        # 与 Settings.read 一致，先展开 Windows 临时目录的短名称，再检查工作树链接。
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve(strict=True)
        root = base / "repo"
        root.mkdir()
        self.cfg = Settings(root, base / "data")
        self.trees = Worktrees(self.cfg)
        self.token = CancellationToken()
        self.enterContext(patch("mecode.core.agent.detect_environment"))
        self.enterContext(
            patch("mecode.core.agent.render_environment_context", return_value="mock")
        )

    def team(self, model):
        team = Team(self.cfg, OpenAIAdapter(model), self.trees, Mock(), self.cfg.data / "tasks")
        self.addCleanup(team.close)
        return team

    def test_stop_hook_failure_preserves_result_and_releases_task(self):
        def fail_on_stop(event, *args, **kwargs):
            if event == "SubAgentStop":
                raise RuntimeError("hook failed")

        team = self.team(Model())
        team.hooks.emit.side_effect = fail_on_stop
        task = team.tasks[team.submit("check")]
        task.future.result(timeout=5)
        self.assertFalse(team.has_active())
        self.assertEqual(task.status, "done")
        self.assertIn("finished", task.result)
        self.assertIn("结束事件失败", task.result)

    def test_assignment_dependency_messages_and_budget(self):
        self.cfg.requests = 2
        model = Model()
        team = self.team(model)
        team.member("add", "review", "check facts")
        first = team.submit("start", "")
        team.send(first, "important")
        second = team.submit("next", dependencies=(first,))
        team.claim(first, "review")
        self.assertIn("done", team.wait(second, self.token, Mock()))
        self.assertIn("important", str(model.seen[0][0]))
        self.assertIn("finished", str(model.seen[1][0]))
        self.assertNotIn("delegate", str(model.seen[0][1]))
        third = team.submit("over budget")
        fourth = team.submit("blocked", dependencies=(third,))
        self.assertIn("blocked", team.wait(fourth, self.token, Mock()))
        self.assertEqual(len(model.seen), 2)
        team.close()
        self.assertFalse(any(t.name.startswith("MeCode-agent") for t in threading.enumerate()))

    def test_cancel_active_tasks_and_dependencies(self):
        barrier = threading.Barrier(3)

        class Waiting:
            def stream_answer(self, *args, cancel_token, **kwargs):
                barrier.wait(5)
                cancel_token.wait(5)
                cancel_token.raise_if_cancelled()
                yield StreamEnd(0, 0)

        team = self.team(Waiting())
        for _ in range(2):
            team.submit("wait")
        barrier.wait(5)
        team.close()
        self.assertTrue(all(t.status == "cancelled" for t in team.tasks.values()))
        self.assertFalse(any(t.name.startswith("MeCode-agent") for t in threading.enumerate()))

    def test_isolated_write_and_dirty_tree_protection(self):
        root = self.cfg.root
        git(root, "init", "-b", "main")
        git(
            root,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "temporary fixture",
        )
        (root / "personal").write_text("keep")
        path = Path(self.trees.create("job")) / "new.txt"
        team = self.team(Model(path))
        key = team.submit("write", tree="job")
        seen = []

        def approve(*args):
            seen.append(threading.current_thread())
            return True

        self.assertIn("done", team.wait(key, self.token, approve))
        self.assertEqual(seen, [threading.main_thread()])
        self.assertEqual(path.read_text(), "test")
        self.assertFalse((root / "new.txt").exists())
        for action in ("merge", "remove"):
            with self.assertRaises(ValueError):
                self.trees.run(action, "job")
        self.assertIn("new.txt", self.trees.run("diff", "job"))
        git(path.parent, "add", "new.txt")
        git(
            path.parent,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "temporary task",
        )
        with self.assertRaises(ValueError):
            self.trees.run("merge", "job")
        self.assertEqual((root / "personal").read_text(), "keep")
        (root / "personal").unlink()
        self.trees.run("merge", "job")
        self.assertEqual((root / "new.txt").read_text(), "test")
        self.trees.run("remove", "job")
        self.assertFalse(path.parent.exists())
