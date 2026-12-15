"""第二轮结构整理回归：临时目录搜索与审批前参数校验。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mecode.core.conversation import AgentMode
from mecode.permissions import PermissionDecision, PermissionPathError, check_path_permission
from mecode.tools import globfile, grepfile, registry
from mecode.tools.file_search import checked_glob_files


class SearchChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(
            prefix=".search-check-", dir=Path(__file__).absolute().parents[1]
        )
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "project"
        for relative in (
            "a.py",
            "src/b.py",
            "src/nested/c.txt",
            ".git/hidden.py",
            "node_modules/hidden.py",
        ):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("needle\n", encoding="utf-8")
        for module in (globfile, grepfile):
            for name in ("PERMISSION_ROOT", "PROJECT_ROOT"):
                patcher = patch.object(module, name, self.root)
                patcher.start()
                self.addCleanup(patcher.stop)

    def test_patterns_exclusions_and_deduplication(self):
        for pattern, expected in [
            ("*.py", {"a.py"}),
            ("**/*.py", {"a.py", "src/b.py"}),
            ("**/**/b.py", {"src/b.py"}),
            ("src/", set()),
            ("**", set()),
            ("missing*", set()),
        ]:
            with self.subTest(pattern=pattern):
                files, skipped = checked_glob_files(self.root, pattern, root=self.root)
                self.assertEqual({f.relative_to(self.root).as_posix() for f in files}, expected)
                self.assertEqual(len(files), len(expected))
                self.assertEqual(skipped, 0)

    def test_invalid_patterns_and_outside_root(self):
        for pattern in ("", "../*.py", str(self.root / "*.py"), "src/a**b"):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                checked_glob_files(self.root, pattern, root=self.root)
        outside = self.base / "outside"
        outside.mkdir()
        with self.assertRaises(PermissionPathError):
            checked_glob_files(outside, "**/*", root=self.root)

    def test_denied_candidate_is_skipped(self):
        denied = self.root / "src"

        def check(path, **kwargs):
            if Path(path) == denied:
                return PermissionDecision("deny", "simulated outside link")
            return check_path_permission(path, **kwargs)

        with patch("mecode.tools.file_search.check_path_permission", side_effect=check):
            files, skipped = checked_glob_files(self.root, "**/*.py", root=self.root)
        self.assertEqual(files, [self.root / "a.py"])
        self.assertEqual(skipped, 1)

    def test_resolved_ancestor_cycle_is_skipped(self):
        # 模拟目录链接解析回祖先，验证循环处理；不依赖 Windows 链接创建权限。
        alias = self.root / "loop"
        alias.mkdir()
        (alias / "should_not_visit.py").write_text("mock", encoding="utf-8")
        resolve = Path.resolve

        def resolve_alias(path, *args, **kwargs):
            return (
                resolve(self.root, *args, **kwargs)
                if path == alias
                else resolve(path, *args, **kwargs)
            )

        with patch.object(Path, "resolve", resolve_alias):
            files, skipped = checked_glob_files(self.root, "**/*.py", root=self.root)
        self.assertEqual({f.name for f in files}, {"a.py", "b.py"})
        self.assertEqual(skipped, 1)

    def test_tool_default_paths_sorting_and_content_search(self):
        os.utime(self.root / "a.py", ns=(1000000000, 1000000000))
        os.utime(self.root / "src/b.py", ns=(2000000000, 2000000000))
        self.assertEqual(globfile.glob_files("**/*.py").splitlines(), ["src/b.py", "a.py"])
        matches = grepfile.grep("needle", include="**/*.py").splitlines()
        self.assertEqual(
            set(matches), {f"{self.root / 'a.py'}:1:needle", f"{self.root / 'src/b.py'}:1:needle"}
        )
        self.assertEqual(grepfile.grep("missing", include="**/*.py"), "未找到匹配内容")


class ValidatorChecks(unittest.TestCase):
    def test_invalid_writes_do_not_reach_path_approval_or_execution(self):
        for name, args in [
            ("write_file", {}),
            ("write_file", {"path": 1}),
            ("write_file", {"path": "mock", "content": None}),
            ("edit_file", {"path": "mock", "old_string": "", "new_string": ""}),
            ("edit_file", {"path": "mock", "old_string": "a", "new_string": 1}),
        ]:
            with self.subTest(name=name, args=args):
                tool = registry.TOOLS[name]
                expected = tool["validate"](args)
                self.assertIsNotNone(expected)
                self.assertEqual(tool["execute"](args), expected)
                approve = Mock()
                with (
                    patch.object(registry, "check_path_permission") as pathcheck,
                    patch.dict(tool, execute=Mock()),
                ):
                    self.assertEqual(
                        registry.execute_tool(name, args, request_approval=approve), expected
                    )
                    tool["execute"].assert_not_called()
                    pathcheck.assert_not_called()
                approve.assert_not_called()

    def test_empty_content_is_valid_and_internal_validator_not_sent_to_model(self):
        self.assertIsNone(registry.TOOLS["write_file"]["validate"]({"path": "mock", "content": ""}))
        self.assertIsNone(
            registry.TOOLS["edit_file"]["validate"](
                {"path": "mock", "old_string": "a", "new_string": ""}
            )
        )
        for protocol in ("openai", "anthropic"):
            schemas = registry.build_tools(protocol)
            self.assertEqual(len(schemas), 6)
            for schema in schemas:
                definition = schema["function"] if protocol == "openai" else schema
                self.assertNotIn("validate", definition)
                self.assertNotIn("execute", definition)
            self.assertEqual(len(registry.build_tools(protocol, AgentMode.PLAN)), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
