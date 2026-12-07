"""Tests for scripts/check_readme_output.py."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_readme_output  # noqa: E402


class CheckChapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.chapter = Path(self.temp.name) / "02-example"
        self.chapter.mkdir()
        (self.chapter / "demo.py").touch()
        (self.chapter / "README.md").write_text(
            "<!-- demo-output:start -->\n"
            "```text\nexpected\n```\n"
            "<!-- demo-output:end -->\n",
            encoding="utf-8",
        )

    def test_runtime_error_is_reported(self) -> None:
        with patch.object(
            check_readme_output, "run_demo", side_effect=RuntimeError("boom")
        ):
            problems = check_readme_output.check_chapter(self.chapter)

        self.assertEqual(len(problems), 1)
        self.assertIn("demo failed", problems[0])
        self.assertIn("boom", problems[0])

    def test_timeout_is_reported(self) -> None:
        error = check_readme_output.subprocess.TimeoutExpired(
            cmd="python demo.py", timeout=60
        )
        with patch.object(check_readme_output, "run_demo", side_effect=error):
            problems = check_readme_output.check_chapter(self.chapter)

        self.assertEqual(len(problems), 1)
        self.assertIn("demo failed", problems[0])

    def test_main_continues_after_a_crashing_demo(self) -> None:
        second = Path(self.temp.name) / "03-example"
        second.mkdir()
        (second / "demo.py").touch()
        (second / "README.md").write_text(
            "<!-- demo-output:start -->\n"
            "```text\nexpected\n```\n"
            "<!-- demo-output:end -->\n",
            encoding="utf-8",
        )

        output = io.StringIO()
        with (
            patch.object(check_readme_output, "REPO_ROOT", Path(self.temp.name)),
            patch.object(
                check_readme_output,
                "run_demo",
                side_effect=[RuntimeError("boom"), "expected\n"],
            ),
            redirect_stdout(output),
        ):
            result = check_readme_output.main()

        self.assertEqual(result, 1)
        self.assertIn("FAIL  02-example", output.getvalue())
        self.assertIn("ok    03-example", output.getvalue())
        self.assertIn("2 chapter(s)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
