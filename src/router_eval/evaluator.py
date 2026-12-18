from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from router_eval.schemas import EvalTask

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(raw: str) -> str:
    """Strip markdown fences if present, returning clean Python source."""
    match = _CODE_BLOCK_RE.search(raw)
    if match:
        return match.group(1).strip() + "\n"
    return raw.strip() + "\n"


def evaluate_solution(task: EvalTask, raw_code: str, timeout_seconds: int = 15) -> tuple[bool, str]:
    """Run pytest against generated code inside an isolated temporary directory."""
    code = extract_python_code(raw_code)
    with tempfile.TemporaryDirectory(prefix=f"eval_{task.task_id}_") as tmp_dir:
        root = Path(tmp_dir)
        (root / task.module_filename).write_text(code, encoding="utf-8")
        (root / task.test_filename).write_text(task.test_code, encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if proc.returncode == 0:
            return True, ""
        err = (proc.stdout + "\n" + proc.stderr).strip()
        return False, err[:400]

