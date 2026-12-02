"""Exercise the shell entry point without installing dependencies or running models."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (["methods"], ["run", "sim", "methods"]),
        (
            ["compare", "--learner", "neural"],
            ["run", "--extra", "neural", "sim", "compare", "--learner", "neural"],
        ),
        (
            ["compare", "--learner=neural"],
            ["run", "--extra", "neural", "sim", "compare", "--learner=neural"],
        ),
    ],
)
def test_launcher_optional_dependency_arguments(tmp_path, arguments, expected):
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    uv.chmod(0o755)
    launcher = Path(__file__).resolve().parents[1] / "run.sh"
    result = subprocess.run(
        ["/bin/bash", str(launcher), *arguments],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == expected
