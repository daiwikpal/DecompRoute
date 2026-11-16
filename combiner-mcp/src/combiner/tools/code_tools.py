import json
import os
import subprocess
import threading
import uuid
from typing import Any


MAX_CODE_LENGTH = 20_000
MAX_OUTPUT_BYTES = 16_000
DOCKER_IMAGE = "python:3.12-slim"


# This runner executes inside the container, never on the host.
_CONTAINER_RUNNER = r'''
import json
import os
import sys
import tempfile
import unittest

payload = json.load(sys.stdin)

workdir = tempfile.mkdtemp(prefix="combiner-test-", dir="/tmp")

with open(os.path.join(workdir, "solution.py"), "w") as f:
    f.write(payload["source_code"])

with open(os.path.join(workdir, "test_solution.py"), "w") as f:
    f.write(payload["test_code"])

sys.dont_write_bytecode = True
sys.path.insert(0, workdir)
os.chdir(workdir)

loader = unittest.defaultTestLoader
suite = loader.discover(
    start_dir=workdir,
    pattern="test_*.py",
    top_level_dir=workdir,
)

if suite.countTestCases() == 0:
    print("No unittest tests were discovered.")
    sys.exit(2)

result = unittest.TextTestRunner(
    stream=sys.stdout,
    verbosity=2,
).run(suite)

sys.exit(0 if result.wasSuccessful() else 1)
'''


def run_code_tests(
    source_code: str,
    test_code: str,
    timeout_seconds: int = 10,
) -> dict[str, Any]:
    """Run Python unittest tests in a restricted Docker container."""

    if not isinstance(source_code, str) or not isinstance(test_code, str):
        return {
            "passed": False,
            "error": "Source code and test code must be strings.",
        }

    if not source_code.strip() or not test_code.strip():
        return {
            "passed": False,
            "error": "Source code and test code cannot be empty.",
        }

    if len(source_code) > MAX_CODE_LENGTH or len(test_code) > MAX_CODE_LENGTH:
        return {
            "passed": False,
            "error": f"Source code and tests must each be at most "
                     f"{MAX_CODE_LENGTH} characters.",
        }

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or not 1 <= timeout_seconds <= 20
    ):
        return {
            "passed": False,
            "error": "timeout_seconds must be an integer from 1 to 20.",
        }

    container_name = f"combiner-test-{uuid.uuid4().hex[:12]}"

    command = [
        "docker", "run",
        "--name", container_name,
        "--rm", "-i", "--init",
        "--network=none",
        "--memory=128m",
        "--memory-swap=128m",
        "--cpus=0.5",
        "--pids-limit=64",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m,mode=1777",
        "--user", "65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pull=never",
        DOCKER_IMAGE,
        "python", "-I", "-c", _CONTAINER_RUNNER,
    ]

    payload = json.dumps({
        "source_code": source_code,
        "test_code": test_code,
    }).encode("utf-8")

    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        return {
            "passed": False,
            "error": "Docker CLI was not found.",
        }
    except OSError as exc:
        return {
            "passed": False,
            "error": f"Could not start Docker: {exc}",
        }

    stdout_buffer = bytearray()
    stderr_buffer = bytearray()
    stdout_state = {"truncated": False}
    stderr_state = {"truncated": False}

    def drain(stream, buffer, state):
        while True:
            chunk = os.read(stream.fileno(), 4096)
            if not chunk:
                break

            remaining = MAX_OUTPUT_BYTES - len(buffer)

            if remaining > 0:
                buffer.extend(chunk[:remaining])

            if len(chunk) > max(remaining, 0):
                state["truncated"] = True

    stdout_thread = threading.Thread(
        target=drain,
        args=(process.stdout, stdout_buffer, stdout_state),
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=drain,
        args=(process.stderr, stderr_buffer, stderr_state),
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()

    timed_out = False

    try:
        process.stdin.write(payload)
        process.stdin.close()
    except (BrokenPipeError, OSError):
        pass

    try:
        return_code = process.wait(timeout=timeout_seconds + 8)
    except subprocess.TimeoutExpired:
        timed_out = True

        # Remove the running container if the test hangs.
        try:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                timeout=3,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            pass

        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return_code = None

    stdout_thread.join(timeout=2)
    stderr_thread.join(timeout=2)

    stdout = stdout_buffer.decode("utf-8", errors="replace")
    stderr = stderr_buffer.decode("utf-8", errors="replace")

    if timed_out:
        return {
            "passed": False,
            "timed_out": True,
            "timeout_seconds": timeout_seconds,
            "stdout": stdout,
            "stderr": stderr,
            "message": "Execution exceeded its time limit.",
        }

    result = {
        "passed": return_code == 0,
        "timed_out": False,
        "exit_code": return_code,
        "stdout": stdout,
        "stderr": stderr,
        "output_truncated": (
            stdout_state["truncated"] or stderr_state["truncated"]
        ),
    }

    if return_code in (125, 126, 127):
        result["error"] = (
            "Docker failed to launch or run the container. "
            "Check stderr for details."
        )

    return result
