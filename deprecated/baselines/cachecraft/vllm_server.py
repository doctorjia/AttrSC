"""VLLMServer — manages a vLLM OpenAI-compat API subprocess.

Usage::

    server = VLLMServer()
    server.start(
        model="NousResearch/Meta-Llama-3-8B-Instruct",
        port=8000,
        enable_prefix_caching=True,
    )
    # ... use VLLMBackend(base_url="http://127.0.0.1:8000/v1", model=...) ...
    server.stop()
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

# vLLM 0.21 needs a newer libstdc++ than the system provides.
# Probe for a conda-packaged one at a well-known path.
_CONDA_LIBSTDCXX = (
    "/root/miniforge3/pkgs/libstdcxx-15.2.0-h934c35e_17/lib/libstdc++.so.6"
)

log = logging.getLogger(__name__)

_DEFAULT_HOST = "127.0.0.1"


class VLLMServer:
    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self.host = _DEFAULT_HOST
        self.port: int = 8000
        self.model: str = ""

    # ── lifecycle ──────────────────────────────────────────────────────────────

    def start(
        self,
        model: str,
        port: int = 8000,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 4096,
        enable_prefix_caching: bool = True,
        log_file: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        """Launch vLLM as a subprocess.

        Args:
            model:                   HuggingFace model ID or local path.
            port:                    Port for the OpenAI-compat API server.
            tensor_parallel_size:    Number of GPUs.
            gpu_memory_utilization:  Fraction of GPU VRAM reserved (0–1).
            max_model_len:           Context length cap.
            enable_prefix_caching:   Pass --enable-prefix-caching flag.
            log_file:                Redirect stdout/stderr here (None → inherit).
            extra_args:              Additional vLLM flags.
        """
        if self._proc is not None and self._proc.poll() is None:
            log.warning("vLLM already running (PID %d)", self._proc.pid)
            return

        self.host = _DEFAULT_HOST
        self.port = port
        self.model = model

        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model,
            "--host", self.host,
            "--port", str(port),
            "--tensor-parallel-size", str(tensor_parallel_size),
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--max-model-len", str(max_model_len),
            "--trust-remote-code",
        ]
        if enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        if extra_args:
            cmd.extend(extra_args)

        stdout = stderr = None
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            f = open(log_file, "w")
            stdout = stderr = f

        # Inject LD_PRELOAD so vLLM's zmq dependency can find GLIBCXX_3.4.29+.
        env = os.environ.copy()
        if os.path.exists(_CONDA_LIBSTDCXX):
            existing = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = (
                f"{_CONDA_LIBSTDCXX}:{existing}" if existing else _CONDA_LIBSTDCXX
            )
            log.debug("LD_PRELOAD set for vLLM subprocess: %s", env["LD_PRELOAD"])

        log.info("Starting vLLM: %s", " ".join(cmd))
        self._proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env)
        log.info("vLLM PID=%d", self._proc.pid)

    def stop(self) -> None:
        """Terminate the vLLM subprocess."""
        if self._proc is None:
            return
        if self._proc.poll() is None:
            log.info("Stopping vLLM PID=%d", self._proc.pid)
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ── health / metrics ───────────────────────────────────────────────────────

    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def _health_url(self) -> str:
        return f"http://{self.host}:{self.port}/health"

    def _metrics_url(self) -> str:
        return f"http://{self.host}:{self.port}/metrics"

    def wait_healthy(self, timeout: float = 180.0, poll_interval: float = 3.0) -> bool:
        """Block until /health returns 200 or timeout expires.

        Returns True if healthy, False on timeout.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(self._health_url(), timeout=2.0)
                if r.status_code == 200:
                    log.info("vLLM healthy at %s", self.base_url())
                    return True
            except Exception:
                pass
            if self._proc is not None and self._proc.poll() is not None:
                log.error("vLLM process exited prematurely (rc=%d)", self._proc.returncode)
                return False
            time.sleep(poll_interval)
        log.error("vLLM did not become healthy within %.0fs", timeout)
        return False

    def get_metrics(self) -> str:
        """Return raw Prometheus metrics text (empty string on failure)."""
        try:
            r = requests.get(self._metrics_url(), timeout=3.0)
            r.raise_for_status()
            return r.text
        except Exception:
            return ""

    # ── context manager support ───────────────────────────────────────────────

    def __enter__(self) -> "VLLMServer":
        return self

    def __exit__(self, *_) -> None:
        self.stop()
