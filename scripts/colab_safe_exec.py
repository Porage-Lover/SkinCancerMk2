from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import time
from typing import Any, Optional


def _parse_system_exit(evalue: str) -> int:
    text = (evalue or "").strip()
    if not text:
        return 0
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return 1


def _stream_output(output: dict[str, Any]) -> None:
    otype = output.get("output_type")
    if otype == "stream":
        text = output.get("text", "")
        stream_name = output.get("name", "stdout")
        dest = sys.stderr if stream_name == "stderr" else sys.stdout
        dest.write(text)
        dest.flush()
    elif otype in ("execute_result", "display_data"):
        data = output.get("data", {})
        if "text/plain" in data:
            sys.stdout.write(str(data["text/plain"]) + "\n")
            sys.stdout.flush()
    elif otype == "error":
        ename = output.get("ename", "")
        evalue = str(output.get("evalue", ""))
        if ename == "SystemExit" and _parse_system_exit(evalue) == 0:
            return
        tb = output.get("traceback") or [f"{ename}: {evalue}"]
        sys.stderr.write("\n".join(tb) + "\n")
        sys.stderr.flush()


def _exit_code_from_outputs(outputs: list[dict[str, Any]]) -> int:
    for out in outputs:
        if out.get("output_type") == "error":
            if out.get("ename") == "SystemExit":
                return _parse_system_exit(str(out.get("evalue", "")))
            return 1
    return 0


def run_colab_exec(
    session: str,
    code: str,
    timeout: float = 0.0,
    handshake_timeout: float = 45.0,
    retries: int = 3,
) -> int:
    """Execute Python code on a Colab session with generous websocket handshake wait and cleanup."""
    from colab_cli.common import setup_logging, state
    from colab_cli.runtime import ColabRuntime
    from colab_cli.utils import is_terminal_error

    setup_logging(False)
    name = state.resolve_session(session)
    s = state.get_session(name)

    def on_started(kid: str) -> None:
        s.kernel_id = kid
        state.store.add(s)

    def on_sess_started(sid: str) -> None:
        s.session_id = sid
        state.store.add(s)

    exec_timeout: Optional[float] = None if timeout <= 0 else float(timeout)
    last_err: Optional[Exception] = None

    for attempt in range(1, max(1, int(retries)) + 1):
        runtime = ColabRuntime(
            s.url,
            s.token,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=on_started,
            on_session_started=on_sess_started,
        )
        try:
            kc = runtime.kernel_client
            client = kc._manager.client
            if not client.connection_ready.wait(timeout=float(handshake_timeout)):
                raise TimeoutError(
                    f"Colab websocket handshake did not complete within {handshake_timeout}s."
                )

            runtime.execute_code(
                "import os, warnings; "
                "warnings.filterwarnings('ignore', message='To exit: use'); "
                "os.makedirs('/content', exist_ok=True); os.chdir('/content')",
                timeout=30.0,
            )
            outputs = runtime.execute_code(
                code,
                output_hook=_stream_output,
                timeout=exec_timeout,
            )
            return _exit_code_from_outputs(outputs)
        except Exception as exc:
            if is_terminal_error(exc):
                state.prune_session(name)
                raise
            last_err = exc
            if attempt < int(retries):
                sys.stderr.write(
                    f"[colab_safe_exec] Attempt {attempt}/{retries} failed ({exc}); retrying in 3s...\n"
                )
                sys.stderr.flush()
                time.sleep(3.0)
        finally:
            runtime.stop(shutdown_kernel=False)

    assert last_err is not None
    raise last_err


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute Python code on an active Google Colab session with reliable handshake & cleanup."
    )
    parser.add_argument("-s", "--session", required=True, help="Colab session name")
    parser.add_argument("-f", "--file", type=Path, default=None, help="Local Python script file")
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Idle output timeout in seconds (0 = unlimited).",
    )
    parser.add_argument(
        "--handshake-timeout",
        type=float,
        default=45.0,
        help="Seconds to wait for websocket connection_ready.",
    )
    parser.add_argument("--retries", type=int, default=3, help="Connection retry attempts.")
    args = parser.parse_args(argv)

    if args.file is not None:
        code = args.file.read_text(encoding="utf-8")
    else:
        code = sys.stdin.read()

    if not code.strip():
        return 0
    return run_colab_exec(
        session=args.session,
        code=code,
        timeout=args.timeout,
        handshake_timeout=args.handshake_timeout,
        retries=args.retries,
    )


if __name__ == "__main__":
    raise SystemExit(main())
