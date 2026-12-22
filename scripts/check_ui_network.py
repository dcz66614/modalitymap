"""Browser network capture for the local UI (P060 FIX-R1, Q07/Q08).

Launches the real Streamlit UI on loopback, drives it with Playwright
Chromium (demo preset MM-B, Run preflight, tab switches), records
every network request and websocket the page makes, and asserts that
every request host is loopback (127.0.0.1 / localhost / ::1). Any
external request is recorded verbatim in the evidence JSON and makes
the script exit non-zero; nothing is filtered or hidden. ``data:``
and ``blob:`` URLs are not network requests and are listed separately.

Playwright is deliberately NOT a project dependency (``uv.lock`` is
unchanged): run this from a throwaway venv that has it, e.g.::

    uv venv /tmp/pw-venv && uv pip install --python /tmp/pw-venv/bin/python playwright==1.66.1
    playwright install chromium-headless-shell   # or reuse the browser cache
    /tmp/pw-venv/bin/python scripts/check_ui_network.py

The Streamlit server itself is started with the project venv python
(``.venv/bin/python`` when present, else ``--server-python``).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "src" / "modalitymap" / "ui" / "app.py"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
NON_NETWORK_SCHEMES = {"data", "blob", "about"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _git_head() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    head = result.stdout.strip()
    return head or None


def _wait_healthy(port: int, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/_stcore/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not become healthy at {url}")


def _classify(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme in NON_NETWORK_SCHEMES:
        return "non-network"
    if parsed.hostname in LOOPBACK_HOSTS:
        return "loopback"
    return "external"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "evidence" / "ui_network_requests.json",
        help="evidence JSON path (default: evidence/ui_network_requests.json)",
    )
    parser.add_argument(
        "--server-python",
        default=None,
        help="python with streamlit installed (default: .venv/bin/python "
        "when present, else the current interpreter)",
    )
    args = parser.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "check_ui_network: playwright is not installed in this "
            "interpreter. It is intentionally not a project dependency; "
            "run from a throwaway venv (see module docstring).",
            file=sys.stderr,
        )
        return 2

    server_python = args.server_python
    if server_python is None:
        venv_python = REPO_ROOT / ".venv" / "bin" / "python"
        server_python = str(venv_python) if venv_python.exists() else sys.executable

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    server = subprocess.Popen(
        [
            server_python,
            "-m",
            "streamlit",
            "run",
            str(APP_PATH),
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    requests: list[dict[str, Any]] = []
    websockets: list[str] = []
    exercised: list[str] = []
    browser_version = None
    try:
        _wait_healthy(port)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                args=["--no-proxy-server"]
            )
            browser_version = browser.version
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on(
                "request",
                lambda request: requests.append(
                    {
                        "method": request.method,
                        "url": request.url,
                        "resource_type": request.resource_type,
                    }
                ),
            )
            page.on("websocket", lambda ws: websockets.append(ws.url))
            page.goto(base_url, wait_until="load", timeout=60_000)
            exercised.append("page load (demo preset MM-B default)")
            run_button = page.get_by_role("button", name="Run preflight")
            run_button.wait_for(state="visible", timeout=60_000)
            # Structure inspection (book 4.1 step 2) renders pre-run.
            page.get_by_text("Input structure (before Run)").wait_for(
                state="visible", timeout=60_000
            )
            exercised.append("pre-run structure inspection rendered")
            run_button.click()
            page.get_by_text("All-modality intersection").first.wait_for(
                state="visible", timeout=60_000
            )
            exercised.append("Run preflight clicked; overview rendered")
            page.get_by_role(
                "tab", name="B · Membership patterns"
            ).click()
            page.wait_for_timeout(1_000)
            exercised.append("tab B (membership patterns) opened")
            page.get_by_role("tab", name="D · Anomalies").click()
            page.wait_for_timeout(1_000)
            exercised.append("tab D (anomalies) opened")
            page.wait_for_load_state("networkidle", timeout=30_000)
            browser.close()
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    for entry in requests:
        entry["classification"] = _classify(entry["url"])
    external = [e for e in requests if e["classification"] == "external"]
    external_ws = [url for url in websockets if _classify(url) == "external"]
    evidence = {
        "schema": "modalitymap.ui_network_capture/v1",
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "git_head": _git_head(),
        "method": (
            "Playwright Chromium page.on('request') + page.on('websocket') "
            "against the real Streamlit UI bound to 127.0.0.1 with "
            "--browser.gatherUsageStats false; browser launched with "
            "--no-proxy-server so loopback is direct (request events "
            "fire regardless of proxy configuration)"
        ),
        "browser_version": browser_version,
        "base_url": base_url,
        "exercised": exercised,
        "request_count": len(requests),
        "loopback_request_count": sum(
            1 for e in requests if e["classification"] == "loopback"
        ),
        "non_network_request_count": sum(
            1 for e in requests if e["classification"] == "non-network"
        ),
        "external_requests": external,
        "websockets": websockets,
        "external_websockets": external_ws,
        "all_loopback": not external and not external_ws,
        "requests": requests,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"check_ui_network: {len(requests)} requests "
        f"({evidence['loopback_request_count']} loopback, "
        f"{evidence['non_network_request_count']} non-network, "
        f"{len(external)} external), {len(websockets)} websockets "
        f"({len(external_ws)} external); evidence: {args.out}"
    )
    if external or external_ws:
        for entry in external:
            print(f"EXTERNAL REQUEST: {entry['method']} {entry['url']}")
        for url in external_ws:
            print(f"EXTERNAL WEBSOCKET: {url}")
        return 1
    print("check_ui_network: PASS (zero external requests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
