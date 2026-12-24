import os
import socket
import time

STARTUP_TIMEOUT_SECS = 60
APP_HOST = os.environ.get("APP_HOST", "localhost")
APP_PORT = int(os.environ.get("APP_PORT", "8050"))


def _wait_for_app_connectivity(url):
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECS
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((APP_HOST, APP_PORT), timeout=1):
                pass
        except OSError:
            time.sleep(1)
            continue
        time.sleep(1)  # Give it a moment to fully initialize
        return
    raise RuntimeError(f"App not accessible at {url} within {STARTUP_TIMEOUT_SECS}s")
