#!/usr/bin/env python3
"""
words-breaker web panel.

A tiny dependency-free (Python stdlib only) HTTP server that wraps the
words-breaker CLI binary: a web UI to configure a search (target address,
candidate pool, locked --must words, threads), start/stop it, and watch
block-level progress. When the search finds the seed, the binary writes
words-breaker-FOUND.txt in the work dir and this panel surfaces it.

It does NOT move funds or touch any wallet. The found seed is private key
material: keep this panel on your local network only.
"""
import json
import os
import re
import shlex
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BIN = os.environ.get("WORDS_BREAKER_BIN", "/app/words-breaker")
WORKDIR = Path(os.environ.get("WORDS_BREAKER_WORKDIR", "/data"))
PORT = int(os.environ.get("PORT", "3737"))
HTML_PATH = Path(__file__).with_name("index.html")

WORKDIR.mkdir(parents=True, exist_ok=True)
PROGRESS_FILE = WORKDIR / "words-breaker-progress.txt"
FOUND_FILE = WORKDIR / "words-breaker-FOUND.txt"
LOG_FILE = WORKDIR / "run.log"

# A BIP-39 word is lowercase a-z; an address is base58/bech32 chars. Reject the
# rest so nothing odd reaches argv (argv is a list, so there is no shell to
# inject into, but we validate anyway).
WORD_RE = re.compile(r"^[a-z]{3,8}$")
ADDR_RE = re.compile(r"^[a-zA-Z0-9]{25,90}$")

_lock = threading.Lock()
_proc = None  # type: subprocess.Popen | None


def _split_words(s):
    return [w.strip().lower() for w in re.split(r"[\s,]+", s or "") if w.strip()]


def start_search(cfg):
    global _proc
    with _lock:
        if _proc is not None and _proc.poll() is None:
            return False, "A search is already running. Stop it first."

        address = (cfg.get("address") or "").strip()
        if not ADDR_RE.match(address):
            return False, "Invalid Bitcoin address."

        pool = _split_words(cfg.get("pool"))
        must = _split_words(cfg.get("must"))
        for w in pool + must:
            if not WORD_RE.match(w):
                return False, f"'{w}' is not a valid BIP-39 word form."
        if len(pool) < 10:
            return False, "Give at least 10 candidate words in the pool."
        for w in must:
            if w not in pool:
                return False, f"--must word '{w}' must also be in the pool."

        threads = int(cfg.get("threads") or 0)
        restart = bool(cfg.get("restart"))

        cmd = [BIN, address] + pool
        for w in must:
            cmd += ["--must", w]
        cmd += ["--cpu"]
        if threads > 0:
            cmd += ["-t", str(threads)]
        if restart:
            cmd += ["--restart"]

        # Clear a stale result from a previous search so the panel starts clean.
        try:
            FOUND_FILE.unlink()
        except FileNotFoundError:
            pass

        logf = open(LOG_FILE, "w")
        logf.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n\n")
        logf.flush()
        _proc = subprocess.Popen(
            cmd, cwd=str(WORKDIR), stdout=logf, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return True, "started"


def stop_search():
    global _proc
    with _lock:
        if _proc is None or _proc.poll() is not None:
            return False, "Nothing is running."
        try:
            os.killpg(os.getpgid(_proc.pid), signal.SIGTERM)
        except Exception:
            _proc.terminate()
        return True, "stopping"


def read_status():
    with _lock:
        running = _proc is not None and _proc.poll() is None
        returncode = None if _proc is None else _proc.poll()

    log = LOG_FILE.read_text(errors="replace") if LOG_FILE.exists() else ""

    blocks_done = blocks_total = None
    percent = None
    for m in re.finditer(r"Blocks:\s*(\d+)/(\d+)\s*\(([\d.]+)%\)", log):
        blocks_done, blocks_total, percent = int(m.group(1)), int(m.group(2)), float(m.group(3))
    resume = None
    rm = re.search(r"Resuming at block (\d+)/(\d+) \(([\d.]+)%", log)
    if rm and blocks_done is None:
        blocks_done, blocks_total, percent = int(rm.group(1)), int(rm.group(2)), float(rm.group(3))

    checked = None
    cm = None
    for cm in re.finditer(r"Checked ([\d.,]+[KMGT]?) candidates", log):
        pass
    if cm:
        checked = cm.group(1)

    combos = None
    pm = re.search(r"([\d,]+)\s+combinations", log)
    if pm:
        combos = pm.group(1)

    found = None
    if FOUND_FILE.exists():
        found = FOUND_FILE.read_text(errors="replace")

    if found:
        state = "found"
    elif running:
        state = "running"
    elif _proc is None:
        state = "idle"
    elif "No matching" in log:
        state = "exhausted"
    elif returncode not in (None, 0):
        state = "stopped"
    else:
        state = "done"

    tail = "\n".join(log.splitlines()[-40:])
    return {
        "state": state,
        "running": running,
        "blocks_done": blocks_done,
        "blocks_total": blocks_total,
        "percent": percent,
        "checked": checked,
        "combinations": combos,
        "found": found,
        "log_tail": tail,
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            html = HTML_PATH.read_text() if HTML_PATH.exists() else "<h1>UI missing</h1>"
            return self._send(200, html, "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self._send(200, json.dumps(read_status()))
        return self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            cfg = json.loads(raw or b"{}")
        except Exception:
            return self._send(400, json.dumps({"error": "bad json"}))
        if self.path == "/api/start":
            ok, msg = start_search(cfg)
            return self._send(200 if ok else 400, json.dumps({"ok": ok, "message": msg}))
        if self.path == "/api/stop":
            ok, msg = stop_search()
            return self._send(200 if ok else 400, json.dumps({"ok": ok, "message": msg}))
        return self._send(404, json.dumps({"error": "not found"}))


def main():
    print(f"words-breaker panel on http://0.0.0.0:{PORT}  (binary: {BIN}, workdir: {WORKDIR})")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
