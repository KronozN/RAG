"""
Driver for the First Responder RAG Streamlit app.

    .venv/bin/python .claude/skills/run-rag/driver.py start [--fake-llm]
    .venv/bin/python .claude/skills/run-rag/driver.py query "List closed roads affecting responders." \
        [--mode situational_awareness|risk_prediction|agency_deployment] \
        [--location Dubbo] [--severity extreme] [--timeout 1800] [--shot NAME]
    .venv/bin/python .claude/skills/run-rag/driver.py shot [NAME]
    .venv/bin/python .claude/skills/run-rag/driver.py stop

Run from the repo root. Screenshots go to /tmp/rag-shots/, server log to
/tmp/rag-streamlit.log. Each `query` opens a fresh browser session, clicks
INITIALISE SYSTEM (cached server-side after the first time), submits the
query and prints the rendered answer.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SKILL = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "bin" / "python"
SHOTS = Path("/tmp/rag-shots")
LOG = Path("/tmp/rag-streamlit.log")
PIDFILE = Path("/tmp/rag-streamlit.pid")

MODE_LABELS = {
    "situational_awareness": "Situational Awareness",
    "risk_prediction": "Risk Prediction",
    "agency_deployment": "Agency Deployment",
}


def url(port: int) -> str:
    return f"http://localhost:{port}"


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"{url(port)}/_stcore/health", timeout=2) as r:
            return r.read().strip() == b"ok"
    except Exception:
        return False


def cmd_start(a):
    if healthy(a.port):
        print(f"already running at {url(a.port)} (run `stop` first to switch mode)")
        return
    entry = SKILL / "fake_llm_app.py" if a.fake_llm else ROOT / "app.py"
    log = open(LOG, "w")
    proc = subprocess.Popen(
        [str(PY), "-m", "streamlit", "run", str(entry),
         "--server.headless", "true", "--server.port", str(a.port),
         "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    PIDFILE.write_text(str(proc.pid))
    for _ in range(60):
        if healthy(a.port):
            print(f"started {'FAKE-LLM' if a.fake_llm else 'real-LLM'} app at {url(a.port)} "
                  f"(pid {proc.pid}, log {LOG})")
            return
        if proc.poll() is not None:
            sys.exit(f"streamlit exited early; see {LOG}:\n{LOG.read_text()[-2000:]}")
        time.sleep(1)
    sys.exit(f"not healthy after 60s; see {LOG}")


def cmd_stop(a):
    if PIDFILE.exists():
        try:
            os.killpg(int(PIDFILE.read_text()), signal.SIGTERM)
        except ProcessLookupError:
            pass
        PIDFILE.unlink()
    for _ in range(20):
        if not healthy(a.port):
            print("stopped")
            return
        time.sleep(0.5)
    sys.exit(f"something else is still serving {url(a.port)}; find it with: lsof -ti:{a.port} -sTCP:LISTEN")


def _browser():
    from playwright.sync_api import sync_playwright
    pw = sync_playwright().start()
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1500, "height": 1000})
    return pw, browser, page


def _shot(page, name: str) -> Path:
    SHOTS.mkdir(exist_ok=True)
    path = SHOTS / f"{name}.png"
    page.screenshot(path=str(path), full_page=True)
    print(f"screenshot: {path}")
    return path


def _open(page, port: int):
    if not healthy(port):
        sys.exit(f"app not running at {url(port)}; run `start` first")
    page.goto(url(port))
    page.get_by_text("OPERATIONAL QUERY").wait_for(timeout=60_000)


def cmd_shot(a):
    pw, browser, page = _browser()
    try:
        _open(page, a.port)
        _shot(page, a.name)
    finally:
        browser.close(); pw.stop()


def cmd_query(a):
    pw, browser, page = _browser()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        _open(page, a.port)

        page.get_by_role("button", name="INITIALISE SYSTEM").click()
        try:
            page.get_by_text("SYSTEM ONLINE").wait_for(timeout=300_000)
        except Exception:
            _shot(page, a.shot + "-init-failed")
            body = page.locator("section.main, [data-testid='stSidebar']").all_inner_texts()
            sys.exit("initialisation failed:\n" + "\n".join(body)[-1500:])
        print("system online")

        sidebar = page.locator("[data-testid='stSidebar']")
        if a.mode != "situational_awareness":
            sidebar.get_by_text(MODE_LABELS[a.mode]).click()
        if a.location:
            box = sidebar.locator("[data-testid='stSelectbox']").filter(has_text="Location")
            box.click()
            page.keyboard.type(a.location)
            page.keyboard.press("Enter")
        if a.severity:
            box = sidebar.locator("[data-testid='stSelectbox']").filter(has_text="Severity")
            box.click()
            page.get_by_role("option", name=a.severity, exact=True).click()

        area = page.get_by_label("Enter your situational awareness query:")
        area.fill(a.text)
        area.press("Control+Enter")  # commit the value to Streamlit before clicking submit
        time.sleep(0.5)
        page.get_by_role("button", name="SUBMIT QUERY").click()

        # The results block always ends with the "Retrieved Context (N documents)" expander
        deadline = time.time() + a.timeout
        last_print = 0.0
        while time.time() < deadline:
            if page.get_by_text("Retrieved Context (").count():
                break
            if time.time() - last_print >= 30:  # progress line every 30s
                alerts = page.locator("[data-testid='stAlert']").all_inner_texts()
                status = next((t for t in alerts if "…" in t), "")
                if status:
                    print("  " + status.strip(), flush=True)
                    last_print = time.time()
            time.sleep(2)
        else:
            _shot(page, a.shot + "-timeout")
            sys.exit(f"no answer within {a.timeout}s")

        main = page.locator("[data-testid='stMain']").inner_text()
        answer = main.split("OPERATIONAL RESPONSE", 1)[-1].split("Retrieved Context (", 1)[0]
        print("\n===== ANSWER =====\n" + answer.strip())
        _shot(page, a.shot)
        if errors:
            print("\nbrowser errors:\n" + "\n".join(errors))
    finally:
        browser.close(); pw.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8501)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("--fake-llm", action="store_true")
    sub.add_parser("stop")
    s = sub.add_parser("shot"); s.add_argument("name", nargs="?", default="home")
    s = sub.add_parser("query")
    s.add_argument("text")
    s.add_argument("--mode", choices=MODE_LABELS, default="situational_awareness")
    s.add_argument("--location")
    s.add_argument("--severity", choices=["extreme", "high", "medium", "low"])
    s.add_argument("--timeout", type=int, default=1800, help="seconds to wait for the answer")
    s.add_argument("--shot", default="answer", help="screenshot name")
    a = p.parse_args()
    {"start": cmd_start, "stop": cmd_stop, "shot": cmd_shot, "query": cmd_query}[a.cmd](a)


if __name__ == "__main__":
    main()
