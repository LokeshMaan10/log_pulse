r"""Saves 1366x768 screenshots of the console pages to outputs/console/screens/ (playwright is not installed, so this drives
Edge or Chrome through the DevTools protocol and waits until Streamlit has finished running each page).

Start the console first (start_console.bat, port 8502), then:  .\.venv\Scripts\python.exe -I tests\take_screens.py
"""
import asyncio
import base64
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import websockets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "console" / "screens"
BASE = "http://localhost:8502"
PORT = 9333
BROWSERS = [p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                        r"C:\Program Files\Google\Chrome\Application\chrome.exe") if Path(p).exists()]
SHOTS = [
    ("01_service_health_demo1", "/", "replay=demo1&now=2005-10-21 16:45", None),
    ("02_service_detail_order_demo1", "/detail", "replay=demo1&now=2005-10-21 16:45&service=order", "Recent log lines"),
    ("03_condition_explorer_s4_cpu", "/conditions", "replay=s4&now=2005-10-18 13:40&preset=CPU > 80%", "match"),
    ("04_incidents_demo3_real", "/incidents", "replay=demo3&now=2005-11-15 19:40", "Why"),
    ("05_ask_logpulse_demo1", "/ask", "replay=demo1&now=2005-10-21 16:45&q=why did I0001 happen?", "claims checked"),
    ("06_evaluation", "/evaluation", "replay=demo1&now=2005-10-21 16:45", "Agent"),
    ("07_analysis", "/analysis", "replay=demo1&now=2005-10-21 16:45", None),
]
IDLE_JS = """(() => { const busy = document.querySelector('[data-testid="stStatusWidget"]');
  return {busy: !!busy, n: document.querySelectorAll('[data-testid="stElementContainer"], [data-testid="stPlotlyChart"]').length,
          text: document.body.innerText}; })()"""


async def call(ws, counter, method, **params):
    counter[0] += 1
    await ws.send(json.dumps({"id": counter[0], "method": method, "params": params}))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("id") == counter[0]:
            return msg.get("result", {})


async def shoot(ws_url):
    counter = [0]
    async with websockets.connect(ws_url, max_size=64 * 1024 * 1024) as ws:
        await call(ws, counter, "Page.enable")
        await call(ws, counter, "Emulation.setDeviceMetricsOverride", width=1366, height=768, deviceScaleFactor=1, mobile=False)
        for name, path, query, marker in SHOTS:
            url = BASE + path + "?" + "&".join(f"{k}={quote(v)}" for k, v in (kv.split("=", 1) for kv in query.split("&")))
            await call(ws, counter, "Page.navigate", url=url)
            deadline, quiet_since = time.time() + 120, None
            while time.time() < deadline:
                await asyncio.sleep(1.0)
                r = await call(ws, counter, "Runtime.evaluate", expression=IDLE_JS, returnByValue=True)
                v = r.get("result", {}).get("value") or {}
                ready = v.get("n", 0) > 2 and not v.get("busy") and (marker is None or marker in v.get("text", ""))
                if ready:
                    quiet_since = quiet_since or time.time()
                    if time.time() - quiet_since > 2.5:        # nothing running for 2.5 s: the page is complete
                        break
                else:
                    quiet_since = None
            await asyncio.sleep(1.0)
            shot = await call(ws, counter, "Page.captureScreenshot", format="png")
            png = OUT / f"{name}.png"
            png.write_bytes(base64.b64decode(shot["data"]))
            print(f"saved {png.relative_to(ROOT)} ({png.stat().st_size // 1024} KB{'' if quiet_since else ', page may be incomplete'})")


def main():
    if not BROWSERS:
        print("No Edge or Chrome found; screenshots not taken.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    profile = OUT.parent / ".browser_profile"
    subprocess.Popen([BROWSERS[0], "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={profile}", f"--remote-debugging-port={PORT}",
                      "--window-size=1366,768", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    targets = None
    for _ in range(40):
        try:
            targets = json.load(urlopen(f"http://127.0.0.1:{PORT}/json", timeout=2))
            pages = [t for t in targets if t.get("type") == "page"]
            if pages:
                break
        except OSError:
            pass
        time.sleep(1)
    else:
        print("The browser did not start its debugging port.")
        return 1
    try:
        asyncio.run(shoot(pages[0]["webSocketDebuggerUrl"]))
    finally:
        try:
            version = json.load(urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=2))
            asyncio.run(_close(version["webSocketDebuggerUrl"]))
        except Exception:                                      # noqa: BLE001
            pass
    return 0


async def _close(url):
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"id": 1, "method": "Browser.close"}))


if __name__ == "__main__":
    sys.exit(main())
