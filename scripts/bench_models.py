import json
import signal
import subprocess
import sys
import time
import urllib.request

BIN = "/opt/cheap-llm-stack/bin/llama-server"
M = "/opt/cheap-llm-stack/models"
PORT = "10201"

prompt = (
    "Spiega in modo conciso perché su un computer a scheda singola con poca memoria "
    "conviene quantizzare i pesi di un modello linguistico e usare una cache KV a 8 bit. "
    "Elenca tre compromessi pratici e tre vantaggi misurabili, senza inventare numeri. "
) * 6


def wait_health(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen("http://127.0.0.1:%s/health" % PORT, timeout=2)
            return time.time() - t0
        except Exception:
            time.sleep(1)
    return None


for name in sys.argv[1:]:
    p = subprocess.Popen(
        [BIN, "-m", "%s/%s.gguf" % (M, name), "--host", "127.0.0.1", "--port", PORT,
         "-t", "8", "-tb", "8", "-c", "8192", "-fa", "on",
         "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--no-webui"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    load = wait_health()
    if load is None:
        print("%-34s LOAD FAIL" % name, flush=True)
        p.kill()
        continue
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 64, "temperature": 0.2, "stream": False}).encode()
    t1 = time.time()
    d = json.loads(urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:%s/v1/chat/completions" % PORT, data=body,
        headers={"content-type": "application/json"}), timeout=900).read())
    wall = time.time() - t1
    tm = d.get("timings", {})
    print("%-34s load=%5.1fs prompt=%4d prefill=%6.1f t/s decode=%5.2f t/s wall=%5.1fs out=%d" % (
        name, load, tm.get("prompt_n", 0), tm.get("prompt_per_second", 0) or 0,
        tm.get("predicted_per_second", 0) or 0, wall, tm.get("predicted_n", 0)), flush=True)
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(20)
    except Exception:
        p.kill()
    time.sleep(2)
