"""DeepSeek-V4-Flash top-5 oracle through the local llama.cpp server.

Starts llama-server (CPU by default; llama.cpp's mmap is demand paging, so the 57.5 GB file is
streamed, never loaded: do not pass --no-mmap or --mlock) and asks for one greedy token with the top-5 probabilities. Kills the server on
exit. Run only when no other model is using the machine.

    python tools/dsv4_oracle.py
    KINDI_DSV4_MODEL=... KINDI_DSV4_PROMPT="Hello" python tools/dsv4_oracle.py
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("KINDI_LLAMA_BIN", r"C:\Users\rr\Desktop\llama-c81901a57\build-hip\bin\llama-server.exe")
MODEL = os.environ.get("KINDI_DSV4_MODEL",
                       r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf")
PROMPT = os.environ.get("KINDI_DSV4_PROMPT", "Hello")
PORT = int(os.environ.get("KINDI_DSV4_PORT", "8089"))
CTX = int(os.environ.get("KINDI_DSV4_CTX", "512"))
NGL = os.environ.get("KINDI_DSV4_NGL", "0")
THREADS = os.environ.get("KINDI_DSV4_THREADS", "6")


def wait_health(timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main():
    cmd = [BIN, "-m", MODEL, "-ngl", NGL, "-c", str(CTX), "-t", THREADS,
           "--host", "127.0.0.1", "--port", str(PORT), "--no-webui"]
    print("starting:", " ".join(cmd), flush=True)
    log = open(os.path.join(os.environ.get("TEMP", "."), "dsv4_server.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_health(float(os.environ.get("KINDI_DSV4_LOAD_TIMEOUT", "3600"))):
            raise SystemExit("server did not become healthy; see the log")
        print("server ready in %.1f s" % (time.time() - float(os.environ.get("KINDI_DSV4_T0", time.time()))), flush=True)
        body = {"prompt": PROMPT, "n_predict": 1, "temperature": 0.0, "top_k": 1,
                "n_probs": 5, "stream": False, "cache_prompt": False}
        req = urllib.request.Request("http://127.0.0.1:%d/completion" % PORT,
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            out = json.loads(r.read().decode("utf-8"))
        print(json.dumps(out, ensure_ascii=False, indent=1)[:4000], flush=True)
        probs = out.get("completion_probabilities") or []
        if probs:
            p = probs[0]
            print("generated token:", p.get("id"), repr(p.get("content")), flush=True)
            for e in (p.get("probs") or []):
                print("  top %8s  logprob %10.6f  prob %.6f" % (
                    e.get("tok_str", e.get("token")), e.get("logprob", 0.0),
                    e.get("prob", 0.0)), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        log.close()


if __name__ == "__main__":
    main()
