"""Logging proxy in front of Ollama: records tokens and timing for every call."""
import json, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM, PORT, LOG = sys.argv[1].rstrip("/"), int(sys.argv[2]), sys.argv[3]
LOCK = threading.Lock()
TRACKED = {"/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions"}
HOP = {"transfer-encoding", "connection", "content-length", "keep-alive", "host"}


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def _handle(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        req = urllib.request.Request(UPSTREAM + self.path, data=body, headers=hdrs, method=self.command)
        t0 = time.time()
        try:
            resp = urllib.request.urlopen(req, timeout=7200)
            code = resp.status
        except urllib.error.HTTPError as e:
            resp, code = e, e.code
        except Exception as e:
            self.send_error(502, str(e))
            return
        self.send_response(code)
        for k, v in resp.headers.items():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.end_headers()

        chunks, last, usage = [], None, None
        while True:
            line = resp.readline()
            if not line:
                break
            chunks.append(line)
            try:
                self.wfile.write(line)
                self.wfile.flush()
            except BrokenPipeError:
                break
            s = line.strip()
            if s.startswith(b"data:"):
                s = s[5:].strip()
            if s and s != b"[DONE]":
                try:
                    obj = json.loads(s)
                    last = obj
                    if isinstance(obj, dict) and obj.get("usage"):
                        usage = obj["usage"]
                except ValueError:
                    pass
        if last is None:
            try:
                last = json.loads(b"".join(chunks))
            except ValueError:
                last = {}

        path = self.path.split("?")[0]
        if path in TRACKED:
            try:
                rq = json.loads(body) if body else {}
            except ValueError:
                rq = {}
            last = last if isinstance(last, dict) else {}
            usage = usage or last.get("usage") or {}
            rec = {
                "t_start": t0, "t_end": time.time(), "path": path, "http_status": code,
                "model": rq.get("model") or last.get("model"),
                "input_tokens": last.get("prompt_eval_count", usage.get("prompt_tokens")),
                "output_tokens": last.get("eval_count", usage.get("completion_tokens")),
                "eval_duration_s": (last["eval_duration"] / 1e9) if last.get("eval_duration") else None,
                "prompt_eval_duration_s": (last["prompt_eval_duration"] / 1e9) if last.get("prompt_eval_duration") else None,
                "total_duration_s": (last["total_duration"] / 1e9) if last.get("total_duration") else None,
            }
            with LOCK, open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")

    do_GET = do_POST = do_DELETE = do_HEAD = _handle


if __name__ == "__main__":
    print(f"metering {UPSTREAM} on :{PORT} -> {LOG}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Proxy).serve_forever()