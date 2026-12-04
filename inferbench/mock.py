"""Deterministic protocol fixture. Not a model or GPU simulator."""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            n = max(1,min(32,int(body["max_tokens"])))
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        def emit(obj):
            self.wfile.write(("data: "+(obj if isinstance(obj,str) else json.dumps(obj))+"\n\n").encode())
            self.wfile.flush()
        try:
            time.sleep(.01)
            for _ in range(n):
                emit({"choices":[{"delta":{"content":" token"}}]})
                time.sleep(.002)
            emit({"choices":[{"delta":{},"finish_reason":"length"}]})
            emit({"choices":[],"usage":{"prompt_tokens":len(body["messages"][0]["content"].split()),"completion_tokens":n}})
            emit("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass


def server(port=0):
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)
