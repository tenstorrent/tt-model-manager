# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Minimal streaming HTTP/1.1 client for OpenAI-compatible servers. Raw sockets with TCP_NODELAY, so each SSE event
is stamped when its bytes arrive (not when a buffered reader hands them over)."""

import hashlib
import json
import socket
import time
import urllib.parse


class HttpError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


def now_us():
    return time.monotonic_ns() // 1000


class Endpoint:
    def __init__(self, url, api_key=None, timeout=7200.0):
        u = urllib.parse.urlparse(url if "://" in url else "http://" + url)
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or 80
        self.prefix = u.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def connect(self):
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    def _request_bytes(self, method, path, body):
        data = b"" if body is None else json.dumps(body).encode()
        head = [f"{method} {self.prefix}{path} HTTP/1.1", f"Host: {self.host}:{self.port}", "Connection: close",
                "Accept: text/event-stream, application/json"]
        if body is not None:
            head += ["Content-Type: application/json", f"Content-Length: {len(data)}"]
        if self.api_key:
            head.append(f"Authorization: Bearer {self.api_key}")
        return ("\r\n".join(head) + "\r\n\r\n").encode() + data

    def stream(self, method, path, body=None, sock=None, on_send=None):
        """Yield (t_us, line) for each body line as it arrives. Raises HttpError on a non-2xx status."""
        s = sock or self.connect()
        try:
            req = self._request_bytes(method, path, body)
            if on_send:
                on_send(now_us())
            s.sendall(req)
            buf = b""
            while b"\r\n\r\n" not in buf:
                data = s.recv(65536)
                if not data:
                    raise HttpError(0, "connection closed before headers")
                buf += data
            head, buf = buf.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            status = int(lines[0].split()[1])
            headers = {k.strip().lower(): v.strip() for k, v in (h.split(":", 1) for h in lines[1:] if ":" in h)}
            chunked = "chunked" in headers.get("transfer-encoding", "").lower()
            length = int(headers["content-length"]) if "content-length" in headers else None
            body_iter = self._chunked(s, buf) if chunked else self._plain(s, buf, length)
            if status >= 300:
                raise HttpError(status, b"".join(d for _, d in body_iter).decode(errors="replace"))
            pending = b""
            for t, data in body_iter:
                pending += data
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    yield t, line.rstrip(b"\r").decode("utf-8", errors="replace")
            if pending:
                yield now_us(), pending.decode("utf-8", errors="replace")
        finally:
            s.close()

    @staticmethod
    def _plain(s, buf, length):
        got = 0
        if buf:
            got += len(buf)
            yield now_us(), buf
        while length is None or got < length:
            data = s.recv(65536)
            if not data:
                return
            got += len(data)
            yield now_us(), data

    @staticmethod
    def _chunked(s, buf):
        def more():
            data = s.recv(65536)
            if not data:
                raise HttpError(0, "connection closed mid-chunk")
            return data
        while True:
            while b"\r\n" not in buf:
                buf += more()
            size_line, buf = buf.split(b"\r\n", 1)
            size = int(size_line.split(b";")[0], 16)
            if size == 0:
                return
            while len(buf) < size + 2:
                t = now_us()
                if buf:
                    take = min(len(buf), size)
                    yield t, buf[:take]
                    buf, size = buf[take:], size - take
                    if size == 0:
                        break
                buf += more()
            if size:
                yield now_us(), buf[:size]
                buf = buf[size:]
            while len(buf) < 2:
                buf += more()
            buf = buf[2:]

    def json(self, method, path, body=None):
        text = "\n".join(line for _, line in self.stream(method, path, body))
        return json.loads(text) if text.strip() else None


def text_of(delta):
    """Text an event carries: content and reasoning (harmony analysis, thinking) both count as generated tokens."""
    return (delta.get("content") or "") + (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "")


def stream_request(ep, body, kind="chat", sock=None, t0_us=0, keep_text=True, rec=None, stop_after=None):
    """One streamed completion. Returns the stream record that stats.py reads (times relative to t0_us). Pass rec
    (a dict) to watch its chunks fill from another thread; stop_after=N closes the connection after N text events
    (a client that leaves mid-reply)."""
    path = "/v1/chat/completions" if kind == "chat" else "/v1/completions"
    rec = rec if rec is not None else {}
    rec.update({"t_send_us": None, "chunks": [], "prompt_tokens": None, "completion_tokens": None, "finish": None,
           "error": None, "logprobs": [], "hashes": []})
    text = []

    def sent(t):
        rec["t_send_us"] = t - t0_us
    try:
        for t, line in ep.stream("POST", path, body, sock=sock, on_send=sent):
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if not isinstance(ev, dict):
                continue
            if ev.get("error"):
                rec["error"] = f"error event: {json.dumps(ev['error'])[:300]}"
                break
            if ev.get("usage"):
                rec["prompt_tokens"] = ev["usage"].get("prompt_tokens", rec["prompt_tokens"])
                rec["completion_tokens"] = ev["usage"].get("completion_tokens", rec["completion_tokens"])
            for ch in ev.get("choices") or []:
                piece = text_of(ch.get("delta") or {}) if kind == "chat" else (ch.get("text") or "")
                if piece:
                    rec["chunks"].append([t - t0_us, len(piece)])
                    text.append(piece)
                lp = ch.get("logprobs")
                if lp and lp.get("content"):
                    for item in lp["content"]:
                        rec["logprobs"].append({"token": item.get("token"), "logprob": item.get("logprob"),
                                                "top": {x["token"]: x["logprob"] for x in item.get("top_logprobs") or []}})
                for key in ("logits_hash", "x_logits_hash"):
                    if ch.get(key) is not None:
                        rec["hashes"].append(ch[key])
                rec["finish"] = ch.get("finish_reason") or rec["finish"]
            if stop_after is not None and len(rec["chunks"]) >= stop_after:
                rec["finish"] = "client_closed"
                break
    except (HttpError, OSError, ValueError) as e:
        rec["error"] = str(e)
    full = "".join(text)
    rec["text_sha256"] = hashlib.sha256(full.encode()).hexdigest()
    if keep_text:
        rec["text"] = full
    if not rec["logprobs"]:
        del rec["logprobs"]
    if not rec["hashes"]:
        del rec["hashes"]
    return rec


def build_body(dialect, prompt, max_tokens, model, kind="chat", extra=None):
    """Request body using only the fields the engine accepts (dialect from probe_dialect)."""
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0}
    if kind == "chat":
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    if dialect.get("stream_options", True):
        body["stream_options"] = {"include_usage": True}
    if dialect.get("ignore_eos"):
        body["ignore_eos"] = True
    if dialect.get("seed", True):
        body["seed"] = 0
    body.update(extra or {})
    return body


def probe_dialect(ep, kind="chat"):
    """Which optional fields the server takes: model id, stream_options, ignore_eos, logprobs. Strict servers
    (tt-lab rejects unknown fields) answer 400, so each is tried alone."""
    d = {"model": "default", "kind": kind}
    try:
        models = ep.json("GET", "/v1/models")
        d["model"] = models["data"][0]["id"]
    except Exception:  # noqa: BLE001 - a server without /v1/models still works with any model name
        pass
    base = {"stream_options": False, "seed": False}
    ok = stream_request(ep, build_body(base, "Hi", 2, d["model"], kind), kind)
    if ok["error"]:
        raise RuntimeError(f"server does not answer a minimal streamed request: {ok['error']}")
    for name, extra in [("stream_options", {"stream_options": {"include_usage": True}}), ("seed", {"seed": 0}),
                        ("ignore_eos", {"ignore_eos": True}), ("logprobs", {"logprobs": True, "top_logprobs": 20})]:
        rec = stream_request(ep, build_body(base, "Hi", 2, d["model"], kind, extra), kind)
        d[name] = rec["error"] is None and (name != "logprobs" or "logprobs" in rec)
    return d
