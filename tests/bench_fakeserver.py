# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A fake OpenAI-compatible streaming server with a stepped, continuously batched engine whose timing and tokens are
known in advance, so the sweep and gate verdicts can be checked against expected answers.

Step time = slowdown x roofline floor(contexts, users) from an inventory (or base_ms when none) + extras:
  ctx_penalty_ms_per_1k   per active user per 1K context (breaks P1)
  batch_penalty           step x (1 + batch_penalty x (B - 1)) (breaks P2)
  serial                  one request at a time, FIFO (a serializing server: P2 fails)
  jitter=(p, ms)          a step takes ms longer with probability p (breaks J)
  jitter_every=(n, ms)    every n-th step takes ms longer (breaks J with a stable mean)
  prefill_budget          prompt tokens prefilled per step (0 or None: whole prompt in one step, decode stalls)
  prefill_ms_per_token    time per prefilled token
  prefix_cache            a prompt seen before costs no prefill (what the sweep's per-request salts defeat)
  no_usage                never send usage (token counts unverifiable)
Tokens are a hash of (prompt, position); batch_variant mixes in the batch size (breaks A1), chunk_variant the
prefill chunk size (breaks A2). Prompt tokens = ceil(chars / 4) + 8, the same rule as Counter("chars:4") + 8.
"""

import hashlib
import json
import math
import queue
import random
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tt_kernel.bench import roofline

WORDS = ("the sea and sky are wide so we sail on past old stone towers where light falls each day as wind "
         "turns grey clouds into rain over quiet green hills").split()
TEMPLATE_TOKENS = 8


def prompt_tokens(text):
    return math.ceil(len(text) / 4) + TEMPLATE_TOKENS


class Job:
    def __init__(self, text, max_tokens, ignore_eos, eos_after, logprobs):
        self.text = text
        self.digest = hashlib.sha256(text.encode()).digest()
        self.prompt = prompt_tokens(text)
        self.prefilled = 0
        self.max_tokens = max_tokens
        self.ignore_eos = ignore_eos
        self.eos_after = eos_after
        self.logprobs = logprobs
        self.generated = 0
        self.chunk = None
        self.out = queue.Queue()

    def ctx(self):
        return self.prompt + self.generated


class Engine(threading.Thread):
    def __init__(self, cfg):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.inv = roofline.load_inventory(cfg["inventory"]) if cfg.get("inventory") else None
        self.rng = random.Random(cfg.get("seed", 1))
        self.waiting = []
        self.running = []
        self.lock = threading.Condition()
        self.stop = False
        self.steps = 0
        self.seen = set()

    def submit(self, job):
        with self.lock:
            if self.cfg.get("prefix_cache"):
                if job.digest in self.seen:
                    job.prefilled = job.prompt - 1
                self.seen.add(job.digest)
            self.waiting.append(job)
            self.lock.notify()

    def decode_ms(self, ctxs):
        c = self.cfg
        b = len(ctxs)
        if self.inv:
            mean_ctx = sum(ctxs) / b
            base = roofline.step_floor_s(self.inv, int(mean_ctx), b, c["gbps"]) * 1000.0
        else:
            base = c.get("base_ms", 5.0) + c.get("per_user_ms", 0.0) * b
        t = base * c.get("slowdown", 1.0) * (1 + c.get("batch_penalty", 0.0) * (b - 1))
        t += c.get("ctx_penalty_ms_per_1k", 0.0) * sum(ctxs) / 1024.0
        p, ms = c.get("jitter", (0.0, 0.0))
        if p and self.rng.random() < p:
            t += ms
        n, ms = c.get("jitter_every", (0, 0.0))
        if n and self.steps % n == n - 1:
            t += ms
        return t

    def token(self, job, pos, batch):
        h = hashlib.sha256(job.digest + pos.to_bytes(4, "little"))
        if self.cfg.get("batch_variant") and batch > 1 and pos % 7 == 3:
            h.update(batch.to_bytes(2, "little"))
        if self.cfg.get("chunk_variant") and job.chunk:
            h.update(job.chunk.to_bytes(4, "little"))
        v = int.from_bytes(h.digest()[:4], "little")
        return WORDS[v % len(WORDS)], v

    def run(self):
        deadline = time.monotonic()
        while not self.stop:
            with self.lock:
                while not self.waiting and not self.running and not self.stop:
                    self.lock.wait(0.1)
                    deadline = time.monotonic()
                c = self.cfg
                max_batch = 1 if c.get("serial") else c.get("max_batch", 64)
                # Admission: prefill the waiting jobs within the budget.
                budget = c.get("prefill_budget") or None
                prefill_tokens = 0
                admitted = []
                for job in list(self.waiting):
                    if len(self.running) + len(admitted) >= max_batch:
                        break
                    need = job.prompt - job.prefilled
                    take = need if budget is None else min(need, budget - prefill_tokens)
                    if take <= 0:
                        break
                    job.chunk = job.chunk or (budget or job.prompt)
                    job.prefilled += take
                    prefill_tokens += take
                    if job.prefilled == job.prompt:
                        admitted.append(job)
                        self.waiting.remove(job)
                active = list(self.running)
            ctxs = [j.ctx() for j in active]
            step = (self.decode_ms(ctxs) if active else 0.0) + prefill_tokens * c.get("prefill_ms_per_token", 0.0)
            deadline = max(deadline, time.monotonic() - 0.001) + step / 1000.0
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            batch = len(active) + len(admitted)
            done = []
            for job in active + admitted:
                word, v = self.token(job, job.generated, batch)
                job.generated += 1
                eos = not job.ignore_eos and job.eos_after and job.generated >= job.eos_after
                finish = "length" if job.generated >= job.max_tokens else ("stop" if eos else None)
                job.out.put((word, v, finish))
                if finish:
                    done.append(job)
            with self.lock:
                self.running = [j for j in active + admitted if j not in done]
                self.steps += 1


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine = None
    cfg = {}

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send_json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": "fake", "object": "model"}]})
        else:
            self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            return self.send_json(400, {"error": {"message": "bad JSON"}})
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self.send_json(404, {"error": {"message": "not found"}})
        allowed = {"model", "messages", "prompt", "stream", "stream_options", "max_tokens", "temperature", "seed",
                   "top_p", "max_completion_tokens"}
        if not self.cfg.get("strict"):
            allowed |= {"ignore_eos", "logprobs", "top_logprobs"}
        for key in body:
            if key not in allowed:
                return self.send_json(400, {"error": {"message": f"unsupported field: {key}"}})
        text = "\n".join(m["content"] for m in body["messages"]) if chat else body["prompt"]
        job = Job(text, body.get("max_tokens") or body.get("max_completion_tokens") or 16,
                  bool(body.get("ignore_eos")), self.cfg.get("eos_after", 0), body.get("top_logprobs") or 0)
        self.engine.submit(job)
        usage = bool((body.get("stream_options") or {}).get("include_usage")) and not self.cfg.get("no_usage")
        if not body.get("stream"):
            words = []
            while True:
                word, _, finish = job.out.get()
                words.append(word)
                if finish:
                    break
            return self.send_json(200, {"object": "chat.completion", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": " ".join(words)}, "finish_reason": finish}],
                "usage": {"prompt_tokens": job.prompt, "completion_tokens": job.generated,
                          "total_tokens": job.prompt + job.generated}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()
        try:
            if chat:
                send({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}}]})
            while True:
                word, v, finish = job.out.get()
                piece = " " + word
                choice = {"index": 0, "finish_reason": None}
                if chat:
                    choice["delta"] = {"content": piece}
                else:
                    choice["text"] = piece
                if job.logprobs:
                    top = {WORDS[(v + i) % len(WORDS)]: -0.1 * (i + 1) - (v % 97) / 1000.0
                           for i in range(min(job.logprobs, len(WORDS)))}
                    choice["logprobs"] = {"content": [{"token": piece, "logprob": top[word] if word in top else -0.1,
                                                       "top_logprobs": [{"token": t, "logprob": lp}
                                                                        for t, lp in top.items()]}]}
                send({"object": "chat.completion.chunk", "choices": [choice]})
                if finish:
                    send({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {},
                                                                          "finish_reason": finish}]})
                    break
            if usage:
                send({"object": "chat.completion.chunk", "choices": [],
                      "usage": {"prompt_tokens": job.prompt, "completion_tokens": job.generated,
                                "total_tokens": job.prompt + job.generated}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def start(cfg, port=0):
    """Start in this process: returns (server, engine, url)."""
    engine = Engine(cfg)
    engine.start()
    handler = type("H", (Handler,), {"engine": engine, "cfg": cfg})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, engine, f"http://127.0.0.1:{server.server_address[1]}"


def stop(server, engine):
    engine.stop = True
    server.shutdown()
    server.server_close()
