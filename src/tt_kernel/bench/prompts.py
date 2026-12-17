# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Prompt sets: real text, a distinct excerpt per user, sized to an exact token count with the engine's own counter.

Sources (cycled, so any length fits) are passed in as {name: text}. User u reads source u % 3 (of three sources)
starting at a different paragraph, and the prompt ends with a request for a long essay so engines without ignore_eos
keep generating.

Counters give the token count of a full chat-templated prompt:
  server      usage.prompt_tokens of a 1-token streamed request (exact, costs a prefill per probe)
  cmd:TEMPLATE  a shell command with {file}; prints one integer (e.g. a tokenizer CLI)
  chars:R     len(text) / R (offline estimate; tests and dry runs)
Piece counts are cached per (counter id, source, piece) in a JSON file, so each engine is counted once.
"""

import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import tempfile

from . import client

TASK = ("\n\n---\nAbove is excerpt {u} of a longer text. Write a long, detailed essay of at least 4000 words about "
        "it: go through it part by part, quote it, and explain every part in depth. Do not stop early.")
PIECE_CHARS = 2000


def split_pieces(text, size=PIECE_CHARS):
    """Pieces of about size chars, cut after a newline so joins don't merge tokens."""
    pieces, i = [], 0
    while i < len(text):
        j = min(i + size, len(text))
        if j < len(text):
            k = text.rfind("\n", i + size // 2, j)
            j = k + 1 if k > 0 else j
        pieces.append(text[i:j])
        i = j
    return pieces


class Counter:
    def __init__(self, spec, endpoint=None, dialect=None, cache_path=None):
        self.spec = spec
        self.endpoint = endpoint
        self.dialect = dialect or {}
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                self.cache = json.load(f)
        if spec == "server":
            self.id = f"server:{self.dialect.get('model', '?')}"
        else:
            self.id = spec
        self.probes = 0

    def save(self):
        if self.cache_path:
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.cache, f)
            os.replace(tmp, self.cache_path)

    def count(self, text):
        key = self.id + ":" + hashlib.sha256(text.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        self.probes += 1
        if self.spec.startswith("chars:"):
            n = math.ceil(len(text) / float(self.spec[6:]))
        elif self.spec.startswith("cmd:"):
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
                f.write(text)
            try:
                out = subprocess.run(self.spec[4:].replace("{file}", shlex.quote(f.name)), shell=True,
                                     capture_output=True, text=True, check=True).stdout
            finally:
                os.unlink(f.name)
            n = int(out.split()[-1])
        elif self.spec == "server":
            body = client.build_body(self.dialect, text, 1, self.dialect.get("model", "default"),
                                     self.dialect.get("kind", "chat"))
            body["stream_options"] = {"include_usage": True}
            rec = client.stream_request(self.endpoint, body, self.dialect.get("kind", "chat"), keep_text=False)
            if rec["error"] or rec["prompt_tokens"] is None:
                raise RuntimeError(f"server counter: {rec['error'] or 'no usage.prompt_tokens'}")
            n = rec["prompt_tokens"]
        else:
            raise ValueError(f"unknown counter {self.spec!r}")
        self.cache[key] = n
        if self.probes % 50 == 0:
            self.save()
        return n


SALT0 = "Session 000000000.\n\n"


def wrap(excerpt, u):
    return SALT0 + excerpt + TASK.format(u=u)


def salted(text, salt):
    """The same prompt with a different 9-digit session number up front, so no request reuses another's prefix
    cache. Fixed-width digits keep the token count (digits tokenize in fixed groups in common vocabularies); the
    server's usage.prompt_tokens is still checked per request."""
    return text.replace(SALT0, f"Session {salt % 10 ** 9:09d}.\n\n", 1)


def drop_words(text, n):
    """text without its last n whitespace-separated words."""
    for _ in range(max(n, 1)):
        k = text.rstrip().rfind(" ")
        k2 = text.rstrip().rfind("\n")
        cut = max(k, k2)
        text = text[:cut] if cut > 0 else text[:-1]
    return text


class PromptSet:
    """Distinct prompts per user at exact token lengths for one counter."""

    def __init__(self, counter, sources):
        self.counter = counter
        self.sources = sources
        self.pieces = {name: split_pieces(text) for name, text in self.sources.items()}
        self.names = sorted(self.sources)

    def fingerprint(self):
        h = hashlib.sha256()
        for name in self.names:
            h.update(name.encode() + b"\0" + self.sources[name].encode())
        h.update(SALT0.encode() + TASK.encode())
        return h.hexdigest()[:16]

    def _added(self, text):
        # Tokens a fragment adds, counted inside the template so the template's own tokens cancel.
        return self.counter.count(wrap(text, 0)) - self.counter.count(wrap("", 0))

    def build(self, u, target):
        """Prompt text for user u with `target` tokens in the full chat-templated request, and its measured count.
        Whole pieces and the tail are sized with small counts; the full prompt is counted only a few times to
        correct the joins (each full count is a prefill on the server counter)."""
        name = self.names[u % len(self.names)]
        pieces = self.pieces[name]
        start = int(((u // len(self.names)) * 0.6180339887) % 1.0 * len(pieces))
        parts, i = [], start
        est = self.counter.count(wrap("", u))
        while True:
            n = max(self._added(pieces[i % len(pieces)]), 0)
            if est + n > target:
                break
            parts.append(pieces[i % len(pieces)])
            est += n
            i += 1
        words = re.findall(r"\s*\S+", pieces[i % len(pieces)])
        lo, hi, k = 0, len(words), 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._added("".join(words[:mid])) <= target - est:
                k, lo = mid, mid + 1
            else:
                hi = mid - 1
        body = "".join(parts) + "".join(words[:k])
        n = self.counter.count(wrap(body, u))
        for _ in range(8):
            if n == target:
                break
            if n > target:
                body = drop_words(body, n - target)
            else:
                body += " ." * (target - n)
            n = self.counter.count(wrap(body, u))
        while n > target:
            body = drop_words(body, 1)
            n = self.counter.count(wrap(body, u))
        text = wrap(body, u)
        return {"user": u, "source": name, "start_piece": start, "target": target, "tokens": n,
                "sha256": hashlib.sha256(text.encode()).hexdigest()[:16], "text": text}

    def build_set(self, users, target):
        prompts = [self.build(u, target) for u in range(users)]
        self.counter.save()
        return prompts


def short_prompt(u=0):
    return f"Request {u}: write one sentence about the sea."
