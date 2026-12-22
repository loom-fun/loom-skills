"""Adversarial correctness probe of a drafting package (diagnostic, not a gate).

  adv.py record PKG URL OUT.jsonl SCENARIO[,SCENARIO] [--seq]   run the scenarios, save every request and reply (--seq: one request at a time)
  adv.py judge PKG LLAMA_URL REC.jsonl [--par 4]                every greedy reply, every token: llama.cpp continues Loom's own text; where its choice
                                                                differs, the gates' near-tie rule decides and Loom's token is forced (teacher forcing)
  adv.py compare PKG DRAFT.jsonl TARGET.jsonl [--llama URL]     drafted against undrafted, the first divergence of each request
"""
import concurrent.futures as cf
import json
import math
import os
import random
import re
import sys
import threading
import time

import requests

from bench_common import Package, doc, draft_counters, near_tie, near_tie_at, top_logprobs

TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": list(p)}}}
         for n, d, p in (("get_weather", "Current weather for a city.", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}),
                         ("write_file", "Write a text file.", {"path": {"type": "string"}, "content": {"type": "string"}}))]
COPY = {
    "code": "def merge(a, b):\n    \"\"\"Merge two sorted lists.\"\"\"\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n\n\nclass Ring:\n    def __init__(self, n):\n        self.n, self.data, self.at = n, [0.0] * n, 0\n\n"
            "    def push(self, x):\n        self.data[self.at % self.n] = x\n        self.at += 1\n        return self.data[(self.at - 1) % self.n]\n",
    "table": "\n".join(f"| {i:03d} | {(i * 7919) % 10007:5d} | {(i * i * 31) % 9973 / 100:.2f} | row-{chr(97 + i % 26)}{i % 7} |" for i in range(1, 41)),
    "unicode": "東京は今日も晴れです。気温は二十三度、湿度は四十五パーセント。🎉🚀 Привет, мир! Ça va très bien, merci. 你好，世界！机器学习很有趣。\nالسلام عليكم ورحمة الله 😀😃😄 "
               "Größe, Straße, Übergang — “quotes” … naïve café. 한국어도 조금 써 봅시다. ∑∫√≠≤≥ αβγδε\n" * 4,
    "json": json.dumps([{"id": i, "name": f"item {i}", "tags": ["a" * (i % 4 + 1), "β"], "price": i * 1.25, "ok": i % 3 == 0} for i in range(20)], indent=1, ensure_ascii=False),
}


class Run:
    def __init__(self, pkg, url, out, seq):
        try:
            P = Package(pkg)
        except Exception as e:  # noqa: BLE001   a card whose chat renderer this kit lacks: the cancel scenarios need only its tokenizer
            print(f"no renderer ({str(e)[:80]}): tokenizer only", flush=True)
            from types import SimpleNamespace
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(pkg + "/tokenizer.json")
            P = SimpleNamespace(path=pkg, tok=tk, model_id=json.load(open(pkg + "/llm_config.json"))["model_id"], ids=lambda s: tk.encode(s, add_special_tokens=False).ids)
        self.P, self.url, self.f, self.seq, self.lock = P, url, open(out, "a"), seq, threading.Lock()
        self.ids_all = self.P.ids(doc(32000))

    def text(self, n, at=0):
        """n tokens of real text from token `at` (cyclic)."""
        t = self.ids_all
        out = []
        while len(out) < n:
            out += t[(at + len(out)) % len(t):][:n - len(out)]
        return self.P.tok.decode(out)

    def size(self, messages, tools=None):
        return len(self.P.ids(self.P.render_messages(messages, tools)))

    def counters(self):
        try:
            return draft_counters(requests.get(self.url + "/metrics", timeout=20).text)
        except requests.RequestException:
            return {}

    def chat(self, name, messages, max_tokens, cancel_after=None, **kw):
        body = {"model": self.P.model_id, "messages": messages, "max_tokens": max_tokens, "temperature": 0, **kw}
        t0 = time.time()
        rec = {"name": name, "request": body, "t0": t0}
        try:
            if cancel_after is not None:
                r = requests.post(self.url + "/v1/chat/completions", json=dict(body, stream=True), stream=True, timeout=1800)
                text = think = ""
                k = 0
                for line in r.iter_lines():
                    if line.startswith(b"data: ") and line != b"data: [DONE]":
                        d = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
                        text += d.get("content") or ""
                        think += d.get("reasoning_content") or d.get("reasoning") or ""
                        k += 1
                        if k >= cancel_after:
                            break
                r.close()
                rec.update(cancelled=True, message={"role": "assistant", "content": text, "reasoning_content": think}, finish="cancel", chunks=k)
            else:
                r = requests.post(self.url + "/v1/chat/completions", json=body, timeout=7000)
                j = r.json()
                if r.status_code != 200:
                    rec["error"] = f"HTTP {r.status_code}: {r.text[:300]}"
                else:
                    c = j["choices"][0]
                    rec.update(message=c["message"], finish=c["finish_reason"], usage=j["usage"])
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[:300]
        rec["seconds"] = round(time.time() - t0, 1)
        m = rec.get("message") or {}
        s = json.dumps(m, ensure_ascii=False)
        bad = "\ufffd" in s
        u = rec.get("usage") or {}
        short = missing_text(self.P, rec)
        if short:
            rec["short"] = short
        with self.lock:
            self.f.write(json.dumps(rec) + "\n"); self.f.flush()
            print(f"REC {name}: prompt {u.get('prompt_tokens')} cached {(u.get('prompt_tokens_details') or {}).get('cached_tokens')} out {u.get('completion_tokens')} "
                  f"{rec.get('finish')} {rec['seconds']}s{' INVALID CHARACTER' if bad else ''}{' ERROR ' + rec['error'] if 'error' in rec else ''}{' ERROR MISSING TEXT ' + short if short else ''}", flush=True)
        return rec

    def turn(self, name, messages, user, n, **kw):
        messages.append({"role": "user", "content": user})
        r = self.chat(name, list(messages), n, **kw)
        m = r.get("message") or {}
        messages.append({"role": "assistant", "content": m.get("content") or "", **({"reasoning_content": m["reasoning_content"]} if m.get("reasoning_content") else {}),
                         **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})})
        return r

    def fill_turn(self, name, messages, end, q, n, at=0, **kw):
        """A turn whose rendered prompt ends `end` tokens in: the reply crosses the next positions."""
        need = end - self.size(messages + [{"role": "user", "content": q + "\n\n"}])
        if need < 0:
            return None
        return self.turn(name, messages, q + "\n\n" + self.text(max(need, 1), at), n, **kw)

    # ---- scenarios
    def grow(self, bounds=(1024, 2048, 4096, 8192, 10240, 16384, 24576, 32768)):
        for k, (back, q) in enumerate(((90, "Here is the next part of the document. Discuss it in detail."), (7, "Explain this part to a new engineer, step by step."))):
            ms = []
            for b in bounds:
                self.fill_turn(f"grow{k}@{b}", ms, b - back, q, 260, at=b + 911 * k)
                if b in (2048, 8192, 16384):
                    self.turn(f"grow{k}@{b}+", ms, "Continue.", 120)

    def far(self):
        ms = []
        for b in (49152, 65536):
            self.fill_turn(f"far@{b}", ms, b - 60, "Here is more of the document. Discuss it in detail.", 300, at=b)

    def long(self):
        for k, (at, n) in enumerate(((0, 3000), (6400, 3000), (14600, 3000))):
            q = "Write a very long, detailed essay (at least 3000 words) on the design of operating systems, with many sections and code examples."
            if at:
                self.fill_turn(f"long@{at}", [], at, "Write a very long, detailed tutorial (at least 3000 words) from this documentation, with code examples.", n, at=5000 * k)
            else:
                self.chat("long@0", [{"role": "user", "content": q}], n)

    def copy(self):
        for k, (kind, src) in enumerate(COPY.items()):
            for at in (0, 7000 + 150 * k, 15600 + 60 * k):
                ms = [{"role": "user", "content": self.text(at, 3000 * k)}, {"role": "assistant", "content": "Noted."}] if at else []
                r = self.chat(f"copy-{kind}@{at}", ms + [{"role": "user", "content": "Repeat the following text exactly, character for character, with nothing before or after it:\n\n" + src}], 3500)
                c = (r.get("message") or {}).get("content") or ""
                print(f"COPY {kind}@{at}: {'exact' if src.strip() in c else 'NOT EXACT'} ({r.get('finish')})", flush=True)

    def jobs(self, seed):
        R = random.Random(seed)
        J = []
        topics = ["how a CPU cache works", "the history of the printing press", "how to bake bread", "binary search trees in Python", "the water cycle", "regular expressions",
                  "how vaccines work", "the rules of chess", "TCP congestion control", "matrix multiplication", "photosynthesis", "SQL joins"]
        for i, t in enumerate(topics):
            J.append((f"short{i}", lambda n, t=t, m=R.choice((40, 90, 170, 330)): self.chat(n, [{"role": "user", "content": f"Explain {t}."}], m)))
        for i in range(3):
            J.append((f"essay{i}", lambda n, t=R.choice(topics): self.chat(n, [{"role": "user", "content": f"Write a long, detailed essay on {t}, with examples."}], 1300)))
        for i in range(6):
            sz, m, at = R.choice((900, 1900, 3100, 7950, 9000, 12000)), R.choice((60, 200, 450)), R.randrange(20000)
            J.append((f"doc{i}-{sz}", lambda n, sz=sz, m=m, at=at: self.chat(n, [{"role": "user", "content": "Discuss this text in detail.\n\n" + self.text(sz, at)}], m)))
        for i, q in enumerate(("What's the weather in Paris in celsius and in Rome in fahrenheit?", "Write a file /tmp/hello.py containing a Python program that prints the first 20 primes.",
                               "Check the weather in München, then in 東京.")):
            J.append((f"tool{i}", lambda n, q=q: self.chat(n, [{"role": "user", "content": q}], 500, tools=TOOLS)))
        for i in range(4):
            J.append((f"sampled{i}", lambda n, i=i, t=R.choice(topics): self.chat(n, [{"role": "user", "content": f"Tell me something surprising about {t}."}], 220, temperature=0.7, top_p=0.9, top_k=20, seed=100 + i)))
        for i in range(4):
            pen = {"presence_penalty": 1.5} if i % 2 else {"repeat_penalty": 1.1, "frequency_penalty": 0.5}
            J.append((f"penalty{i}", lambda n, pen=pen, t=R.choice(topics): self.chat(n, [{"role": "user", "content": f"Write three paragraphs on {t}."}], 220, **pen)))
        for i in range(3):
            def conv(n, i=i, t=R.choice(topics)):
                ms = []
                for k, (q, m) in enumerate(((f"Explain {t} briefly.", 120), ("Go on.", 60), ("Give an example.", 150), ("Thanks. And why?", 90), ("Shorter.", 40))):
                    self.turn(f"{n}.{k}", ms, q, m)
            J.append((f"conv{i}", conv))
        R.shuffle(J)
        return J

    def mixed(self):
        for seed, w in ((1, 4), (2, 3), (3, 2)):
            before = self.counters()
            with cf.ThreadPoolExecutor(1 if self.seq else w) as ex:
                list(ex.map(lambda j: j[1](f"mixed{seed}/{j[0]}"), self.jobs(seed)))
            self.acc(f"mixed{seed} ({w} streams)", before)

    def burst(self):
        """The cancel scenario's requests, none cancelled: B runs to its end instead."""
        self.cancel(burst=True)

    def cancel(self, burst=False):
        for k, cut in enumerate((3, 25, 80, 160, 333, 500)):
            tid = f"{'burst' if burst else 'cancel'}{k}"
            top = self.text((700, 1900, 7900, 8100, 12000, 16200)[k], 2500 * k)
            with cf.ThreadPoolExecutor(1 if self.seq else 4) as ex:
                a = ex.submit(self.chat, tid + "/A", [{"role": "user", "content": f"Write a long essay on the number {k + 3} in mathematics."}], 900)
                u = {"role": "user", "content": "Write a long, detailed discussion of this text.\n\n" + top}
                b = self.chat(tid + "/B", [u], cut if burst else 2000, cancel_after=None if burst else cut)
                m = b.get("message") or {}
                c = ex.submit(self.chat, tid + "/C", [u, {"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or ""},
                                                      {"role": "user", "content": "Go on from there."}], 260)
                d = ex.submit(self.chat, tid + "/D", [{"role": "user", "content": f"List {k + 5} facts about rivers, with numbers."}], 200)
                e = ex.submit(self.chat, tid + "/E", [u], 200)   # the cancelled request again
                rs = [x.result() for x in (a, c, d, e)]
                if any('error' in r for r in rs):
                    print(f'SERVER DEAD after {tid}', requests.get(self.url + '/v1/status', timeout=20).text[:1500], flush=True)
                    return

    # ---- cancels, each shape alone: rounds until the server dies
    def rounds(self, what, one, n=10):
        for k in range(n):
            one(f"{what}{k}", k)
            r = self.chat(f"{what}{k}/ok", [{"role": "user", "content": f"Name river number {k + 1}."}], 40)
            if "error" in r:
                print(f"KILL {what}: DEAD in round {k + 1} of {n}", flush=True)
                return
        print(f"KILL {what}: survived {n} rounds", flush=True)

    def essay(self, k):
        return [{"role": "user", "content": f"Write a long essay on the number {k + 3} in mathematics."}]

    def page(self, k, n=700):
        return [{"role": "user", "content": "Write a long, detailed discussion of this text.\n\n" + self.text(n + 13 * k, 997 * k)}]

    def killA(self):
        """The only stream, cancelled while it drafts."""
        self.rounds("killA", lambda n, k: self.chat(n + "/A", self.essay(k), 900, cancel_after=3 + 7 * k))

    def killB(self):
        """One stream drafts to its end; a second one is cancelled after its first chunks; nothing else arrives."""
        def one(n, k):
            with cf.ThreadPoolExecutor(1) as ex:
                a = ex.submit(self.chat, n + "/A", self.essay(k), 300)
                self.chat(n + "/B", self.page(k), 2000, cancel_after=3 + 5 * k)
                a.result()
        self.rounds("killB", one)

    def killC(self):
        """The only drafting stream is cancelled while another prompt is being prefilled."""
        def one(n, k):
            with cf.ThreadPoolExecutor(1) as ex:
                a = ex.submit(self.chat, n + "/A", self.essay(k), 900, cancel_after=20 + k)
                time.sleep(0.25 + 0.04 * k)
                self.chat(n + "/B", self.page(k, (700, 3000, 9000)[k % 3]), 60)
                a.result()
        self.rounds("killC", one, 15)

    def killD(self):
        """Two streams, one cancelled, three requests at that moment (the shape that failed)."""
        def one(n, k):
            with cf.ThreadPoolExecutor(4) as ex:
                a = ex.submit(self.chat, n + "/A", self.essay(k), 300)
                self.chat(n + "/B", self.page(k), 2000, cancel_after=3 + k % 4)
                fs = [ex.submit(self.chat, f"{n}/{x}", m, 60) for x, m in (("C", self.page(k) + [{"role": "assistant", "content": "Noted."}, {"role": "user", "content": "Go on."}]),
                                                                        ("D", self.essay(k + 50)), ("E", self.page(k)))]
                [f.result() for f in (a, *fs)]
        self.rounds("killD", one, 25)

    def plain(self, n, k):
        """n requests at once, none cancelled; True when all were answered."""
        with cf.ThreadPoolExecutor(n) as ex:
            fs = [ex.submit(self.chat, f"plain{n}.{k}/{i}", self.page(i, (0, 700, 2500)[i % 3] or 60) if i % 2 else self.essay(i + k), (60, 200, 350)[i % 3]) for i in range(n)]
            bad = [r["error"][:120] for r in (f.result() for f in fs) if "error" in r]
        print(f"KILL plain {n} at once, round {k + 1}: {n - len(bad)} answered, {len(bad)} failed {bad[:1]}", flush=True)
        return not bad

    def five(self):
        self.plain(4, 0) and self.plain(5, 0)

    def nine(self):
        self.plain(4, 0) and self.plain(9, 0)

    def crowd(self):
        for k in range(5):
            for n in (5, 6, 7, 8, 9, 10, 11, 12):
                if not self.plain(n, k):
                    return

    def joinlong(self):
        """Long prompts (their replies cross 8192, 12288, 16384 and 32768) that decode while short requests join, end and are cancelled."""
        R = random.Random(11)
        L = [(8192 - 60, 500), (12288 - 90, 350), (16384 - 40, 500), (32768 - 70, 400), (8192 - 7, 300), (16384 - 130, 600), (20480 - 50, 200), (9000, 700)]
        J = []
        for i, (at, n) in enumerate(L):
            J.append(lambda i=i, at=at, n=n: self.fill_turn(f"joinlong{i}@{at}", [], at, "Discuss this documentation in detail.", n, at=2300 * i))
            for j in range(5):
                m, cut = R.choice((25, 60, 130, 240)), R.randrange(2, 60) if j == 4 else None
                J.append(lambda i=i, j=j, m=m, cut=cut: self.chat(f"joinlong{i}/s{j}", self.essay(10 * i + j) if j % 2 else self.page(3 * i + j, (90, 700, 2100)[j % 3]), m if cut is None else 900, cancel_after=cut))
        before = self.counters()
        with cf.ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda f: f(), J))
        self.acc("joinlong (4 streams)", before)

    def fourlong(self):
        """Four prompts of more than 30K tokens at once, 400-token replies; the last round repeats the first (cached prefixes)."""
        for k in range(6):
            with cf.ThreadPoolExecutor(1 if self.seq else 4) as ex:
                j = k % 5
                fs = [ex.submit(self.fill_turn, f"fourlong{k}/{i}", [], (30100, 31869, 32768 - 200, 33500)[i] + 37 * j, "Discuss this documentation in detail.", 400, at=1700 * i + 6100 * j) for i in range(4)]
                bad = [r["name"] for r in (f.result() for f in fs) if "error" in r or "short" in r]
            print(f"FOURLONG round {k + 1}: {4 - len(bad)} good, bad {bad}", flush=True)

    def deepswitch(self):
        """One stream copies text (deep drafts) across a position while short requests join, end and are cancelled, with gaps in which it is alone."""
        for i, b in enumerate((1024, 2048, 4096, 8192)):
            for k, (kind, src) in enumerate(COPY.items()):
                n = f"deep-{kind}@{b}"
                q = {"role": "user", "content": "Repeat the following text exactly, character for character, with nothing before or after it:\n\n" + src}
                need = b - (60, 400)[(i + k) % 2] - self.size([{"role": "user", "content": "x"}, {"role": "assistant", "content": "Noted."}, q])
                ms = ([{"role": "user", "content": self.text(need, 3000 * k + 500 * i)}, {"role": "assistant", "content": "Noted."}] if need > 30 else []) + [q]
                R, joins = random.Random(10 * i + k), 0
                with cf.ThreadPoolExecutor(1) as ex:
                    a = ex.submit(self.chat, n, ms, 3500)
                    while not self.seq and not a.done() and joins < 40:
                        time.sleep(R.choice((0.3, 0.7, 1.2)))
                        if a.done():
                            break
                        self.chat(f"{n}/j{joins}", self.page(joins, 300) if joins % 3 == 1 else self.essay(joins), 400 if joins % 3 == 2 else R.choice((9, 24, 50)), cancel_after=R.randrange(2, 25) if joins % 3 == 2 else None)
                        joins += 1
                    r = a.result()
                c = (r.get("message") or {}).get("content") or ""
                u = r.get("usage") or {}
                print(f"COPY {n}: {'exact' if src.strip() in c else 'NOT EXACT'} ({r.get('finish')}), positions {u.get('prompt_tokens')} to {u.get('total_tokens')}, {joins} requests joined", flush=True)

    PENS = {"p15f05": dict(presence_penalty=1.5, frequency_penalty=0.5), "p15f10": dict(presence_penalty=1.5, frequency_penalty=1.0),
            "p20f20": dict(presence_penalty=2.0, frequency_penalty=2.0), "r11f05": dict(repeat_penalty=1.1, frequency_penalty=0.5)}

    def penrep(self):
        """The sampling gate's penalized repetitive request, alone, 10 times per setting, every other time after a reply that repeats itself (full
        acceptance) or an essay: what the row did before must not change the text beyond rounding."""
        ms = [{"role": "user", "content": "Write the word apple twenty times, separated by spaces, and nothing else."}]
        for s, pen in self.PENS.items():
            for k in range(10):
                if k % 3 == 1:
                    self.chat(f"between-{s}/{k}", [{"role": "user", "content": "Repeat the following text exactly:\n\n" + COPY["code"]}], 500)
                elif k % 3 == 2:
                    self.chat(f"between-{s}/{k}", self.essay(k), 60)
                self.chat(f"penrep-{s}/{k}", ms, 128, **pen)

    def pentopics(self):
        """Penalized prose on twelve subjects, alone."""
        for i, t in enumerate(("a CPU cache", "the printing press", "bread", "binary search trees", "the water cycle", "regular expressions", "vaccines", "chess", "TCP", "matrices", "photosynthesis", "SQL joins")):
            s = ("r11f05", "p15f05", "p20f20")[i % 3]
            self.chat(f"pentopic{i}-{s}", [{"role": "user", "content": f"Write three paragraphs on {t}."}], 220, **self.PENS[s])

    def replay(self):
        """Saved replies of an earlier run, to be judged again."""
        for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adv_replay.jsonl")):
            self.f.write(x)
        self.f.flush()

    def killmix(self):
        """Four workers, 240 requests of mixed sizes, a third of them cancelled at a random chunk."""
        R = random.Random(7)
        J = [(i, R.choice((0, 0, 300, 900, 2500, 8000)), R.choice((30, 120, 400)), R.randrange(1, 150) if R.random() < 0.34 else None) for i in range(240)]

        def one(j):
            i, sz, m, cut = j
            return self.chat(f"killmix{i}", self.page(i % 20, sz) if sz else self.essay(i), 1500 if cut else m, cancel_after=cut)
        with cf.ThreadPoolExecutor(4) as ex:
            bad = [r["name"] for r in ex.map(one, J) if "error" in r]
        print(f"KILL killmix: {len(bad)} of {len(J)} requests failed, first {bad[:1]}", flush=True)

    def top(self):
        cap = json.load(open(self.P.path + "/model.json"))["presets"]
        ctx = next(iter(cap.values()))["execution"]["context_capacity"]
        ms = []
        for b in (131072, 262144 if ctx > 262144 + 2000 else ctx - 400):
            self.fill_turn(f"top@{b}", ms, b - 200, "Here is more of the document. Discuss it in detail.", 420 if b in (131072, 262144) else 590, at=b)

    def acc(self, what, before):
        a = self.counters()
        p = a.get("draft_proposed_tokens", 0) - before.get("draft_proposed_tokens", 0)
        if p:
            print(f"ACCEPTANCE {what}: {(a['draft_accepted_inputs'] - before.get('draft_accepted_inputs', 0)) / p:.3f} of {p:.0f}", flush=True)


def missing_text(P, rec):
    """What is wrong when a reply holds far less text than the tokens the server counted (an empty reply cut at its limit)."""
    m = rec.get("message")
    if m is None:
        return ""
    t = (m.get("content") or "") + (m.get("reasoning_content") or "") + "".join(json.dumps(c["function"], ensure_ascii=False) for c in m.get("tool_calls") or [])
    if rec["finish"] == "cancel":
        return f"no text in {rec['chunks']} chunks" if rec["chunks"] >= 5 and not t.strip() else ""
    n, k = (rec.get("usage") or {}).get("completion_tokens") or 0, len(P.ids(t))
    return f"{k} text tokens of {n} counted" if not t.strip() or (n >= 24 and k < n / 2) else ""


def reply_ids(P, rec):
    req = rec["request"]
    prompt = P.render_messages(req["messages"], req.get("tools"))
    raw = P.raw_from_chat(rec["message"], rec["finish"] in ("stop", "tool_calls"), None, prompt)
    out, n = P.ids(raw), (rec.get("usage") or {}).get("completion_tokens")
    alt = P.ids(raw.replace("<|start|>assistant to=user<|message|>", "<|eom|><|start|>assistant to=user<|message|>", 1))
    return P.ids(prompt), alt if n and abs(n - len(alt)) < abs(n - len(out)) else out   # <|eom|> closes the reasoning or not: the token count tells


def ask(url, ids, n, slot):
    r = requests.post(url + "/completion", timeout=7000, json={"prompt": ids, "n_predict": n, "n_probs": 10, "return_tokens": True, "temperature": 0, "cache_prompt": True,
                                                              "id_slot": slot, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}).json()
    cp = r.get("completion_probabilities") or []
    gen = r.get("tokens") or [x["id"] for x in cp]
    return gen, cp, r


def judge_one(P, url, rec, slot):
    """The parsed reply does not say whether its text was addressed to the user or was commentary before a tool call that was cut off: judge both."""
    prompt, out = reply_ids(P, rec)
    res = judge_ids(P, url, rec, slot, prompt, out)
    if res[3] and rec["request"].get("tools") and rec["finish"] == "length" and not rec["message"].get("tool_calls"):
        alt = P.ids(P.tok.decode(out, skip_special_tokens=False).replace("assistant to=user<|message|>", "assistant to=commentary<|message|>", 1))
        r2 = judge_ids(P, url, rec, slot, prompt, alt)
        print(f"HEADER {rec['name']}: {len(res[3])} not near-ties as to=user, {len(r2[3])} as to=commentary", flush=True)
        if len(r2[3]) < len(res[3]):
            res = (*r2[:4], r2[4] + " [as to=commentary]")
    return res


def judge_ids(P, url, rec, slot, prompt, out):
    n0 = (rec.get("usage") or {}).get("prompt_tokens")
    note = "" if n0 in (None, len(prompt)) else f" [prompt {n0} vs rendered {len(prompt)}]"
    i, ties, retok, bad = 0, 0, 0, []
    while i < len(out):
        gen, cp, raw = ask(url, prompt + out[:i], min(48, len(out) - i), slot)
        if not gen:
            if raw.get("error"):
                bad.append((i, "no reference: " + str(raw["error"])[:120]))
                break
            gen = [-1]
        k = 0
        while k < len(gen) and i + k < len(out) and gen[k] == out[i + k]:
            k += 1
        i += k
        if i >= len(out) or k == len(gen):
            continue
        a, b = P.tok.decode(out[i:i + 8], skip_special_tokens=False), P.tok.decode(gen[k:k + 8], skip_special_tokens=False)
        la, lb = (P.tok.decode(x, skip_special_tokens=False) for x in (out[i:i + 1], gen[k:k + 1]))
        cn = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        aligned = len(cp) > k and cp[k]["id"] == gen[k]
        top = top_logprobs(cp, k) if aligned else {}
        if la != lb and cn >= max(len(la), len(lb)):
            retok += 1   # the same text in other tokens
        elif top and (near_tie(top, gen[k], out[i]) or near_tie_at(url, prompt + out[:i], top, gen[k], out[i], P)):
            ties += 1
        else:
            gap = round(top[gen[k]] - top[out[i]], 2) if gen[k] in top and out[i] in top else None
            bad.append((i, f"position {len(prompt) + i}: loom {a!r} llama.cpp {b!r} gap {gap} p {top.get(gen[k])}; before: {P.tok.decode(out[max(0, i - 12):i])!r}"))
        i += 1
    return len(out), ties, retok, bad, note


def judge(pkg, url, path, par):
    P = Package(pkg)
    recs = [json.loads(x) for x in open(path)]
    todo = [r for r in recs if r.get("message") and not r["request"].get("temperature") and not any(k in r["request"] for k in ("presence_penalty", "repeat_penalty", "frequency_penalty"))
            and r["finish"] != "cancel" and not r["name"].startswith("top@") and re.match(os.environ.get("ADV_JUDGE", "."), r["name"])]
    todo.sort(key=lambda r: not r["name"].startswith(("joinlong", "cancel")))
    slots = list(range(par))
    lock = threading.Lock()
    tot = [0, 0, 0, 0]

    def go(r):
        with lock:
            s = slots.pop()
        try:
            n, t, k, bad, note = judge_one(P, url, r, s)
        except Exception as e:  # noqa: BLE001
            n, t, k, bad, note = 0, 0, 0, [(0, "judge error " + repr(e)[:200])], ""
        with lock:
            slots.append(s)
            tot[0] += n; tot[1] += t; tot[2] += k; tot[3] += len(bad)
            print(f"JUDGE {r['name']}: {n} tokens, {t} near-ties, {k} retokenized, {len(bad)} NOT near-ties{note}", flush=True)
            for i, w in bad[:8]:
                print(f"   BAD {r['name']} token {i}: {w}", flush=True)
    with cf.ThreadPoolExecutor(par) as ex:
        list(ex.map(go, todo))
    inv = [r["name"] for r in recs if "\ufffd" in json.dumps(r.get("message") or {}, ensure_ascii=False)]
    err = [r["name"] for r in recs if "error" in r]
    short = [f"{r['name']} ({w})" for r in recs if (w := missing_text(P, r))]
    print(f"ADV {path.split('/')[-1]}: {len(todo)} replies, {tot[0]} tokens, {tot[1]} near-ties, {tot[2]} retokenized, {tot[3]} not near-ties; invalid characters {inv}; errors {err}; missing text {short}", flush=True)


def compare(pkg, a_path, b_path, url):
    P = Package(pkg)
    A, B = ({r["name"]: r for r in map(json.loads, open(p))} for p in (a_path, b_path))
    same = ties = 0
    odd = []
    for name, x in A.items():
        y = B.get(name)
        if not y or "message" not in x or "message" not in y or "cancel" in (x["finish"], y["finish"]):
            continue
        if x["request"]["messages"] != y["request"]["messages"]:
            continue   # a later turn of a conversation that had already diverged
        prompt, t1 = reply_ids(P, x)
        _, t2 = reply_ids(P, y)
        if t1 == t2:
            same += 1
            continue
        k = next((j for j, (u, v) in enumerate(zip(t1, t2)) if u != v), min(len(t1), len(t2)))
        kind = "sampled" if x["request"].get("temperature") else "penalty" if any("penalty" in q for q in x["request"]) else "greedy"
        msg = f"{kind} {name} token {k}: draft {P.tok.decode(t1[k:k + 6])!r} undrafted {P.tok.decode(t2[k:k + 6])!r}"
        if k < min(len(t1), len(t2)) and url and len(prompt) < 60000:
            gen, cp, _ = ask(url, prompt + t1[:k], 1, 0)
            top = top_logprobs(cp, 0) if cp else {}
            la, lb = top.get(t1[k]), top.get(t2[k])
            msg += f"; llama.cpp logp {la} vs {lb}"
            if la is not None and lb is not None and abs(la - lb) <= 1.0:
                ties += 1
                continue
        odd.append(msg)
    print(f"ADVCMP: {same} identical, {ties} near-tie, {len(odd)} other", flush=True)
    for m in odd:
        print("   OTHER " + m, flush=True)


def pen_score(url, ids, req, slot=0):
    """token id -> log-probability after llama.cpp applied the request's penalties (its own sampler, 64-token window, temperature 1)."""
    b = {"prompt": ids, "n_predict": 1, "n_probs": 40, "post_sampling_probs": True, "temperature": 1.0, "samplers": ["penalties"], "repeat_last_n": 64, "cache_prompt": True, "seed": 1, "id_slot": slot,
         "presence_penalty": req.get("presence_penalty", 0.0), "frequency_penalty": req.get("frequency_penalty", 0.0), "repeat_penalty": req.get("repeat_penalty", 1.0)}
    j = requests.post(url + "/completion", json=b, timeout=3000).json()
    return {x["id"]: math.log(x["prob"]) for x in j["completion_probabilities"][0].get("top_probs") or [] if x["prob"] > 0}


def pen(pkg, url, a_path, b_path):
    """Penalized greedy replies: the first divergence of each repeat (penrep) and of each drafted / undrafted pair, and every token, with llama.cpp's penalties applied."""
    P = Package(pkg)
    R = {}
    for tag, path in (("drafted", a_path), ("undrafted", b_path)):
        for r in map(json.loads, open(path)):
            if "message" in r and not r["request"].get("temperature") and any("penalty" in q for q in r["request"]):
                n = r["name"]
                if n.startswith("r3u-"):   # release 3's saved undrafted replies
                    R["undrafted", n.replace("r3u-", "r3-")] = r
                else:
                    R[tag, n] = r
    d = P.tok.decode

    def first(label, x, y):
        pr, a = reply_ids(P, x)
        _, b = reply_ids(P, y)
        k = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None)
        if k is None:
            return "same" if len(a) == len(b) else "length"
        t = pen_score(url, pr + a[:k], x["request"]); u = pen_score(url, pr + a[:k], {})
        f = lambda z, i: None if z.get(i) is None else round(z[i], 3)
        best = max(t, key=t.get)
        la, lb = t.get(a[k]), t.get(b[k])
        gap = None if la is None or lb is None else round(abs(la - lb), 3)
        worst = None if None in (la, lb) else round(t[best] - min(la, lb), 3)
        print(f"PENDIV {label} token {k}: {d(a[k:k + 1])!r} vs {d(b[k:k + 1])!r}; PENALIZED {f(t, a[k])} vs {f(t, b[k])} gap {gap}, below llama.cpp's best {d([best])!r} by at most {worst}; unpenalized {f(u, a[k])} vs {f(u, b[k])}", flush=True)
        return "differ"
    for tag in ("drafted", "undrafted"):
        for s in Run.PENS:
            g = [R[tag, f"penrep-{s}/{k}"] for k in range(10) if (tag, f"penrep-{s}/{k}") in R]
            if g:
                print(f"PENREP {tag} {s}: {len(g)} runs, against run 0: {[first(f'{tag} penrep-{s}/{i + 1} vs 0', g[0], x) for i, x in enumerate(g[1:])]}, drafted depth history differs", flush=True)
    for (tag, n), x in sorted(R.items()):
        if tag == "drafted" and ("undrafted", n) in R and not (n.startswith("penrep") and not n.endswith("/0")):
            print(f"PENPAIR {n}: {first('pair ' + n, x, R['undrafted', n])}", flush=True)
    seen = {}
    for tag in ("drafted", "undrafted"):
        tot = other = 0; bad = []
        for (t, n), x in sorted(R.items()):
            if t != tag:
                continue
            pr, o = reply_ids(P, x)
            key = (tuple(pr), tuple(o))
            if key in seen:
                continue
            seen[key] = n
            for i, w in enumerate(o):
                p = pen_score(url, pr + o[:i], x["request"])
                best = max(p, key=p.get); tot += 1
                if best != w:
                    other += 1; gap = p[best] - p.get(w, -99)
                    if gap > 1.0:
                        bad.append((n, i, d([w]), d([best]), round(gap, 2)))
        for z in bad:
            print("PENBAD", tag, *map(repr, z), flush=True)
        print(f"PENALL {tag}: {tot} tokens scored with penalties, {other} not llama.cpp's first choice, {len(bad)} by more than 1.0", flush=True)


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "record":
        run = Run(a[0], a[1], a[2], "--seq" in a)
        for s in a[3].split(","):
            b0 = run.counters(); t = time.time()
            getattr(run, s)()
            run.acc(s, b0)
            print(f"SCENARIO {s} done in {time.time() - t:.0f}s", flush=True)
    elif c == "pen":
        pen(*a[:4])
    elif c == "judge":
        judge(a[0], a[1], a[2], int(a[a.index("--par") + 1]) if "--par" in a else 4)
    else:
        compare(a[0], a[1], a[2], a[a.index("--llama") + 1] if "--llama" in a else None)
