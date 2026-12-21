"""Prompt-reading speed model, live ETA tracking and the admin calibration test.
Seconds per token is modelled as a + b*position, fitted per number of replies decoding alongside."""
import asyncio, json, os, random, time
import httpx

PATH = os.getenv("RAIVEN_CAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json"))
try:
    with open(PATH) as fh:
        CAL = json.load(fh)
except Exception:
    CAL = {"levels": {}}
RUN = {"running": False, "msg": "", "task": None}


def predict(k, start, end, fallback_tps=None):
    """Seconds to read tokens [start, end) while k replies are decoding."""
    lv = CAL["levels"]
    if lv:
        m = lv[min(lv, key=lambda x: abs(int(x) - k))]
        a, b = m["a"], m["b"]
    else:
        a, b = 1 / (fallback_tps or 500), 0
    n = max(0, end - start)
    return a * n + b * n * (start + end) / 2


def decode_tps(streams):
    lv = {int(k): v["decode"] for k, v in CAL["levels"].items() if v.get("decode")}
    return lv[min(lv, key=lambda k: abs(k - streams))] if lv else None


class Track:
    """One prompt being read. Guesses between llama.cpp's sparse updates and corrects on each one."""
    def __init__(s, total, cache, k, fallback):
        s.total, s.done, s.cache, s.k, s.fallback = max(total, 1), cache, cache, k, fallback
        s.start = s.at = time.time()
        s.corr, s.seen = 1.0, False

    def update(s, done, total, cache, k):
        now = time.time()
        s.total, s.cache = total, cache
        start = s.done if s.seen else cache
        if done > start:
            guess = predict(s.k, start, done, s.fallback)
            if guess > 0 and now - s.at > 0.2:
                r = min(5, max(0.2, (now - s.at) / guess))
                s.corr = 0.4 * s.corr + 0.6 * r
        s.done, s.at, s.k, s.seen = done, now, k, True

    def remaining(s):
        full = predict(s.k, s.done, s.total, s.fallback) * s.corr
        return max(0.0, full - (time.time() - s.at))

    @property
    def need(s):
        return max(0, s.total - s.cache)


def fit(pts):
    """pts: [(tokens_done, seconds)] -> (a, b), least squares weighted by segment size."""
    seg = [((n0 + n1) / 2, (t1 - t0) / (n1 - n0), n1 - n0)
           for (n0, t0), (n1, t1) in zip(pts, pts[1:]) if n1 > n0 and t1 > t0]
    if not seg:
        return None
    w = sum(s[2] for s in seg)
    mx, my = sum(x * n for x, _, n in seg) / w, sum(y * n for _, y, n in seg) / w
    var = sum(n * (x - mx) ** 2 for x, _, n in seg)
    b = sum(n * (x - mx) * (y - my) for x, y, n in seg) / var if var else 0
    a = my - b * mx
    return (a, b) if b > 0 and a > 0 else (my, 0)


WORDS = "river stone cloud apple table green seven light north paper music horse glass train ocean candle".split()


def filler(n):
    return " ".join(random.choice(WORDS) for _ in range(n))


async def _stream(c, url, text, max_tokens, on):
    body = {"model": "raiven", "stream": True, "return_progress": True, "cache_prompt": False, "ignore_eos": True,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": text}]}
    async with c.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                on(json.loads(line[5:]))


async def calibrate(url, tokens, model, lock):
    levels, bg = {}, []
    try:
        RUN["msg"] = "Waiting for the current prompt to finish"
        async with lock:      # users queue behind the test so they don't skew it
            async with httpx.AsyncClient(timeout=httpx.Timeout(60, read=600)) as c:
                try:      # the probe needs a free slot, so test at most slots-1 background replies
                    slots = int((await c.get(f"{url}/props")).json()["total_slots"])
                except Exception:
                    slots = 5
                for k in range(min(5, slots)):
                    RUN["msg"] = f"Level {k}: starting {k} background replies"
                    counts = [0] * k

                    def counter(i):
                        def on(j):
                            d = (j.get("choices") or [{}])[0].get("delta", {})
                            counts[i] += bool(d.get("content") or d.get("reasoning_content"))
                        return on
                    bg = [asyncio.create_task(_stream(c, url, "Write a very long story. " + filler(20), 32000, counter(i)))
                          for i in range(k)]
                    dec = None
                    if k:
                        for _ in range(120):
                            if all(counts) or any(t.done() for t in bg):
                                break
                            await asyncio.sleep(0.5)
                        if not all(counts):
                            raise RuntimeError(f"only {sum(map(bool, counts))} of {k} replies started. "
                                               f"llama-server needs --parallel 5 or more for the full test")
                        before, t0 = sum(counts), time.time()
                        await asyncio.sleep(10)
                        dec = round((sum(counts) - before) / (time.time() - t0) / k, 1)
                    RUN["msg"] = f"Level {k}: reading a {tokens:,}-token probe"
                    pts, t0 = [], time.time()

                    def probe(j):
                        p = j.get("prompt_progress")
                        if p:
                            sec = p["time_ms"] / 1000 if "time_ms" in p else time.time() - t0
                            pts.append((p["processed"], sec))
                    await _stream(c, url, filler(tokens), 1, probe)
                    if any(t.done() for t in bg):
                        raise RuntimeError(f"a background reply ended during level {k}")
                    if not pts:
                        raise RuntimeError("llama-server sent no prompt_progress")
                    ab = fit(pts) or ((time.time() - t0) / pts[-1][0], 0)
                    levels[str(k)] = {"a": ab[0], "b": ab[1], "decode": dec, "tokens": pts[-1][0], "points": len(pts)}
                    for t in bg:
                        t.cancel()
                    await asyncio.gather(*bg, return_exceptions=True)
        CAL.update(levels=levels, model=model, when=time.time())
        with open(PATH, "w") as fh:
            json.dump(CAL, fh)
        RUN["msg"] = "Done"
    except asyncio.CancelledError:
        RUN["msg"] = "Cancelled"
    except Exception as e:
        RUN["msg"] = f"Failed: {e}"[:250]
    finally:
        for t in bg:
            t.cancel()
        RUN["running"] = False
