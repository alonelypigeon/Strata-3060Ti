"""server_parts/kv_auto.py - K7: the KV format from the context length (opt-in "kv": "auto").

The Qwen4 engine's KV cache is small (10 full-attention layers, 2 KV heads x 256): fp16 costs 20,480 B a token,
q4_0 5,760 B.  A long context therefore spends VRAM that the expert cache needs.  With "kv": "auto" the server
writes --kv q4_0 when --max-context is above the threshold and --kv fp16 below it; a hand-written --kv (any value
but "auto") is the person's own and stays.  The default path is unchanged: no "kv" key, no change.
"""
from __future__ import annotations


THRESHOLD = 65536   # tokens: above this q4_0 (0.18 GiB at 32k, 1.4 GiB at 256k against 0.62 / 5.0 GiB fp16)


def choose_kv(cfg: dict, args: list[str]) -> list[str]:
    """Replace --kv with the format for this context when the config says "auto" (and only then)."""
    if str(cfg.get("kv", "")).lower() != "auto":
        return args
    ctx = 0
    for i, a in enumerate(args):
        if a == "--max-context" and i + 1 < len(args):
            try:
                ctx = int(args[i + 1])
            except ValueError:
                ctx = 0
            break
    if ctx <= 0:
        return args
    fmt = "q4_0" if ctx > THRESHOLD else "fp16"
    out: list[str] = []
    i, done = 0, False
    while i < len(args):
        if args[i] == "--kv" and i + 1 < len(args):
            out += ["--kv", fmt]
            i += 2
            done = True
            continue
        out.append(args[i])
        i += 1
    if not done:
        out += ["--kv", fmt]
    print("[strata] K7: kv %s for a %d-token context (auto)" % (fmt, ctx), flush=True)
    return out
