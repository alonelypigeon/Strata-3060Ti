"""server_parts/spec_learn.py - K5: the draft window (--spec) from the measured accept (opt-in "spec": "auto").

Same rolling accept as K2 (server_parts/draft_conf_learn.py): a wide window pays only when the drafts land.

  accept >= 70 %  -> --spec 6
  50..70 %        -> --spec 4
  < 50 %          -> --spec 2

A hand-written --spec (any value but "auto") is the person's own and stays; no measured accept leaves the args as they are.
"""
from __future__ import annotations

from serve.server_parts.draft_conf_learn import rolling_accept


def spec_for(accept: float | None) -> int | None:
    if accept is None:
        return None
    if accept >= 0.70:
        return 6
    if accept >= 0.50:
        return 4
    return 2


def choose_spec(cfg: dict, args: list[str]) -> list[str]:
    if str(cfg.get("spec", "")).lower() != "auto":
        return args
    spec = spec_for(rolling_accept(cfg))
    if spec is None:
        return args
    out: list[str] = []
    i, done = 0, False
    while i < len(args):
        if args[i] == "--spec" and i + 1 < len(args):
            out += ["--spec", str(spec)]
            i += 2
            done = True
            continue
        out.append(args[i])
        i += 1
    if not done:
        out += ["--spec", str(spec)]
    print("[strata] K5: spec %d from the measured accept" % spec, flush=True)
    return out
