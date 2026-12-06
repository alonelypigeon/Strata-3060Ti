"""server_parts/draft_conf_learn.py - K2: the DFlash2 confidence from measured accept (opt-in "draft_conf": "auto").

The server records the accept of every DFlash2 run (engine line "drafts accepted X of Y") in a small JSON beside the
run configs; at the next start with `"draft_conf": "auto"` the confidence is chosen from the rolling accept:

  accept >= 70 %  -> 0.35 (a wide window pays: the drafts land)
  50..70 %        -> 0.5
  < 50 %          -> 0.8 (a narrow window: the drafts mostly miss)

Only the start-time choice changes; a hand-written --draft-conf or "draft_conf": <number> stays the person's own.
Nothing here changes the engine: the same flags are written, with the learned number.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

SETS = ("dflash2",)
DEFAULT_STATS = "draft-accept.json"


def stats_path(cfg: dict) -> Path:
    raw = cfg.get("draft_accept_stats") or DEFAULT_STATS
    p = Path(raw)
    if p.is_absolute():
        return p
    return Path(cfg.get("cwd") or ".") / p


def rolling_accept(cfg: dict) -> float | None:
    """The mean accept of the last runs (0..1), or None when nothing was measured yet."""
    try:
        data = json.loads(stats_path(cfg).read_text(encoding="utf-8"))
        vals = [float(x) for x in data.get("accept", []) if isinstance(x, (int, float))]
    except (OSError, ValueError, TypeError):
        return None
    vals = vals[-8:]
    return sum(vals) / len(vals) if vals else None


def conf_for(accept: float | None) -> float | None:
    if accept is None:
        return None
    if accept >= 0.70:
        return 0.35
    if accept >= 0.50:
        return 0.5
    return 0.8


def chosen_conf(cfg: dict) -> float | None:
    """The learned confidence for this start, or None (not asked / nothing measured)."""
    if str(cfg.get("draft_conf", "")).lower() != "auto":
        return None
    return conf_for(rolling_accept(cfg))


def record_accept(cfg: dict, accepted: int, tried: int) -> None:
    """Append one run's accept (called by the server when a DFlash2 request finishes)."""
    if tried <= 0:
        return
    p = stats_path(cfg)
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except (OSError, ValueError):
        data = {}
    vals = [float(x) for x in data.get("accept", []) if isinstance(x, (int, float))]
    vals.append(round(accepted / tried, 4))
    data["accept"] = vals[-32:]
    try:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
