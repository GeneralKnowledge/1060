"""Obstacle study: why do agents die (or stall) at one place in a level?

From a training run's episode records (every episode has its button trace),
pick the episodes that died with their furthest x in ``[x_min, x_max]`` and,
for contrast, episodes that got past ``x_max``. Each is replayed exactly in
the emulator, and the tool records for the frames before the death:

* x, y, speeds, airborne flag and buttons, frame by frame;
* screenshots at fixed offsets before the death (a contact sheet per episode)
  and the structured tile grid around Mario;
* the take-off that carried Mario into the obstacle: its x, speed, whether it
  was a normal jump (B) or spin jump (A), and whether run (Y/X) was held.

The jump of each death is then labelled by comparing its take-off with the
take-offs of the episodes that crossed: ``absent`` (no take-off near the
obstacle), ``early`` / ``late`` (take-off x before / after the range the
crossers used), ``slow`` (take-off in range but slower than the crossers),
or ``in_range`` (the take-off looked like a crossing one, so the cause is
elsewhere: an enemy, a ceiling, the landing). Deaths are also labelled
``fall`` (Mario ends well below where he took off) or ``enemy`` (a sprite
within 24 px) when the RAM shows it.

Optionally, the emulator state is saved at the moment each replay first
reaches ``x_min - approach`` px: these save states form an obstacle-specific
evaluation set (start just before the obstacle, different approach speeds).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from .traces import decode_trace
from .fitness import make_fitness

B, Y, X, A, RIGHT = 0, 1, 9, 8, 7
OFFSETS = (90, 60, 40, 20, 10, 1)  # frames before the end for the contact sheet


def collect(run_dir, x_min: int, x_max: int, states=None, kind: str = "death") -> tuple[list, list]:
    """Episodes (with their generation/key) that ended in the range, and
    episodes that passed ``x_max`` (crossers). Deduplicated by action hash."""
    hits, crossers, seen = [], [], set()
    for path in sorted(Path(run_dir, "episodes").glob("gen-*.jsonl.gz")):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                row = json.loads(line)
                for e in row["episodes"]:
                    c = e.get("components") or {}
                    if e.get("error") or "trace" not in e or "max_x" not in c:
                        continue
                    if states and e["state"] not in states:
                        continue
                    h = (e["state"], e.get("action_hash"))
                    if h in seen:
                        continue
                    seen.add(h)
                    rec = dict(e, generation=row["generation"], key=row["key"])
                    ended_here = x_min <= c["max_x"] <= x_max
                    if kind == "death" and c.get("died") and ended_here:
                        hits.append(rec)
                    elif kind == "stall" and e.get("stop_reason") == "stall" and ended_here:
                        hits.append(rec)
                    elif c["max_x"] > x_max + 32:
                        crossers.append(rec)
    return hits, crossers


def _spread(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def replay_frames(env, record: dict, fitness: str, fitness_params: dict | None = None,
                  keep_screens: bool = True, save_state_at_x: int | None = None) -> dict:
    """Replay an episode; return per-frame telemetry, screenshots near the
    end, the grid near the end and (optionally) a save state on approach."""
    masks = decode_trace(record["trace"])
    fn = make_fitness(fitness, **(fitness_params or {}))
    _, info = env.reset(seed=record.get("seed"))
    fn.start(info)
    tel, screens, views, state_bytes = [], [], [], None
    death_frame = None
    for i, m in enumerate(masks):
        _, reward, terminated, truncated, info = env.step_mask(m)
        v = env.view()
        tel.append({"f": i, "x": info["x"], "y": info["y"], "vx": int(v.x_speed), "vy": int(v.y_speed),
                    "air": bool(v.airborne), "buttons": [int(b) for b in m],
                    "sprite_dx": _nearest_sprite(v)})
        if keep_screens:
            screens.append(env.last_frame.copy())
            views.append(v)
            if len(screens) > max(OFFSETS) + 1:
                screens.pop(0)
                views.pop(0)
        if save_state_at_x is not None and state_bytes is None and info["x"] >= save_state_at_x:
            state_bytes = _get_state(env)
        if info["dead"] and death_frame is None:
            death_frame = i
        if fn.update(reward, info, done=terminated) or terminated or truncated:
            break
    return {"telemetry": tel, "screens": screens, "views": views, "death_frame": death_frame,
            "state_bytes": state_bytes}


def _nearest_sprite(v) -> int | None:
    try:
        sp = v.sprites()
    except Exception:  # noqa: BLE001
        return None
    if not sp:
        return None
    mx, my = v.mario_x, v.mario_y
    return int(min(max(abs(sx - mx), abs(sy - my)) for sx, sy in sp))


def _get_state(env):
    em = getattr(getattr(env.backend, "env", None), "em", None)
    return em.get_state() if em is not None else None


def takeoff(tel: list, x_lo: int, x_hi: int) -> dict | None:
    """The last jump (ground->air with B or A pressed on that frame or the
    two before) with x in [x_lo, x_hi]. Walking off an edge is not a jump."""
    best = None
    for i in range(1, len(tel)):
        prev, cur = tel[i - 1], tel[i]
        if prev["air"] or not cur["air"] or not (x_lo <= cur["x"] <= x_hi):
            continue
        if any(t["buttons"][B] or t["buttons"][A] for t in tel[max(0, i - 2):i + 1]):
            best = cur
    if best is None:
        return None
    b = best["buttons"]
    return {"x": best["x"], "frame": best["f"], "vx": best["vx"], "y": best["y"],
            "spin": bool(b[A]) and not b[B], "run": bool(b[Y] or b[X]), "right": bool(b[RIGHT])}


def first_crossing_takeoff(tel: list, x_min: int, x_max: int, before: int) -> dict | None:
    """For a crosser: the take-off that carried it past ``x_max``."""
    cut = next((i for i, t in enumerate(tel) if t["x"] > x_max), len(tel))
    return takeoff(tel[:cut + 1], x_min - before, x_max)


def _walked_off(tel: list) -> bool:
    """Left the ground without pressing jump in the last frames."""
    for i in range(1, len(tel)):
        if not tel[i - 1]["air"] and tel[i]["air"]:
            if not any(t["buttons"][B] or t["buttons"][A] for t in tel[max(0, i - 2):i + 1]):
                return True
    return False


def classify(death: dict, window: dict | None) -> str:
    t = death["takeoff"]
    if t is None:
        return "absent (walked off)" if death.get("walked_off") else "absent"
    if window is None:
        return "unknown (no crossers to compare)"
    if t["x"] < window["x_lo"]:
        return "early"
    if t["x"] > window["x_hi"]:
        return "late"
    if abs(t["vx"]) < window["vx_lo"]:
        return "slow"
    return "in_range"


def cause(tel: list, t: dict | None) -> str:
    end = tel[-1]
    if end.get("sprite_dx") is not None and end["sprite_dx"] <= 24:
        return "enemy"
    ref = t["y"] if t else tel[max(0, len(tel) - 90)]["y"]
    # SMW y grows downwards; the synthetic game's info y grows upwards.
    if abs(end["y"] - ref) >= 48:
        return "fall"
    return "other"


def contact_sheet(screens: list, path, labels=OFFSETS) -> str | None:
    """Screenshots at fixed offsets before the end, side by side (PNG)."""
    if not screens:
        return None
    import cv2

    tiles = []
    for off in labels:
        if off <= len(screens):
            img = np.ascontiguousarray(screens[-off][:, :, ::-1])  # RGB -> BGR for cv2
            img = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
            cv2.putText(img, f"-{off}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            tiles.append(img)
    if not tiles:
        return None
    cv2.imwrite(str(path), np.hstack(tiles))
    return str(path)


def study(make_env_for, run_dir, out_dir, x_min: int, x_max: int, fitness: str, fitness_params=None,
          states=None, limit: int = 24, crossers_limit: int = 24, approach: int = 200,
          kind: str = "death", save_states: bool = True, grid=None) -> dict:
    """Run the whole study; writes deaths.json, OBSTACLE.md, PNGs and states."""
    out = Path(out_dir)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    hits, crossers = collect(run_dir, x_min, x_max, states, kind)
    picked, picked_c = _spread(hits, limit), _spread(crossers, crossers_limit)
    lo = x_min - approach

    xs = []
    for rec in picked_c:
        r = replay_frames(make_env_for(rec["state"]), rec, fitness, fitness_params, keep_screens=False,
                          save_state_at_x=lo if save_states else None)
        t = first_crossing_takeoff(r["telemetry"], x_min, x_max, approach)
        rec["takeoff"] = t
        rec["_state"] = r["state_bytes"]
        if t:
            xs.append(t)
    window = None
    if xs:
        tx = np.array([t["x"] for t in xs])
        vx = np.array([abs(t["vx"]) for t in xs])
        window = {"x_lo": int(np.percentile(tx, 10)), "x_hi": int(np.percentile(tx, 90)),
                  "vx_lo": float(np.percentile(vx, 10)), "n": len(xs),
                  "spin_share": float(np.mean([t["spin"] for t in xs])),
                  "run_share": float(np.mean([t["run"] for t in xs]))}

    rows = []
    for n, rec in enumerate(picked):
        env = make_env_for(rec["state"])
        r = replay_frames(env, rec, fitness, fitness_params, keep_screens=True,
                          save_state_at_x=lo if save_states else None)
        tel = r["telemetry"]
        t = takeoff(tel, lo, x_max)
        row = {"state": rec["state"], "seed": rec["seed"], "generation": rec["generation"], "key": rec["key"],
               "max_x": rec["components"]["max_x"], "end_x": tel[-1]["x"] if tel else None,
               "frames": len(tel), "death_frame": r["death_frame"], "takeoff": t,
               "last_90_frames": tel[-90:]}
        row["walked_off"] = _walked_off(tel[-90:])
        row["jump"] = classify(row, window)
        row["cause"] = cause(tel, t) if tel else "unknown"
        row["sheet"] = contact_sheet(r["screens"], out / "sheets" / f"{n:03d}-{rec['state']}-g{rec['generation']}-k{rec['key']}.png")
        if grid is not None and r["views"]:
            v = r["views"][-min(20, len(r["views"]))]
            row["grid_20_before"] = grid.ascii(v)
        rec["_state"] = r["state_bytes"]
        rows.append(row)

    saved = []
    if save_states:
        (out / "states").mkdir(exist_ok=True)
        for tag, group in (("death", picked), ("cross", picked_c)):
            for n, rec in enumerate(group):
                if rec.get("_state"):
                    p = out / "states" / f"obstacle-{x_min}-{rec['state']}-{tag}{n:03d}.state"
                    with gzip.open(p, "wb") as fh:
                        fh.write(rec["_state"])
                    saved.append(str(p))

    summary = {
        "run_dir": str(run_dir), "x_min": x_min, "x_max": x_max, "kind": kind,
        "episodes_in_range": len(hits), "studied": len(rows), "crossers": len(crossers),
        "crossers_studied": len(picked_c), "crossing_window": window,
        "jump": _tally(r["jump"] for r in rows), "cause": _tally(r["cause"] for r in rows),
        "by_state": _tally(r["state"] for r in rows),
        "spin_share": float(np.mean([r["takeoff"]["spin"] for r in rows if r["takeoff"]])) if any(r["takeoff"] for r in rows) else None,
        "run_share": float(np.mean([r["takeoff"]["run"] for r in rows if r["takeoff"]])) if any(r["takeoff"] for r in rows) else None,
        "saved_states": saved,
    }
    (out / "deaths.json").write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1, default=str))
    (out / "OBSTACLE.md").write_text(markdown(summary, rows))
    return summary


def _tally(items) -> dict:
    out: dict = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def markdown(s: dict, rows: list) -> str:
    L = [f"# Obstacle study: x {s['x_min']}-{s['x_max']} ({s['kind']})", "",
         f"Run: `{s['run_dir']}`", "",
         f"{s['episodes_in_range']} distinct episodes ended here ({s['studied']} replayed); "
         f"{s['crossers']} got past ({s['crossers_studied']} replayed).", ""]
    w = s["crossing_window"]
    if w:
        L.append(f"Crossing take-offs (n={w['n']}): x {w['x_lo']}-{w['x_hi']} (10th-90th percentile), "
                 f"speed >= {w['vx_lo']:.0f}, spin jump {w['spin_share']:.0%}, run held {w['run_share']:.0%}.")
    else:
        L.append("No episode got past this range, so take-offs can't be compared with successful ones.")
    L += ["", f"Jump: {s['jump']}", f"Cause: {s['cause']}", f"Levels: {s['by_state']}",
          f"Spin share among deaths with a take-off: {s['spin_share']}, run held: {s['run_share']}", "",
          "| # | level | seed | gen | key | max x | take-off x | speed | spin | run | jump | cause | sheet |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in enumerate(rows):
        t = r["takeoff"] or {}
        L.append(f"| {n} | {r['state']} | {r['seed']} | {r['generation']} | {r['key']} | {r['max_x']} | "
                 f"{t.get('x', '-')} | {t.get('vx', '-')} | {t.get('spin', '-')} | {t.get('run', '-')} | "
                 f"{r['jump']} | {r['cause']} | {Path(r['sheet']).name if r['sheet'] else '-'} |")
    grids = [r for r in rows if r.get("grid_20_before")][:3]
    for r in grids:
        L += ["", f"Grid 20 frames before the end ({r['state']}, gen {r['generation']}, key {r['key']}):",
              "```", r["grid_20_before"], "```"]
    if s["saved_states"]:
        L += ["", f"{len(s['saved_states'])} approach save states written to states/ (obstacle evaluation set)."]
    return "\n".join(L) + "\n"
