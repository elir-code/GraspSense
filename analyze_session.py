"""
Turn one session's logs into something readable: a text summary, a table
with one row per EMG onset, and one figure.

    python analyze_session.py                       # newest session in logs/
    python analyze_session.py logs/20261204-153012  # a given session
    python analyze_session.py ~/jetson-logs         # newest session in that folder

Writes into the session folder:
  summary.txt  EMG sample rate and gaps, calibration (rest, squeeze,
               thresholds), camera FPS, detections per class, and the
               per-onset table below
  grasps.csv   one row per EMG onset: what happened (grasp / no object /
               released early), grip and object, onset -> grip latency, how
               long the grip was held, how far the hand closed. The
               "intended" column is empty: fill in what you really reached
               for and count the matches to get the prediction accuracy.
  session.png  EMG with its thresholds, detections, and hand closure on one
               time axis; grips shaded in the same colour in every panel

Times are seconds since the session started. The figure needs matplotlib,
which ultralytics already installs; without it only the text is written.
The figure is saved, never shown, so this works over SSH and on the Jetson.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

# Okabe-Ito colours (colour-blind safe); a grip keeps its colour in every panel.
GRIP_COLORS = {"power": "#0072B2", "pinch": "#E69F00"}
SPARE_COLORS = ["#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
FULL_SCALE = 1015          # MCP3008 counts at or above this = pinned at the top (gain too high)


# ---------------------------------------------------------------------- loading
def find_session(path):
    """A session folder, or the newest session folder inside `path`."""
    if os.path.exists(os.path.join(path, "session.json")):
        return path
    subs = sorted(d for d in os.listdir(path)
                  if os.path.exists(os.path.join(path, d, "session.json")))
    if not subs:
        sys.exit(f"no session folders (with session.json) in {path}")
    return os.path.join(path, subs[-1])


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_detail(s):
    """'mean=99.8 sd=8.1' -> {'mean': '99.8', 'sd': '8.1'} (other words ignored)."""
    return dict(p.split("=", 1) for p in (s or "").split() if "=" in p)


def load(d):
    with open(os.path.join(d, "session.json")) as f:
        meta = json.load(f)
    t0 = meta["t_monotonic_start"]

    emg = [(to_float(r["t"]), to_float(r["value"])) for r in read_rows(os.path.join(d, "emg.csv"))]
    emg = np.array([p for p in emg if None not in p]).reshape(-1, 2)   # a crash can cut the last line
    emg[:, 0] -= t0

    events = [(to_float(r["t"]) - t0, r["event"], r["detail"])
              for r in read_rows(os.path.join(d, "events.csv"))
              if to_float(r["t"]) is not None]

    frame_t, dets = [], []
    for r in read_rows(os.path.join(d, "frames.csv")):
        t = to_float(r["t"])
        if t is None:
            continue
        t -= t0
        if not frame_t or frame_t[-1] != t:
            frame_t.append(t)
        conf = to_float(r["conf"])
        if r["cls"] and conf is not None:
            dets.append((t, r["cls"], conf))

    hand = []
    for r in read_rows(os.path.join(d, "hand.csv")):
        t, c = to_float(r["t"]), to_float(r["closure"])
        if t is not None and c is not None:
            hand.append((t - t0, r["grasp"], 0.0 if r["grasp"] == "open" else c))

    return {"dir": d, "meta": meta, "cfg": meta.get("config", {}), "emg": emg,
            "events": events, "frame_t": np.array(frame_t), "dets": dets, "hand": hand}


# ---------------------------------------------------------------------- analysis
def calibrations(events, t_first):
    """[(rest span, squeeze span or None, thresholds dict, t_calibrated)] in order."""
    out, cal_start, sq_start = [], t_first, None
    for t, name, detail in events:
        if name == "squeeze":
            sq_start = t
        elif name == "calibrated":
            rest = (cal_start, sq_start if sq_start is not None else t)
            sq = (sq_start, t) if sq_start is not None else None
            out.append((rest, sq, parse_detail(detail), t))
            sq_start = None
        elif name == "recalibrate":
            cal_start, sq_start = t, None
    return out


def grasp_table(events, hand):
    """One dict per EMG onset, in order."""
    rows, cur = [], None

    def end(t, result=None):
        if result and not cur["result"]:
            cur["result"] = result
        if cur["_t_grip"] is not None:
            cur["hold_s"] = round(t - cur["_t_grip"], 2)
            held = [c for th, g, c in hand if cur["_t_grip"] <= th <= t and g != "open"]
            cur["max_closure"] = round(max(held), 2) if held else ""
            cur["_t_end"] = t

    for t, name, detail in events:
        if name == "onset":
            cur = {"n": len(rows) + 1, "onset_s": round(t, 2), "result": "", "grip": "",
                   "object": "", "vision_score": "", "latency_ms": "", "hold_s": "",
                   "max_closure": "", "intended": "",
                   "_t_onset": t, "_t_grip": None, "_t_end": None}
            rows.append(cur)
        elif cur is None:
            continue
        elif name == "predict" and cur["_t_grip"] is None:
            words = detail.split()       # "power via bottle vision=0.83 frames=9 ..."
            cur["grip"] = words[0] if words else ""
            cur["object"] = words[2] if len(words) > 2 and words[1] == "via" else ""
            cur["vision_score"] = parse_detail(detail).get("vision", "")
            cur["latency_ms"] = round((t - cur["_t_onset"]) * 1000)
            cur["_t_grip"] = t
            cur["result"] = "grasp"
        elif name == "wait_timeout":
            end(t, "no object seen")
            cur = None
        elif name == "release":
            end(t, "released before an object was seen")
            cur = None
        elif name in ("recalibrate", "stop"):
            end(t, "recalibrated" if name == "recalibrate" else "session ended")
            cur = None
    if cur is not None and hand:          # log ended mid-grasp (crash / kill -9)
        end(hand[-1][0], "log ended")
    return rows


def summarize(S):
    emg, events, frame_t, dets = S["emg"], S["events"], S["frame_t"], S["dets"]
    meta, cfg = S["meta"], S["cfg"]
    L = [f"GraspSense session {os.path.basename(os.path.normpath(S['dir']))}",
         f"started {meta.get('wall_clock_start', '?')[:19]}   "
         f"command: python {' '.join(meta.get('argv', []))}"]
    ends = [a[-1] for a in (emg[:, 0], frame_t) if len(a)] + [e[0] for e in events[-1:]]
    L.append(f"length {max(ends) if ends else 0:.1f} s")
    L.append("")

    if len(emg) > 1:
        t, v = emg[:, 0], emg[:, 1]
        rate = (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 0
        gap = np.diff(t).max() * 1000
        L.append(f"EMG          {len(t):,} samples, {rate:.1f} Hz, largest gap {gap:.0f} ms")
        sat = (v >= FULL_SCALE).mean() * 100
        L.append(f"             value min {v.min():.0f} / median {np.median(v):.0f} / max {v.max():.0f}"
                 f"; {sat:.1f} % of samples at full scale (>= {FULL_SCALE})")
    else:
        L.append("EMG          no samples")

    for (rest, sq, c, _) in calibrations(events, emg[0, 0] if len(emg) else 0.0):
        line = f"calibration  rest {c.get('mean', '?')} ± {c.get('sd', '?')}"
        if sq:
            line += f", squeeze peak {c.get('mvc', '?')} ({c.get('mvc_status', '?')})"
        line += f" -> onset above {c.get('on_thr', '?')}, release below {c.get('off_thr', '?')}"
        L.append(line)

    if len(frame_t) > 1:
        fps = (len(frame_t) - 1) / (frame_t[-1] - frame_t[0])
        size = next((parse_detail(d) for _, n, d in events if n == "camera"), {})
        L.append(f"camera       {len(frame_t):,} frames, {fps:.1f} FPS"
                 + (f", {size['w']}x{size['h']}" if "w" in size else ""))
    min_conf = cfg.get("fusion", {}).get("min_conf", 0.5)
    by_cls = {}
    for t, c, conf in dets:
        by_cls.setdefault(c, {}).setdefault(t, []).append(conf)
    for i, (c, per_frame) in enumerate(sorted(by_cls.items())):
        confs = [max(x) for x in per_frame.values()]       # best box per frame
        share = len(per_frame) / max(len(frame_t), 1) * 100
        strong = sum(x >= min_conf for x in confs)
        L.append(f"{'detections' if i == 0 else '':13s}{c:12s} in {len(per_frame):,} frames ({share:.0f} %), "
                 f"conf mean {np.mean(confs):.2f} max {max(confs):.2f}, {strong:,} frames >= {min_conf}")
    if not by_cls:
        L.append("detections   none")
    L.append("")

    rows = grasp_table(events, S["hand"])
    res = Counter(r["result"] for r in rows)
    grips = Counter(r["grip"] for r in rows if r["_t_grip"] is not None)
    L.append(f"onsets {len(rows)}: " + (", ".join(f"{n} {k}" for k, n in res.items()) or "none")
             + (f"   grips: {', '.join(f'{g} {n}' for g, n in grips.items())}" if grips else ""))
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] != ""]
    if lat:
        L.append(f"onset -> grip latency: median {np.median(lat):.0f} ms, max {max(lat)} ms "
                 "(0 = the object was already in view when the onset fired)")
    if rows:
        L.append("")
        L.append(f"{'#':>3} {'onset s':>8}  {'result':34s} {'grip':6s} {'object':11s} "
                 f"{'vision':>6} {'lat ms':>6} {'hold s':>6} {'closure':>7}")
        for r in rows:
            L.append(f"{r['n']:>3} {r['onset_s']:>8.2f}  {r['result']:34s} {r['grip']:6s} "
                     f"{r['object']:11s} {r['vision_score']:>6} {str(r['latency_ms']):>6} "
                     f"{str(r['hold_s']):>6} {str(r['max_closure']):>7}")
    return "\n".join(line.rstrip() for line in L) + "\n", rows


# ---------------------------------------------------------------------- figure
_spare_used = {}


def grip_color(g):
    """Fixed colour per grip; grips not in GRIP_COLORS take the spare colours in order."""
    if g in GRIP_COLORS:
        return GRIP_COLORS[g]
    if g not in _spare_used:
        _spare_used[g] = SPARE_COLORS[len(_spare_used) % len(SPARE_COLORS)]
    return _spare_used[g]


def plot(S, rows, out):
    import matplotlib
    matplotlib.use("Agg")                 # save only: no window, works over SSH
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    emg, events, cfg = S["emg"], S["events"], S["cfg"]
    grasp_map = cfg.get("grasp_map", {})
    fig, (ax_e, ax_v, ax_h) = plt.subplots(3, 1, sharex=True, figsize=(13, 8), layout="constrained",
                                           gridspec_kw={"height_ratios": [3, 1.3, 1.3]})
    ends = [a[-1] for a in (emg[:, 0], S["frame_t"]) if len(a)] + [e[0] for e in events[-1:]]
    t_end = max(ends) if ends else 1.0
    name = os.path.basename(os.path.normpath(S["dir"]))
    start = next((d for _, n, d in events if n == "start"), "")
    fig.suptitle(f"GraspSense session {name}   ({start})", fontsize=11)

    # grips held: shaded in every panel
    for r in rows:
        if r["_t_grip"] is not None and r["_t_end"] is not None:
            for ax in (ax_e, ax_v, ax_h):
                ax.axvspan(r["_t_grip"], r["_t_end"], color=grip_color(r["grip"]), alpha=0.15, lw=0)

    # --- EMG
    handles = []
    if len(emg):
        t, v = emg[:, 0], emg[:, 1]
        rate = cfg.get("emg", {}).get("rate_hz", 500)
        win_s = cfg.get("onset", {}).get("ma_window_s", 0.05)
        n = max(1, int(round(win_s * rate)))
        ma = np.convolve(v, np.ones(n) / n, mode="full")[:len(v)]
        ax_e.plot(t, v, color="#BBBBBB", lw=0.5)
        ax_e.plot(t, ma, color="#222222", lw=1.0)
        handles += [Line2D([], [], color="#BBBBBB", lw=1, label="EMG sample"),
                    Line2D([], [], color="#222222", lw=1, label=f"{win_s * 1000:.0f} ms average")]
        t_last = t[-1]
        cals = calibrations(events, t[0])
        for i, (rest, sq, c, t_cal) in enumerate(cals):
            ax_e.axvspan(*rest, color="#000000", alpha=0.05, lw=0)
            ax_e.text(rest[0], 1.0, " rest calib.", transform=ax_e.get_xaxis_transform(),
                      va="top", fontsize=8, color="#555555")
            if sq:
                ax_e.axvspan(*sq, color="#000000", alpha=0.12, lw=0)
                ax_e.text(sq[0], 1.0, " squeeze", transform=ax_e.get_xaxis_transform(),
                          va="top", fontsize=8, color="#555555")
            t_next = next((te for te, n, _ in events if n == "recalibrate" and te > t_cal), t_last)
            for key, style in (("mean", ":"), ("on_thr", "--"), ("off_thr", "-.")):
                y = to_float(c.get(key))
                if y is not None:
                    ax_e.hlines(y, t_cal, t_next, colors="#555555", linestyles=style, lw=1)
        handles += [Line2D([], [], color="#555555", ls=":", label="rest"),
                    Line2D([], [], color="#555555", ls="--", label="onset threshold"),
                    Line2D([], [], color="#555555", ls="-.", label="release threshold")]
    for t, name_, _ in events:
        if name_ == "onset":
            ax_e.axvline(t, color="#009E73", lw=0.9)
        elif name_ == "release":
            ax_e.axvline(t, color="#888888", lw=0.9, ls=(0, (2, 2)))
    handles += [Line2D([], [], color="#009E73", lw=1, label="onset"),
                Line2D([], [], color="#888888", lw=1, ls=(0, (2, 2)), label="release")]
    for r in rows:
        if r["_t_grip"] is not None:
            ax_e.text(r["_t_grip"], 0.93, f" {r['grip']}", transform=ax_e.get_xaxis_transform(),
                      fontsize=8, va="top", color="#222222")
    ax_e.set_ylabel("EMG (ADC counts)")
    if len(emg):
        ax_e.set_ylim(top=emg[:, 1].max() * 1.12 + 5)   # room for the grip labels
    ax_e.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=8,
                ncol=len(handles), frameon=False)

    # --- detections, coloured by the grip their class selects
    min_conf = cfg.get("fusion", {}).get("min_conf", 0.5)
    for c in sorted({c for _, c, _ in S["dets"]}):
        pts = [(t, conf) for t, cc, conf in S["dets"] if cc == c]
        g = grasp_map.get(c)
        ax_v.scatter(*zip(*pts), s=6, color=grip_color(g) if g else "#888888",
                     label=f"{c} -> {g}" if g else c)
    ax_v.axhline(min_conf, color="#555555", ls="--", lw=1, label=f"fusion uses conf >= {min_conf}")
    ax_v.set_ylim(0, 1.05)
    ax_v.set_ylabel("detection\nconfidence")
    ax_v.legend(loc="lower right", fontsize=8, ncol=3, framealpha=0.9)

    # --- hand closure (the shading shows which grip)
    if S["hand"]:
        ht = [0.0] + [h[0] for h in S["hand"]] + [t_end]
        hc = [0.0] + [h[2] for h in S["hand"]] + [S["hand"][-1][2]]
        ax_h.step(ht, hc, where="post", color="#222222", lw=1.2)
    ax_h.set_ylim(-0.05, 1.05)
    ax_h.set_ylabel("hand closure\n(0 open, 1 full)")
    ax_h.set_xlabel("seconds since start")
    held = [Patch(color=grip_color(g), alpha=0.3, label=f"{g} held")
            for g in dict.fromkeys(r["grip"] for r in rows if r["_t_grip"] is not None)]
    if held:
        ax_h.legend(handles=held, loc="upper right", fontsize=8, framealpha=0.9)

    for ax in (ax_e, ax_v, ax_h):
        ax.grid(axis="y", color="#EEEEEE", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax_h.set_xlim(0, t_end)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def analyze(path, make_plot=True):
    d = find_session(path)
    S = load(d)
    text, rows = summarize(S)
    files = []
    try:
        with open(os.path.join(d, "summary.txt"), "w") as f:
            f.write(text)
        with open(os.path.join(d, "grasps.csv"), "w", newline="") as f:
            cols = [k for k in (rows[0] if rows else {}) if not k.startswith("_")]
            w = csv.DictWriter(f, fieldnames=cols or ["n"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        files += ["summary.txt", "grasps.csv"]
        if make_plot:
            try:
                plot(S, rows, os.path.join(d, "session.png"))
                files.append("session.png")
            except ImportError:
                print("(no matplotlib here, so no session.png; the text files are written)")
    except PermissionError:
        sys.exit(f"can't write in {d}: it was made by sudo. Run: sudo chown -R $USER {os.path.dirname(d) or '.'}")
    return d, text, files


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Summarize a GraspSense session's logs.")
    p.add_argument("path", nargs="?", default=os.path.join(here, "logs"),
                   help="a session folder, or a folder of sessions (newest is used); default logs/")
    p.add_argument("--no-plot", action="store_true", help="text only")
    args = p.parse_args()
    d, text, files = analyze(args.path, make_plot=not args.no_plot)
    print(text)
    print(f"wrote {', '.join(files)} in {d}")


if __name__ == "__main__":
    main()
