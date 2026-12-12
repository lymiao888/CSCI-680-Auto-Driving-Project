"""Analyze replay logs: RQ1 (profiling), RQ2 (temporal drafts), RQ3 (deadline scheduling).

Usage: python analyze.py RUN_DIR OUT_DIR
"""

from __future__ import annotations

import glob
import json
import os
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 15, "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"B1": "#6b7280", "TO": "#2563eb", "TODL": "#16a34a", "B2": "#a855f7",
     "B3_2": "#f59e0b", "B3_5": "#ea580c", "B3_10": "#b91c1c"}
KS = (2, 5, 10)

clips = {}
for f in sorted(glob.glob(os.path.join(RUN, "*.jsonl"))):
    rows = [json.loads(l) for l in open(f)]
    if rows:
        clips[rows[0]["clip"]] = rows
R = [r for rows in clips.values() for r in rows]
NPZ = {c: np.load(os.path.join(RUN, c + ".npz")) for c in clips}


def dev(r, age):
    """Mean L2 distance (m) between the trajectory from a stale trace and the B1
    trajectory on the same frame with the same diffusion noise."""
    z = NPZ[r["clip"]]
    a, b = z[f"stale{age}_{r['step']}"], z[f"b1_{r['step']}"]
    return float(np.linalg.norm(a[:, :2] - b[:, :2], axis=1).mean())


def is_stale(r, age):
    return clips[r["clip"]][r["step"] - age]["b1_tokens"] != r["b1_tokens"]

N = len(R)
S = {"n_clips": len(clips), "n_steps": N}
ms = lambda x: float(x) * 1e3
pct = lambda a, q: float(np.percentile(a, q))


def stats(a):
    a = np.asarray(a)
    return {"mean": ms(a.mean()), "p50": ms(pct(a, 50)), "p95": ms(pct(a, 95)),
            "p99": ms(pct(a, 99)), "max": ms(a.max()), "std": ms(a.std())}


pre = np.array([r["t_prefill"] for r in R])
exp = np.array([r["t_expert"] for r in R])
b1d = np.array([r["b1_decode"] for r in R])
tod = np.array([r["to_decode"] for r in R])
ntok = np.array([r["b1_passes"] for r in R])
top = np.array([r["to_passes"] for r in R])
acc = np.array([r["to_accepted"] for r in R])
dlen = np.array([r["to_draft_len"] for r in R])
step = np.array([r["step"] for r in R])
ade_b1 = np.array([r["ade_b1"] for r in R])
L_b1, L_to = pre + b1d + exp, pre + tod + exp

# ------------------------------------------------------------------ RQ1
S["stage_b1"] = {"prefill": stats(pre), "decode": stats(b1d), "expert": stats(exp), "total": stats(L_b1)}
S["stage_to"] = {"decode": stats(tod), "total": stats(L_to)}
S["decode_share_of_mean"] = float(b1d.mean() / L_b1.mean())
var_tot = L_b1.var()
S["variance_share"] = {k: float(np.cov(v, L_b1)[0, 1] / var_tot)
                       for k, v in (("prefill", pre), ("decode", b1d), ("expert", exp))}
S["tokens_per_trace"] = {"mean": float(ntok.mean()), "p50": pct(ntok, 50), "p99": pct(ntok, 99),
                         "min": int(ntok.min()), "max": int(ntok.max())}
S["ms_per_token"] = ms(b1d.sum() / ntok.sum())
S["corr_tokens_latency"] = float(np.corrcoef(ntok, L_b1)[0, 1])

has = step > 0  # steps that have a draft
same_trace = np.array([r["step"] > 0 and r["to_accepted"] == r["to_draft_len"] and
                       r["to_passes"] == 1 for r in R])
S["redundancy"] = {
    "identical_to_prev": float(same_trace[has].mean()),
    "first_token_mismatch": float((acc[has] == 0).mean()),
    "partial": float(((acc[has] > 0) & ~same_trace[has]).mean()),
    "mean_accept_frac_of_new_trace": float((acc[has] / ntok[has]).mean()),
}
runs = []
for rows in clips.values():
    cur = 1
    for a, b in zip(rows[:-1], rows[1:]):
        if a["b1_tokens"] == b["b1_tokens"]:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
runs = np.array(runs)
S["trace_run_length_steps"] = {"mean": float(runs.mean()), "p50": pct(runs, 50), "max": int(runs.max())}
S["distinct_traces_per_clip"] = float(np.mean([len({tuple(r["b1_tokens"]) for r in rows})
                                               for rows in clips.values()]))

# ------------------------------------------------------------------ RQ2
S["lossless_exact_match"] = float(np.mean([r["to_identical"] for r in R]))
S["decode_passes"] = {"B1": float(ntok.mean()), "TO": float(top.mean()),
                      "reduction_x": float(ntok.sum() / top.sum())}
S["decode_time_reduction_x"] = float(b1d.sum() / tod.sum())
S["e2e_speedup_mean_x"] = float(L_b1.mean() / L_to.mean())
S["verify_ms"] = stats([r["to_verify"] for r in R if r["to_verify"] > 0])

# B2: prompt-lookup decoding (n-gram drafts from the prompt, no temporal source).
# Its output is the greedy trace by construction, so acceptance can be replayed exactly
# from the logged B1 tokens; time is estimated as passes x mean per-pass time.
try:
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
    cams = ["Front left camera", "Front camera", "Front right camera", "Front telephoto camera"]
    ptxt = "You are a driving assistant that generates safe and accurate actions. " + "".join(
        f"{c}: frame 0 frame 1 frame 2 frame 3 " for c in cams) + (
        "output the chain-of-thought reasoning of the driving process, then output the future trajectory.")
    prompt = tk(ptxt)["input_ids"]

    def pld_passes(trace, ngram=2, k=10):
        passes, i = 0, 0
        ctx = list(prompt)
        while i < len(trace):
            cand = []
            key = ctx[-ngram:]
            for j in range(len(prompt) - ngram, -1, -1):
                if prompt[j:j + ngram] == key:
                    cand = prompt[j + ngram:j + ngram + k]
                    break
            # one pass feeds trace[i] plus the candidates and checks them
            n_ok = 0
            while n_ok < len(cand) and i + 1 + n_ok < len(trace) and cand[n_ok] == trace[i + 1 + n_ok]:
                n_ok += 1
            passes += 1
            ctx += trace[i:i + 1 + n_ok]
            i += 1 + n_ok
        return passes

    b2p = np.array([pld_passes(r["b1_tokens"]) for r in R])
    S["decode_passes"]["B2"] = float(b2p.mean())
    b2d = b2p * (b1d.sum() / ntok.sum())
except Exception as e:  # noqa: BLE001
    print("B2 simulation skipped:", e)
    b2p, b2d = ntok.copy(), b1d.copy()
L_b2 = pre + b2d + exp

# ------------------------------------------------------------------ B3 and deadline
def stale(r, age, key):
    return r["stale"][str(age)][key]


L_b3, ade_b3, dev_b3, wrong_b3 = {}, {}, {}, {}
for k in KS:
    L, A, Dv, W = [], [], [], []
    for r in R:
        a = r["step"] % k
        if a == 0:
            L.append(r["t_prefill"] + r["b1_decode"] + r["t_expert"])
            A.append(r["ade_b1"]); Dv.append(0.0); W.append(False)
        else:
            L.append(r["t_prefill"] + stale(r, a, "t_tf") + stale(r, a, "t_expert"))
            A.append(stale(r, a, "ade")); Dv.append(dev(r, a)); W.append(is_stale(r, a))
    L_b3[k], ade_b3[k], dev_b3[k], wrong_b3[k] = np.array(L), np.array(A), np.array(Dv), np.array(W)

med_b1 = float(np.median(L_b1))
tau = float(b1d.sum() / ntok.sum())  # per-token decode time, known from offline profiling
exp_est, = (float(np.median(exp)),)
alphas = np.round(np.arange(0.5, 1.61, 0.05), 2)


def todl(alpha):
    """Deadline-aware ThinkOnce: after verification, if the predicted finish time exceeds
    D, emit a trajectory conditioned on the unverified draft now (trace finishes async)."""
    D = alpha * med_b1
    L, A, Dv, fb = [], [], [], 0
    for r in R:
        full = r["t_prefill"] + r["to_decode"] + r["t_expert"]
        Dv.append(0.0)
        if r["step"] == 0 or (r["to_accepted"] == r["to_draft_len"] and r["to_passes"] == 1):
            L.append(full); A.append(r["ade_b1"]); continue
        remaining = max(r["to_draft_len"] - r["to_accepted"], 1)
        predicted = r["t_prefill"] + r["to_verify"] + remaining * tau + exp_est
        if predicted > D:
            fb += 1
            L.append(r["t_prefill"] + stale(r, 1, "t_tf") + stale(r, 1, "t_expert"))
            A.append(stale(r, 1, "ade")); Dv[-1] = dev(r, 1)
        else:
            L.append(full); A.append(r["ade_b1"])
    return np.array(L), np.array(A), fb / N, np.array(Dv)


miss = {m: [] for m in ["B1", "B2", "TO", "TODL"] + [f"B3_{k}" for k in KS]}
todl_ade, todl_fb, todl_p99, todl_dev, todl_max = [], [], [], [], []
for a in alphas:
    D = a * med_b1
    miss["B1"].append((L_b1 > D).mean()); miss["B2"].append((L_b2 > D).mean())
    miss["TO"].append((L_to > D).mean())
    for k in KS:
        miss[f"B3_{k}"].append((L_b3[k] > D).mean())
    L, A, fb, Dv = todl(a)
    miss["TODL"].append((L > D).mean()); todl_ade.append(A.mean()); todl_fb.append(fb)
    todl_p99.append(ms(pct(L, 99))); todl_dev.append(Dv.mean()); todl_max.append(ms(L.max()))

S["median_b1_ms"] = ms(med_b1)
S["latency"] = {"B1": stats(L_b1), "B2": stats(L_b2), "TO": stats(L_to),
                **{f"B3_{k}": stats(L_b3[k]) for k in KS}}
S["ade"] = {"B1=TO": float(ade_b1.mean()), **{f"B3_{k}": float(ade_b3[k].mean()) for k in KS}}
# paired ADE difference of stale reuse on steps where the trace actually changed
chg = [(stale(r, 1, "ade") - r["ade_b1"]) for r in R
       if r["step"] > 0 and r["b1_tokens"] != clips[r["clip"]][r["step"] - 1]["b1_tokens"]]
S["stale1_ade_delta_on_changed_steps"] = {"n": len(chg), "mean": float(np.mean(chg)) if chg else None,
                                          "p95_abs": pct(np.abs(chg), 95) if chg else None}
S["fidelity"] = {f"B3_{k}": {"wrong_trace_rate": float(wrong_b3[k].mean()),
                              "traj_dev_mean_m": float(dev_b3[k].mean()),
                              "traj_dev_p99_m": pct(dev_b3[k], 99), "traj_dev_max_m": float(dev_b3[k].max())}
                 for k in KS}
for k in KS:
    d = ade_b3[k] - ade_b1
    S[f"B3_{k}_ade_delta"] = {"mean": float(d.mean()), "p99_abs": pct(np.abs(d), 99), "max": float(d.max())}
S["deadline"] = {str(a): {m: float(miss[m][i]) for m in miss} |
                 {"TODL_ade": float(todl_ade[i]), "TODL_fallback_rate": float(todl_fb[i]),
                  "TODL_p99_ms": todl_p99[i], "TODL_max_ms": todl_max[i],
                  "TODL_traj_dev_mean_m": float(todl_dev[i])}
                 for i, a in enumerate(alphas)}

# ------------------------------------------------------------------ gating signals
chg_mask = has & ~same_trace
dv = np.array([abs(r["speed"] - r["speed_1s_ago"]) for r in R])
imd = np.array([r["img_diff"] if r["img_diff"] is not None else np.nan for r in R])


def auc(score, label):
    ok = ~np.isnan(score) & has
    s, y = score[ok], label[ok]
    if y.sum() == 0 or y.sum() == len(y):
        return None
    order = np.argsort(s)
    rank = np.empty(len(s)); rank[order] = np.arange(1, len(s) + 1)
    return float((rank[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))


S["gating"] = {
    "trace_change_rate": float(chg_mask[has].mean()),
    "auc_speed_change": auc(dv, chg_mask), "auc_img_diff": auc(imd, chg_mask),
    "auc_yaw_rate": auc(np.abs([r["yaw_rate"] for r in R]), chg_mask),
    "changed_steps_caught_by_first_token": float((acc[chg_mask] == 0).mean()) if chg_mask.any() else None,
    "wasted_verify_ms_per_step": ms(np.sum([r["to_verify"] for r in R if r["step"] > 0 and r["to_passes"] > 1]) / N),
}

# ------------------------------------------------------------------ energy
try:
    en = {}
    for g in (0, 1):
        pf = os.path.join(RUN, f"power_gpu{g}.csv")
        if not os.path.exists(pf):
            continue
        ts, pw = [], []
        for line in open(pf):
            a, b = line.strip().rsplit(",", 1)
            ts.append(datetime.strptime(a.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()); pw.append(float(b))
        en[g] = (np.array(ts), np.array(pw))
    # nvidia-smi prints local time; python wall is epoch -> align by assuming same host clock
    acc_p = {"prefill": [], "to": [], "b1": [], "expert": []}
    for r in R:
        w = r["wall"]
        for g, (ts, pw) in en.items():
            if ts[0] <= w[0] and w[4] <= ts[-1]:
                for name, (a, b) in zip(("prefill", "to", "b1", "expert"),
                                        ((w[0], w[1]), (w[1], w[2]), (w[2], w[3]), (w[3], w[4]))):
                    sel = pw[(ts >= a) & (ts <= b)]
                    if len(sel):
                        acc_p[name].append(sel.mean())
    P = {k: float(np.mean(v)) for k, v in acc_p.items() if v}
    if len(P) == 4:
        e_b1 = P["prefill"] * pre.mean() + P["b1"] * b1d.mean() + P["expert"] * exp.mean()
        e_to = P["prefill"] * pre.mean() + P["b1"] * tod.mean() + P["expert"] * exp.mean()
        S["energy"] = {"stage_power_W": P, "J_per_step_B1": float(e_b1), "J_per_step_TO": float(e_to)}
except Exception as e:  # noqa: BLE001
    print("energy skipped:", e)

json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(S, indent=1))

# ================================================================== figures
# Fig 1: stage breakdown
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for y, (name, dec) in enumerate((("B1 (vanilla)", b1d), ("ThinkOnce", tod))):
    left = 0
    for lab, v, col in (("See: encode + prefill", pre, "#94a3b8"), ("Think: decode trace", dec, "#2563eb"),
                        ("Act: action expert", exp, "#f59e0b")):
        ax.barh(y, ms(v.mean()), left=left, color=col, label=lab if y == 0 else None)
        ax.text(left + ms(v.mean()) / 2, y, f"{ms(v.mean()):.0f}", ha="center", va="center", color="white", fontsize=13)
        left += ms(v.mean())
    ax.text(left + 15, y, f"{left:.0f} ms", va="center")
ax.set_yticks([0, 1], ["B1 (vanilla)", "ThinkOnce"]); ax.invert_yaxis()
ax.set_xlabel("mean latency per control step (ms)"); ax.set_xlim(0, ms(L_b1.mean()) * 1.18)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=3, frameon=False, fontsize=11)
fig.savefig(os.path.join(OUT, "fig1_stage_breakdown.png")); plt.close(fig)

# Fig 2: latency vs trace length + variance share
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
axs[0].scatter(ntok, L_b1 * 1e3, s=4, alpha=0.25, color=C["B1"])
axs[0].set_xlabel("trace length (tokens)"); axs[0].set_ylabel("B1 step latency (ms)")
n_out = int((ntok > 100).sum())
axs[0].set_xlim(0, 100); axs[0].set_ylim(1000, 5500)
axs[0].set_title(f"r = {S['corr_tokens_latency']:.2f}" + (f"  ({n_out} steps > 100 tokens not shown)" if n_out else ""), fontsize=12)
vs = S["variance_share"]
axs[1].bar(["See", "Think", "Act"], [vs["prefill"] * 100, vs["decode"] * 100, vs["expert"] * 100],
           color=["#94a3b8", "#2563eb", "#f59e0b"])
axs[1].set_ylabel("share of latency\nvariance (%)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_variance.png")); plt.close(fig)

# Fig 3: redundancy
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
red = S["redundancy"]
axs[0].bar(["identical\nto previous", "partly\nreusable", "first token\ndiffers"],
           [red["identical_to_prev"] * 100, red["partial"] * 100, red["first_token_mismatch"] * 100],
           color=["#2563eb", "#93c5fd", "#9ca3af"])
axs[0].set_ylabel("% of control steps")
frac = (acc[has] / np.maximum(dlen[has], 1))
axs[1].hist(runs, bins=np.arange(1, runs.max() + 2) - 0.5, color="#2563eb")
axs[1].set_yscale("log"); axs[1].set_xlabel("consecutive steps with the same trace"); axs[1].set_ylabel("count")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_redundancy.png")); plt.close(fig)

# Fig 4: latency CDF
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for name, L, col, ls in (("B1 vanilla", L_b1, C["B1"], "-"), ("B2 prompt lookup", L_b2, C["B2"], ":"),
                         ("B3 (k=5, unverified)", L_b3[5], C["B3_5"], "--"), ("ThinkOnce (lossless)", L_to, C["TO"], "-")):
    x = np.sort(L) * 1e3
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=name, color=col, ls=ls, lw=2)
ax.set_xlabel("end-to-end step latency (ms)"); ax.set_ylabel("CDF"); ax.legend(frameon=False, fontsize=12)
ax.axhline(0.99, color="k", lw=0.5, ls=":"); ax.set_xlim(800, 3500)
ax.text(3450, 0.955, "p99", ha="right", fontsize=11)
fig.savefig(os.path.join(OUT, "fig4_latency_cdf.png")); plt.close(fig)

# Fig 5: decode passes
fig, ax = plt.subplots(figsize=(5.2, 3.4))
names = ["B1", "B2\nprompt lookup", "ThinkOnce"]
vals = [ntok.mean(), b2p.mean(), top.mean()]
ax.bar(names, vals, color=[C["B1"], C["B2"], C["TO"]])
for i, v in enumerate(vals):
    ax.text(i, v + 0.2, f"{v:.1f}", ha="center")
ax.set_ylabel("sequential decode passes / step")
fig.savefig(os.path.join(OUT, "fig5_decode_passes.png")); plt.close(fig)

# Fig 6: deadline-miss rate vs budget
fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8))
for m, lab, ls in (("B1", "B1 vanilla", "-"), ("B2", "B2 prompt lookup", ":"), ("B3_5", "B3 (k=5)", "--"),
                   ("B3_10", "B3 (k=10)", "--"), ("TO", "ThinkOnce (lossless)", "-"),
                   ("TODL", "ThinkOnce + deadline", "-")):
    axs[0].plot(alphas, np.array(miss[m]) * 100, label=lab, color=C[m], ls=ls, lw=2, marker="o", ms=3)
axs[0].set_xlabel(r"budget $\alpha$  (D = $\alpha$ × median B1 latency)"); axs[0].set_ylabel("deadline-miss rate (%)")
axs[0].legend(frameon=False, fontsize=11)
axs[1].plot(alphas, todl_dev, color=C["TODL"], lw=2, marker="o", ms=3, label="ThinkOnce + deadline")
axs[1].axhline(0, color=C["TO"], lw=2, label="ThinkOnce (lossless)")
for k in (5, 10):
    axs[1].axhline(dev_b3[k].mean(), color=C[f"B3_{k}"], ls="--", lw=2, label=f"B3 (k={k})")
axs[1].set_xlabel(r"budget $\alpha$"); axs[1].set_ylabel("trajectory deviation\nfrom B1 (m, mean)"); axs[1].legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=11, loc="upper right", ncol=2)
axs[1].set_ylim(-0.004, max(dev_b3[10].mean(), max(todl_dev)) * 1.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_deadline.png")); plt.close(fig)

# Fig 7: one clip timeline
def _same_rate(c):
    rows = clips[c]
    return np.mean([a["b1_tokens"] == b["b1_tokens"] for a, b in zip(rows[:-1], rows[1:])])


cid = min(clips, key=lambda c: abs(_same_rate(c) - S["redundancy"]["identical_to_prev"]))  # a typical clip
rows = clips[cid]
fig, ax = plt.subplots(figsize=(9.6, 3.2))
t = np.array([r["step"] for r in rows]) / 10
ax.plot(t, [(r["t_prefill"] + r["b1_decode"] + r["t_expert"]) * 1e3 for r in rows], color=C["B1"], label="B1 vanilla")
ax.plot(t, [(r["t_prefill"] + r["to_decode"] + r["t_expert"]) * 1e3 for r in rows], color=C["TO"], label="ThinkOnce")
ax.set_xlabel("time in clip (s)"); ax.set_ylabel("step latency (ms)"); ax.legend(frameon=False, ncol=2)
ax.set_title("one typical clip: spikes = the trace changed", fontsize=13)
fig.savefig(os.path.join(OUT, "fig7_timeline.png")); plt.close(fig)
with open(os.path.join(OUT, "timeline_traces.txt"), "w") as f:
    last = None
    for r in rows:
        if r["b1_text"] != last:
            f.write(f"{r['step'] / 10:5.1f}s acc={r['to_accepted']}/{r['to_draft_len']}  {r['b1_text']}\n")
            last = r["b1_text"]
print("figures written to", OUT)
