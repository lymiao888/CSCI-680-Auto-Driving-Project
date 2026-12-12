"""For the steps where ThinkOnce and B1 traces differ: measure the logit margin between
the two candidate tokens at the first diverging position, computed (a) token by token and
(b) in one batched pass. A near-zero margin that flips sign shows a numerical near-tie.

Usage: python diag_margin.py RUN_DIR OUT_JSON
"""
import glob, json, os, sys
import numpy as np, physical_ai_av, torch
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from engine import Engine
from run_replay import Clip

RUN, OUT = sys.argv[1], sys.argv[2]
bad = []
for f in sorted(glob.glob(os.path.join(RUN, "*.jsonl"))):
    bad += [r for r in map(json.loads, open(f)) if not r["to_identical"]]
print(len(bad), "non-identical steps", flush=True)
model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16).to("cuda").eval()
eng = Engine(model)
avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
res, typical = [], []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for n, r in enumerate(bad):
        try:
            a, b = r["b1_tokens"], r["to_tokens"]
            i = next(j for j in range(min(len(a), len(b))) if a[j] != b[j])
            clip = Clip(avdi, r["clip"], r["t0_us"], 1)
            s = clip.sample(0)
            inp = eng.preprocess(s["frames"], clip.cam_idx, s["hist_xyz"], s["hist_rot"])
            cache, first, P, _ = eng.prefill(inp)
            for j in range(i):  # sequential
                lg = eng._forward(cache, [a[j]])[-1].float()
                top = lg.topk(2).values
                if j < i - 1:
                    typical.append(float(top[0] - top[1]))
            m_seq = float(lg[a[i]] - lg[b[i]])
            cache.crop(P)
            lgb = eng._forward(cache, a[:i], all_logits=True)[-1].float()
            m_bat = float(lgb[a[i]] - lgb[b[i]])
            res.append({"clip": r["clip"], "step": r["step"], "pos": i, "margin_seq": m_seq, "margin_batch": m_bat})
            print(n, res[-1], flush=True)
        except Exception as e:  # noqa: BLE001
            print("skip", r["clip"], r["step"], repr(e), flush=True)
ms_, mb = np.abs([x["margin_seq"] for x in res]), np.abs([x["margin_batch"] for x in res])
summ = {"n": len(res), "abs_margin_seq_median": float(np.median(ms_)), "abs_margin_seq_max": float(ms_.max()),
        "abs_margin_batch_median": float(np.median(mb)), "abs_margin_batch_max": float(mb.max()),
        "typical_top1_top2_margin_median": float(np.median(typical)) if typical else None,
        "typical_top1_top2_margin_p10": float(np.percentile(typical, 10)) if typical else None}
json.dump({"summary": summ, "steps": res}, open(OUT, "w"), indent=1)
print(summ)
