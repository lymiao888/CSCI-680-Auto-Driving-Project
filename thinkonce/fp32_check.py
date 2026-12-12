"""Does the 1.4% ThinkOnce/B1 mismatch come from bf16 numerics?

Re-run the steps where the bf16 replay gave ThinkOnce != B1, now in float32
(SDPA attention, TF32 off). On each step:
  B1        sequential greedy decoding from the prefill
  ThinkOnce the same draft as in the replay (B1 trace of the previous step),
            verified in one pass, then decoded from the first mismatch
If the mismatch is numerical, fp32 should make the two identical on (almost) all steps.
A random sample of steps that matched in bf16 is run as a control.

Usage: python fp32_check.py RUN_DIR OUT_JSON [--n-control 50]
"""
import argparse, glob, json, os, random, time

import physical_ai_av
import torch

from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5, Alpamayo1_5Config
from engine import Engine
from run_replay import Clip

ap = argparse.ArgumentParser()
ap.add_argument("run_dir"); ap.add_argument("out")
ap.add_argument("--n-control", type=int, default=50)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num-shards", type=int, default=1)
args = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

# steps to re-run: (record of step i, B1 tokens of step i-1 = the draft)
bad, good = [], []
for f in sorted(glob.glob(os.path.join(args.run_dir, "*.jsonl"))):
    recs = [json.loads(l) for l in open(f)]
    for prev, r in zip(recs, recs[1:]):
        item = (r, prev["b1_tokens"])
        (good if r["to_identical"] else bad).append(item)
random.Random(0).shuffle(good)
items = [("mismatch_bf16", x) for x in bad] + [("match_bf16", x) for x in good[: args.n_control]]
print(len(bad), "bf16-mismatch steps,", min(args.n_control, len(good)), "control steps", flush=True)
items = items[args.shard :: args.num_shards]
print(f"shard {args.shard}/{args.num_shards}: {len(items)} steps", flush=True)

name = "nvidia/Alpamayo-1.5-10B"
cfg = Alpamayo1_5Config.from_pretrained(name)
cfg.attn_implementation = "sdpa"
cfg.model_dtype = "float32"
model = Alpamayo1_5.from_pretrained(name, config=cfg, dtype=torch.float32)
model = model.float().to("cuda").eval()  # dtype= alone leaves about half the weights in bf16
non_fp32 = [n for n, p in list(model.named_parameters()) + list(model.named_buffers())
            if p.is_floating_point() and p.dtype != torch.float32]
assert not non_fp32, non_fp32[:5]
info = {
    "vlm_dtype": str(model.vlm.dtype),
    "attn": model.vlm.config._attn_implementation,
    "attn_text": model.vlm.config.text_config._attn_implementation,
    "tf32": torch.backends.cuda.matmul.allow_tf32,
}
print(info, flush=True)
assert model.vlm.dtype == torch.float32 and "flash" not in str(info["attn"]) + str(info["attn_text"])

eng = Engine(model)
avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
res = []
t_start = time.time()
with torch.no_grad():
    for n, (group, (r, draft)) in enumerate(items):
        try:
            clip = Clip(avdi, r["clip"], r["t0_us"], 1)
            s = clip.sample(0)
            inp = eng.preprocess(s["frames"], clip.cam_idx, s["hist_xyz"], s["hist_rot"])
            cache, first, P, _ = eng.prefill(inp)
            to = eng.decode_with_draft(cache, first, draft)
            cache.crop(P)
            b1 = eng.decode_vanilla(cache, first)
            rec = {
                "group": group, "clip": r["clip"], "step": r["step"],
                "identical_fp32": to.tokens == b1.tokens,
                "b1_fp32_equals_b1_bf16": b1.tokens == r["b1_tokens"],
                "accepted": to.accepted, "draft_len": to.draft_len,
                "b1_passes": b1.n_passes, "to_passes": to.n_passes,
            }
            if not rec["identical_fp32"]:
                a, b = b1.tokens, to.tokens
                i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                rec["first_diff"] = i
                rec["b1_text"], rec["to_text"] = eng.text(a), eng.text(b)
            res.append(rec)
            print(n, rec, f"{time.time() - t_start:.0f}s", flush=True)
            del cache, inp
        except Exception as e:  # noqa: BLE001
            print("skip", r["clip"], r["step"], repr(e), flush=True)


def summ(g):
    rs = [x for x in res if x["group"] == g]
    return {
        "n": len(rs),
        "identical_fp32": sum(x["identical_fp32"] for x in rs),
        "b1_fp32_equals_b1_bf16": sum(x["b1_fp32_equals_b1_bf16"] for x in rs),
    }


out = {"setup": info, "summary": {g: summ(g) for g in ("mismatch_bf16", "match_bf16")}, "steps": res}
json.dump(out, open(args.out, "w"), indent=1)
print(out["summary"], flush=True)
