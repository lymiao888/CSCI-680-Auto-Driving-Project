"""Mechanics check with synthetic frames (no dataset access needed)."""
import torch
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from engine import Engine

model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16).to("cuda").eval()
eng = Engine(model)
g = torch.Generator().manual_seed(0)
frames = torch.randint(0, 255, (4, 4, 3, 1080, 1920), dtype=torch.uint8, generator=g)
cams = torch.tensor([0, 1, 2, 6])
t = torch.arange(-15, 1).float() * 0.1
hist_xyz = torch.stack([t * 8.0, torch.zeros(16), torch.zeros(16)], -1)[None, None]
hist_rot = torch.eye(3).expand(1, 1, 16, 3, 3).clone()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for rep in range(3):
        inp = eng.preprocess(frames, cams, hist_xyz, hist_rot)
        cache, first, P, t_pre = eng.prefill(inp)
        b1 = eng.decode_vanilla(cache, first)
        pred, t_exp = eng.expert(cache, inp, seed=0)
        print(f"[{rep}] P={P} prefill={t_pre*1e3:.0f}ms decode={b1.time_s*1e3:.0f}ms ({len(b1.tokens)} tok) expert={t_exp*1e3:.0f}ms pred={tuple(pred.shape)}")
        print("   ", eng.text(b1.tokens))
        cache.crop(P); to = eng.decode_with_draft(cache, first, b1.tokens)
        print(f"    self-draft: acc {to.accepted}/{to.draft_len} passes={to.n_passes} {to.time_s*1e3:.0f}ms same={to.tokens==b1.tokens}")
        bad = list(b1.tokens); bad[len(bad)//2] += 1
        cache.crop(P); to = eng.decode_with_draft(cache, first, bad)
        print(f"    corrupt-draft: acc {to.accepted}/{to.draft_len} passes={to.n_passes} {to.time_s*1e3:.0f}ms same={to.tokens==b1.tokens}")
print("peak GB", torch.cuda.max_memory_allocated()/1e9)
