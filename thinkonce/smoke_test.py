"""Sanity check: my greedy engine == HF generate(do_sample=False) on one frame."""

import sys

import torch
from transformers import LogitsProcessorList, StoppingCriteriaList

from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5, ExpertLogitsProcessor
from alpamayo1_5.models.token_utils import StopAfterEOS
from engine import Engine

clip_id = "030c760c-ae38-49aa-9ad8-f5650a545d26"
data = load_physical_aiavdataset(clip_id, t0_us=5_100_000)
print({k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in data.items()})

model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16).to("cuda")
model.eval()
print("attn impl:", model.vlm.config._attn_implementation, model.vlm.config.text_config._attn_implementation)
eng = Engine(model)

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for rep in range(3):
        inp = eng.preprocess(
            data["image_frames"], data["camera_indices"],
            data["ego_history_xyz"], data["ego_history_rot"],
        )
        cache, first, P, t_pre = eng.prefill(inp)
        b1 = eng.decode_vanilla(cache, first)
        pred, t_exp = eng.expert(cache, inp, seed=0)
        gt = data["ego_future_xyz"][0, 0]
        ade = (pred[0, :, :2] - gt[:, :2]).norm(dim=-1).mean().item() if pred.dim() == 3 else (pred[:, :2] - gt[:, :2]).norm(dim=-1).mean().item()
        print(f"[{rep}] prompt_len={P} prefill={t_pre*1e3:.0f}ms decode={b1.time_s*1e3:.0f}ms "
              f"({len(b1.tokens)} tok, {b1.time_s/len(b1.tokens)*1e3:.1f} ms/tok) expert={t_exp*1e3:.0f}ms ADE={ade:.3f} pred={tuple(pred.shape)}")
        print("    trace:", eng.text(b1.tokens))
        # ThinkOnce with a perfect draft and with a corrupted draft
        cache.crop(P)
        to = eng.decode_with_draft(cache, first, b1.tokens)
        print(f"    draft=self: accepted {to.accepted}/{to.draft_len} passes={to.n_passes} "
              f"time={to.time_s*1e3:.0f}ms same={to.tokens == b1.tokens}")
        bad = list(b1.tokens)
        bad[len(bad) // 2] = bad[len(bad) // 2] + 1
        cache.crop(P)
        to = eng.decode_with_draft(cache, first, bad)
        print(f"    draft=corrupt@{len(bad)//2}: accepted {to.accepted}/{to.draft_len} passes={to.n_passes} "
              f"time={to.time_s*1e3:.0f}ms same={to.tokens == b1.tokens}")

    # reference: HF generate, greedy
    gen_cfg = model.vlm.generation_config
    gen_cfg.do_sample = False
    gen_cfg.top_p = None
    gen_cfg.temperature = None
    gen_cfg.top_k = None
    gen_cfg.num_return_sequences = 1
    gen_cfg.max_new_tokens = 256
    gen_cfg.return_dict_in_generate = True
    gen_cfg.pad_token_id = model.tokenizer.pad_token_id
    out = model.vlm.generate(
        input_ids=inp["input_ids"],
        attention_mask=inp["attention_mask"],
        pixel_values=inp["pixel_values"],
        image_grid_thw=inp["image_grid_thw"],
        generation_config=gen_cfg,
        stopping_criteria=StoppingCriteriaList([StopAfterEOS(eos_token_id=eng.eos)]),
        logits_processor=LogitsProcessorList(
            [ExpertLogitsProcessor(model.config.traj_token_start_idx, model.config.traj_vocab_size)]
        ),
    )
    ref = out.sequences[0, inp["input_ids"].shape[1]:].tolist()
    ref = ref[: ref.index(eng.eos) + 1]
    print("HF greedy == engine:", ref == b1.tokens, len(ref), len(b1.tokens))
    if ref != b1.tokens:
        print("HF:", eng.text(ref))
print("peak mem GB:", torch.cuda.max_memory_allocated() / 1e9)
sys.exit(0)
