"""Replay PhysicalAI-AV clips at 10 Hz and log, for every control step:

  B1        vanilla greedy reasoning at every step
  ThinkOnce previous trace verified as a draft (KV-cache level)
  B3(k)     re-reason every k steps, reuse the stale trace unverified in between

All methods are measured on the same frame with the same prefill, so the comparison is
paired. Output: one JSONL (per-step records) and one NPZ (trajectories) per clip.

Usage: python run_replay.py --shard 0 --num-shards 2 --num-clips 100 --out /path/out
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import numpy as np
import pandas as pd
import physical_ai_av
import scipy.spatial.transform as spt
import torch
from einops import rearrange

from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from engine import Engine

DT_US = 100_000
N_HIST, N_FUT, N_IMG = 16, 64, 4
CAM_INDEX = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    "camera_front_tele_30fov": 6,
}
B3_PERIODS = (2, 5, 10)


class Clip:
    """Loads a clip once and serves model inputs for any t0 on the 10 Hz grid."""

    def __init__(self, avdi, clip_id: str, t_start_us: int, n_steps: int):
        self.clip_id = clip_id
        self.ego = avdi.get_clip_feature(clip_id, avdi.features.LABELS.EGOMOTION, maybe_stream=True)
        self.t0s = t_start_us + DT_US * np.arange(n_steps, dtype=np.int64)
        img_ts = t_start_us + DT_US * np.arange(-(N_IMG - 1), n_steps, dtype=np.int64)
        cams = [
            avdi.features.CAMERA.CAMERA_CROSS_LEFT_120FOV,
            avdi.features.CAMERA.CAMERA_FRONT_WIDE_120FOV,
            avdi.features.CAMERA.CAMERA_CROSS_RIGHT_120FOV,
            avdi.features.CAMERA.CAMERA_FRONT_TELE_30FOV,
        ]
        frames, idx = [], []
        for cam in cams:
            reader = avdi.get_clip_feature(clip_id, cam, maybe_stream=True)
            f, _ = reader.decode_images_from_timestamps(img_ts)
            frames.append(rearrange(torch.from_numpy(f), "t h w c -> t c h w"))
            idx.append(CAM_INDEX[cam.split("/")[-1].lower()])
        order = np.argsort(idx)
        self.frames = torch.stack([frames[i] for i in order], 0)  # (4, T+3, 3, H, W)
        self.cam_idx = torch.tensor([idx[i] for i in order], dtype=torch.int64)

    def sample(self, i: int) -> dict:
        t0 = int(self.t0s[i])
        h_ts = t0 + DT_US * np.arange(-(N_HIST - 1), 1, dtype=np.int64)
        f_ts = t0 + DT_US * np.arange(1, N_FUT + 1, dtype=np.int64)
        h, f = self.ego(h_ts), self.ego(f_ts)
        hx, hq = h.pose.translation, h.pose.rotation.as_quat()
        fx = f.pose.translation
        r_inv = spt.Rotation.from_quat(hq[-1]).inv()
        hist_xyz = r_inv.apply(hx - hx[-1])
        hist_rot = (r_inv * spt.Rotation.from_quat(hq)).as_matrix()
        fut_xyz = r_inv.apply(fx - hx[-1])
        return {
            "frames": self.frames[:, i : i + N_IMG],
            "hist_xyz": torch.from_numpy(hist_xyz).float()[None, None],
            "hist_rot": torch.from_numpy(hist_rot).float()[None, None],
            "fut_xyz": fut_xyz.astype(np.float32),
            "prev_xyz": hist_xyz[-2].astype(np.float32),  # pose of step i-1 in frame of step i
            "prev_rot": hist_rot[-2].astype(np.float32),
            "speed": float(np.linalg.norm(hist_xyz[-1] - hist_xyz[-2]) / 0.1),
            "speed_1s_ago": float(np.linalg.norm(hist_xyz[-10] - hist_xyz[-11]) / 0.1),
            "yaw_rate": float(
                spt.Rotation.from_matrix(hist_rot[-2]).inv().as_euler("zyx")[0] / 0.1
            ),
        }


def ade(pred: torch.Tensor, gt: np.ndarray) -> float:
    p = pred.reshape(-1, 3).numpy()[:, :2]
    return float(np.linalg.norm(p - gt[:, :2], axis=1).mean())


def run_clip(eng: Engine, clip: Clip, out_dir: str) -> None:
    recs, preds = [], {}
    history: list[list[int]] = []  # B1 traces of previous steps
    prev_small = None
    for i in range(len(clip.t0s)):
        s = clip.sample(i)
        wall0 = time.time()
        tp0 = time.perf_counter()
        inp = eng.preprocess(s["frames"], clip.cam_idx, s["hist_xyz"], s["hist_rot"])
        t_pp = time.perf_counter() - tp0

        cache, first, P, t_pre = eng.prefill(inp)
        w_pre = time.time()

        # ---- ThinkOnce: draft = trace of the previous step
        draft = history[-1] if history else None
        to = eng.decode_with_draft(cache, first, draft)
        w_to = time.time()

        # ---- B1: vanilla decoding from the same prefill
        cache.crop(P)
        b1 = eng.decode_vanilla(cache, first)
        w_b1 = time.time()
        pred, t_exp = eng.expert(cache, inp, seed=i)
        w_exp = time.time()

        rec = {
            "clip": clip.clip_id, "step": i, "t0_us": int(clip.t0s[i]),
            "prompt_len": P, "t_preproc": t_pp, "t_prefill": t_pre, "t_expert": t_exp,
            "b1_tokens": b1.tokens, "b1_text": eng.text(b1.tokens),
            "b1_decode": b1.time_s, "b1_passes": b1.n_passes, "b1_pass_times": b1.pass_times,
            "to_decode": to.time_s, "to_passes": to.n_passes, "to_verify": to.verify_s,
            "to_accepted": to.accepted, "to_draft_len": to.draft_len,
            "to_identical": to.tokens == b1.tokens, "to_pass_times": to.pass_times,
            "ade_b1": ade(pred, s["fut_xyz"]),
            "speed": s["speed"], "speed_1s_ago": s["speed_1s_ago"], "yaw_rate": s["yaw_rate"],
            "wall": [wall0, w_pre, w_to, w_b1, w_exp],
        }
        preds[f"b1_{i}"] = pred.reshape(-1, 3).numpy()
        if not rec["to_identical"]:
            rec["to_tokens"] = to.tokens

        # visual change of the newest front-wide frame w.r.t. the previous step
        small = torch.nn.functional.avg_pool2d(s["frames"][1, -1].float()[None], 16)[0]
        rec["img_diff"] = float((small - prev_small).abs().mean()) if prev_small is not None else None
        prev_small = small

        # ---- stale reuse (B3 and the deadline fallback): teacher-force an old trace
        ages = {1} | {i % k for k in B3_PERIODS}
        rec["stale"] = {}
        for age in sorted(a for a in ages if 0 < a <= len(history)):
            cache.crop(P)
            t_tf = eng.teacher_force(cache, history[-age])
            p_st, t_e = eng.expert(cache, inp, seed=i)
            rec["stale"][str(age)] = {"t_tf": t_tf, "t_expert": t_e, "ade": ade(p_st, s["fut_xyz"])}
            preds[f"stale{age}_{i}"] = p_st.reshape(-1, 3).numpy()

        preds[f"gt_{i}"] = s["fut_xyz"]
        preds[f"prevpose_{i}"] = np.concatenate([s["prev_xyz"], s["prev_rot"].reshape(-1)])
        history.append(b1.tokens)
        recs.append(rec)
        del cache, inp

    with open(os.path.join(out_dir, f"{clip.clip_id}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(os.path.join(out_dir, f"{clip.clip_id}.npz"), **preds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--num-clips", type=int, default=100)
    ap.add_argument("--t-start", type=float, default=2.0)
    ap.add_argument("--n-steps", type=int, default=110)
    ap.add_argument("--clip-list", default="alpamayo1.5/notebooks/clip_ids.parquet")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    clips = pd.read_parquet(args.clip_list)["clip_id"].tolist()
    rng = np.random.default_rng(0)
    clips = [clips[j] for j in rng.permutation(len(clips))[: args.num_clips]]
    clips = clips[args.shard :: args.num_shards]

    model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16)
    model = model.to("cuda").eval()
    eng = Engine(model)
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()

    for n, cid in enumerate(clips):
        if os.path.exists(os.path.join(args.out, f"{cid}.jsonl")):
            continue
        t0 = time.time()
        try:
            clip = Clip(avdi, cid, int(args.t_start * 1e6), args.n_steps)
            t_load = time.time() - t0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if n == 0:  # warm-up, not logged
                    s = clip.sample(0)
                    for _ in range(3):
                        inp = eng.preprocess(s["frames"], clip.cam_idx, s["hist_xyz"], s["hist_rot"])
                        c, first, _, _ = eng.prefill(inp)
                        eng.decode_vanilla(c, first)
                        eng.expert(c, inp, seed=0)
                run_clip(eng, clip, args.out)
            print(f"[shard {args.shard}] {n + 1}/{len(clips)} {cid} load={t_load:.0f}s "
                  f"total={time.time() - t0:.0f}s", flush=True)
        except Exception:
            print(f"[shard {args.shard}] FAILED {cid}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
