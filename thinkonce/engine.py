"""ThinkOnce inference engine for Alpamayo 1.5.

A step-by-step (KV-cache level) re-implementation of the Alpamayo 1.5 VLM rollout with
greedy decoding, so that each stage can be timed and the reasoning trace of the previous
control step can be verified as a draft in a single forward pass.

Stages of one control step:
    prefill  : vision encode + prompt prefill              (See)
    decode   : token-by-token reasoning trace decoding     (Think)
    expert   : flow-matching action expert                 (Act)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import einops
import torch

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

MAX_NEW_TOKENS = 256


def _sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


@dataclass
class DecodeResult:
    tokens: list[int]  # generated tokens, ending with <|traj_future_start|>
    n_passes: int  # number of sequential VLM forward passes after prefill
    time_s: float  # wall time of all passes
    accepted: int = 0  # draft tokens accepted (ThinkOnce only)
    draft_len: int = 0
    verify_s: float = 0.0  # time of the verification pass (included in time_s)
    pass_times: list[float] = field(default_factory=list)


class Engine:
    def __init__(self, model: Alpamayo1_5, device: str = "cuda"):
        self.model = model
        self.vlm = model.vlm
        self.tok = model.tokenizer
        self.device = device
        self.processor = helper.get_processor(self.tok)
        self.eos = self.tok.convert_tokens_to_ids("<|traj_future_start|>")
        self.traj_lo = model.config.traj_token_start_idx
        self.traj_hi = self.traj_lo + model.config.traj_vocab_size
        self.n_diff = model.action_space.get_action_space_dims()[0]

    # ------------------------------------------------------------------ inputs
    def preprocess(self, frames, camera_indices, hist_xyz, hist_rot) -> dict:
        """CPU-side preprocessing. frames: (N_cam, T, 3, H, W) uint8."""
        messages = helper.create_message(
            frames=frames.flatten(0, 1), camera_indices=camera_indices
        )
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = helper.to_device(dict(inputs), self.device)
        hist_xyz = hist_xyz.to(self.device)
        hist_rot = hist_rot.to(self.device)
        inputs["input_ids"] = self.model.fuse_traj_tokens(
            inputs["input_ids"], {"ego_history_xyz": hist_xyz, "ego_history_rot": hist_rot}
        )
        inputs["hist_xyz"] = hist_xyz
        inputs["hist_rot"] = hist_rot
        return inputs

    # ------------------------------------------------------------------ VLM
    def _pick(self, logits: torch.Tensor) -> torch.Tensor:
        """Greedy choice with trajectory tokens masked (as ExpertLogitsProcessor)."""
        logits = logits.float()
        logits[..., self.traj_lo : self.traj_hi] = float("-inf")
        return logits.argmax(-1)

    def prefill(self, inputs: dict):
        """Vision encode + prefill. Returns (cache, first_token, prompt_len, seconds)."""
        t0 = _sync()
        out = self.vlm(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            use_cache=True,
            logits_to_keep=1,
        )
        first = int(self._pick(out.logits[0, -1]))
        t1 = _sync()
        cache = out.past_key_values
        return cache, first, cache.get_seq_length(), t1 - t0

    def _forward(self, cache, tokens: list[int], all_logits: bool = False):
        """Feed `tokens` on top of the cache in ONE forward pass."""
        cur = cache.get_seq_length()
        n = len(tokens)
        ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
        out = self.vlm(
            input_ids=ids,
            attention_mask=torch.ones((1, cur + n), device=self.device, dtype=torch.long),
            past_key_values=cache,
            cache_position=torch.arange(cur, cur + n, device=self.device),
            use_cache=True,
            **({} if all_logits else {"logits_to_keep": 1}),
        )
        return out.logits[0]

    def _decode_from(self, cache, cur: int, res: DecodeResult) -> None:
        """Sequential greedy decoding starting with token `cur` (not yet in cache)."""
        while True:
            t0 = _sync()
            res.tokens.append(cur)
            logits = self._forward(cache, [cur])
            nxt = int(self._pick(logits[-1]))
            t1 = _sync()
            res.n_passes += 1
            res.pass_times.append(t1 - t0)
            if cur == self.eos or len(res.tokens) >= MAX_NEW_TOKENS:
                break
            cur = nxt

    def decode_vanilla(self, cache, first: int) -> DecodeResult:
        """B1: full greedy decoding of the reasoning trace."""
        res = DecodeResult(tokens=[], n_passes=0, time_s=0.0)
        t0 = _sync()
        self._decode_from(cache, first, res)
        res.time_s = _sync() - t0
        return res

    def decode_with_draft(self, cache, first: int, draft: list[int] | None) -> DecodeResult:
        """ThinkOnce temporal draft: verify the previous trace in one pass.

        Accept the longest prefix of the draft that equals the model's own greedy
        choices, then resume normal decoding at the first mismatch.
        """
        res = DecodeResult(tokens=[], n_passes=0, time_s=0.0)
        t0 = _sync()
        if not draft or draft[0] != first:
            # free gate: the prefill already tells us the first token differs
            res.draft_len = len(draft) if draft else 0
            self._decode_from(cache, first, res)
            res.time_s = _sync() - t0
            return res

        prompt_len = cache.get_seq_length()
        n = len(draft)
        logits = self._forward(cache, draft, all_logits=True)  # (n, V)
        preds = self._pick(logits).tolist()  # preds[i] = model's token after draft[: i + 1]
        m = 1
        while m < n and preds[m - 1] == draft[m]:
            m += 1
        tv = _sync()
        res.verify_s = tv - t0
        res.n_passes = 1
        res.pass_times.append(tv - t0)
        res.accepted = m
        res.draft_len = n
        res.tokens = list(draft[:m])
        if m < n:
            cache.crop(prompt_len + m)
            self._decode_from(cache, preds[m - 1], res)
        res.time_s = _sync() - t0
        return res

    def teacher_force(self, cache, tokens: list[int]) -> float:
        """Put a given (stale) trace into the cache without checking it (B3 reuse)."""
        t0 = _sync()
        self._forward(cache, tokens)
        return _sync() - t0

    # ------------------------------------------------------------------ expert
    def expert(self, cache, inputs: dict, seed: int):
        """Action expert conditioned on the current cache. Returns (pred_xyz[64,3], seconds)."""
        m = self.model
        t0 = _sync()
        seq_len = cache.get_seq_length()
        offset = torch.tensor([seq_len], device=self.device)
        position_ids, attention_mask = m._build_expert_pos_ids_and_attn_mask(
            offset=offset,
            rope_deltas=self.vlm.model.rope_deltas,
            kv_cache_seq_len=seq_len,
            n_diffusion_tokens=self.n_diff,
            b_star=1,
            device=self.device,
            prefix_mask=None,
        )
        fwd_kwargs = {"is_causal": False} if m.config.expert_non_causal_attention else {}

        def step_fn(x, t):
            emb = m.action_in_proj(x, t)
            if emb.dim() == 2:
                emb = emb.view(x.shape[0], self.n_diff, -1)
            out = m.expert(
                inputs_embeds=emb,
                position_ids=position_ids,
                past_key_values=cache,
                attention_mask=attention_mask,
                use_cache=True,
                **fwd_kwargs,
            )
            cache.crop(seq_len)
            h = out.last_hidden_state[:, -self.n_diff :]
            return m.action_out_proj(h).view(-1, *m.action_space.get_action_space_dims())

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        action = m.diffusion.sample(
            batch_size=1, step_fn=step_fn, device=self.device, return_all_steps=False
        )
        hist_xyz = einops.repeat(inputs["hist_xyz"][:, -1], "b ... -> (b n) ...", n=1)
        hist_rot = einops.repeat(inputs["hist_rot"][:, -1], "b ... -> (b n) ...", n=1)
        pred_xyz, _ = m.action_space.action_to_traj(action, hist_xyz, hist_rot)
        t1 = _sync()
        self._restore_dtype(cache)
        return pred_xyz[0].float().cpu(), t1 - t0

    def _restore_dtype(self, cache) -> None:
        """The expert appends float32 K/V, which promotes the whole cache; cast it back
        (bf16 -> f32 -> bf16 is exact) so the VLM can keep using the cache afterwards."""
        dt = self.vlm.dtype
        for layer in cache.layers:
            if layer.keys is not None and layer.keys.dtype != dt:
                layer.keys = layer.keys.to(dt)
                layer.values = layer.values.to(dt)

    def text(self, tokens: list[int]) -> str:
        s = self.tok.decode(tokens, skip_special_tokens=False)
        return s.split("<|cot_end|>")[0].replace("<|cot_start|>", "").strip()
