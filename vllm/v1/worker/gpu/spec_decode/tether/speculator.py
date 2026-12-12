# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tether proposals from the last accepted Qwen4 residual and live target caches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from .model import (
    Qwen4TetherConfig,
    Qwen4TetherModel,
    compute_qwen4_ple_ngram_ids,
)

if TYPE_CHECKING:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger("vllm.v1.worker.gpu.spec_decode.tether")


def mixed_gdn_slots(sm, spec_indices, non_spec_indices, t_anchor):
    # Metadata packs speculative rows separately. Prefix ranks locate each
    # stream without synchronizing a mask or its cardinality to the host.
    rank = sm.long().cumsum(0)
    slots = torch.full_like(rank, -1)
    if spec_indices is not None and spec_indices.shape[0]:
        row = (rank - 1).clamp(0, spec_indices.shape[0] - 1)
        col = t_anchor.clamp(0, spec_indices.shape[1] - 1)
        slots = torch.where(sm, spec_indices[row, col].long(), slots)
    if non_spec_indices is not None and non_spec_indices.shape[0]:
        row = torch.arange(sm.numel(), device=rank.device) - rank
        row = row.clamp(0, non_spec_indices.shape[0] - 1)
        slots = torch.where(sm, slots, non_spec_indices[row].long())
    return slots


@dataclass
class _CapturedTetherGraph:
    bucket_b: int
    active_k: int
    pool_sig: tuple[int, int]
    graph: torch.cuda.CUDAGraph
    bonus_ids: torch.Tensor
    prev2_ids: torch.Tensor
    prev1_ids: torch.Tensor
    anchor_hidden: torch.Tensor
    anchor_pos: torch.Tensor
    block_table: torch.Tensor
    gdn_slot_ids: torch.Tensor | None
    out_tokens: torch.Tensor


class Qwen4TetherSpeculator(BaseSpeculator):
    """Read the accepted target state without maintaining a separate draft KV cache."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState,
    ):
        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        spec = vllm_config.speculative_config
        assert spec is not None
        self.num_speculative_steps = int(spec.num_speculative_tokens)
        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.max_num_batched_tokens = int(
            vllm_config.scheduler_config.max_num_batched_tokens
        )

        ckpt_dir = spec.model
        assert ckpt_dir is not None
        ckpt_path = Path(ckpt_dir)
        self.tether_cfg = Qwen4TetherConfig.from_pretrained(ckpt_path)
        self.tether = (
            Qwen4TetherModel(self.tether_cfg)
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
        sd = load_file(str(ckpt_path / "model.safetensors"))
        self.tether.load_state_dict(sd, strict=True)

        self.use_cudagraph = not vllm_config.model_config.enforce_eager
        self.vocab_limit = 248077
        self.drafts = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )
        self.draft_token_confidence_probs = torch.ones(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )

        self._req_last_anchor_tok = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int64, device=device
        )
        self._req_last_anchor_pos = torch.full(
            (self.max_num_reqs,), -2, dtype=torch.int64, device=device
        )

        self._target_bound = False
        self._backbone: nn.Module | None = None
        self._embed_weight: torch.Tensor | None = None
        self._target_lm: nn.Module | None = None
        self._ple_emb: Any = None
        self._qsa_layers: list[nn.Module] = []
        self._qsa_layer_names: list[str] = []
        self._gdn_layers: list[nn.Module] = []
        self._gdn_layer_names: list[str] = []
        self._graphs: dict[tuple[int, int], _CapturedTetherGraph] = {}

        logger.info(
            "Loaded Tether v%d from %s", self.tether_cfg.tether_version, ckpt_dir
        )

    def add_request(self, req_index: int, new_req_data) -> None:
        self._req_last_anchor_pos[req_index] = -2

    def bind_target_model(self, target_model: nn.Module) -> None:
        lm = getattr(target_model, "language_model", target_model)
        backbone = lm.model
        self._backbone = backbone
        self._embed_weight = backbone.embed_tokens.weight
        self._target_lm = lm
        self._qsa_layers = [
            backbone.layers[idx].self_attn
            for idx in self.tether_cfg.target_kv_layer_ids
        ]
        self._qsa_layer_names = [mod.layer_name for mod in self._qsa_layers]
        if self.tether_cfg.use_gdn_state_readout:
            self._gdn_layers = [
                backbone.layers[idx].linear_attn
                for idx in self.tether_cfg.target_gdn_layer_ids
            ]
            self._gdn_layer_names = [
                getattr(mod, "prefix", getattr(mod, "layer_name", ""))
                for mod in self._gdn_layers
            ]
        self._graphs.clear()

        self._ple_emb = None
        if self.tether_cfg.use_ple_ngram:
            for t_layer in backbone.layers:
                ple_mod = getattr(t_layer, "ple", None)
                ple_e = (
                    getattr(ple_mod, "ple_embedding", None)
                    if ple_mod is not None
                    else None
                )
                if ple_e is not None:
                    ng = getattr(ple_e, "ngram_embedding", None)
                    # skip only DiskOffload / non-UVA HostStaged tables (`staged_rows`).
                    if ng is not None and not hasattr(ng, "staged_rows"):
                        self._ple_emb = ple_e
                    break

        self._target_bound = True

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        del cudagraph_mode

    def capture(self) -> None:
        if not self.use_cudagraph:
            return
        if (
            not self._target_bound
            or not self._qsa_layers
            or self._qsa_layers[0].kv_cache.numel() == 0
        ):
            return None

        spec = self.vllm_config.speculative_config
        sched = (
            getattr(spec, "num_speculative_tokens_per_batch_size", None)
            if spec is not None
            else None
        )
        raw_buckets = [
            b for b in (1, 2, 4, 8, 16, 32, 64, 128) if b <= self.max_num_reqs
        ]
        if self.max_num_reqs not in raw_buckets and self.max_num_reqs > 0:
            raw_buckets.append(self.max_num_reqs)

        pairs: list[tuple[int, int]] = []
        prev_b = 0
        for b in sorted(set(raw_buckets)):
            b_lo = prev_b + 1
            ks_for_b: set[int] = set()
            if sched:
                for lo, hi, k_val in sched:
                    if not (hi < b_lo or lo > b) and k_val > 0:
                        ks_for_b.add(int(k_val))
            else:
                ks_for_b.add(self.num_speculative_steps)
            for ak in sorted(ks_for_b):
                if ak > 0:
                    pairs.append((b, ak))
            prev_b = b

        first_kvc = self._qsa_layers[0].kv_cache
        page_size = max(1, int(first_kvc.shape[2]))
        max_model_len = int(
            getattr(self.vllm_config.model_config, "max_model_len", 65536)
        )
        bt_cols = (max_model_len // page_size) + 8
        for b, ak in pairs:
            self._get_or_capture_graph(b, ak, bt_cols)
        logger.info(
            "Pre-captured %d Qwen4Tether v%d CUDAGraphs at startup: %s",
            len(self._graphs),
            self.tether_cfg.tether_version,
            sorted(self._graphs.keys()),
        )
        return None

    @staticmethod
    def _bucket_size(num_reqs: int, max_reqs: int) -> int:
        for b in (1, 2, 4, 8, 16, 32, 64, 128):
            if num_reqs <= b:
                return min(b, max(num_reqs, max_reqs))
        return num_reqs

    def _project(self, hidden: torch.Tensor) -> torch.Tensor:
        # Use the target's own quantization kernel. Packed vocabulary weights
        # cannot be sliced and treated as a dense linear layer.
        assert self._target_lm is not None
        logits = self._target_lm.compute_logits(hidden.flatten(0, 1))
        if logits is None:
            raise RuntimeError("Tether requires target logits on the local rank")
        return logits[:, : self.vocab_limit].reshape(*hidden.shape[:2], -1)

    def _lookup_ple_gpu(
        self,
        prev2_ids: torch.Tensor,
        prev1_ids: torch.Tensor,
        curr_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        ple = self._ple_emb
        if ple is None:
            return None
        ngram_ids = compute_qwen4_ple_ngram_ids(
            prev2_ids,
            prev1_ids,
            curr_ids,
            ple.layer_multipliers,
            ple.ngram_heads_vocab_sizes,
            ple.ngram_heads_offsets,
            eos_token_id=int(ple.eos_token_id),
            heads_per_ngram=int(ple.heads_per_ngram),
        )
        lead_shape = curr_ids.shape
        flat_ids = ngram_ids.reshape(-1, ngram_ids.shape[-1])
        ng = ple.ngram_embedding
        raw = ng.sync_lookup(flat_ids) if hasattr(ng, "sync_lookup") else ng(flat_ids)
        emb = ng.dequantize(raw.flatten(-2), torch.bfloat16)
        return emb.reshape(*lead_shape, -1)

    def _compute_gdn_slot_ids(
        self,
        num_reqs: int,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        attn_metadata: dict[str, Any],
    ) -> torch.Tensor | None:
        if not self.tether_cfg.use_gdn_state_readout or not self._gdn_layers:
            return None

        gdn_name = self._gdn_layer_names[0]
        gdn_meta = attn_metadata.get(gdn_name)
        if gdn_meta is None:
            return None

        q_starts = input_batch.query_start_loc[: num_reqs + 1]
        q_lens = q_starts[1:] - q_starts[:-1]
        t_anchor = (q_lens - num_rejected[:num_reqs]).clamp_min(1) - 1  # [num_reqs]

        spec_masks = getattr(gdn_meta, "spec_sequence_masks", None)
        spec_indices = getattr(gdn_meta, "spec_state_indices_tensor", None)
        non_spec_indices = getattr(gdn_meta, "non_spec_state_indices_tensor", None)

        if spec_masks is None:
            if non_spec_indices is None:
                return None
            return non_spec_indices[:num_reqs].long()
        if (
            int(getattr(gdn_meta, "num_prefills", 0)) == 0
            and int(getattr(gdn_meta, "num_decodes", 0)) == 0
        ):
            if spec_indices is None:
                return None
            col = t_anchor.clamp(min=0, max=spec_indices.shape[1] - 1).unsqueeze(1)
            return spec_indices[:num_reqs].gather(1, col).squeeze(1).long()

        # Mixed prefill + spec-decode batch
        sm = spec_masks[:num_reqs].bool()
        return mixed_gdn_slots(sm, spec_indices, non_spec_indices, t_anchor)

    def _current_pool_sig(self) -> tuple[int, int]:
        kv_ptr = int(self._qsa_layers[0].kv_cache.data_ptr()) if self._qsa_layers else 0
        gdn_ptr = (
            int(self._gdn_layers[0].kv_cache[1].data_ptr()) if self._gdn_layers else 0
        )
        return (kv_ptr, gdn_ptr)

    def _get_or_capture_graph(
        self, bucket_b: int, active_k: int, bt_max_cols: int
    ) -> _CapturedTetherGraph:
        sig = self._current_pool_sig()
        key = (bucket_b, active_k)
        cached = self._graphs.get(key)
        if cached is not None and cached.pool_sig != sig:
            self._graphs.clear()
            cached = None
        if cached is not None and cached.block_table.shape[1] >= bt_max_cols:
            return cached

        assert self._embed_weight is not None and self._target_lm is not None
        ew = self._embed_weight
        hc_dim = self.tether_cfg.hc_count * self.tether_cfg.hidden_size
        first_kvc = self._qsa_layers[0].kv_cache
        page_size = max(1, int(first_kvc.shape[2]))
        max_model_len = int(
            getattr(self.vllm_config.model_config, "max_model_len", 65536)
        )
        alloc_bt_cols = max(bt_max_cols, (max_model_len // page_size) + 8)

        bonus_buf = torch.zeros((bucket_b,), dtype=torch.int64, device=self.device)
        prev2_buf = torch.full(
            (bucket_b,),
            int(self.tether_cfg.eos_token_id),
            dtype=torch.int64,
            device=self.device,
        )
        prev1_buf = torch.full(
            (bucket_b,),
            int(self.tether_cfg.eos_token_id),
            dtype=torch.int64,
            device=self.device,
        )
        anchor_h_buf = torch.zeros(
            (bucket_b, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        anchor_pos_buf = torch.zeros((bucket_b,), dtype=torch.int64, device=self.device)
        bt_buf = torch.zeros(
            (bucket_b, alloc_bt_cols), dtype=torch.int32, device=self.device
        )
        gdn_slot_buf: torch.Tensor | None = None
        if self.tether_cfg.use_gdn_state_readout and self._gdn_layers:
            gdn_slot_buf = torch.full(
                (bucket_b,), -1, dtype=torch.int64, device=self.device
            )
        out_tok_buf = torch.zeros(
            (bucket_b, active_k), dtype=torch.int64, device=self.device
        )

        ple_fn = self._lookup_ple_gpu if self._ple_emb is not None else None
        paged_kvcs = [m.kv_cache for m in self._qsa_layers]
        paged_ks = [m._k_scale_float for m in self._qsa_layers]
        paged_vs = [m._v_scale_float for m in self._qsa_layers]
        gdn_pools = (
            [m.kv_cache[1] for m in self._gdn_layers]
            if (gdn_slot_buf is not None)
            else None
        )

        def _run_step() -> None:
            kv_pairs = bmask = gdn_states = None
            toks, _ = self.tether.draft_greedy(
                bonus_buf,
                anchor_h_buf,
                kv_pairs,
                anchor_pos_buf,
                embed_fn=lambda ids: F.embedding(ids, ew),
                lm_head_fn=self._project,
                prev2_token_ids=prev2_buf,
                prev1_token_ids=prev1_buf,
                ple_lookup_fn=ple_fn,
                gdn_states=gdn_states,
                gdn_pools=gdn_pools,
                gdn_slot_ids=(gdn_slot_buf),
                paged_kv_caches=paged_kvcs,
                paged_block_table=(bt_buf),
                paged_k_scales=paged_ks,
                paged_v_scales=paged_vs,
                block_size=active_k,
                bool_attn_mask=bmask,
                need_confidences=False,
            )
            out_tok_buf.copy_(toks)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _run_step()
        torch.cuda.current_stream(device=self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _run_step()
        torch.cuda.current_stream(device=self.device).wait_stream(s)

        entry = _CapturedTetherGraph(
            bucket_b=bucket_b,
            active_k=active_k,
            pool_sig=sig,
            graph=g,
            bonus_ids=bonus_buf,
            prev2_ids=prev2_buf,
            prev1_ids=prev1_buf,
            anchor_hidden=anchor_h_buf,
            anchor_pos=anchor_pos_buf,
            block_table=bt_buf,
            gdn_slot_ids=gdn_slot_buf,
            out_tokens=out_tok_buf,
        )
        self._graphs[key] = entry
        return entry

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        del (
            slot_mappings,
            aux_hidden_states,
            temperature,
            seeds,
            dp_sync_state,
            mm_inputs,
        )
        num_reqs = input_batch.num_reqs
        out = self.drafts[:num_reqs]
        out.zero_()
        if dummy_run or is_profile or skip_attn_for_dummy_run or num_reqs == 0:
            return out

        req_k = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else int(num_speculative_tokens)
        )
        if req_k <= 0:
            out.fill_(-1)
            return out

        if (
            not self._target_bound
            or self._embed_weight is None
            or self._target_lm is None
        ):
            raise RuntimeError("Tether requires a bound target model")

        first_name = self._qsa_layer_names[0]
        qsa_meta = attn_metadata.get(first_name)
        block_table = getattr(qsa_meta, "block_table", None)
        if block_table is None:
            raise RuntimeError(f"Missing target block table for {first_name}")

        is_warmup_batch = bool(
            input_batch.req_ids and str(input_batch.req_ids[0]).startswith("_warmup_")
        )
        active_k = req_k
        idx_map = input_batch.idx_mapping[:num_reqs]
        ctx_end = input_batch.query_start_loc[1 : num_reqs + 1]
        valid_ctx_end = (ctx_end - num_rejected[:num_reqs]).clamp(
            min=1, max=last_hidden_states.shape[0]
        )
        anchor_row_idx = valid_ctx_end - 1

        if (
            self.tether_cfg.hc_count > 1
            and self._backbone is not None
            and getattr(self._backbone, "_mtp_hidden_buffer", None) is not None
        ):
            hc_buf: torch.Tensor = self._backbone._mtp_hidden_buffer
            anchor_hidden = hc_buf[anchor_row_idx].to(torch.bfloat16)
        else:
            anchor_hidden = last_hidden_states[anchor_row_idx].to(torch.bfloat16)

        anchor_pos = input_batch.positions[anchor_row_idx].long().clamp_min(0)
        ew = self._embed_weight
        max_tok_id = min(self.vocab_limit, ew.shape[0]) - 1
        bonus_ids = (
            torch.where(
                num_sampled[:num_reqs] > 0,
                last_sampled.view(-1)[idx_map],
                next_prefill_tokens.view(-1)[idx_map],
            )
            .long()
            .clamp(min=0, max=max_tok_id)
        )

        q_starts = input_batch.query_start_loc[:num_reqs]
        prev1_ids = (
            input_batch.input_ids[anchor_row_idx].long().clamp(min=0, max=max_tok_id)
        )
        prev_in_batch = anchor_row_idx > q_starts
        batch_prev2 = input_batch.input_ids[(anchor_row_idx - 1).clamp_min(0)].long()
        cached_tok = self._req_last_anchor_tok[idx_map]
        cached_ok = self._req_last_anchor_pos[idx_map] == (anchor_pos - 1)
        all_tok_gpu = self.req_states.all_token_ids.gpu
        uva_prev2 = all_tok_gpu[
            idx_map,
            (anchor_pos - 1).clamp(min=0, max=all_tok_gpu.shape[1] - 1),
        ].long()
        fallback_prev2 = torch.where(cached_ok, cached_tok, uva_prev2)
        eos_id = int(self.tether_cfg.eos_token_id)
        prev2_ids = torch.where(
            anchor_pos == 0,
            torch.full_like(prev1_ids, eos_id),
            torch.where(prev_in_batch, batch_prev2, fallback_prev2),
        ).clamp(min=0, max=max_tok_id)
        self._req_last_anchor_tok[idx_map] = prev1_ids
        self._req_last_anchor_pos[idx_map] = anchor_pos

        if (
            self.use_cudagraph
            and not is_warmup_batch
            and self._qsa_layers[0].kv_cache.numel() > 0
        ):
            bucket_b = self._bucket_size(num_reqs, self.max_num_reqs)
            bt_cols = int(block_table.shape[1])
            cg = self._get_or_capture_graph(bucket_b, active_k, bt_cols)
            cg.bonus_ids[:num_reqs].copy_(bonus_ids)
            cg.prev2_ids[:num_reqs].copy_(prev2_ids)
            cg.prev1_ids[:num_reqs].copy_(prev1_ids)
            cg.anchor_hidden[:num_reqs].copy_(anchor_hidden)
            if num_reqs < bucket_b:
                cg.anchor_pos[num_reqs:].zero_()
                cg.block_table[num_reqs:].zero_()
            cg.anchor_pos[:num_reqs].copy_(anchor_pos)
            if bt_cols < cg.block_table.shape[1]:
                cg.block_table[:num_reqs, bt_cols:].zero_()
            cg.block_table[:num_reqs, :bt_cols].copy_(block_table[:num_reqs, :bt_cols])
            if cg.gdn_slot_ids is not None:
                slot_ids = self._compute_gdn_slot_ids(
                    num_reqs, input_batch, num_rejected, attn_metadata
                )
                cg.gdn_slot_ids.fill_(-1)
                if slot_ids is not None:
                    cg.gdn_slot_ids[:num_reqs].copy_(slot_ids)
            cg.graph.replay()
            draft_toks = cg.out_tokens[:num_reqs].clamp(min=0, max=max_tok_id)
        else:
            kv_pairs = bmask = gdn_states = None
            paged_kvcs = [m.kv_cache for m in self._qsa_layers]
            paged_ks = [m._k_scale_float for m in self._qsa_layers]
            paged_vs = [m._v_scale_float for m in self._qsa_layers]
            slot_ids = self._compute_gdn_slot_ids(
                num_reqs, input_batch, num_rejected, attn_metadata
            )
            if (
                slot_ids is None
                and self.tether_cfg.use_gdn_state_readout
                and self._gdn_layers
            ):
                slot_ids = torch.full(
                    (num_reqs,), -1, dtype=torch.int64, device=self.device
                )
            gdn_pools = (
                [m.kv_cache[1] for m in self._gdn_layers]
                if slot_ids is not None
                else None
            )

            draft_toks, _ = self.tether.draft_greedy(
                bonus_ids,
                anchor_hidden,
                kv_pairs,
                anchor_pos,
                embed_fn=lambda ids: F.embedding(ids, ew),
                lm_head_fn=self._project,
                prev2_token_ids=prev2_ids,
                prev1_token_ids=prev1_ids,
                ple_lookup_fn=(
                    self._lookup_ple_gpu if self._ple_emb is not None else None
                ),
                gdn_states=gdn_states,
                gdn_pools=gdn_pools,
                gdn_slot_ids=slot_ids,
                paged_kv_caches=paged_kvcs,
                paged_block_table=(
                    block_table[:num_reqs].contiguous()
                    if paged_kvcs is not None
                    else None
                ),
                paged_k_scales=paged_ks,
                paged_v_scales=paged_vs,
                block_size=active_k,
                bool_attn_mask=bmask,
                need_confidences=False,
            )
            draft_toks = draft_toks.clamp(min=0, max=max_tok_id)

        if active_k < self.num_speculative_steps:
            out[:, active_k:] = -1
        out[:, :active_k] = draft_toks
        return out
