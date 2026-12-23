"""One-request STEVE with stock SGLang EAGLE-3 inside the NVFP4 loop.

All three caches use the same virtual positions. EAGLE's draft cache pairs
the feature for token i with the embedding for token i+1. After a correction
of i+1, re-extend that last draft entry before resuming generation.
"""

import json
import os
from contextlib import contextmanager


def build_eagle(base):
    from sglang.srt.speculative import (
        dflash_worker_v2 as m,
        eagle_worker_v2 as e,
        eagle_utils,
    )
    from sglang.srt.runtime_context import get_spec
    from .worker import Verifier, request_stops, relaxed_matches
    from .shared_prefill import shared_prefill_target

    torch = m.torch

    def verifier_spec():
        # Reuse the causal target runner, independently of the inner tree width.
        return get_spec().override(
            speculative_algorithm="DFLASH",
            speculative_eagle_topk=1,
            speculative_num_steps=1,
        )

    class BF16(Verifier):
        @contextmanager
        def _scope(self, *, width):
            with verifier_spec(), super()._scope(width=width):
                yield

    class HierEagle(base):
        def __init__(self, server_args, gpu_id, nccl_port, target_worker):
            super().__init__(server_args, gpu_id, nccl_port, target_worker)
            assert self.page_size == 1 and self.speculative_algorithm.is_eagle3()
            assert self._hosts_draft and server_args.disable_overlap_schedule
            with verifier_spec():
                self.v = BF16.build(
                    self,
                    m,
                    server_args=server_args,
                    gpu_id=gpu_id,
                    nccl_port=nccl_port,
                    target_worker=target_worker,
                )
            self.width = self.v.config["width"]
            self.scratch = max(
                self.topk * self.speculative_num_steps,
                self.speculative_num_draft_tokens,
            )
            assert self.width > self.speculative_num_steps
            assert os.environ["TINYML_HIER_SHARED_PREFILL"] == "1"
            # One server per process. The scheduler normally reserves just a tree.
            original = eagle_utils.get_alloc_reserve_per_decode
            reserve = 2 * (self.width + self.scratch)
            eagle_utils.get_alloc_reserve_per_decode = lambda: max(original(), reserve)
            self.audit = os.environ.get("STEVE_EAGLE_AUDIT")
            self.forced = json.loads(os.getenv("STEVE_EAGLE_FORCE", "{}"))
            assert not self.forced or self.audit
            self.features = None
            self.v.log(
                "STEVE with EAGLE3, steps=%d, topk=%d, tree=%d, K=%d, delta=%s",
                self.speculative_num_steps,
                self.topk,
                self.speculative_num_draft_tokens,
                self.width,
                self.v.config["delta"],
            )

        def alloc_memory_pool(self, *a, **kw):
            super().alloc_memory_pool(*a, **kw)
            self.v.alloc_memory_pool(*a, **kw)

        def init_attention_backends(self):
            super().init_attention_backends()
            self.v.init_attention_backends()

        def init_cuda_graphs(self):
            super().init_cuda_graphs()
            self.v.init_cuda_graphs()

        def verify(self, batch, *a, **kw):
            result = super().verify(batch, *a, **kw)
            # SGLang has compacted the accepted tree branch to the front.
            # Preserve the replica features before the next graph replay.
            if self.v.config["risk_cap"] is not None:
                # Tree logits are indexed in breadth-first tree order, whereas
                # returned tokens and features have been compacted by SGLang.
                indices = result.accept_index.reshape(-1)
                values = result.logits_output.next_token_logits
                selected = values.index_select(0, indices.clamp_min(0).long())
                top = selected.topk(2, dim=-1).values.float()
                self.path_margins = top[:, 0] - top[:, 1]
                if self.audit:
                    self.path_predictions = selected.argmax(-1)
                    self.path_indices = indices.clone()
            self.saved = result.logits_output.hidden_states.clone()
            return result

        @staticmethod
        def advance(batch, lens, cpu):
            batch.seq_lens = lens
            batch.seq_lens_cpu = cpu
            batch.seq_lens_sum = int(cpu[0])
            batch.input_ids = None
            batch.forward_mode = e.ForwardMode.DECODE

        def reextend(self, batch, result, start, cpu, out, j, left, anchor):
            """Rebuild [left,j] on the committed path. Usually only row j."""
            w = self.speculative_num_draft_tokens
            n = j - left + 1
            assert 0 < n <= w
            self.advance(batch, start + left, cpu + left)
            batch.out_cache_loc = m.assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=self.req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                end_offset=batch.seq_lens + w,
                batch_size=1,
                draft_token_num=w,
                device=start.device,
            )
            result.logits_output.hidden_states = self.features.new_zeros(
                (w, self.features.shape[1])
            )
            result.logits_output.hidden_states[:n].copy_(self.features[left : j + 1])
            result.next_token_ids = out.new_zeros(w)
            result.next_token_ids[:n].copy_(out[left : j + 1])
            result.accept_lens = result.accept_lens.new_full((1,), n)
            result.new_seq_lens = start + j + 1
            result.prepared_draft_extend_inputs = None
            result.next_draft_input = e.EagleDraftInput(
                bonus_tokens=out[j : j + 1].to(anchor.dtype).clone()
            )
            with (
                e.draft_tp_context(self.draft_worker.parallel_layout),
                e.speculative_moe_backend_context(),
                e.speculative_moe_a2a_backend_context(),
            ):
                self.draft_worker._draft_extend_for_decode(
                    batch, result, iteration_ids=None
                )
            return result.next_draft_input

        @torch.inference_mode()
        def forward_batch_generation(
            self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None
        ):
            native = super().forward_batch_generation
            if batch.forward_mode.is_idle():
                return native(batch, on_publish, grammar_barrier, pp_proxy_tensors)
            assert len(batch.reqs) == 1
            req = batch.reqs[0]
            if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
                with shared_prefill_target(self, self.v):
                    return native(batch, on_publish, grammar_barrier, pp_proxy_tensors)
            assert batch.sampling_info.is_all_greedy
            start = batch.seq_lens.clone()
            cpu = (
                batch.seq_lens_cpu.clone()
                if batch.seq_lens_cpu is not None
                else start.cpu()
            )
            assert req.kv.kv_allocated_len >= int(cpu[0]) + self.width + self.scratch
            anchor = batch.spec_info.bonus_tokens.clone()
            remaining = int(req.sampling_params.max_new_tokens) - len(req.output_ids)
            goal = min(self.width - self.speculative_num_steps, remaining)
            v, w, device = self.v, self.speculative_num_draft_tokens, start.device
            v._ready_step(device, w)
            cand, ids = v._candidates, v._ids
            stops = v._stops_tensor(request_stops(req), device)
            total = 0
            rounds = []
            cycle_risk = 0
            risks = []
            path_gaps = []
            threshold, risk_cap = v.config.get("margin"), v.config.get("risk_cap")
            while True:
                result = native(batch, None, grammar_barrier, pp_proxy_tensors)
                v._pack_round_meta(
                    result.accept_lens,
                    result.next_token_ids,
                    stops,
                    self.path_margins if risk_cap is not None else None,
                    threshold,
                    risk_cap,
                    w,
                )
                emitted, stop, _, risk = v._meta_gpu.tolist()
                cycle_risk += risk
                if risk_cap is not None and self.audit:
                    pred = result.next_token_ids.reshape(-1)[:emitted]
                    assert torch.equal(pred, self.path_predictions[:emitted])
                    assert int(self.path_indices[:emitted].min()) >= 0
                    risks.append(risk)
                    path_gaps.append(self.path_margins[:emitted].tolist())
                assert 0 < emitted <= self.speculative_num_steps + 1
                take = min(emitted, stop + 1, remaining - total)
                assert 0 < take <= self.width - total
                if self.features is None:
                    assert self.saved.ndim == 2 and self.saved.shape[1] == 3 * 4096
                    self.features = self.saved.new_empty(
                        (self.width, self.saved.shape[1])
                    )
                cand[total : total + take].copy_(
                    result.next_token_ids.reshape(-1)[:take]
                )
                self.features[total : total + take].copy_(self.saved[:take])
                rounds.append(take)
                total += take
                check_early = (
                    risk_cap is not None
                    and total >= v.config["risk_min_tokens"]
                    and cycle_risk >= round(1000 * risk_cap)
                )
                if total >= goal or stop < emitted or check_early:
                    break
                self.advance(batch, result.new_seq_lens, cpu + total)
                batch.spec_info = result.next_draft_input
            ids.zero_()
            ids[0, 0] = anchor.reshape(-1)[0]
            ids[0, 1:total].copy_(cand[: total - 1])
            logits = v.verify(batch, start, cpu, ids)[0, :total]
            top, best = logits.max(-1)
            cand = cand[:total]
            delta = v.config["delta"]
            forced = self.forced.pop(str(req.rid), None)
            if forced is not None:
                # Probe only. Corrupt a proposal after generating a real tail.
                assert forced < total and delta == 0
                cand[forced] = (best[forced] + 1) % logits.shape[-1]
            chosen = (
                logits.gather(1, cand[:, None]).squeeze(1)
                if delta or self.audit
                else None
            )
            matches = relaxed_matches(top, best, chosen, cand, delta, stops)
            accepted = int(matches.int().cumprod(0).sum().item())
            n = min(total, accepted + 1)
            out = result.next_token_ids.new_zeros(self.width)
            out[:n].copy_(cand[:n])
            if accepted < total:
                out[n - 1] = best[n - 1]
            repair = accepted < total or take < emitted
            audit_error = None
            if repair:
                following = self.reextend(
                    batch, result, start, cpu, out, n - 1, n - 1, anchor
                )
                if self.audit and n > 1:
                    # Independent draft-cache check. Recompute from earlier
                    # in the prefix and compare the next draft state.
                    index = following.topk_index.clone()
                    h = following.hidden_states.float().clone()
                    p = following.topk_p.float().clone()
                    following = self.reextend(
                        batch, result, start, cpu, out, n - 1, max(0, n - w), anchor
                    )
                    h2 = following.hidden_states.float()
                    rel = ((h - h2).norm() / h.norm().clamp_min(1e-8)).item()
                    assert rel < 0.05 and torch.isfinite(h2).all()
                    audit_error = [
                        rel,
                        bool(torch.equal(index, following.topk_index)),
                        (p - following.topk_p.float()).abs().max().item(),
                    ]
            else:
                following = result.next_draft_input
            if self.audit:
                assert int(following.bonus_tokens[0]) == int(out[n - 1])
                assert torch.isfinite(logits).all()
                with open(self.audit, "a") as f:
                    print(
                        json.dumps(
                            dict(
                                rid=str(req.rid),
                                start=int(cpu[0]),
                                anchor=int(anchor[0]),
                                rounds=rounds,
                                risks=risks,
                                path_gaps=path_gaps,
                                early=check_early,
                                proposed=cand.tolist(),
                                top=best.tolist(),
                                accepted=accepted,
                                gaps=(top - chosen).float().tolist(),
                                emitted=out[:n].tolist(),
                                repair=repair,
                                forced=forced,
                                replay=audit_error,
                                graph_replays=v.graph_replays,
                            )
                        ),
                        file=f,
                    )
            result.next_token_ids = out
            result.new_seq_lens = start + n
            result.accept_lens = result.accept_lens.new_full((1,), n)
            result.speculative_num_draft_tokens = self.width
            if hasattr(result, "speculative_output_stride"):
                result.speculative_output_stride = self.width
            result.block_accept_lens = result.cap_lens = result.accept_index = None
            result.prepared_draft_extend_inputs = None
            result.next_draft_input = following
            if on_publish is not None:
                on_publish(result.new_seq_lens)
            v.record(rounds=len(rounds), drafted=total, committed=n, accepted=accepted)
            return result

    HierEagle.__qualname__ = HierEagle.__name__
    return HierEagle
