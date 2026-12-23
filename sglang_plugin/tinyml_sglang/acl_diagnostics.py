"""Opt-in single-request sampling and evaluation hooks for the pinned server.

Sampling never reads evaluation labels or reference outputs. Teacher forcing
runs only in a separate process, carries no timings, and must reproduce every
input continuation verbatim. The normal greedy path never imports this file.
"""

import json
import os
from pathlib import Path
import torch
from .kl_budget import Account, allocation, mix
from .sampling import block_draw, outer_check, relaxed_law, direct_law, qwen_probs


def score(p_logits, tokens, stops, replica_logits=None, draft=None, balances=None):
    """Sufficient statistics at aligned causal histories. No vocabulary truncation."""
    ids = tokens.long().reshape(-1, 1)
    z = p_logits.float()
    top, best = z.max(-1)
    gap = top - z.gather(1, ids).flatten()
    if len(z) != len(tokens):
        raise ValueError("causal replay shape")
    stats = dict(n=len(tokens), gaps=gap.tolist(), argmax_miss=(best != ids.flatten()).tolist())
    if replica_logits is None and draft is None:
        return stats
    # Compute reference KL in float64 and do not use top-k or empirical token counts.
    p = z.double().softmax(-1)
    if os.getenv("STEVE_DUPLEX"):
        from .duplex import score_path_rows
        stats.update(score_path_rows(p,ids,stops,balances,replica_logits=replica_logits,
                                     draft=draft,native=os.getenv("STEVE_DUPLEX")=="replica"))
        return stats

    def measures(a, b):
        assert torch.isfinite(b).all() and (b > 0).all()
        t = a.log() - b.log()
        return torch.stack(((a * t).sum(-1), (-b * t).sum(-1), (a - b).abs().sum(-1) * 0.5), 1)

    metrics = {}

    def controller(s, key):
        if balances is None:
            return
        k = metrics[key+"1.0"][:, 0].clamp_min(0)
        for b, left in balances.items():
            a, after = allocation(k, left)
            q = mix(p, s, a)
            assert torch.equal(q[:, stops], p[:, stops])
            entry = measures(p, q)
            assert torch.all(entry[:, 0] <= a*k + 2e-10)
            balances[b] = after[-1]
            metrics[f"{key}B{b:g}"] = entry

    def likelihood(s):
        return (s.gather(1, ids).log() - p.gather(1, ids).log()).sum().item()

    if os.getenv("STEVE_SCORE_REPLAY")=="1":
        # The posterior probability of having routed the *entire* request
        # to a slack-one decoder depends only on the preceding log ratios.
        # Use conditional KL for the mixture, independently of the signed
        # Monte Carlo log ratio of a complete reference sample.
        import math
        if replica_logits is not None:
            r=replica_logits.double().softmax(-1)
            metrics={"r":measures(p,r)}
            s=relaxed_law(p,r,1.,stops)
            key="s1.0"
        else:
            assert draft is not None
            s=direct_law(torch.cat([p,p[-1:]],0),draft.clamp_min(0),1.,stops)[:-1]
            s[draft<0]=p[draft<0]
            metrics={}
            key="d1.0"
        if balances is None:
            # First token is an unconditional BF16 draw.
            assert len(p)==1
            s=p
        assert torch.equal(s[:,stops],p[:,stops])
        metrics[key]=measures(p,s)
        lr=(s.gather(1,ids).log()-p.gather(1,ids).log()).flatten()
        start=0. if balances is None else balances.get("logodds",0.)
        running=lr.cumsum(0)+start
        before=torch.cat([lr.new_tensor([start]),running[:-1]])
        weight=torch.sigmoid(before+math.log(math.expm1(2.)))[:,None]
        mixed=p*(1.-weight)+s*weight
        mixed[:,stops]=p[:,stops]
        assert (mixed.sum(-1)-1).abs().max()<1.e-9
        metrics["mix"]=measures(p,mixed)
        if balances is not None:
            balances["logodds"]=float(running[-1])
        stats.update(step_lr=lr.tolist(),step_cost=metrics[key][:,0].tolist(),
                     mix_cost=metrics["mix"][:,0].tolist(),
                     sums={k:v.sum(0).tolist() for k,v in metrics.items()})
        return stats

    if replica_logits is not None:
        r = replica_logits.double().softmax(-1)
        metrics["r"] = measures(p, r)
        stats["llr"] = likelihood(r)
        stats["stop_abs"] = (p[:, stops] - r[:, stops]).abs().sum().item()
        stats["ratio_outside"] = (p * ((p.log() - r.log()).abs() > 1)).sum().item()
        for d in (0.0, 0.25, 0.5, 1.0, 2.0):
            s = relaxed_law(p, r, d, stops)
            v = measures(p, s)
            assert torch.all(v <= metrics["r"] + 2e-10)
            assert torch.allclose(s.sum(1), torch.ones_like(s[:, 0]), rtol=1e-10, atol=1e-12)
            assert torch.equal(s[:, stops], p[:, stops])
            metrics["s" + str(d)] = v
            if d == 1.:
                if balances is not None and os.getenv("STEVE_MINIMUM_KL") == "1":
                    from .minimum_kl import audit as audit_law
                    stats["minimum_kl"] = audit_law(p, r, s, stops)
                controller(s, "s")
    else:
        # -1 denotes a bonus row. It has no proposal and must keep p.
        valid = draft >= 0
        padded = torch.cat([p, p[-1:]], 0)
        for d in (0.0, 0.25, 0.5, 1.0, 2.0):
            s = direct_law(padded, draft.clamp_min(0), d, stops)[:-1]
            s[~valid] = p[~valid]
            metrics["d" + str(d)] = measures(p, s)
            if d == 1.:
                controller(s, "d")
    stats["sums"] = {k: v.sum(0).tolist() for k, v in metrics.items()}
    return stats


class Extension:
    def __init__(self, mode, delta, block):
        self.mode = mode
        self.k = int(block)
        self.delta = delta
        self.sampling = os.getenv("STEVE_T1") == "1"
        self.qwen = os.getenv("STEVE_QWEN_SAMPLE") == "1"
        self.profile = os.getenv("STEVE_STANDARD_PRESET")
        if self.profile:
            from .presets import PROFILES
            assert self.profile in PROFILES and self.sampling and not self.qwen
            assert not any(os.getenv(k) for k in ("STEVE_FULL_DRAFT","STEVE_REQUEST_BUDGET","STEVE_PREFIX_BOUND"))
        self.sample_info = None
        self.limit = os.getenv("STEVE_REQUEST_BUDGET")
        self.account = None
        if self.limit is not None:
            assert self.sampling and not self.qwen
            # The hierarchy carries the outer delta on the BF16 verifier.
            # Its inner sampling pass has zero slack.
            if self.mode != "hier":
                assert 0 < self.delta <= 1
        if self.qwen and not self.sampling:
            raise ValueError("Qwen control requires stochastic verification")
        self.stock = os.getenv("STEVE_NATIVE") == "1"
        self.full = os.getenv("STEVE_FULL_DRAFT") == "1"
        self.route = os.getenv("STEVE_ROUTE") == "1"
        self.adaptive = os.getenv("STEVE_ADAPTIVE") == "1"
        self.score_limit = os.getenv("STEVE_PREFIX_BOUND")
        self.guard = None
        if self.score_limit is not None:
            assert self.sampling and not self.stock and not self.qwen and not self.full
            assert self.limit is None and (mode=="hier" or self.delta==1.)
        self.shortcut = os.getenv("STEVE_SHORTCUT") == "1"
        self.exhausted = False
        if self.shortcut:
            assert self.limit is not None
        if self.full:
            assert self.sampling and not self.qwen and not self.stock
            if mode == "hier":
                assert self.limit is None and self.score_limit is None
        if self.adaptive:
            assert (self.limit is not None or self.score_limit is not None) and mode == "hier"
        self.audit = os.getenv("STEVE_CHECK") == "1"
        if self.route:
            assert self.sampling and not (self.stock or self.qwen or self.profile or self.adaptive)
            assert self.limit is None and self.score_limit is None and not self.shortcut
            assert self.mode=="hier" or self.delta==1.
        self.screen = os.getenv("STEVE_SCREEN") == "1"
        self.replay = os.getenv("STEVE_TEACHER")
        self.marginal = os.getenv("STEVE_MARGINAL") == "1"
        if self.marginal:
            assert self.replay and not self.sampling and mode!="hier" and not self.full
        self.dump = os.getenv("STEVE_DIAGNOSTICS")
        self.kl = os.getenv("STEVE_KL") == "1"
        self.forced = None
        self.rid = None
        self.cache = None
        self.gen = None
        self.verbose = False
        if sum([self.sampling, self.screen, bool(self.replay)]) != 1:
            raise ValueError("one of sampling, screening, teacher forcing is required")
        if self.replay:
            assert self.dump
            self.data = {
                row["rid"]: row["token_ids"]
                for row in (json.loads(l) for l in Path(self.replay).open())
            }
        if self.screen:
            assert self.dump and mode == "hier"
        self.fp = None

    def save(self, **obj):
        if not self.dump:
            return
        if self.fp is None:
            self.fp = open(self.dump, "x", buffering=1)
        self.fp.write(json.dumps(dict(rid=self.rid, **obj), allow_nan=False) + "\n")

    def start(self, batch, stops):
        if len(batch.reqs) != 1:
            raise ValueError("requires one active sequence")
        req = batch.reqs[0]
        rid = str(req.rid)
        if rid == self.rid:
            return
        self.rid = rid
        if self.route:
            if rid in ("warmup0","warmup1"):
                self.exhausted=rid=="warmup0"
            else:
                assert rid[-1] in ("e","f") and len(rid)==32
                self.exhausted=rid.endswith("e")
            if self.audit or rid.startswith("warmup"):
                import logging
                logging.getLogger(__name__).warning("STEVE request route %s exact=%d",rid,int(self.exhausted))
        if self.full and self.mode == "hier" and self.audit:
            self.inner_trace = []
        self.stops = tuple(sorted(stops))
        if self.score_limit is not None:
            from .prefix_guard import PrefixGuard
            self.guard = PrefixGuard(float(self.score_limit),1.,batch.seq_lens.device,self.audit)
            self.exhausted = False
        if self.limit is not None:
            self.account = Account(float(self.limit), batch.seq_lens.device, self.audit)
            self.exhausted = False
        self.balances = {b: b for b in (0.5, 2., 5.)} if self.kl else None
        self.offset = 1
        if self.marginal:
            from .marginal import Marginal
            self.dp = Marginal(self.k,self.stops,audit=self.audit)
        self.remaining = req.sampling_params.max_new_tokens
        if self.sampling:
            p = req.sampling_params
            temp, nucleus, topk = (0.6, .95, 20) if self.qwen else (1., 1., None)
            if self.profile:
                from .presets import PROFILES
                temp, nucleus, topk = PROFILES[self.profile]
            if (
                p.temperature != temp
                or p.top_p != nucleus
                or p.min_p != 0.0
                or (p.top_k != topk if topk is not None else 0 < p.top_k < 151936)
                or p.repetition_penalty != 1.0
                or p.frequency_penalty != 0.0
                or p.presence_penalty != 0.0
            ):
                raise ValueError("unrecognized temperature, truncation, or penalty configuration")
        if self.replay:
            if rid not in self.data:
                raise KeyError("teacher request missing")
            self.forced = torch.tensor(
                self.data[rid] + [0] * self.k, dtype=torch.long, device=batch.seq_lens.device
            )
            assert self.remaining == len(self.data[rid])
        if self.sampling and not self.verbose:
            import logging

            logging.getLogger(__name__).warning(
                "STEVE %s active: mode=%s slack=%g stops=%s",
                ("preset "+self.profile) if self.profile else ("Qwen T0.6 K20 P0.95" if self.qwen else "T1"),
                self.mode,
                self.delta,
                self.stops,
            )
            self.verbose = True
            if self.full:
                logging.getLogger(__name__).warning(
                    "STEVE %s full draft sampling active", "inner" if self.mode=="hier" else "direct"
                )
            if self.adaptive:
                logging.getLogger(__name__).warning("STEVE adaptive 64/32 active, graph width 64")
            if self.shortcut:
                logging.getLogger(__name__).warning("STEVE exact shortcut enabled")
            if self.guard is not None:
                logging.getLogger(__name__).warning("STEVE prefix guard limit=%s",self.score_limit)

    def begin_verify(self):
        # An exact block cannot spend any more budget. Cache exhaustion only
        # until the next prefill. No reading from a speculative future row.
        if self.shortcut and not self.exhausted:
            self.exhausted = float(self.account.balance) == 0
        if self.guard is not None and not self.exhausted:
            self.exhausted = self.guard.closed()

    def active_cap(self, width):
        self.begin_verify()
        if self.route:
            assert width==64 and self.mode=="hier"
            self.cap=32 if self.exhausted else 64
            return self.cap
        if self.adaptive:
            assert width == 64 and (self.account is not None or self.guard is not None)
            small = self.exhausted if self.shortcut or self.guard is not None else float(self.account.balance) == 0
            self.cap = 32 if small else 64
            return self.cap
        return width

    def prompt(self, z, replica_z):
        """Score position zero, where the shared BF16 prefill has zero KL by construction."""
        assert self.replay and len(z) == 1
        q = replica_z if replica_z is not None else z
        stats = score(z, self.forced[:1], self.stops, replica_logits=q if self.kl else None,
                      balances=self.balances if os.getenv("STEVE_DUPLEX") else None)
        # The first token always comes from the target for all STEVE variants.
        if self.kl:
            for key in stats["sums"]:
                if key.startswith("s"):
                    stats["sums"][key] = [0.0, 0.0, 0.0]
        self.save(start=0, prefill=True, **stats)

    def prefill(self, result):
        if self.replay:
            # Both KV pools represent the prompt. Feed the prescribed first token
            # into the seeded row of the first draft, replacing the prefill sample.
            # SGLang returns inference tensors outside the lifetime of its context.
            with torch.inference_mode():
                result.next_token_ids.copy_(self.forced[:1].view_as(result.next_token_ids))
                result.next_draft_input.bonus_tokens.copy_(
                    self.forced[:1].view_as(result.next_draft_input.bonus_tokens)
                )
        return result

    def filter_probs(self, logits, info):
        if self.profile:
            from .presets import preset_probs
            return preset_probs(logits, info, self.profile, audit=self.audit)
        return qwen_probs(logits, info, audit=self.audit) if self.qwen else None

    def block(self, kwargs):
        logits = kwargs["next_token_logits"]
        if logits is None or int(kwargs["bs"]) != 1 or kwargs.get("cutoff_verify_lens") is not None:
            raise ValueError("full logits on one uncapped block required")
        z = logits.view(self.k, -1)
        d = kwargs["candidates"].reshape(self.k)[1:].long()
        if self.screen or (self.replay and self.mode != "hier"):
            self.raw = d.clone()
        if self.sampling:
            info = kwargs["sampling_info"]
            if info is None or info.is_all_greedy:
                raise ValueError("unexpected greedy fallback")
            filtered = None
            if self.qwen or self.profile:
                self.sample_info = info
                if self.audit or not self.stock:
                    filtered = self.filter_probs(z, info)
            if self.stock:
                assert (
                    self.delta == 0 and self.mode != "hier" and kwargs.get("target_predict") is None
                )
                return
            if self.mode != "hier":
                self.begin_verify()
            if self.full:
                from .distribution_draft import sampled_block
                rows = self.draft_rows
                if self.audit:
                    assert torch.equal(rows.ids, d), "stale draft probabilities"
                    self.disagreements = int((d != rows.prob.argmax(-1)).sum())
                    self.full_draft = d.tolist()
                if self.mode == "hier":
                    pred, self.block_scores = sampled_block(
                        z, d, rows.prob, 0., self.stops, audit=self.audit,
                        return_distribution=True)
                else:
                    pred = sampled_block(z, d, rows.prob, 0. if self.exhausted else self.delta,
                                         self.stops, account=None if self.exhausted else self.account,
                                         audit=self.audit)
                kwargs["target_predict"] = pred[None]
                if self.audit:
                    self.pred = pred.clone()
                return
            pred, r = block_draw(
                z,
                d,
                self.delta if self.mode != "hier" and not self.exhausted else 0.0,
                self.stops,
                distribution=filtered,
                account=self.account if self.mode != "hier" and not self.exhausted else None,
                guard=self.guard if self.mode != "hier" and not self.exhausted else None,
            )
            self.block_scores = r
            kwargs["target_predict"] = pred[None]
        elif self.marginal:
            # Force exactly one reference token using the worker's normal
            # verification cutoff. Only the first BF16 logit row is used.
            assert self.replay and self.offset<self.remaining and self.kl
            if self.audit:
                assert torch.equal(self.draft_rows.ids,d)
            self.one_step=self.dp.score(z[0],self.draft_rows.prob,self.forced[self.offset])
            kwargs["target_predict"]=self.forced[self.offset:self.offset+self.k].view(1,-1)
            kwargs["cutoff_verify_lens"]=torch.ones(1,device=z.device,dtype=torch.int32)
        elif self.replay:
            self.block_scores = z.clone() if self.kl else None
            kwargs["target_predict"] = self.forced[self.offset : self.offset + self.k].view(1, -1)

    def after_block(self, out):
        if self.marginal:
            assert int(out[1].reshape(-1)[0])==1
            assert int(out[3].flatten()[0])==int(self.forced[self.offset])
            self.save(start=self.offset,**self.one_step)
            self.offset+=1
            return
        if self.mode != "hier" and self.guard is not None:
            n = out[1].reshape(-1)[0]
            if not self.exhausted:
                self.guard.commit(n, out[3])
            if self.audit:
                self.save(start=self.offset, exact=self.exhausted,
                          committed=out[3].reshape(-1)[:int(n)].tolist(), score=float(self.guard.score),
                          log_ratio=[0.]*int(n) if self.exhausted else self.guard.log)
                self.offset += int(n)
        if self.full and self.audit:
            n = int(out[1].reshape(-1)[0])
            assert 1 <= n <= self.k
            assert torch.equal(self.pred[:n], out[3].reshape(-1)[:n])
            detail = dict(non_argmax=self.disagreements, proposed=self.full_draft,
                          committed=self.pred[:n].tolist())
            if self.mode == "hier":
                self.inner_trace.append(detail)
            else:
                self.save(start=self.offset, **detail)
                if self.account is None:
                    self.offset += n
        if self.mode != "hier" and self.account is not None:
            # Include the first correction or bonus. A terminal overhang
            # cannot affect a later request, whose account is always new.
            n = out[1].reshape(-1)[0]
            if not self.exhausted:
                self.account.commit(n)
            if self.audit:
                self.save(start=self.offset, charged_rows=int(n), balance=float(self.account.balance),
                          actual=self.account.actual, partial=self.account.partial, exact=self.exhausted)
                self.offset += int(n)
        if self.mode != "hier" and self.replay:
            n = min(int(out[1].reshape(-1)[0]), self.remaining - self.offset)
            assert n > 0
            assert torch.equal(
                out[3].flatten()[:n].long(), self.forced[self.offset : self.offset + n]
            )
            bonus = torch.full((1,), -1, dtype=torch.long, device=self.raw.device)
            raw = torch.cat([self.raw, bonus])[:n]
            self.save(
                start=self.offset,
                **score(
                    self.block_scores[:n],
                    self.forced[self.offset : self.offset + n],
                    self.stops,
                    draft=raw,
                    balances=self.balances,
                ),
            )
            self.offset += n

    def append(self, total, take, width, device):
        if self.screen:
            if total == 0:
                self.inner = torch.full((width,), -1, device=device, dtype=torch.long)
            n = min(take, self.k - 1)
            self.inner[total : total + n].copy_(self.raw[:n])
        if self.sampling or (self.replay and self.kl):
            if self.cache is None:
                self.cache = self.block_scores.new_empty((width, self.block_scores.shape[1]))
            self.cache[total : total + take].copy_(self.block_scores[:take])
        if self.replay:
            self.offset += take

    def check(self, logits, cand, delta):
        if self.sampling:
            if self.account is not None:
                assert self.mode == "hier" and 0 < delta <= 1
            filtered = self.filter_probs(logits, self.sample_info)
            accepted, out = outer_check(
                logits,
                self.cache[: len(cand)],
                cand,
                0. if self.exhausted else delta,
                self.stops,
                audit=self.audit,
                distribution=filtered,
                account=None if self.exhausted else self.account,
                guard=None if self.exhausted else self.guard,
            )
            if self.dump:
                n = min(accepted + 1, len(cand))
                self.save(
                    start=self.offset,
                    accepted=accepted,
                    drafted=len(cand),
                    active_cap=getattr(self, "cap", None),
                    score=None if self.guard is None else float(self.guard.score),
                    log_ratio=None if self.guard is None else (
                        [0.]*n if self.exhausted else self.guard.log),
                    exact=self.exhausted,
                    emitted=out[:n].tolist(),
                    candidate=cand.tolist(),
                    **({"inner_trace": self.inner_trace} if self.full and self.audit else {}),
                    account=None if self.account is None else dict(
                        balance=float(self.account.balance), actual=self.account.actual,
                        partial=self.account.partial),
                )
                if self.full and self.audit:
                    self.inner_trace = []
                self.offset += n
            return accepted, out
        if self.replay:
            start = self.offset - len(cand)
            assert torch.equal(cand.long(), self.forced[start : self.offset])
            self.save(
                start=start,
                **score(
                    logits,
                    cand,
                    self.stops,
                    replica_logits=self.cache[: len(cand)] if self.kl else None,
                    balances=self.balances,
                ),
            )
            return len(cand), cand
        raise AssertionError("screening must use standard greedy verification")

    def report_screen(self, logits, cand, accepted):
        # A proposal and a possible correction are evaluated on the same history.
        # Rows past the first outer rejection were never reached during decoding.
        n = len(cand)
        z = logits.float()
        top, idx = z.max(1)
        raw = self.inner[:n]
        self.save(
            start=self.offset,
            accepted=accepted,
            raw=raw.tolist(),
            replica=cand.tolist(),
            target=idx.tolist(),
            raw_gap=(top - z.gather(1, raw.clamp_min(0)[:, None]).flatten()).tolist(),
            replica_gap=(top - z.gather(1, cand.long()[:, None]).flatten()).tolist(),
        )
        self.offset += min(accepted + 1, n)
