"""Opt-in counterfactual tests of causal masking in the live BF16 verification graph."""

import hashlib
import json
from pathlib import Path
import struct


def prompt_key(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def compare(left, right):
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("Misaligned logits")
    if not len(left):
        return dict(rows=0, max_abs=0.0, argmax_changes=0)
    delta = (left.float() - right.float()).abs()
    maximum = delta.max().item()
    import math

    if not math.isfinite(maximum):
        raise ValueError("Nonfinite verification logits")
    return dict(
        rows=len(left),
        max_abs=maximum,
        argmax_changes=int((left.argmax(1) != right.argmax(1)).sum().item()),
    )


def row_scores(row, focus):
    top, indices = row.topk(2)
    return dict(
        best=int(row.argmax().item()),
        top_two=indices.tolist(),
        top_values=top.float().tolist(),
        focus_scores={str(t): float(row[t]) for t in focus},
    )


def clean_window(forward, ids, target):
    """Score the saved fixed-width window against the new request's independently prefilled cache."""
    original = ids.clone()
    try:
        ids.copy_(ids.new_tensor(target["ids"]).reshape_as(ids))
        actual = forward()[0].clone()
        duplicate = compare(actual, forward()[0])
        scores = [row_scores(actual[r["cut"]], r["focus"]) for r in target["rows"]]
    finally:
        ids.copy_(original)
        restored = forward()[0]
    return restored, dict(scores=scores, duplicate=duplicate)


def intervention(forward, ids, before, cut, focus=()):
    """Restore both graph inputs and window KV even if a comparison fails."""
    if not 0 <= cut < ids.shape[1] - 1 or len(before) != ids.shape[1]:
        raise ValueError("A probe requires at least one future ID")
    original = ids.clone()
    base = before.clone()

    def substitute(values):
        # Use ordinary in-vocabulary IDs; every replacement differs.
        size = min(base.shape[-1], 32000)
        if size < 2:
            raise ValueError("Insufficient vocabulary")
        return (values + 1 + (size // 3)) % size

    def score():
        return forward()[0]

    try:
        duplicate = compare(base, score())
        ids[:, cut + 1 :].copy_(substitute(original[:, cut + 1 :]))
        altered = score()
        invariant = compare(base[: cut + 1], altered[: cut + 1])
        suffix = compare(base[cut + 1 :], altered[cut + 1 :])
        ids.copy_(original)
        ids[:, cut : cut + 1].copy_(substitute(original[:, cut : cut + 1]))
        positive = score()
        before_cut = compare(base[:cut], positive[:cut])
        at_cut = compare(base[cut : cut + 1], positive[cut : cut + 1])
    finally:
        ids.copy_(original)
        restored = score()
    restoration = compare(base, restored)
    row = base[cut]
    return restored, dict(
        cut=cut,
        duplicate=duplicate,
        future_effect_on_prefix=invariant,
        future_effect_on_suffix=suffix,
        self_effect_on_prefix=before_cut,
        self_effect_at_cut=at_cut,
        restored=restoration,
        **row_scores(row, focus),
    )


class CausalProbe:
    def __init__(self, path):
        self.path = Path(path)
        self.targets = json.loads(self.path.read_text())
        self.output = self.path.with_name("interventions.jsonl")
        self.keys = {}

    def check(self, request, start, count, forward, ids, logits, graph_counter):
        rid = str(request.rid)
        if rid not in self.keys:
            self.keys[rid] = prompt_key(request.origin_input_ids)
        target = self.targets.get(self.keys[rid])
        if target is None:
            return logits
        begin = int(start.reshape(-1)[0])
        width = ids.shape[1]
        if "clean_window" in target:
            if begin != target["start"]:
                return logits
            replays = graph_counter()
            logits, result = clean_window(forward, ids, target["clean_window"])
            with self.output.open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            request=rid,
                            key=self.keys[rid],
                            start=begin,
                            graph_replays=graph_counter() - replays,
                            **result,
                        )
                    )
                    + "\n"
                )
            return logits
        with self.path.with_name("windows.jsonl").open("a") as stream:
            stream.write(
                json.dumps(dict(request=rid, start=begin, ids=ids[0].tolist())) + "\n"
            )
        for absolute, focus in target["targets"].items():
            cut = int(absolute) - begin
            if 0 <= cut < min(count, width - 1):
                replays = graph_counter()
                logits, event = intervention(forward, ids, logits, cut, focus)
                with self.output.open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(
                                request=rid,
                                prompt_id=target["prompt_id"],
                                start=begin,
                                width=width,
                                count=count,
                                graph_replays=graph_counter() - replays,
                                **event,
                            )
                        )
                        + "\n"
                    )
        return logits
