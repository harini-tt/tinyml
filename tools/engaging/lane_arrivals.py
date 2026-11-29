"""Validate asynchronous lane replacement and the fixed-group experiment that motivated it."""

from collections import defaultdict

from tools.engaging.batched_hierarchy import replay_lanes


def selected_width(summary):
    width = summary["selected"]
    if width != 2:
        raise ValueError("The fixed backlog did not select two lanes")
    for order in ("forward", "reverse"):
        table = summary["timing"]["confirm-" + order]
        if table["w8-direct-2"]["seconds"] <= table["r3-hier-2"]["seconds"]:
            raise ValueError("Held-out grouped hierarchy did not beat matched direct in each order")
    return width


def check_turnover(rows, cycles):
    """Reconstruct concurrent memberships from consecutive rows of each verified cycle."""
    adapted = [dict(r, request_id=r["request_ids"][0]) for r in rows]
    result = replay_lanes(adapted, cycles, 2)
    measured = {r["request_id"] for r in adapted}
    if len(measured) != len(rows):
        raise ValueError("Repeated asynchronous request")
    partners = defaultdict(set)
    i = 0
    while i < len(cycles):
        size = cycles[i]["batch_size"]
        batch = cycles[i:i + size]
        if size not in (1, 2) or len(batch) != size or any(r["batch_size"] != size for r in batch):
            raise ValueError("Incomplete native cycle")
        members = {r["request"] for r in batch}
        if len(members) != size or members & measured and not members <= measured:
            raise ValueError("Invalid request membership in the timed wave")
        if size == 2 and members <= measured:
            for rid in members:
                partners[rid].update(members - {rid})
        i += size
    changed = sum(len(other) >= 2 for other in partners.values())
    if not changed:
        raise ValueError("No measured request continued with a replacement partner")
    return dict(**result, requests_with_new_partners=changed,
                distinct_measured_pairs=len({tuple(sorted((a, b))) for a, ps in partners.items() for b in ps}))
