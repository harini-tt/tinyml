"""MATH-500 grading in a separate math-verify[antlr4_13_2]==0.9.0 environment.

No credit for an unfinished reasoning section. The primary score requires a
boxed final answer after the closing think tag. No LLM judge or manual grading.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from functools import lru_cache
from importlib import metadata
import re

from math_verify import LatexExtractionConfig, parse, verify

MATH = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
TIMEOUT_SECONDS = 60


def read(path):
    with path.open() as f:
        return [json.loads(x) for x in f]


def last_box(text):
    hits = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not hits:
        return None
    begin = hits[-1].end()
    depth = 1
    for i in range(begin, len(text)):
        if i > 0 and text[i - 1] == "\\":
            continue
        if text[i] == "{":
            depth += 1
        if text[i] == "}":
            depth -= 1
            if not depth:
                return text[begin:i].strip()
    return None


@lru_cache(maxsize=10000)
def extract(text):
    return parse(
        "$" + text.strip().strip("$").strip() + "$",
        extraction_config=[LatexExtractionConfig()],
        extraction_mode="first_match",
        parsing_timeout=TIMEOUT_SECONDS,
        # A timeout is an infrastructure failure, never an incorrect answer.
        raise_on_error=True,
    )


def equivalent(gold, answer):
    if not answer or len(answer) > 1200:
        return False
    if re.sub(r"\s+", "", gold) == re.sub(r"\s+", "", answer):
        return True
    g = extract(gold)
    p = extract(answer)
    return bool(
        g
        and p
        and verify(
            g, p, strict=True, timeout_seconds=TIMEOUT_SECONDS, raise_on_error=True
        )
    )


def criterion(gold, completion):
    ended = "</think>" in completion
    final = completion.rsplit("</think>", 1)[-1] if ended else ""
    answer = last_box(final)
    return dict(
        closed=ended,
        boxed=bool(answer),
        answer=answer,
        correct=equivalent(gold, answer),
    )


def smoke(questions):
    assert metadata.version("math-verify") == "0.9.0"
    assert last_box(r"\boxed{x}\boxed{\frac{a}{b}}") == r"\frac{a}{b}"
    assert last_box(r"\boxed{1}\boxed{2") is None
    assert not criterion("3", r"\boxed{3}")["correct"]
    assert not criterion("3", r"<think>\boxed{3}</think> Final \boxed{5}")["correct"]
    assert criterion("3", r"<think>\boxed{5}</think> Final \boxed{3}")["correct"]
    for a, b in [
        (r"\frac{1}{2}", r"0.5"),
        ("2", "2.0"),
        ("x^2", "x \\cdot x"),
        (r"\sqrt{16}", "4"),
        (
            r"\left[ \frac{\pi^2}{8}, \frac{5 \pi^2}{4} \right]",
            r"\left[ \dfrac{\pi^2}{8}, \dfrac{5\pi^2}{4} \right]",
        ),
    ]:
        assert equivalent(a, b), (a, b)
    for a, b in [("2", "3"), ("2", "-2"), ("x+2", "x"), ("1", ""), ("3", "0.3")]:
        assert not equivalent(a, b)
    for p in questions.values():
        assert criterion(p["answer"], r"</think>\boxed{" + p["answer"] + "}")[
            "correct"
        ], p["answer"]
    print("Passed math tests including 500 official boxed self-checks")


def main(args):
    assert hashlib.sha256(args.questions.read_bytes()).hexdigest() == MATH
    questions = {"math500/" + r["unique_id"]: r for r in read(args.questions)}
    assert len(questions) == 500
    smoke(questions)
    if args.smoke:
        return
    assert args.out and args.decoded
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.decoded:
        results = []
        counts = Counter()
        for r in read(path):
            pid = r["prompt_id"]
            source = questions[pid]
            assert r["level"] == source["level"]
            answer = criterion(source["answer"], r["completion"])
            results.append(
                dict(
                    prompt_id=pid,
                    token_sha256=r.get("token_sha256"),
                    subject=source["subject"],
                    level=r["level"],
                    cap_hit=r["cap_hit"],
                    n=r["n"],
                    **answer,
                )
            )
            for key in ("closed", "boxed", "correct"):
                counts[key] += int(answer[key])
            counts["capped"] += int(r["cap_hit"])
        assert len(results) == len({r["prompt_id"] for r in results})
        out = args.out / path.name
        out.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
        )
        print(path.name, len(results), counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--decoded", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args())
