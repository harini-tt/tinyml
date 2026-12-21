"""Lock prompt IDs and exact tokenized inputs before measuring a single quantity."""

import argparse, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path
from benchmarks.datasets import format_prompt

STD = "e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed"
MATH = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
TARGET = "b968826d9c46dd6066d109eabc6255188de91218"
MATH_ID = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
PANEL_SEED = 20261221
SEEDS = (17, 43, 109)
SYNTHETIC = [
    ("math", "What is the integer product 7 times 8? End with '#### ' and the value.", 64),
    ("code", "Only continue this Python function with its body.\ndef add(x, y):\n", 36),
    ("chat", "Explain why a solar eclipse is brief in two sentences.", 97),
    ("rollback", "Count the even integers from 2 through 200. Give the list only.", 83),
    ("stop", "Answer ONLY with the single digit 7.", 16),
    ("one", "Reply with exactly two words.", 1),
    ("two", "Give three examples of prime numbers.", 2),
    ("partial", "List the first ten Fibonacci numbers.", 15),
    ("sample1", "Suggest a short name for a bookstore. Give four different options.", 52),
    ("sample2", "Suggest a short name for a bookstore. Give four different options.", 52),
    ("sample3", "Suggest a short name for a bookstore. Give four different options.", 52),
    (
        "long",
        "Find all pairs of positive integers x,y satisfying x^2+y^2=65. End in a boxed answer.",
        270,
    ),
]


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def read(file):
    return [json.loads(l) for l in Path(file).open()]


def write(file, items):
    with file.open("w") as f:
        for row in items:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def balanced_order(data, key, seed):
    """Seeded permutation within strata and proportionate interleaving between them."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for row in data:
        by[row[key]].append(row)
    ranked = []
    for _, values in sorted(by.items()):
        rng.shuffle(values)
        for i, x in enumerate(values):
            ranked.append(((i + 0.5) / len(values), rng.random(), x))
    return [x[-1] for x in sorted(ranked)]


def main(args):
    from transformers import AutoTokenizer

    assert digest(args.standard) == STD and digest(args.math) == MATH
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def row(pid, ds, prompt, thinking, limit):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            enable_thinking=thinking,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
        )
        # Qwen3 generates <think> itself. Only non-thinking prompts pre-fill
        # an empty reasoning block (the special tokens alone do not enable it).
        suffix = "<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n")
        assert tokenizer.decode(ids).endswith(suffix)
        assert len(ids) > 0
        if not limit:
            limit = 1024 - len(ids)
        assert limit > 0 and len(ids) + limit <= 10240
        return dict(prompt_id=pid, dataset=ds, input_ids=ids, cap=limit, thinking=thinking)

    standard = read(args.standard)
    assert Counter(x["dataset"] for x in standard) == dict(
        gsm8k=128, humaneval=128, mbpp=128, chat=80
    )
    history = read(args.raw / "exp2_std_table1/bf16/records.jsonl")
    std = [row(x["prompt_id"], x["dataset"], format_prompt(x), False, None) for x in standard]
    for s, old in zip(std, history, strict=True):
        assert (s["prompt_id"], len(s["input_ids"]), s["cap"]) == (
            old["prompt_id"],
            old["prompt_tokens"],
            old["generation_budget"],
        ), (s["prompt_id"], old["prompt_tokens"], len(s["input_ids"]))
    problems = balanced_order(read(args.math), "level", PANEL_SEED)
    assert len(problems) == len({p["unique_id"] for p in problems}) == 500
    long = [
        dict(
            row(
                "math500/" + p["unique_id"],
                "math500",
                p["problem"]
                + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
                True,
                8192,
            ),
            level=p["level"],
            subject=p["subject"],
        )
        for p in problems
    ]
    smoke = [row("smoke/" + tag, "smoke", text, tag == "long", cap) for tag, text, cap in SYNTHETIC]
    panels = {
        "standard": balanced_order(std, "dataset", PANEL_SEED),
        "math500": long,
        "smoke": smoke,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, items in panels.items():
        p = args.out / (name + ".jsonl")
        write(p, items)
        hashes[p.name] = digest(p)
        assert len({r["prompt_id"] for r in items}) == len(items)
        print(name, len(items), hashes[p.name], max(len(x["input_ids"]) for x in items))
    # Only previously measured tokens and IDs. No references or test code sent to the GPU.
    for arm in ("bf16", "direct_d1", "hier_d1", "replica_dflash"):
        items = read(args.raw / f"exp2_std_table1/{arm}/records.jsonl")
        assert {r["prompt_id"] for r in items} == {r["prompt_id"] for r in std}
        p = args.out / f"greedy-{arm}.jsonl"
        write(p, [{k: r[k] for k in ("prompt_id", "token_ids")} for r in items])
        hashes[p.name] = digest(p)
    (args.out / "inputs.json").write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen3-8B",
                "revision": TARGET,
                "standard": STD,
                "math500": MATH,
                "math500_revision": MATH_ID,
                "seed": PANEL_SEED,
                "sampling_seeds": SEEDS,
                "hashes": hashes,
                "eos": [151643, 151645],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tokenizer", "standard", "math", "out", "raw"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
