"""Construct the locked Llama-3.1 test set and check the old greedy replication."""
from .panels import STD, digest, read, write, format_prompt, SYNTHETIC, SEEDS
from pathlib import Path
import json
import sys

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SHA = "0e9e39f249a16976918f6564b8830bc894c89659"


def main(standard, tok, previous, dest):
    from transformers import AutoTokenizer

    assert digest(standard) == STD
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(tok, local_files_only=True)
    stops = json.loads((tok / "generation_config.json").read_text())["eos_token_id"]
    assert set(stops) == {128001, 128008, 128009}

    def row(pid, ds, prompt, cap=None):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, return_dict=False,
            add_generation_prompt=True, date_string="26 Jul 2024",
        )
        assert ids[0] == 128000 and tokenizer.decode(ids).endswith("assistant<|end_header_id|>\n\n")
        assert 0 < len(ids) < 1024 and max(ids) < 128256
        return dict(prompt_id=pid, dataset=ds, input_ids=ids, cap=cap or 1024 - len(ids), thinking=False)

    std = [row(r["prompt_id"], r["dataset"], format_prompt(r)) for r in read(standard)]
    old = {r["prompt_id"]: r for r in read(previous)}
    assert len(old) == len(std) == 464
    for r in std:
        o = old[r["prompt_id"]]
        assert (len(r["input_ids"]), r["cap"]) == (o["prompt_tokens"], o["generation_budget"]), (
            r["prompt_id"], len(r["input_ids"]), o["prompt_tokens"]
        )
    smoke = [row("smoke/" + key, "smoke", text, n) for key, text, n in SYNTHETIC]
    for name, rows in [("standard", std), ("smoke", smoke)]:
        write(dest / (name + ".jsonl"), rows)
    lock = dict(model=MODEL, revision=SHA, standard=STD, eos=stops, sampling_seeds=SEEDS,
                hashes={name:digest(dest / name) for name in ("standard.jsonl", "smoke.jsonl")})
    (dest / "inputs.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(lock)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
