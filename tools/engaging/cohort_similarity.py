"""Group pre-existing task descriptions and MBPP reference programs, without model outputs."""

import ast
from collections import defaultdict
import hashlib
import itertools
import re


def description(row):
    text = row["prompt"]
    if row["dataset"] != "gsm8k":
        try:
            tree = ast.parse(text)
            fun = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == row["entry_point"]
            )
            text = ast.get_docstring(fun) or ""
        except (SyntaxError, StopIteration):
            text = text.split('"""', 1)[-1].split("'''", 1)[-1]
        text = re.split(r"(?im)^\s*(?:>>>|examples?\s*:)", text, maxsplit=1)[0]
        text = re.sub(
            r"^\s*(?:write (?:a|an) (?:python )?function (?:to |that |which )?|write a python program to )",
            "",
            text,
            flags=re.I,
        )
    return tuple(re.findall(r"[a-z]+|#", re.sub(r"\d+(?:\.\d+)?", "#", text.lower())))


def program_signature(code):
    """Conservatively alpha-rename single-function programs with simple lexical scope."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    funcs = [
        n
        for n in ast.walk(tree)
        if isinstance(
            n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        )
    ]
    if len(funcs) != 1 or not isinstance(funcs[0], ast.FunctionDef):
        return None
    func = funcs[0]
    if any(isinstance(n, (ast.Nonlocal, ast.Global)) for n in ast.walk(tree)):
        return None
    if ast.get_docstring(func) is not None:
        func.body.pop(0)
    names = {func.name: "__func__"}
    for n in ast.walk(func):
        if isinstance(n, ast.arg):
            name = n.arg
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            name = n.id
        else:
            continue
        names.setdefault(name, "__local_" + str(len(names)))
    func.name = names[func.name]
    for n in ast.walk(func):
        if isinstance(n, ast.arg):
            n.arg = names[n.arg]
        if isinstance(n, ast.Name) and n.id in names:
            n.id = names[n.id]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def components(problems, prior, fresh, reference_code):
    if prior & fresh or prior | fresh != problems.keys():
        raise ValueError("Ambiguous split")
    joins = defaultdict(dict)
    groups = defaultdict(list)
    tokens = {pid: description(r) for pid, r in problems.items()}
    signatures = {}
    for pid, code in reference_code.items():
        if pid in problems and (sig := program_signature(code)):
            signatures[pid] = sig
            groups[sig].append(pid)
    for bunch in groups.values():
        for a, b in itertools.combinations(sorted(bunch), 2):
            joins[a, b]["reference_program"] = True
    exact = defaultdict(list)
    inverted = defaultdict(list)
    ngrams = {}
    for pid, words in tokens.items():
        domain = "math" if problems[pid]["dataset"] == "gsm8k" else "code"
        if len(words) >= 5:
            exact[domain, words].append(pid)
        if len(words) < 8:
            continue
        bigrams = set(zip(words, words[1:]))
        ngrams[pid] = bigrams
        for pair in bigrams:
            inverted[domain, pair].append(pid)
    for bunch in exact.values():
        for a, b in itertools.combinations(sorted(bunch), 2):
            joins[a, b]["exact_description"] = True
    for pid, ws in tokens.items():
        if pid not in ngrams:
            continue
        domain = "math" if problems[pid]["dataset"] == "gsm8k" else "code"
        grams = ngrams[pid]
        matches = defaultdict(int)
        for pair in grams:
            for other in inverted[domain, pair]:
                if other > pid and min(len(grams), len(ngrams[other])) >= 0.8 * max(
                    len(grams), len(ngrams[other])
                ):
                    matches[other] += 1
        for other, n in matches.items():
            sim = n / (len(grams) + len(ngrams[other]) - n)
            if sim >= 0.8:
                joins[pid, other]["bigram_jaccard"] = sim
    parent = {pid: pid for pid in problems}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in joins:
        parent[find(a)] = find(b)
    clusters = defaultdict(set)
    for pid in problems:
        clusters[find(pid)].add(pid)
    kept = set(fresh)
    hits = []
    for ids in clusters.values():
        new, old = ids & fresh, ids & prior
        if not new or len(ids) == 1:
            continue
        keeper = (
            None
            if old
            else min(
                new,
                key=lambda pid: hashlib.sha256(
                    ("unique-task-v1/" + pid).encode()
                ).digest(),
            )
        )
        kept -= new
        if keeper:
            kept.add(keeper)
        hits.append(
            dict(
                fresh=sorted(new),
                prior=sorted(old),
                kept=keeper,
                evidence=[
                    dict(a=a, b=b, **e)
                    for (a, b), e in sorted(joins.items())
                    if a in ids and b in ids
                ],
            )
        )
    return dict(
        kept=sorted(kept),
        removed=sorted(fresh - kept),
        groups=hits,
        parsed_reference_programs=len(signatures),
        description_tokens={
            pid: list(tokens[pid]) for h in hits for pid in h["prior"] + h["fresh"]
        },
    )
