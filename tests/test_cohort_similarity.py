from tools.engaging.cohort_similarity import components, program_signature


def test_same_reference_preserves_operations_constants_and_calls():
    x = "def f(x):\n y=x+1\n return abs(y)"
    assert program_signature(x) == program_signature(
        'def g(a):\n """Documentation."""\n b=a+1\n return abs(b)'
    )
    assert program_signature(x) != program_signature(x.replace("+1", "+2"))
    assert program_signature(x) != program_signature(x.replace("abs", "int"))


def test_duplicate_reduction_distinguishes_fresh_and_prior():
    a = "Multiply 3 apples in the market by the number packed in each crate."
    b = "Given the temperature today, compute the number of hours spent in the sun."
    texts = {
        "prior": a,
        "b": a.replace("3", "23"),
        "c": b,
        "d": b,
        "e": "Count backwards from zero.",
    }
    rows = {k: dict(dataset="gsm8k", prompt=t) for k, t in texts.items()}
    result = components(rows, {"prior"}, set(rows) - {"prior"}, {})
    assert "b" in result["removed"] and "e" in result["kept"]
    assert len(result["removed"]) == 2
