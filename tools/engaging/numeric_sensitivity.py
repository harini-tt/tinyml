"""Secondary GSM8K grading that accepts a numeric final answer wrapped in Markdown or LaTeX."""
from benchmarks.datasets import numeric_answer


def unformat(text):
    """Unwrap complete formatting pairs only. Keep prose and other numeric content intact."""
    wrappers = (("**","**"),("__","__"),("$","$"),(r"\(",r"\)"),(r"\[",r"\]"),(r"\boxed{","}"))
    for _ in range(6):
        text = text.strip()
        for left,right in wrappers:
            if text.startswith(left) and text.endswith(right) and len(text)>=len(left)+len(right):
                text = text[len(left):-len(right)]
                break
        else:
            return text
    return text.strip()


def final_value(text):
    strict = numeric_answer(text)
    if strict is not None:
        return strict,"strict"
    lines = [unformat(line) for line in text.splitlines() if line.strip()]
    if not lines:
        return None,"unreadable"
    final = "\n".join(lines).rsplit("####",1)
    if len(final)!=2:
        return None,"unreadable"
    val = numeric_answer("#### "+unformat(final[1]))
    if val is not None:
        return val,"wrapped_final"
    if final[1].strip() or lines[-1]!="####" or len(lines)<3:
        return None,"unreadable"
    previous=[]
    for line in lines[-3:-1]:
        if not line.startswith("####") or line.count("####")!=1:
            return None,"unreadable"
        previous.append(numeric_answer("#### "+unformat(line[4:])))
    if previous[0] is not None and previous[0]==previous[1]:
        return previous[0],"repeated_before_empty_final"
    return None,"unreadable"
