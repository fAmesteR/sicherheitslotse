"""Rerun today's citation check on a run's stored answers, and score two rules on meaning against
the judge's verdict on each sentence. No API call.

LOTSE_INDEX_DIR=index_public uv run python eval/recheck_answers.py data/eval_answers_ffd9447.jsonl

The details hold full answer texts and stay on this machine. The passages come from the retrieval
cache next to the index, so use the index the run used; the script checks they are the same.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from lotse import config
from lotse.generation.answer import MARKER, Answer, Citation, check, sentences
from lotse.pipeline import index

# Words too common to show that a sentence and its quote say the same thing.
STOP_WORDS = (
    "der die das den dem des ein eine einer eines einem einen und oder aber auch nicht kein "
    "keine für mit von bei nach aus auf in im an am zu zur zum ist sind wird werden muss müssen "
    "darf dürfen kann können soll sollen hat haben sein seine ihre ihr sie er es wenn dass als "
    "wie über unter durch gegen ohne bis vor noch nur so diese dieser dieses jede jeder jedes "
    "alle"
)
STOP = set(STOP_WORDS.split())
NEGATION = re.compile(r"\b(?:nicht|kein\w*|nie|niemals|ohne|weder|verboten|unzulässig)\b")


def content(text: str) -> set[str]:
    """Word stems of four letters or more that aren't in STOP."""
    return {word[:5] for word in re.findall(r"[a-zäöüß]{4,}", text.lower()) if word not in STOP}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("details", type=Path, help="data/eval_answers_<commit>.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.details.open(encoding="utf-8")]
    chunks = {chunk["id"]: chunk for chunk in index().chunks}
    cache = json.loads((config.INDEX_DIR / "reranked.json").read_text(encoding="utf-8"))["ranked"]

    shown = [row for row in rows if row["status"] == "answered"]
    rejected, rules = [], {"no shared content word": Counter(), "negation on one side": Counter()}
    for row in shown:
        passages = [chunks[chunk_id] for _, chunk_id in cache[row["question"]]]
        assert row["sources"] == [f"{c['doc']} {c['section']}" for c in passages], row["id"]
        citations = [Citation(**citation) for citation in row["citations"]]
        if check(Answer(answerable=True, answer=row["answer"], citations=citations), passages):
            rejected.append(f"{row['id']} run {row['run'] + 1}")
        verdicts = {s["sentence"]: s["supported"] for s in row.get("support") or []}
        for number, sentence in enumerate(sentences(row["answer"]), start=1):
            if number not in verdicts:
                continue
            marks = {int(n) for group in MARKER.findall(sentence) for n in group.split(",")}
            quotes = " ".join(c.quote for c in citations if c.source in marks)
            shared = content(MARKER.sub("", sentence)) & content(quotes)
            one_sided = bool(NEGATION.search(sentence.lower())) != bool(
                NEGATION.search(quotes.lower())
            )
            rules["no shared content word"][verdicts[number], not shared] += 1
            rules["negation on one side"][verdicts[number], one_sided] += 1

    counts = rules["negation on one side"]
    result = {
        "details": args.details.name,
        "shown": len(shown),
        "rejected_by_todays_check": rejected,
        "sentences": sum(counts.values()),
        "unsupported": counts[False, True] + counts[False, False],
        # A rule "fires" when it would reject the sentence.
        "rules": {
            name: {"caught": c[False, True], "wrongly_rejected": c[True, True]}
            for name, c in rules.items()
        },
    }
    commit = args.details.stem.removeprefix("eval_answers_")
    results = config.ROOT / "eval" / "results"
    (run,) = results.glob(f"*_{commit}_answers.json")  # the run these details belong to
    path = results / run.name.replace("_answers.json", "_recheck.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), f"\nsaved to {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
