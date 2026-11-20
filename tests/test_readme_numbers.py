"""Every measured number in the README, recomputed from the result files in eval/results.

The scripts write those files. This finds each number in the README as the files give it, so none
can be typed in by hand, and a new result that changes one fails here until the README says so.
"""

import importlib.util
import json
from decimal import ROUND_HALF_UP, Decimal
from statistics import fmean

from lotse.config import ROOT

RESULTS = ROOT / "eval" / "results"
README = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
QUESTIONS = {
    q["id"]: q for q in map(json.loads, (ROOT / "eval" / "questions.jsonl").open(encoding="utf-8"))
}
NEAR = {qid for qid, q in QUESTIONS.items() if q.get("near_domain") and q["split"] == "dev"}

ANSWERS = "2026-11-16_ffd9447_answers.json"
TALLY = "2026-11-16_ffd9447_answers_tally.json"  # made from that run's details, see its note


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_live, run_answers = script("run_live"), script("run_answers")


def result(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def num(value: float, places: int = 2) -> str:
    """Rounded half up, as a reader rounds 0.345, which float formatting would make 0.34."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP))


def said(*phrases: str) -> None:
    for phrase in phrases:
        assert " ".join(phrase.split()) in README, phrase


def span(counts: list[int]) -> str:
    return f"{min(counts)} to {max(counts)}"


def test_the_search_table():
    bare = result("2026-11-16_1d5997e_rerank_bare.json")
    prefixed = result("2026-11-14_67d2ebb.json")["setups"]
    plain = result("2026-11-16_1d5997e_no_prefix.json")["setups"]
    setups = bare["setups"]
    rows = [
        ("BM25 only", setups["bm25_only"]),
        ("Dense only (bge-m3)", setups["dense_only"]),
        ("Hybrid (RRF)", setups["hybrid_rrf"]),
        ("Hybrid + `mmarco-mMiniLMv2-L12-H384-v1`", prefixed["hybrid_rerank_small"]),
        ("Hybrid + `bge-reranker-v2-m3`, prefix for both", prefixed["hybrid_rerank_bge"]),
        ("No context prefix anywhere", plain["hybrid_rerank_bge"]),
        ("No context prefix: dense only", plain["dense_only"]),
    ]
    for label, measured in rows:
        said(f"| {label} | {num(measured['recall_at_5'])} | {num(measured['mrr_at_10'])} |")
    demo = setups["hybrid_rerank_bge"]
    said(
        "| **Hybrid + `bge-reranker-v2-m3`, reranker without the prefix (the demo's setup)** | "
        f"**{num(demo['recall_at_5'])}** | **{num(demo['mrr_at_10'])}** |",
        f"Search ran on the laws-only index of {bare['chunks']:,} chunks",
        f"n = {demo['n']}. The 95% interval for {num(demo['recall_at_5'])} is "
        f"{num(demo['recall_interval_95'][0])} to {num(demo['recall_interval_95'][1])}.",
        f"It helps dense search ({num(setups['dense_only']['recall_at_5'])} against "
        f"{num(plain['dense_only']['recall_at_5'])})",
        f"mostly on everyday wording ({demo['recall_by_type']['everyday'].replace('/', ' of ')} "
        f"against {prefixed['hybrid_rerank_bge']['recall_by_type']['everyday'].replace('/', ' of ')})",
        f"{num(setups['hybrid_rrf']['recall_at_5'])} against "
        f"{num(setups['dense_only']['recall_at_5'])} in Recall@5, because BM25 alone reaches only "
        f"{num(setups['bm25_only']['recall_at_5'])}, and "
        f"{setups['bm25_only']['recall_by_type']['everyday'].replace('/', ' of ')} on everyday wording",
        f"The reranker more than makes up for it ({num(demo['recall_at_5'])}).",
        f"Both sections are in the top 5 for {demo['recall_by_type']['two_sources'].replace('/', ' of ')}.",
    )
    gained = plain["hybrid_rerank_bge"]["recall_at_5"] - demo["recall_at_5"]
    assert round(gained * demo["n"]) == 1
    said("Removing the prefix everywhere gains one more question")


def test_the_answer_table():
    metrics = result(ANSWERS)["metrics"]

    def share(name: str, unit: str) -> str:
        measured = metrics[name]
        low, high = measured["interval_95"]
        return f"| {num(measured['share'])} | {num(low)} to {num(high)} | {unit.format(measured['n'])} |"

    def every_run(name: str) -> str:
        measured = metrics[name]
        assert len(set(measured["per_run"])) == 1
        return f"{round(measured['share'] * measured['n'])} of {measured['n']} in every run"

    run = result(ANSWERS)
    said(
        "| Answer rate " + share("answer_rate", "{} answerable questions"),
        "| Citation validity: first replies that pass the check "
        + share("citation_validity", "about {} replies"),
        '| Correctness: judged correct against the reference, "partly" counts as not correct '
        + share("correctness", "about {} shown answers"),
        "| Faithfulness: sentences the judge finds supported by their source "
        + share("faithfulness", "about {} sentences"),
        f"| Refusal, all unanswerable questions | {every_run('refusal_rate')} | "
        f"{num(metrics['refusal_rate']['interval_95'][0])} to "
        f"{num(metrics['refusal_rate']['interval_95'][1])} |",
        f"| Refusal, of those near-domain | {every_run('refusal_rate_near_domain')} |",
        f"| API time per answer, p50 and p95 | {num(run['api_seconds']['p50'], 1)} s and "
        f"{num(run['api_seconds']['p95'], 1)} s |",
        f"| API cost per answer | ${run['usd_per_question']} |",
        "answer rate {}, {} and {}".format(*(num(s) for s in metrics["answer_rate"]["per_run"])),
    )
    assert metrics["answer_rate"]["share"] < 0.90
    said("| ≥ 0.90, missed |")
    left_out = result(TALLY)["judge_failures"]["support"]
    said(f"| ≥ 0.90, but {left_out} answers aren't in it, see below |")


def test_what_the_metrics_leave_out():
    run, tally = result(ANSWERS), result(TALLY)
    # The tally is of that run: the same outcome for every question and run.
    relabelled = {
        qid: [s.replace("no_verdict", "answered") for s in v]
        for qid, v in tally["outcomes"].items()
    }
    assert relabelled == run["outcomes"]
    answerable = [
        s for qid, v in tally["outcomes"].items() if QUESTIONS[qid]["answerable"] for s in v
    ]
    shown = [
        s for v in tally["outcomes"].values() for s in v if s not in ("no_answer", "unverified")
    ]
    failed, rejected = tally["judge_failures"], tally["rejections"]
    rated = tally["sentences"]
    said(
        f"Of the {len(answerable)} tries at an answerable question, {answerable.count('unverified')} "
        f"ended without an answer because the check rejected both replies, and "
        f"{answerable.count('no_answer')} because the model refused.",
        f"Of the {sum(rejected.values())} replies the check rejected, "
        f"{rejected['quote not word for word']} had a quote that wasn't word for word.",
        f"The judge's reply was unusable for {failed['correctness']} of the {failed['of']} shown "
        f"answers on correctness and for {failed['support']} on faithfulness",
        f"faithfulness covers {failed['of'] - failed['support']} of the {failed['of']} answers",
        f"none of their {len(shown)} shown answers fails the stricter check",
        f"the {rated['rated']} sentences it rated in those runs, "
        f"{rated['rated'] - rated['supported']} of which it found unsupported",
    )
    assert failed["of"] == len(answerable) - answerable.count("unverified") - answerable.count(
        "no_answer"
    )


def test_the_judge_token_limit():
    from lotse.config import JUDGE_MAX_TOKENS, JUDGE_TIMEOUT_MS

    calls = result("2026-11-20_judge_token_limit.json")["calls"]
    cut = [c for c in calls if c["max_tokens"] == 3000]
    done = [c for c in calls if c["finish_reason"] == "stop"]
    assert all(c["finish_reason"] == "length" and c["reply_parts"] == ["ThinkChunk"] for c in cut)
    assert all(c["valid_verdict"] for c in done) and len(cut) == len(done) == 2
    needed = sorted(c["completion_tokens"] for c in done)
    assert JUDGE_MAX_TOKENS >= 2 * needed[-1]
    slowest = min(c["completion_tokens"] / c["seconds"] for c in calls)  # tokens a second
    assert JUDGE_TIMEOUT_MS / 1000 > JUDGE_MAX_TOKENS / slowest
    failed = result(TALLY)["judge_failures"]
    said(
        f"it spent all {cut[0]['completion_tokens']:,} tokens reasoning and returned no verdict",
        f"two of them needed {needed[0]:,} and {needed[1]:,}",
        f"{failed['support']} of the {failed['of']} shown answers in the dev runs above",
        f"The limit is now {JUDGE_MAX_TOKENS:,}",
    )


def test_the_recheck_of_the_stored_answers():
    recheck, rated = result("2026-11-16_ffd9447_recheck.json"), result(TALLY)["sentences"]
    assert recheck["rejected_by_todays_check"] == []
    assert recheck["sentences"] == rated["rated"]
    assert recheck["unsupported"] == rated["rated"] - rated["supported"]
    overlap = recheck["rules"]["no shared content word"]
    negation = recheck["rules"]["negation on one side"]
    said(
        f"none of their {recheck['shown']} shown answers fails the stricter check",
        f"would catch {overlap['caught']} of the {recheck['unsupported']} and reject "
        f"{overlap['wrongly_rejected']} supported sentences",
        f"would catch {negation['caught']} and reject {negation['wrongly_rejected']}.",
    )


def test_the_tally_counts_what_the_metrics_leave_out():
    unusable = {"verdict": None, "support": None, "sentences": 0, "supported": 0}
    judged = {"verdict": "correct", "support": [], "sentences": 2, "supported": 1}
    rows = [
        {"id": "a", "answerable": True, "status": "answered", "failures": []} | unusable,
        {
            "id": "b",
            "answerable": True,
            "status": "answered",
            "failures": ["„x“ steht nicht wörtlich"],
        }
        | judged,
        {
            "id": "c",
            "answerable": True,
            "status": "unverified",
            "failures": [run_answers.prompts.INVALID, "Zu [1] fehlt ein Zitat."],
        },
        {"id": "d", "answerable": False, "status": "answered", "failures": []},
    ]
    tally = run_answers.tally(rows)
    assert tally["outcomes"] == {
        "a": ["no_verdict"],
        "b": ["correct"],
        "c": ["unverified"],
        "d": ["answered"],
    }
    assert tally["judge_failures"] == {"correctness": 1, "support": 1, "of": 2}
    assert tally["sentences"] == {"rated": 2, "supported": 1}
    assert tally["rejections"] == {
        "quote not word for word": 1,
        "reply not valid JSON": 1,
        "source without a quote": 1,
    }


def test_the_refusal_threshold():
    from lotse.config import REFUSAL_THRESHOLD

    scores = result(TALLY)["top_scores"]
    answerable = [s for qid, s in scores.items() if QUESTIONS[qid]["answerable"]]
    below = [qid for qid, s in scores.items() if s < REFUSAL_THRESHOLD]
    assert not any(QUESTIONS[qid]["answerable"] for qid in below)
    near = sum(qid in NEAR for qid in below)
    unanswerable_at_zero = sum(
        s < 0 for qid, s in scores.items() if not QUESTIONS[qid]["answerable"]
    )
    said(
        f"a cut at 0 refuses {unanswerable_at_zero} of the 20 unanswerable questions but also "
        f"{sum(s < 0 for s in answerable)} of the {len(answerable)} answerable ones",
        f"the lowest answerable dev question ({min(answerable):.2f})",
        f"It refuses {len(below) - near} off-topic and {near} near-domain question before any API "
        "call and costs no answerable one.",
    )


def test_the_near_domain_and_two_section_questions():
    outcomes = result(ANSWERS)["outcomes"]
    near = result(ANSWERS)["metrics"]["refusal_rate_near_domain"]
    assert len(set(near["per_run"])) == 1
    said(f"and {round(near['share'] * 10)} of 10 once the reranker read the bare text")
    always = sorted(qid for qid in NEAR if outcomes[qid] == ["answered"] * 3)
    assert always == ["d077", "d081"]
    assert "Nachtschicht" in QUESTIONS["d077"]["question"]
    said("Still answered in every run: night work while pregnant and the site safety coordinator")

    def two_sources(outcomes: dict, hit) -> float:
        ids = [qid for qid in outcomes if QUESTIONS[qid]["type"] == "two_sources"]
        return fmean(sum(hit(outcomes[qid][n]) for qid in ids) for n in range(3))

    before = result("2026-11-15_c22a39e_answers.json")["outcomes"]
    shown = two_sources(outcomes, lambda s: s not in ("no_answer", "unverified"))
    correct = two_sources(outcomes, lambda s: s == "correct")
    said(
        f"About {round(shown)} of 12 get an answer, and the judge rates about {round(correct)} of 12 "
        f"fully correct, up from {round(two_sources(before, lambda s: s == 'correct'))} before",
    )


def test_the_live_demo():
    live = result("2026-11-17_d44fc6d_live.json")
    app, client = live["metrics"], run_live.summary(live["rows"])
    answerable, unanswerable = (
        client["outcomes"]["answerable"],
        client["outcomes"]["not_answerable"],
    )
    said(
        f"on the current version (`{live['commit']}`)",
        f"| In the app, question in to answer out (its `/metrics`) | {num(app['p50_seconds'], 1)} s "
        f"| {num(app['p95_seconds'], 1)} s |",
        f"| For a visitor, network and queue included | {num(client['p50_seconds'], 1)} s "
        f"| {num(client['p95_seconds'], 1)} s |",
        f"The slowest for a visitor, {num(client['slowest_seconds'], 1)} s,",
        f"Of the {sum(answerable.values())} answerable questions, {answerable['answered']} were "
        f"answered and {answerable['no_answer']} refused; of the {sum(unanswerable.values())} "
        f"unanswerable ones, {unanswerable['no_answer']} were refused and "
        f"{unanswerable['answered']} was answered",
        f"The Mistral API cost ${num(app['usd_total'], 4)} for the {app['queries']}",
        f"**${num(app['usd_per_1000_queries'])} per 1,000 queries**",
    )
    assert app["queries"] == len(live["rows"]) and app["from_cache"] == 0
    assert not any(row["error"] for row in live["rows"])
    said("No question failed.")
    wrongly = [
        row["id"] for row in live["rows"] if row["status"] == "answered" and row["id"] in NEAR
    ]
    assert (
        wrongly == ["d081"]
        and "Sicherheits- und Gesundheitsschutzkoordinator" in (QUESTIONS["d081"]["question"])
    )
    earlier = [
        run_live.summary([row | {"status": "?"} for row in result(name)["rows"]])["p50_seconds"]
        for name in ("2026-11-16_6c2777d_live.json", "2026-11-16_ab5c576_live.json")
    ]
    said(f"a visitor median of {num(earlier[0], 1)} and {num(earlier[1], 1)} s")


def test_the_reranker_timing():
    rows = [json.loads(line) for line in (RESULTS / "rerank_timing.jsonl").open(encoding="utf-8")]

    def cpu(model: str, threads: int) -> str:
        row = next(
            r
            for r in rows
            if r["model"].endswith(model) and r.get("threads") == threads and r["candidates"] == 20
        )
        assert len(row["answer_ranks"]) == 8  # "over 8 questions"
        return num(row["typical_ms_p50"] / 1000, 1)

    gpu = next(r for r in rows if r.get("run") == "warm")
    said(
        "Median time to rerank 20 passages, over 8 questions",
        f"| `bge-reranker-v2-m3` | ZeroGPU, queue included | {num(gpu['typical_total_s_p50'])} s |",
        f"| `bge-reranker-v2-m3` | 12 CPU threads | {cpu('bge-reranker-v2-m3', 12)} s |",
        f"| `bge-reranker-v2-m3` | 2 CPU threads | {cpu('bge-reranker-v2-m3', 2)} s |",
        f"| `mmarco-mMiniLMv2-L12-H384-v1` | 2 CPU threads | {cpu('mmarco-mMiniLMv2-L12-H384-v1', 2)} s |",
    )


def test_the_settings_it_names():
    from lotse import config, demo
    from lotse.generation.llm import RETRIES

    app = (ROOT / "app" / "app.py").read_text(encoding="utf-8")
    assert "demo.queue(default_concurrency_limit=4, max_size=20)" in app
    said(
        f"on the {len(config.LAWS)} laws",
        f"A visitor gets {demo.QUESTIONS_PER_WINDOW} questions per "
        f"{demo.WINDOW_SECONDS // 60} minutes and {demo.MAX_QUESTION_CHARS} characters per question",
        f"Once the day's API calls have cost ${demo.DAILY_BUDGET_USD:g}",
        "On the page four questions run at a time and up to 20 wait.",
        f"Each call to the model gives up after {config.ANSWER_TIMEOUT_MS // 1000} s",
        f"retried with backoff for up to {RETRIES.backoff.max_elapsed_time // 1000} s",
        f"Best score at least {config.REFUSAL_THRESHOLD}?",
        f"The threshold the app uses, {config.REFUSAL_THRESHOLD},",
        f"A cross-encoder reads the top {config.RERANK_CANDIDATES} again",
        f"keeps the best {config.ANSWER_PASSAGES}",
    )
    full = result("2026-11-01_uncommitted.json")["chunks"]
    laws = result("2026-11-16_1d5997e_rerank_bare.json")["chunks"]
    said(f"{laws:,} of the {full:,} chunks", f"that changes when {full - laws} chunks leave")
    compared = result("2026-11-20_3ff927a_index_compare.json")
    assert compared["chunks"] == {"full": full, "laws_only": laws}
    changed = [n for n in compared["different"].values() if n]
    said(
        f"on the {len(compared['different'])} dev questions, {len(changed)} get between "
        f"{min(changed)} and {max(changed)} different candidates out of {compared['candidates']}"
    )


def test_the_prompt_rule():
    variants = result("2026-11-14_ffca045_prompt_variants.json")["variants"]

    def per_run(name: str, hit) -> list[int]:
        outcomes = variants[name]["outcomes"]
        return [sum(hit(qid, runs[n]) for qid, runs in outcomes.items()) for n in range(3)]

    def refused_near(name: str) -> list[int]:
        return per_run(name, lambda qid, status: qid in NEAR and status != "answered")

    def answered(name: str) -> list[int]:
        return per_run(name, lambda qid, s: QUESTIONS[qid]["answerable"] and s == "answered")

    cost = fmean(answered("B_check_fix")) - fmean(answered("C1_rule"))
    assert round(cost) == 3
    said(
        f"it raised near-domain refusals from {span(refused_near('B_check_fix'))} of 10 to "
        f"{span(refused_near('C1_rule'))} of 10, and cost about 3 of 60 answerable questions",
        f"refused about as many, {span(refused_near('C2_rule_and_scope'))} of 10",
    )
    first = result("2026-11-14_67d2ebb_answers.json")["metrics"]["refusal_rate_near_domain"]
    said(f"In the first run {round((1 - first['share']) * 10)} of 10 such questions got an answer.")
    judged = result("2026-11-15_c22a39e_answers.json")["metrics"]["refusal_rate_near_domain"]
    assert len(set(judged["per_run"])) == 1
    said(f"With the judge it refused {round(judged['share'] * 10)} of 10")
