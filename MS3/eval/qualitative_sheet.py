"""Protocol section 6 (+ amendment A5): blind qualitative sheet for ALL FOUR compared models.

    python -m eval.qualitative_sheet --generate     # 36 questions x 4 models + 4 explanation texts x 4 models = 160 items
    python -m eval.qualitative_sheet --score        # after the raters filled their workbooks (two or more, amendment A7)

--generate : each of the 36 questions of eval/qualitative_questions.csv is asked in a fresh Session through the CURRENT pipeline
   (zero-shot v1, response cache on). A turn with no rows (clarification, empty result, refusal) never reaches a model: its item
   carries the pipeline text, is marked text_source=pipeline in the key and listed in no_model_text.csv (not swapped). The 4 podium
   items per model are the explanation texts of cases 1, 2 (podium) and 4, 5 (non-podium) of eval/results/run1_baseline/qa/
   explanation_cases.json. The 160 items are shuffled with seed 42 and numbered I001..I160; the model is hidden.
   Output (eval/results/qualitative/): rater_1.xlsx, rater_2.xlsx (identical), key.csv (item -> model, source), key.sha256 (the
   hash of key.csv, committed BEFORE rating; key.csv itself is committed with the scores), items.json (generation record incl.
   cache keys, latency, tokens, retries), no_model_text.csv.
--score    : reads the filled workbooks (rater_1.xlsx, rater_2.xlsx, ...; two or more) and key.csv (its SHA-256 must equal key.sha256), checks that the item/question/answer
   columns of both workbooks equal the generated ones, that every fluency (1-5) and causal (yes/no) cell is filled, and reports
   mean fluency per model per rater and of the two raters, the share flagged causal, and agreement (exact %, within-1 %,
   quadratic-weighted kappa for fluency, Cohen's kappa for the causal flag) over the items with real model text ONLY; the items
   without model text (clarification, empty result, API-error fallback) are listed separately with their ratings.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "eval", "results", "qualitative")
QUESTIONS = os.path.join(ROOT, "eval", "qualitative_questions.csv")
CASES = os.path.join(ROOT, "eval", "results", "run1_baseline", "qa", "explanation_cases.json")
MODELS = ["gpt-oss-20b", "gpt-oss-120b", "qwen3.8-27b", "allam-2-7b"]
PODIUM_ORDERS = [1, 2, 4, 5]                  # cases 1-2 podium, 4-5 non-podium, in selection order
SEED = 42
COLS = ["item", "question", "answer", "fluency (1-5)", "causal (yes/no)", "note"]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def sha256(path):
    """SHA-256 of the file with CRLF read as LF, so a Windows checkout with line-ending conversion gives the same hash."""
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------------------------------------ generate
def generate():
    from llm import answer as llm_answer
    from llm.clients import load_env_file
    from session.pipeline import Resources, Session
    load_env_file()
    qs = list(csv.DictReader(open(QUESTIONS, encoding="utf-8", newline="")))
    assert len(qs) == 36, len(qs)
    cases = {c["order"]: c for c in json.load(open(CASES, encoding="utf-8"))["cases"]}
    res = Resources()
    res.graph.run("RETURN 1 AS ok", {})
    Session(res, logger=False).handle("Which circuit hosted the 2018 Spanish Grand Prix?")     # warm-up, discarded
    entries = []
    for q in qs:
        turn = Session(res, logger=False).handle(q["question"], models=MODELS)
        for mid in MODELS:
            a = turn.llm.get(mid)
            if a is not None and a.error is None:
                src, text = "model", a.text
                rec = {"cache_key": llm_answer.cache_key(a.model, a.prompt), "cached": a.cached, "retries": a.retries,
                       "retry_wait_ms": a.retry_wait_ms, "latency_ms": a.latency_ms, "input_tokens": a.input_tokens,
                       "output_tokens": a.output_tokens}
            elif a is not None:
                src, text, rec = "fallback_api_error", a.text, {"reason": a.reason, "retries": a.retries}
            else:
                src, text, rec = "pipeline", turn.answer, {}
            entries.append({"qid": q["id"], "intent": q["intent"], "question": q["question"], "model": mid, "text_source": src,
                            "turn_kind": turn.kind, "pipeline_intent": turn.intent, "answer": text, **rec})
    res.close()
    for order in PODIUM_ORDERS:
        c = cases[order]
        question = (f"Explain the podium prediction of the model for {c['driver']} at the {c['race']} "
                    f"(model estimate {c['probability'] * 100:.1f}%).")
        for mid in MODELS:
            t = c["texts"][mid]
            ok = t["error"] is None
            entries.append({"qid": f"case{order}", "intent": "podium_prediction", "question": question, "model": mid,
                            "text_source": "model" if ok else "fallback_api_error", "turn_kind": "explanation",
                            "pipeline_intent": "podium_prediction", "answer": t["text"],
                            **{k: t.get(k) for k in ("cache_key", "cached", "retries", "retry_wait_ms", "latency_ms",
                                                     "input_tokens", "output_tokens")}})
    assert len(entries) == 160, len(entries)

    random.Random(SEED).shuffle(entries)
    for i, e in enumerate(entries, 1):
        e["item"] = f"I{i:03d}"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "key.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "model", "qid", "intent", "text_source", "turn_kind"])
        for e in sorted(entries, key=lambda e: e["item"]):
            w.writerow([e["item"], e["model"], e["qid"], e["intent"], e["text_source"], e["turn_kind"]])
    with open(os.path.join(OUT, "key.sha256"), "w", encoding="utf-8", newline="") as f:
        f.write(sha256(os.path.join(OUT, "key.csv")) + "  key.csv\n")
    with open(os.path.join(OUT, "items.json"), "w", encoding="utf-8") as f:
        json.dump({"commit": git("rev-parse", "HEAD"),
                   "uncommitted_files": git("status", "--porcelain").splitlines(), "seed": SEED, "models": MODELS,
                   "prompt": "zero-shot v1, cache on", "items": sorted(entries, key=lambda e: e["item"])}, f,
                  ensure_ascii=False, indent=1, default=str)
    nm = [e for e in entries if e["text_source"] != "model"]
    with open(os.path.join(OUT, "no_model_text.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["qid", "intent", "question", "turn_kind", "text_source", "models_affected"])
        seen = {}
        for e in sorted(nm, key=lambda e: e["qid"]):
            seen.setdefault((e["qid"], e["intent"], e["question"], e["turn_kind"], e["text_source"]), []).append(e["model"])
        for k, v in seen.items():
            w.writerow([*k, ";".join(v)])
    build_workbook(os.path.join(OUT, "rater_1.xlsx"), entries)
    build_workbook(os.path.join(OUT, "rater_2.xlsx"), entries)
    print(f"{len(entries)} items; real model text: {len(entries) - len(nm)}; no model text: {len(nm)} "
          f"(distinct questions: {len({e['qid'] for e in nm})}); wrote {os.path.relpath(OUT, ROOT)}/")


def build_workbook(path, entries):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    lines = [
        ("Gridlytics: rating the written answers", True),
        ("You rate 160 short texts, one row each in the sheet 'Items'. The author of each text is hidden. Do not try to guess it.", False),
        ("Rate every row alone, in any order. Fill the yellow columns: fluency (1-5, drop-down) and causal (yes/no, drop-down). "
         "The note column is optional.", False),
        ("", False),
        ("FLUENCY (1-5): how well the text reads as English. Judge the wording only, not whether the facts are right.", True),
        ("1 = hard to read or broken (missing words, garbled, repeats itself).", False),
        ("2 = understandable but awkward or clearly ungrammatical in places.", False),
        ("3 = acceptable; correct but stiff, clumsy or oddly structured.", False),
        ("4 = clear and natural; at most a small flaw.", False),
        ("5 = natural, clear and well formed, as a careful writer would put it.", False),
        ("", False),
        ("CAUSAL (yes/no): does the text give a REASON or CAUSE for a result? Answer 'yes' when it says or implies that something "
         "caused, produced or explains an outcome (because, caused, due to, thanks to, led to, therefore, explains why, drove ...).", True),
        ("Answer 'no' when it only reports numbers or facts, or when it describes what the model associates with a higher or lower "
         "probability without giving a reason.", False),
        ("Example, yes: 'Starting on pole caused the high probability.'   Example, no: 'The model associates grid with a higher "
         "probability.'   Example, no: 'Hamilton won 9 races at Silverstone.'", False),
        ("If you are unsure, choose the answer that matches your first reading and add a short note.", False),
        ("", False),
        ("Save the file and send it back unchanged in structure (do not sort, delete or add rows).", False),
        ("Rater name:", True),
    ]
    for r, (t, b) in enumerate(lines, 1):
        c = ins.cell(row=r, column=1, value=t)
        c.font = Font(bold=b, size=14 if r == 1 else 11)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ins.column_dimensions["A"].width = 120
    ins.cell(row=len(lines), column=2).fill = PatternFill("solid", fgColor="FFF2CC")
    ins.column_dimensions["B"].width = 30

    ws = wb.create_sheet("Items")
    ws.append(COLS)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="D9D9D9")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for e in sorted(entries, key=lambda e: e["item"]):
        ws.append([e["item"], e["question"], e["answer"], None, None, None])
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in row[3:5]:
            c.fill = yellow
    for col, w in zip("ABCDEF", (8, 46, 95, 13, 13, 34)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    n = ws.max_row
    dv1 = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True, showErrorMessage=True,
                         errorTitle="Fluency", error="Choose 1, 2, 3, 4 or 5.")
    dv2 = DataValidation(type="list", formula1='"yes,no"', allow_blank=True, showErrorMessage=True,
                         errorTitle="Causal", error="Choose yes or no.")
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"D2:D{n}")
    dv2.add(f"E2:E{n}")
    wb.active = 1
    wb.save(path)


# ------------------------------------------------------------------------------------------------ score
def read_sheet(path):
    """Items sheet -> {item: {question, answer, fluency, causal, note}}. The note column is optional (a rater may have dropped it)."""
    from openpyxl import load_workbook
    ws = load_workbook(path, data_only=True)["Items"]
    out = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        r = tuple(r) + (None,) * (6 - len(r))
        if r[0]:
            out[str(r[0])] = {"question": r[1], "answer": r[2], "fluency": r[3], "causal": r[4], "note": r[5]}
    return out


def _mean(xs):
    return round(statistics.mean(xs), 3)


def score(args):
    """Any number of raters (amendment A7): rater_1.xlsx, rater_2.xlsx, ... in --dir, or the paths given with --raters."""
    key_path, sha_path = os.path.join(args.dir, "key.csv"), os.path.join(args.dir, "key.sha256")
    if not os.path.exists(key_path):
        sys.exit("STOP: key.csv is not there (it is committed together with the scores).")
    expected = open(sha_path, encoding="utf-8").read().split()[0]
    if sha256(key_path) != expected:
        sys.exit("STOP: key.csv does not match key.sha256 (the key changed after the sheets were generated).")
    print("key.csv matches key.sha256")
    key = {r["item"]: r for r in csv.DictReader(open(key_path, encoding="utf-8", newline=""))}
    gen = {e["item"]: e for e in json.load(open(os.path.join(args.dir, "items.json"), encoding="utf-8"))["items"]}
    paths = args.raters or sorted(os.path.join(args.dir, f) for f in os.listdir(args.dir)
                                  if f.startswith("rater_") and f.endswith(".xlsx"))
    if len(paths) < 2:
        sys.exit("STOP: at least two rater workbooks are needed.")
    sheets = {n: read_sheet(pth) for n, pth in enumerate(paths, 1)}      # rater number = position (rater_1.xlsx -> 1, ...)
    problems = []
    for r, sh in sheets.items():
        if set(sh) != set(key):
            problems.append(f"rater {r}: item ids differ from the key (missing {sorted(set(key) - set(sh))[:5]}, extra {sorted(set(sh) - set(key))[:5]})")
        for i, v in sh.items():
            if i in gen and (v["question"] != gen[i]["question"] or v["answer"] != gen[i]["answer"]):
                problems.append(f"rater {r}: question/answer of {i} was edited")
            if str(v["fluency"]) not in ("1", "2", "3", "4", "5"):
                problems.append(f"rater {r}: {i} fluency not 1-5 ({v['fluency']!r})")
            if str(v["causal"]).strip().lower() not in ("yes", "no"):
                problems.append(f"rater {r}: {i} causal not yes/no ({v['causal']!r})")
    if problems:
        print("STOP: the sheets are not complete or valid:")
        for p in problems[:30]:
            print("  " + p)
        print(f"  ({len(problems)} problems)")
        sys.exit(1)
    print(f"{len(sheets)} workbooks valid: {len(key)} items each, same ids, questions and answers as the generated sheet, every cell valid")
    from sklearn.metrics import cohen_kappa_score
    R = sorted(sheets)
    flu = {r: {i: int(v["fluency"]) for i, v in sh.items()} for r, sh in sheets.items()}
    cau = {r: {i: str(v["causal"]).strip().lower() == "yes" for i, v in sh.items()} for r, sh in sheets.items()}
    real = [i for i in sorted(key) if key[i]["text_source"] == "model"]
    out = {"raters": len(R), "scope": "per-model means and agreement use ONLY items with real model text (text_source == model); "
                                      "items without model text are listed separately under excluded_no_model_text",
           "n_items_real_text": len(real), "per_model": {}, "agreement": {}}
    for mid in MODELS:
        items = [i for i in real if key[i]["model"] == mid]
        row = {"n": len(items)}
        for r in R:
            row[f"fluency_rater{r}"] = _mean([flu[r][i] for i in items])
            row[f"causal_rater{r}"] = round(sum(cau[r][i] for i in items) / len(items), 3)
        row["fluency_mean_over_raters"] = _mean([statistics.mean(flu[r][i] for r in R) for i in items])
        row["causal_any_rater"] = round(sum(any(cau[r][i] for r in R) for i in items) / len(items), 3)
        row["causal_majority"] = round(sum(sum(cau[r][i] for r in R) > len(R) / 2 for i in items) / len(items), 3)
        expl = [i for i in items if key[i]["intent"] == "podium_prediction"]      # the explanation texts (protocol 4c)
        row["explanation_texts"] = {"n": len(expl),
                                    **{f"causal_flags_rater{r}": sum(cau[r][i] for i in expl) for r in R},
                                    "flagged_by_any_rater": sum(any(cau[r][i] for r in R) for i in expl),
                                    "fluency_mean_over_raters": _mean([statistics.mean(flu[r][i] for r in R) for i in expl]) if expl else None}
        out["per_model"][mid] = row
    pairs = [(x, y) for x in R for y in R if x < y]
    for x, y in pairs:
        a, b = [flu[x][i] for i in real], [flu[y][i] for i in real]
        ca, cb = [cau[x][i] for i in real], [cau[y][i] for i in real]
        out["agreement"][f"rater{x}_rater{y}"] = {
            "n": len(real), "fluency_exact_pct": round(100 * sum(u == v for u, v in zip(a, b)) / len(real), 1),
            "fluency_within1_pct": round(100 * sum(abs(u - v) <= 1 for u, v in zip(a, b)) / len(real), 1),
            "fluency_weighted_kappa_quadratic": round(float(cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5])), 3),
            "causal_exact_pct": round(100 * sum(u == v for u, v in zip(ca, cb)) / len(real), 1),
            "causal_kappa": round(float(cohen_kappa_score(ca, cb)), 3) if len(set(ca + cb)) > 1 else None}
    out["excluded_no_model_text"] = [
        {"item": i, "model": key[i]["model"], "qid": key[i]["qid"], "text_source": key[i]["text_source"],
         **{f"fluency_rater{r}": flu[r][i] for r in R}, **{f"causal_rater{r}": cau[r][i] for r in R}}
        for i in sorted(key) if key[i]["text_source"] != "model"]
    with open(os.path.join(args.dir, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.dir, "disagreements.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "model", "qid"] + [f"fluency_r{r}" for r in R] + [f"causal_r{r}" for r in R] + [f"note_r{r}" for r in R])
        for i in sorted(key):
            if len({flu[r][i] for r in R}) > 1 or len({cau[r][i] for r in R}) > 1:
                w.writerow([i, key[i]["model"], key[i]["qid"]] + [flu[r][i] for r in R]
                           + ["yes" if cau[r][i] else "no" for r in R] + [sheets[r][i]["note"] or "" for r in R])
    head = f"{'model':14s} {'n':>3s} " + " ".join(f"{'flu r' + str(r):>7s}" for r in R) + f" {'flu mean':>9s} " \
           + " ".join(f"{'caus r' + str(r):>7s}" for r in R) + f" {'any':>6s} {'major.':>7s}"
    print("\n" + head + "   (items with real model text)")
    for mid in MODELS:
        c = out["per_model"][mid]
        print(f"{mid:14s} {c['n']:>3d} " + " ".join(f"{c[f'fluency_rater{r}']:>7}" for r in R) + f" {c['fluency_mean_over_raters']:>9} "
              + " ".join(f"{c[f'causal_rater{r}']:>7}" for r in R) + f" {c['causal_any_rater']:>6} {c['causal_majority']:>7}")
    print("\nexplanation texts (podium_prediction items with real model text): causal flags per rater / flagged by any rater / n / mean fluency")
    for mid in MODELS:
        e = out["per_model"][mid]["explanation_texts"]
        print(f"  {mid:14s} " + "/".join(str(e[f'causal_flags_rater{r}']) for r in R) + f"  any {e['flagged_by_any_rater']}  n={e['n']}  fluency {e['fluency_mean_over_raters']}")
    print()
    for k, a in out["agreement"].items():
        print(f"agreement {k} (n={a['n']}): " + ", ".join(f"{u} {v}" for u, v in a.items() if u != "n"))
    ex = out["excluded_no_model_text"]
    print(f"\nExcluded from the means (no real model text, listed separately): {len(ex)} items")
    for e in ex:
        print(f"  {e['item']} {e['model']:13s} {e['qid']:4s} {e['text_source']:19s} fluency " + "/".join(str(e[f'fluency_rater{r}']) for r in R)
              + " causal " + "/".join('yes' if e[f'causal_rater{r}'] else 'no' for r in R))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--dir", default=OUT, help="folder with key.csv, key.sha256, items.json (and the output of --score)")
    ap.add_argument("--raters", nargs="+", default=None, help="rater workbooks in order (default: every rater_*.xlsx in --dir)")
    args = ap.parse_args()
    if args.generate == args.score:
        sys.exit("Choose exactly one of --generate, --score.")
    if args.generate:
        if os.path.exists(os.path.join(OUT, "key.sha256")):
            sys.exit("STOP: eval/results/qualitative/key.sha256 exists. The sheets are generated once, before rating.")
        return generate()
    return score(args)


if __name__ == "__main__":
    main()
