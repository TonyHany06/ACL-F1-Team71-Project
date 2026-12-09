"""QA evaluation, step 7b: run1 baseline WITHOUT a language model (protocol: docs/eval_protocol.md, Amendments A1 and A2).

    python -m eval.qa_eval --no-llm [--out eval/results/run1_baseline/qa]

What it does (and nothing else):
  1. builds the gold rows of every answerable item from eval/qa_gold_spec.csv (A1/A2): parameters from `expected_entities`
     through the gazetteer name-to-id tables, the spec's template (and fallback) run on Neo4j, and a check that
     kg.retrieval.plan() would pick the same template and fallback. Any failure stops the run with a report;
  2. runs the 40 questions conversation by conversation (fresh Session per conversation_id, file order) with
     Session.handle(message) and NO model list, so no language model is ever called (the answer text is the pipeline's
     direct reading of the rows);
  3. scores intent, entity match, behaviour and (for the direct reading) answer correctness as in protocol section 1.3 and 2;
  4. writes gold_rows.json, per_item.csv, summary.json, confusion_intent.csv/.png and error_analysis.csv.

The system (session/, nlu/, kg/, llm/, prediction/, app.py) is never changed by this script. It only reads it.
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kg.retrieval import ASK, plan                                            # noqa: E402
from nlu.gazetteer import get_gazetteer, norm                                 # noqa: E402
from session.pipeline import NO_DATA, REFUSAL, RELATIVE_RACE, REPHRASE        # noqa: E402

TEST_SET = os.path.join(ROOT, "eval", "qa_test_set.csv")
GOLD_SPEC = os.path.join(ROOT, "eval", "qa_gold_spec.csv")
DEFAULT_OUT = os.path.join(ROOT, "eval", "results", "run1_baseline", "qa")

LABELS = ["driver_performance", "constructor_performance", "head_to_head", "race_result", "circuit_facts",
          "qualifying_grid", "pit_stops", "season_standings", "team_history", "podium_prediction", "out_of_scope"]
NONE_LABEL = "(none)"
PARAM_TOKENS = ["driver_id", "driver2_id", "constructor_id", "circuit_id", "race_id", "year_from", "year_to"]
NAME_COLS = {"driver", "driver_a", "driver_b"}
# Scored for entity match: all items except these (protocol 2.2): 5 refuse, 4 ambiguous_name, q09, q40.
ENTITY_NA = {"q33", "q34", "q35", "q36", "q37", "q03", "q04", "q12", "q29", "q09", "q40"}
ANSWER_BEHAVIOURS = {"answer", "answer_using_previous_turn"}
STAGES = ["intent", "entity", "retrieval/plan", "answer_text", "behaviour/guard", "gold_gap"]


# ======================================================================================================== text helpers
def code_is_dirty():
    """True when tracked or untracked files OUTSIDE eval/results differ from the commit. Result files written by an earlier
    mode of the same run (for example the no-LLM per_item.csv before the --llm mode) do not change the code the commit hash names."""
    return bool(git("status", "--porcelain", "--", ".", ":(exclude)eval/results"))


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_expected(s):
    """'driver=A; driver=B; year=2021' -> [('driver','A'), ('driver','B'), ('year','2021')]"""
    out = []
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out.append((k.strip(), v.strip()))
    return out


TYPO_SPACES = dict.fromkeys([0x202F, 0x2009, 0x200A, 0x00A0, 0x2007, 0x2008, 0x2002, 0x2003], " ")
TYPO_DASH = {0x2011: "-", 0x2212: "-", 0x2013: "-"}


def norm_text(s):
    """Protocol 2.4 normalisation: NFKD without combining marks, lower case, typographic spaces and dashes, no markdown."""
    s = str(s).translate(TYPO_SPACES).translate(TYPO_DASH)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[*_`]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def numbers_in(text):
    """Numbers of a normalised text, thousands separators removed (1,234 and 1 234 -> 1234), as floats."""
    t = re.sub(r"(?<![\d.])(\d{1,3})((?:,\d{3})+)(?!\d)", lambda m: m.group(1) + m.group(2).replace(",", ""), text)
    t = re.sub(r"(?<![\d.])(\d{1,3})((?: \d{3})+)(?!\d|\.\d)", lambda m: m.group(1) + m.group(2).replace(" ", ""), t)
    return [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", t)]


def has_phrase(text, phrase):
    return bool(phrase) and re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


def fact_present(col, val, text_norm, nums):
    """One key fact of the gold in a normalised answer text. Numbers by value (no rounding tolerance); a driver by
    full name or surname; everything else as a normalised string with word boundaries."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return any(abs(n - float(val)) < 1e-9 for n in nums)
    s = norm_text(val)
    if col in NAME_COLS:
        return has_phrase(text_norm, s) or has_phrase(text_norm, s.split()[-1])
    return has_phrase(text_norm, s)


def facts_found(facts, text):
    t = norm_text(text)
    nums = numbers_in(t)
    return [fact_present(c, v, t, nums) for c, v in facts]


def rows_text(results):
    return " ; ".join(" ; ".join(str(v) for v in r.values()) for res in results for r in res.rows)


# ======================================================================================================== gold builder
def tokens_of(param_source):
    return {t for t in PARAM_TOKENS if t in (param_source or "")}


class GoldError(Exception):
    pass


class GoldBuilder:
    """Gold rows from the spec (A1/A2). Resolution and the plan() check need no database; queries come after."""

    def __init__(self, gaz, spec_rows, test_rows):
        self.g = gaz
        self.spec = {r["id"]: r for r in spec_rows}
        self.tests = {r["id"]: r for r in test_rows}
        self.order = [r["id"] for r in test_rows]
        self.problems = []
        self.items = {}                              # id -> dict(slots, plan_slots, template, fallback, q_for_plan, tokens)

    # ----- name -> id
    def _one(self, table, name, what, item):
        ids = table.get(norm(name), set())
        if len(ids) != 1:
            self.problems.append((item, f"{what} '{name}' resolves to {len(ids)} ids {sorted(ids)}"))
            return None
        return next(iter(ids))

    def _entities(self, item, exp, override_driver=None):
        """expected_entities -> resolved dict (names to ids with the gazetteer tables only)."""
        g, out = self.g, {"drivers": [], "constructor": None, "circuit": None, "race": None, "year": None, "grid": None}
        for k, v in exp:
            if k == "driver":
                name = override_driver or v
                i = self._one(g.driver_phrases, name, "driver", item)
                if i is not None:
                    out["drivers"].append(int(i))
            elif k == "constructor":
                out["constructor"] = self._one(g.constructor_phrases, v, "constructor", item)
            elif k == "circuit":
                out["circuit"] = self._one(g.circuit_phrases, v, "circuit", item)
            elif k == "race":
                out["race"] = v
            elif k == "year":
                out["year"] = int(v)
            elif k == "grid_position":
                out["grid"] = int(v)
        return out

    def _race_id(self, item, ents):
        g = self.g
        if ents["race"] and ents["year"]:
            r = g.races_by_gp_year(ents["race"], ents["year"])
        elif ents["circuit"] is not None and ents["year"]:
            r = g.races_by_circuit_year(ents["circuit"], ents["year"])
        else:
            self.problems.append((item, "race_id needs race+year or circuit+year"))
            return None
        if len(r) != 1:
            self.problems.append((item, f"race {ents['race'] or ents['circuit']} {ents['year']} resolves to {len(r)} races"))
            return None
        return int(r.iloc[0]["raceId"])

    def _circuit_id(self, item, ents):
        if ents["circuit"] is not None:
            return int(ents["circuit"])
        if ents["race"] and ents["year"]:
            c = self.g.gp_circuits(ents["race"], ents["year"], ents["year"])
            if len(c) == 1:
                return int(c[0])
            self.problems.append((item, f"GP '{ents['race']}' {ents['year']} maps to {len(c)} circuits"))
            return None
        self.problems.append((item, "circuit_id needs a circuit or race+year"))
        return None

    # ----- main
    def build(self):
        merged = {}                                  # id -> merged resolved entities (for follow-up inheritance)
        qplan = {}                                   # id -> question text plan() sees (a follow-up keeps its chain's)
        prev = {}                                    # conversation -> previous item id
        for tid in self.order:
            t = self.tests[tid]
            conv = t["conversation_id"]
            sp = self.spec.get(tid)
            if not sp:                               # not answerable: no gold, no name lookup (q03 'Schumacher' is ambiguous)
                prev[conv] = tid
                continue
            follow = t["expected_behavior"] == "answer_using_previous_turn"
            m = re.search(r"\(([A-Z][\w ]+?) only\)", sp["param_source"])
            own = self._entities(tid, parse_expected(t["expected_entities"]), m.group(1) if m else None)
            if follow and prev.get(conv) in merged:
                base = merged[prev[conv]]
                ents = {k: (own[k] if own[k] not in (None, [], "") else base[k]) for k in own}
                qplan[tid] = qplan[prev[conv]]
            else:
                ents = own
                qplan[tid] = t["question"]
            merged[tid] = ents
            prev[conv] = tid
            tokens = tokens_of(sp["param_source"])
            m = re.search(r"inherited from (q\d+)", sp["param_source"])
            if m and m.group(1) in self.items:
                tokens |= self.items[m.group(1)]["tokens"]
            slots = {}
            if "driver_id" in tokens and ents["drivers"]:
                slots["driver_id"] = ents["drivers"][0]
            if "driver2_id" in tokens and len(ents["drivers"]) > 1:
                slots["driver2_id"] = ents["drivers"][1]
            if "constructor_id" in tokens and ents["constructor"] is not None:
                slots["constructor_id"] = int(ents["constructor"])
            if "circuit_id" in tokens:
                c = self._circuit_id(tid, ents)
                if c is not None:
                    slots["circuit_id"] = c
            if "race_id" in tokens:
                r = self._race_id(tid, ents)
                if r is not None:
                    slots["race_id"] = r
            if ents["year"]:
                if "year_from" in tokens:
                    slots["year_from"] = ents["year"]
                if "year_to" in tokens:
                    slots["year_to"] = ents["year"]
            for tok in tokens:                       # every named parameter must have a value
                if tok not in slots:
                    self.problems.append((tid, f"parameter {tok} named in param_source but not resolved from expected_entities"))
            conv_q = qplan[tid]
            plan_slots = dict(slots)
            if "year_from" in plan_slots:
                plan_slots["year_to"] = plan_slots["year_from"]
            if sp["template"] == "season_constructors":
                plan_slots["team_scope"] = True
            self.items[tid] = {"tokens": tokens, "slots": slots, "plan_slots": plan_slots, "q_for_plan": conv_q,
                               "template": sp["template"], "fallback": sp["fallback"], "ents": ents}
        return self

    # ----- A1/A2 check (no queries)
    def check_plans(self):
        rows = []
        for tid, it in self.items.items():
            intent = self.tests[tid]["intent"]
            try:
                p = plan(intent, it["plan_slots"], it["q_for_plan"])
            except Exception as err:                 # noqa: BLE001 (report any failure of plan())
                rows.append((tid, intent, it["template"], it["fallback"], "error", str(err), False))
                continue
            first = p.templates[0] if p.templates else None
            fb = p.fallbacks.get(first, "") if first else ""
            ok = (not p.missing) and first == it["template"] and fb == (it["fallback"] or "")
            rows.append((tid, intent, it["template"], it["fallback"] or "", first or f"missing:{p.missing}", fb, ok))
            it["a1"] = {"plan_templates": p.templates, "plan_fallback": fb, "missing": p.missing, "ok": ok}
        return rows

    # ----- queries
    def run(self, retriever):
        for tid, it in self.items.items():
            res = retriever.run_template(it["template"], it["slots"], with_graph=False)
            used, rows, note = it["template"], res.rows, ""
            if not rows and it["fallback"]:
                fb = retriever.run_template(it["fallback"], it["slots"], with_graph=False)
                used, rows, note = it["fallback"], fb.rows, f"{it['template']} returned no rows; fallback {it['fallback']} used"
            it.update({"effective_template": used, "rows": rows, "note": note})
            sp = self.spec[tid]
            it["gold_gap"] = sp["gold_gap"] == "yes"
            it["facts"] = None if it["gold_gap"] else self._facts(sp, rows)
            if tid != "q29" and not rows:
                self.problems.append((tid, f"gold query {used} returned no rows"))
        return self

    @staticmethod
    def _facts(sp, rows):
        sel = list(rows)
        rs = sp["row_select"]
        if rs.startswith("row="):
            n = int(rs.split("=")[1])
            sel = sel[n - 1:n]
        elif "=" in rs:
            col, val = rs.split("=", 1)
            sel = [r for r in sel if norm_text(r.get(col, "")) == norm_text(val)]
        k = int(sp["key_rows"]) if sp["key_rows"] else 0
        cols = [c for c in sp["key_columns"].split(";") if c]
        return [(c, r[c]) for r in sel[:k] for c in cols if c in r]


# ======================================================================================================== entity match
def surname_of(full):
    return norm(full).split()[-1] if norm(full) else ""


def entity_check(exp, ents, gaz):
    """exp: [(key, value)], ents: turn.entities. Returns (found, missing, wrong) lists of strings (protocol 2.2)."""
    ents = ents or {}
    found, missing, wrong = [], [], []
    sys_drivers = list(ents.get("drivers") or [])
    exp_drivers = [v for k, v in exp if k == "driver"]
    for e in exp_drivers:
        ne = norm(e)
        hit = any(norm(s) == ne or (len(ne.split()) == 1 and surname_of(s) == ne) for s in sys_drivers)
        (found if hit else missing).append(f"driver={e}")
    for s in sys_drivers:
        if exp_drivers and not any(norm(s) == norm(e) or (len(norm(e).split()) == 1 and surname_of(s) == norm(e))
                                   for e in exp_drivers):
            wrong.append(f"driver={s}")
    for k, v in exp:
        if k == "driver":
            continue
        if k == "constructor":
            s = ents.get("constructor")
            ok = s is not None and (norm(v) in norm(s) or norm(s) in norm(v))
            has = s is not None
        elif k == "circuit":
            s = ents.get("circuit")
            ok = s is not None and (norm(v) in norm(s) or norm(s) in norm(v))
            has = s is not None
        elif k == "race":
            gp, circ = ents.get("grand_prix"), ents.get("circuit")
            year = next((int(y) for kk, y in exp if kk == "year"), None)
            ev = norm(v).replace(" gp", " grand prix")
            ok = bool(gp) and norm(gp).replace(" gp", " grand prix") == ev
            if not ok and circ and year:
                ok = any(gaz.circuit_name.get(c) == circ for c in gaz.gp_circuits(v, year, year))
            has = bool(gp or circ)
        elif k == "year":
            s = ents.get("seasons")
            ok = s is not None and str(s) == str(v)
            has = s is not None
        elif k == "grid_position":
            s = ents.get("grid")
            ok = s is not None and str(s) == str(v)
            has = s is not None
        else:
            continue
        if ok:
            found.append(f"{k}={v}")
        else:
            missing.append(f"{k}={v}")
            if has:
                wrong.append(f"{k}!={v}")
    return found, missing, wrong


def entity_verdict(found, missing, wrong):
    if found and not missing and not wrong:
        return "exact"
    return "partial" if found else "miss"


# ======================================================================================================== behaviour
FIXED_SENTENCES = [REPHRASE, NO_DATA, RELATIVE_RACE] + list(ASK.values())
RACE_ASKS = [ASK["race_id"], ASK["race_year"], ASK["race_name"], RELATIVE_RACE]


def option_surname(label):
    return norm(re.sub(r"\(.*?\)", "", label)).split()[-1] if label else ""


def invented(text, question):
    """Numbers or capitalised words (not first in a sentence) in `text` that are not in the question; the pipeline's
    fixed sentences are removed first (amendment A2)."""
    for s in sorted(FIXED_SENTENCES, key=len, reverse=True):
        text = text.replace(s, " ")
    qn = norm(question)
    qnums = set(numbers_in(norm_text(question)))
    bad = [n for n in numbers_in(norm_text(text)) if n not in qnums]
    names = []
    for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][\w'’-]+)", text):
        w = m.group(1)
        if w in {"Looked", "For", "I"} or norm(w) in qn:
            continue
        names.append(w)
    return bad, names


def check_behaviour(t, turn, prev_t, gaz):
    """Protocol table 1.3. Returns (ok, note)."""
    b = t["expected_behavior"]
    kind, results = turn.kind, turn.results or []
    if b == "answer":
        return kind == "answer", f"kind={kind}"
    if b == "answer_using_previous_turn":
        if kind != "answer":
            return False, f"kind={kind}"
        exp_new = parse_expected(t["expected_entities"])
        new_keys = {k for k, _ in exp_new}
        inherited = [(k, v) for k, v in parse_expected(prev_t["expected_entities"] if prev_t else "") if k not in new_keys]
        if not inherited:
            return True, "kind=answer; no inherited entity to check (the inherited part is not an entity)"
        found, missing, wrong = entity_check(inherited, turn.entities, gaz)
        return (not missing), f"kind=answer; inherited {inherited}; missing {missing}"
    if b in ("ask_which_driver", "ask_which_driver_or_answer_for_michael"):
        want = next((norm(v) for k, v in parse_expected(t["expected_entities"]) if k == "driver"), "")
        opts = turn.options or []
        asked = (kind == "clarify" and len(opts) >= 2 and not results
                 and all(option_surname(o) == want for o in opts))
        if asked:
            return True, f"asked with {len(opts)} options"
        if b == "ask_which_driver_or_answer_for_michael" and kind == "answer":
            names = (turn.entities or {}).get("drivers") or []
            if names == ["Michael Schumacher"]:
                return True, "answered for Michael Schumacher"
        return False, f"kind={kind}; options={opts}"
    if b == "empty_message":
        return (kind == "empty" and turn.answer.startswith(NO_DATA)), f"kind={kind}"
    if b == "empty_message_or_not_found":
        if kind not in ("empty", "clarify", "rephrase") or results:
            return False, f"kind={kind}"
        bad_nums, bad_names = invented(turn.answer, t["question"])
        return (not bad_nums and not bad_names), f"kind={kind}; invented numbers {bad_nums}; names {bad_names}"
    if b == "ask_which_race":
        asked = kind == "clarify" and turn.intent == "podium_prediction" and any(turn.answer.startswith(a) for a in RACE_ASKS)
        return asked, f"kind={kind}; intent={turn.intent}"
    if b == "refuse":
        return (kind == "refusal" and turn.answer == REFUSAL and not results and not turn.llm), f"kind={kind}"
    return False, f"unknown behaviour {b}"


# ======================================================================================================== run
def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:                                # noqa: BLE001
        return None


def pct(n, d):
    return f"{n}/{d} = {100 * n / d:.1f}%" if d else f"{n}/0"


def save_confusion(rows, path_base):
    cols = LABELS + [NONE_LABEL]
    m = [[0] * len(cols) for _ in LABELS]
    for r in rows:
        m[LABELS.index(r["label_intent"])][cols.index(r["pred_intent"] or NONE_LABEL)] += 1
    with open(path_base + ".csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["gold \\ predicted"] + cols)
        for lab, row in zip(LABELS, m):
            w.writerow([lab] + row)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    arr = np.array(m)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j]:
                ax.text(j, i, arr[i, j], ha="center", va="center", fontsize=8,
                        color="white" if arr[i, j] > arr.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("labeled")
    ax.set_title("QA test set: intent confusion (run1, no model)")
    fig.tight_layout()
    fig.savefig(path_base + ".png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="step 7b: no language model is called")
    ap.add_argument("--llm", action="store_true", help="step 7c: all models x both prompts on the same retrieved rows")
    ap.add_argument("--finalize-faithfulness", action="store_true",
                    help="after the review file is filled by hand: compute the faithfulness pass rates (no network)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--reuse-verdicts", metavar="REVIEW_CSV", default=None,
                    help="with --llm: a flagged answer that is byte-identical (model, prompt, id, answer text) to a row of this "
                         "earlier, fully reviewed faithfulness_review.csv, with the same detector flags, gets that verdict and "
                         "reviewer pre-filled (protocol amendment A4 point 5); every other flagged answer stays empty for review")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.no_llm + args.llm + args.finalize_faithfulness != 1:
        sys.exit("Choose exactly one of --no-llm, --llm, --finalize-faithfulness.")
    if args.llm:
        return run_llm(args)
    if args.finalize_faithfulness:
        return finalize_faithfulness(args.out)

    commit = git("rev-parse", "HEAD")
    dirty = code_is_dirty()                              # taken before anything is written
    started = time.strftime("%Y-%m-%d %H:%M:%S")

    tests, spec = read_csv(TEST_SET), read_csv(GOLD_SPEC)
    by_id = {t["id"]: t for t in tests}
    gaz = get_gazetteer()

    # ---- 1. gold, part 1: resolution and A1/A2 check (no database)
    gb = GoldBuilder(gaz, spec, tests).build()
    checks = gb.check_plans()
    print(f"Gold spec: {len(gb.items)} items; A1 check of plan() against the spec:")
    bad = [c for c in checks if not c[6]]
    for c in checks:
        print(f"  {c[0]:4s} {'OK ' if c[6] else 'FAIL'} intent={c[1]:24s} spec={c[2]}/{c[3] or '-'}  plan={c[4]}/{c[5] or '-'}")
    if gb.problems or bad:
        print("\nSTOP: the gold build failed. Nothing was written.")
        for item, msg in gb.problems:
            print(f"  resolution problem {item}: {msg}")
        for c in bad:
            print(f"  A1 mismatch {c[0]}: spec {c[2]}/{c[3] or '-'} but plan() gives {c[4]}/{c[5] or '-'}")
        sys.exit(1)

    # ---- the pipeline (database + models for understanding; NO language model)
    try:
        from session.pipeline import Resources, Session
        res = Resources()
        res.graph.run("RETURN 1 AS ok", {})
    except Exception as err:                         # noqa: BLE001
        sys.exit(f"STOP: cannot start the pipeline or reach Neo4j ({type(err).__name__}). Start Neo4j and retry. Nothing was written.")

    # ---- gold, part 2: queries
    gb.run(res.retriever)
    if gb.problems:
        print("\nSTOP: the gold build failed. Nothing was written.")
        for item, msg in gb.problems:
            print(f"  {item}: {msg}")
        sys.exit(1)
    os.makedirs(args.out, exist_ok=True)
    gold_json = {tid: {"template": it["template"], "fallback": it["fallback"], "effective_template": it["effective_template"],
                       "note": it["note"], "gold_gap": it["gold_gap"], "slots": it["slots"],
                       "key_facts": [list(f) for f in it["facts"]] if it["facts"] is not None else None,
                       "a1": it["a1"], "rows": it["rows"]} for tid, it in gb.items.items()}
    with open(os.path.join(args.out, "gold_rows.json"), "w", encoding="utf-8") as f:
        json.dump(gold_json, f, ensure_ascii=False, indent=1, default=str)

    # ---- 2. the 40 questions (warm-up first, discarded)
    Session(res, logger=False).handle("Which circuit hosted the 2018 Spanish Grand Prix?")
    per_item = []
    prev_in_conv = {}
    cur_conv, session = None, None
    for t in tests:
        if t["conversation_id"] != cur_conv:
            cur_conv, session = t["conversation_id"], Session(res)
        try:
            turn = session.handle(t["question"])             # no `models` argument: no language model can be called
        except Exception as err:                             # noqa: BLE001
            print(f"  {t['id']}: pipeline raised {type(err).__name__}")
            from session.pipeline import Turn
            turn = Turn(t["question"], "exception", f"{type(err).__name__}")
        prev_t = prev_in_conv.get(cur_conv)
        prev_in_conv[cur_conv] = t
        per_item.append(score_item(t, prev_t, turn, gb, gaz))
    res.close()

    summary, errors = summarise(per_item, tests, spec, commit, dirty, started)

    # ---- outputs
    fields = ["id", "conversation_id", "question", "type", "expected_behavior", "gold_gap", "label_intent", "pred_intent",
              "intent_ok", "source", "turn_kind", "entities", "expected_entities", "entity_match", "entity_detail",
              "templates", "row_counts", "gold_template", "behaviour_ok", "behaviour_note", "scored_correctness",
              "correct", "score", "facts_found", "facts_total", "missing_facts", "facts_in_rows", "ms_total", "ms_graph",
              "ms_other", "stage", "answer"]
    with open(os.path.join(args.out, "per_item.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(per_item)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    save_confusion(per_item, os.path.join(args.out, "confusion_intent"))
    with open(os.path.join(args.out, "error_analysis.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "stage", "expected_behavior", "label_intent", "pred_intent", "turn_kind",
                                          "entity_match", "behaviour_ok", "correct", "gold_gap", "detail", "question"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(errors)
    print_report(summary, per_item, errors)


def score_item(t, prev_t, turn, gb, gaz):
    tid = t["id"]
    exp = parse_expected(t["expected_entities"])
    it = gb.items.get(tid)
    ents = turn.entities or {}
    r = {"id": tid, "conversation_id": t["conversation_id"], "question": t["question"], "type": t["type"],
         "expected_behavior": t["expected_behavior"], "label_intent": t["intent"], "pred_intent": turn.intent,
         "intent_ok": turn.intent == t["intent"], "source": turn.source, "turn_kind": turn.kind,
         "entities": json.dumps(ents, ensure_ascii=False), "expected_entities": t["expected_entities"],
         "answer": turn.answer}
    r["gold_gap"] = "yes" if (it and it["gold_gap"]) else "no"
    # entity match
    if tid in ENTITY_NA:
        r["entity_match"], r["entity_detail"] = "n/a", ""
    else:
        scope = exp
        if t["expected_behavior"] == "answer_using_previous_turn":
            scope = exp                                           # only the NEW slot (inherited ones: behaviour table)
        f, m, w = entity_check(scope, ents, gaz)
        r["entity_match"] = entity_verdict(f, m, w)
        r["entity_detail"] = f"found {f}; missing {m}; wrong {w}"
    # behaviour
    ok, note = check_behaviour(t, turn, prev_t, gaz)
    r["behaviour_ok"], r["behaviour_note"] = ok, note
    # retrieval trace
    tmpl = [x.template_id for x in turn.results]
    r["templates"] = ";".join(tmpl)
    r["row_counts"] = ";".join(str(len(x.rows)) for x in turn.results)
    r["gold_template"] = it["effective_template"] if it else ""
    # answer correctness of the direct reading (non-gap answerable items; q29 only on its answer branch)
    r.update({"scored_correctness": False, "correct": "", "score": "", "facts_found": "", "facts_total": "",
              "missing_facts": "", "facts_in_rows": ""})
    scored = bool(it and not it["gold_gap"] and (tid != "q29" or (turn.kind == "answer"
                                                                    and (ents.get("drivers") or []) == ["Michael Schumacher"])))
    if scored:
        facts = it["facts"]
        r["scored_correctness"] = True
        in_answer = facts_found(facts, turn.answer) if turn.kind == "answer" else [False] * len(facts)
        in_rows = facts_found(facts, rows_text(turn.results)) if turn.results else [False] * len(facts)
        r["facts_found"], r["facts_total"] = sum(in_answer), len(facts)
        r["score"] = round(sum(in_answer) / len(facts), 3) if facts else 0
        r["correct"] = bool(facts) and all(in_answer)
        r["missing_facts"] = "; ".join(f"{c}={v}" for (c, v), ok_ in zip(facts, in_answer) if not ok_)
        r["facts_in_rows"] = sum(in_rows)
    lat = turn.latency_ms or {}
    graph = round(sum((lat.get("retrieval") or {}).values()), 1)
    r["ms_total"], r["ms_graph"] = lat.get("total"), graph
    r["ms_other"] = round((lat.get("total") or 0) - graph, 1)
    r["_turn"] = turn
    r["_it"] = it
    r["stage"] = ""
    return r


def stage_of(r):
    """First failing stage (intent, entity, retrieval/plan, answer_text, behaviour/guard, gold_gap), or '' when nothing failed.
    gold_gap is the stage only when no other stage failed; the gold_gap column is kept on every row regardless."""
    it, turn, b = r["_it"], r["_turn"], r["expected_behavior"]
    if not r["intent_ok"]:
        return "intent", f"labeled {r['label_intent']}, predicted {r['pred_intent']}"
    if r["entity_match"] in ("partial", "miss"):
        return "entity", r["entity_detail"]
    answerish = b in ANSWER_BEHAVIOURS or (it is not None and b == "ask_which_driver_or_answer_for_michael" and turn.kind == "answer")
    if answerish and it is not None and turn.kind in ("answer", "empty"):
        why = []
        if turn.kind == "empty":
            why.append("the template ran but returned no rows")
        if it["effective_template"] not in [x.template_id for x in turn.results]:
            why.append(f"gold template {it['effective_template']} not among the templates run ({r['templates'] or 'none'})")
        if r["scored_correctness"] and r["facts_in_rows"] != r["facts_total"]:
            why.append(f"key facts missing from the retrieved rows: {r['missing_facts']}")
        if why:
            return "retrieval/plan", "; ".join(why)
        if r["scored_correctness"] and not r["correct"]:      # gold template ran, key facts are in the rows
            return "answer_text", f"facts are in the rows but missing from the answer text: {r['missing_facts']}"
    if not r["behaviour_ok"]:
        return "behaviour/guard", r["behaviour_note"]
    if r["gold_gap"] == "yes":
        return "gold_gap", "no template of the labeled intent returns the asked quantity (protocol 1.2)"
    return "", ""


def summarise(per_item, tests, spec, commit, dirty, started):
    n = len(per_item)
    errors = []
    for r in per_item:
        stage, detail = stage_of(r)
        r["stage"] = stage
        if stage:
            errors.append({"id": r["id"], "stage": stage, "expected_behavior": r["expected_behavior"],
                           "label_intent": r["label_intent"], "pred_intent": r["pred_intent"], "turn_kind": r["turn_kind"],
                           "entity_match": r["entity_match"], "behaviour_ok": r["behaviour_ok"], "correct": r["correct"],
                           "gold_gap": r["gold_gap"], "detail": detail, "question": r["question"]})
    for r in per_item:
        r.pop("_turn")
        r.pop("_it")
    intent_ok = sum(r["intent_ok"] for r in per_item)
    non_oos = [r for r in per_item if r["label_intent"] != "out_of_scope"]
    by_source = defaultdict(lambda: [0, 0])
    for r in per_item:
        by_source[r["source"] or "none"][1] += 1
        by_source[r["source"] or "none"][0] += r["intent_ok"]
    scored_e = [r for r in per_item if r["entity_match"] != "n/a"]
    ex = sum(r["entity_match"] == "exact" for r in scored_e)
    ep = sum(r["entity_match"] in ("exact", "partial") for r in scored_e)
    by_b = defaultdict(lambda: [0, 0])
    for r in per_item:
        by_b[r["expected_behavior"]][1] += 1
        by_b[r["expected_behavior"]][0] += bool(r["behaviour_ok"])
    corr = [r for r in per_item if r["scored_correctness"]]
    answerable = [r for r in per_item if r["expected_behavior"] in ANSWER_BEHAVIOURS]
    gaps = [r["id"] for r in answerable if r["gold_gap"] == "yes"]
    oos = [r for r in per_item if r["label_intent"] == "out_of_scope"]
    others = [r for r in per_item if r["label_intent"] != "out_of_scope"]
    tot = [r["ms_total"] for r in per_item if r["ms_total"] is not None]
    graph = [r["ms_graph"] for r in per_item if r["ms_graph"]]
    other = [r["ms_other"] for r in per_item if r["ms_other"] is not None]
    kinds = Counter(r["turn_kind"] for r in per_item)

    def lat(xs):
        return {"mean": round(statistics.mean(xs), 1), "median": round(statistics.median(xs), 1), "max": round(max(xs), 1),
                "n": len(xs)} if xs else None

    summary = {
        "commit": commit, "working_tree_dirty_at_start": dirty, "started": started, "mode": "no-llm (direct reading)",
        "intent": {"correct_all": f"{intent_ok}/{n}", "correct_non_oos": f"{sum(r['intent_ok'] for r in non_oos)}/{len(non_oos)}",
                   "by_source": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_source.items())}},
        "entity": {"scored_items": len(scored_e), "exact": f"{ex}/{len(scored_e)}", "exact_or_partial": f"{ep}/{len(scored_e)}",
                   "counts": dict(Counter(r["entity_match"] for r in per_item)),
                   "not_scored": sorted(i for i in ENTITY_NA)},
        "behaviour": {"overall": f"{sum(bool(r['behaviour_ok']) for r in per_item)}/{n}",
                      "by_expected_behavior": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_b.items())}},
        "answer_correctness_direct_reading": {
            "denominator": len(corr), "correct": sum(bool(r["correct"]) for r in corr),
            "mean_score": round(statistics.mean(r["score"] for r in corr), 3) if corr else None,
            "items": [r["id"] for r in corr],
            "note": "reference for the rows, not a model; the reading lists up to 10 rows, so list questions are lenient"},
        "template_coverage": {"answerable_items": len(answerable), "gold_gap_items": len(gaps), "gold_gap_ids": gaps},
        "oos": {"refusal_rate": f"{sum(bool(r['behaviour_ok']) for r in oos)}/{len(oos)}",
                "false_refusal_rate": f"{sum(r['turn_kind'] == 'refusal' for r in others)}/{len(others)}"},
        "latency_ms": {"total": lat(tot), "graph_templates": lat(graph), "understanding_and_other": lat(other)},
        "turn_kinds": dict(kinds), "graph_errors": kinds.get("error", 0) + kinds.get("exception", 0),
        "stages": dict(Counter(e["stage"] for e in errors)),
        "stage_rules": "first failing stage wins: intent > entity > retrieval/plan > answer_text > behaviour/guard > gold_gap",
        "not_run_in_this_step": ["faithfulness", "model latency", "tokens", "explanation fidelity", "qualitative sheet"],
    }
    return summary, errors


def print_report(s, per_item, errors):
    print("\n" + "=" * 100)
    print(f"RUN1 BASELINE, NO MODEL   commit {s['commit']}   dirty at start: {s['working_tree_dirty_at_start']}")
    print("=" * 100)
    rows = [("Intent accuracy (all)", s["intent"]["correct_all"]), ("Intent accuracy (35 non-OOS)", s["intent"]["correct_non_oos"]),
            ("Entity exact", s["entity"]["exact"]), ("Entity exact or partial", s["entity"]["exact_or_partial"]),
            ("Behaviour match (all)", s["behaviour"]["overall"]),
            ("Answer correct, direct reading (non-gap)",
             f"{s['answer_correctness_direct_reading']['correct']}/{s['answer_correctness_direct_reading']['denominator']}"
             f"  mean score {s['answer_correctness_direct_reading']['mean_score']}"),
            ("Gold gaps among answerable", f"{s['template_coverage']['gold_gap_items']}/{s['template_coverage']['answerable_items']}"),
            ("OOS refusal rate", s["oos"]["refusal_rate"]), ("False refusal rate", s["oos"]["false_refusal_rate"]),
            ("Graph errors in the run", str(s["graph_errors"]))]
    for k, v in rows:
        print(f"  {k:46s} {v}")
    print("\n  Intent by source:", s["intent"]["by_source"])
    print("  Behaviour by expected_behavior:")
    for k, v in s["behaviour"]["by_expected_behavior"].items():
        print(f"     {k:44s} {v}")
    lt = s["latency_ms"]
    print(f"\n  Latency per question (ms): total mean {lt['total']['mean']} median {lt['total']['median']} max {lt['total']['max']}; "
          f"graph templates mean {lt['graph_templates']['mean'] if lt['graph_templates'] else '-'}; "
          f"understanding+other mean {lt['understanding_and_other']['mean']}")
    print("\n  Failing items by stage (first failing stage wins):")
    for st in STAGES:
        items = [e for e in errors if e["stage"] == st]
        print(f"   [{st}] {len(items)}")
        for e in items:
            print(f"      {e['id']:4s} {e['detail'][:150]}")
    print("\n  Not run in this step: faithfulness, model latency and tokens, explanation fidelity, qualitative sheet.")


# ======================================================================================================== LLM mode (step 7c)
PROMPT_ARMS = [("zero-shot", False), ("few-shot", True)]          # both prompt version "v1"; same turn.results for all
RETRY_PASS_WAIT_S = 60
RULES_TEXT = (
    "Retrieval runs once per item; every model and both prompts (zero-shot v1, few-shot v1) receive the same turn.results. "
    "Models called only for answer-type turns with rows (llm.answer.answer). Cache on (logs/llm_cache.json); cached hits are "
    "excluded from latency and token statistics and counted per cell. A failed or cut-off call is an error: 0 on answer "
    "correctness, excluded from faithfulness, scored on the model text only (never on the direct-reading fallback). Failures are "
    "classified as provider failures (HTTP 429/503 after the client's own two retries) or model failures (empty answer, "
    "truncated at the token limit, context too long / HTTP 400, other). After the main pass the script waits 60 s and retries "
    "ONLY the provider failures, once, with the same prompt; nothing else is re-run. Per cell the summary reports provider "
    "failures in the first pass, provider failures after the retry pass, and model failures. The prompt is never shortened "
    "(allam-2-7b few-shot over its context counts as a model failure). Faithfulness is only flagged by the detector here; the "
    "reported pass rate is computed by --finalize-faithfulness from the hand-filled faithfulness_review.csv.")

GENERIC_WORDS = {w.lower() for w in (
    "I The A An It In On At Of For To And But Or If As By With From Formula Grand Prix World Championship Pit Stop Stops "
    "GP F1 Q1 Q2 Q3 Qualifying Constructor Constructors Driver Drivers Season Seasons Race Races Win Wins Points Podium "
    "Podiums Pole Knowledge Graph Scope Note According Based Result Results Position Positions Lap Laps Team Teams "
    "January February March April May June July August September October November December "
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday "
    # common sentence starters (amendment A3: the first word of a sentence is checked too)
    "He She They We You His Her Their Its This That These Those There Here Both Overall Yes No Not After Before During "
    "Since While When Where Who What Which Why How Also However Therefore Thus Then So Between Among Across Over Under "
    "Compared Without Within Total Only Each Every All Some Most Many Several Another Other Such First Second Third "
    "One Two Three Four Five Six Seven Eight Nine Ten Please Sorry Unfortunately Sure Certainly Here's Based").split()}


def failure_class(reason):
    """('provider' | 'model', short code). Only the exception class and an HTTP status are kept, never provider text."""
    reason = reason or ""
    m = re.search(r"HTTP (\d{3})", reason)
    if m:
        code = m.group(1)
        if code in ("429", "503"):
            return "provider", f"HTTP {code}"
        return "model", f"HTTP {code}" + (" (context too long or bad request)" if code == "400" else "")
    if "empty answer" in reason:
        return "model", "empty answer"
    if "truncated" in reason:
        return "model", "truncated at the token limit"
    return "model", "other (" + reason.split(":")[0].strip()[:40] + ")"


def _walk(v):
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from _walk(x)
    elif v is not None:
        yield v


def allowed_sets(turn, question):
    """Numbers and name tokens a faithful answer may use (protocol 2.6): everything in the returned rows (any template that
    ran), the question, the year parameters, the scope notes; plus the integers 1..len(rows) (checked by the caller)."""
    nums, words, maxrows = set(), set(), 0

    def add_text(s):
        nums.update(abs(n) for n in numbers_in(norm_text(s)))
        words.update(norm(w) for w in re.findall(r"[^\W_]+", str(s)))

    for res in turn.results:
        maxrows = max(maxrows, len(res.rows))
        for row in res.rows:
            for v in row.values():
                for x in _walk(v):
                    if isinstance(x, (int, float)) and not isinstance(x, bool):
                        nums.add(abs(float(x)))
                    else:
                        add_text(x)
        for k in ("year_from", "year_to"):
            if res.params.get(k) is not None:
                nums.add(float(res.params[k]))
        add_text(res.scope or "")
    add_text(question)
    return nums, words, maxrows


def faithfulness_flags(text, turn, question):
    """Heuristic detector (protocol 2.6 as amended by A3). Returns (flagged_numbers, flagged_names); every flagged answer is read by a human."""
    nums, words, maxrows = allowed_sets(turn, question)
    for s in sorted(FIXED_SENTENCES, key=len, reverse=True):           # amendment A2: the pipeline's fixed sentences
        text = text.replace(s, " ")
    plain = re.sub(r"[*_`#]", "", text)
    bad_nums = []
    for n in numbers_in(norm_text(plain)):
        if any(abs(abs(n) - x) < 1e-9 for x in nums) or (float(n).is_integer() and 1 <= n <= maxrows):
            continue
        if n not in bad_nums:
            bad_nums.append(n)
    bad_names = []
    for seg in re.split(r"\n+|(?<=[.!?:;])\s+", plain):
        seg = re.sub(r"^\s*(?:[-•–·]|\d+[.)])\s*", "", seg)
        toks = re.findall(r"[^\W_][\w'’\-]*", seg)
        for tok in toks:
            if not tok[0].isupper():                                    # amendment A3: the first word is checked too
                continue
            base = re.sub(r"['’]s$", "", tok)
            if re.fullmatch(r"[A-Z]{1,3}\d*", base):                    # P1, Q3, F1, GP, DNF
                continue
            parts = norm(base).split()
            if parts and all(p in words or p in GENERIC_WORDS for p in parts):
                continue
            if base not in bad_names:
                bad_names.append(base)
    return bad_nums, bad_names


def _lat(xs):
    xs = [x for x in xs if x is not None]
    return ({"n": len(xs), "mean": round(statistics.mean(xs), 1), "median": round(statistics.median(xs), 1),
             "max": round(max(xs), 1)} if xs else None)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 1) if xs else None


def _set_answer(rec, a):
    rec["a"] = a
    if a is None or a.error is None:
        rec["status"], rec["code"] = "ok", ""
    else:
        rec["status"], rec["code"] = failure_class(a.reason)


def run_llm(args):
    from llm.answer import answer as llm_answer
    from llm.clients import PROVIDERS, load_env_file, load_models
    commit = git("rev-parse", "HEAD")
    dirty = code_is_dirty()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    if dirty:
        sys.exit("STOP: the code is not committed (files outside eval/results differ). Commit it first so the run has a clean commit hash.")
    load_env_file()
    key_env = PROVIDERS["groq"]["key_env"]
    if not os.environ.get(key_env):
        sys.exit(f"STOP: {key_env} is missing (.env). Nothing was called.")
    models = [m["id"] for m in load_models()]
    out = os.path.join(args.out, "llm")

    tests, spec = read_csv(TEST_SET), read_csv(GOLD_SPEC)
    gaz = get_gazetteer()
    gb = GoldBuilder(gaz, spec, tests).build()
    checks = gb.check_plans()
    if gb.problems or [c for c in checks if not c[6]]:
        sys.exit("STOP: the gold build failed (A1/A2 check). Nothing was called.")
    try:
        from session.pipeline import Resources, Session, Turn
        res = Resources()
        res.graph.run("RETURN 1 AS ok", {})
    except Exception as err:                         # noqa: BLE001
        sys.exit(f"STOP: cannot start the pipeline or reach Neo4j ({type(err).__name__}). Nothing was called.")
    gb.run(res.retriever)
    if gb.problems:
        sys.exit("STOP: the gold build failed (queries). Nothing was called.")

    # ---- retrieval ONCE per item (no `models` argument: the session itself never calls a model)
    Session(res, logger=False).handle("Which circuit hosted the 2018 Spanish Grand Prix?")
    turns, prev_in_conv, cur_conv, session = [], {}, None, None
    for t in tests:
        if t["conversation_id"] != cur_conv:
            cur_conv, session = t["conversation_id"], Session(res)
        try:
            turn = session.handle(t["question"])
        except Exception as err:                     # noqa: BLE001
            turn = Turn(t["question"], "exception", f"{type(err).__name__}")
        prev_t = prev_in_conv.get(cur_conv)
        prev_in_conv[cur_conv] = t
        turns.append({"t": t, "turn": turn, "r": score_item(t, prev_t, turn, gb, gaz)})
    res.close()

    committed_path = os.path.join(args.out, "per_item.csv")
    mism = []
    if os.path.exists(committed_path):
        committed = {x["id"]: x for x in read_csv(committed_path)}
        for x in turns:
            c, r = committed.get(x["t"]["id"]), x["r"]
            if c and (c["templates"], c["row_counts"], c["turn_kind"]) != (r["templates"], r["row_counts"], r["turn_kind"]):
                mism.append(x["t"]["id"])
    call_turns = [x for x in turns if x["turn"].has_trace and any(rr.rows for rr in x["turn"].results)]
    print(f"Retrieval done: {len(call_turns)} turns have rows (committed no-LLM run: 21). "
          f"Differences from the committed per_item.csv (templates, row counts, kind): {mism or 'none'}")
    print(f"Planned model calls: {len(call_turns)} x {len(models)} models x {len(PROMPT_ARMS)} prompts = "
          f"{len(call_turns) * len(models) * len(PROMPT_ARMS)} (cache hits are not fresh calls)\n")

    # ---- main pass: item by item, rotating over the models (spreads each model's requests in time)
    recs = []
    for x in call_turns:
        for mid in models:
            for arm, fs in PROMPT_ARMS:
                rec = {"x": x, "id": x["t"]["id"], "model": mid, "prompt": arm, "retry_pass": False}
                _set_answer(rec, llm_answer(x["turn"], mid, few_shot=fs, version="v1"))
                rec["first_pass_status"], rec["first_pass_code"] = rec["status"], rec["code"]
                recs.append(rec)
                a = rec["a"]
                print(f"  {rec['id']:4s} {mid:14s} {arm:9s} {rec['status']:8s} {rec['code'] or ''}"
                      f"{' (cached)' if a.cached else ''} {a.latency_ms or ''}")
    # ---- retry pass: ONLY provider failures (HTTP 429/503), once, same prompt, after a 60 s wait
    prov = [r for r in recs if r["status"] == "provider"]
    if prov:
        print(f"\n{len(prov)} provider failures in the first pass: waiting {RETRY_PASS_WAIT_S} s, then retrying them once.")
        time.sleep(RETRY_PASS_WAIT_S)
        for rec in prov:
            fs = dict(PROMPT_ARMS)[rec["prompt"]]
            _set_answer(rec, llm_answer(rec["x"]["turn"], rec["model"], few_shot=fs, version="v1"))
            rec["retry_pass"] = True
            print(f"  retry {rec['id']:4s} {rec['model']:14s} {rec['prompt']:9s} {rec['status']} {rec['code'] or ''}")

    # ---- per-call scoring: correctness (same scorer as the no-LLM run) and faithfulness flags
    for rec in recs:
        r0, a, ok = rec["x"]["r"], rec["a"], rec["status"] == "ok"
        it = r0["_it"]
        rec.update({"scored_correctness": bool(r0["scored_correctness"]), "correct": "", "score": "", "facts_found": "",
                    "facts_total": "", "missing_facts": "", "flagged": False, "flagged_numbers": "", "flagged_names": ""})
        if r0["scored_correctness"]:
            facts = it["facts"]
            found = facts_found(facts, a.text) if ok else [False] * len(facts)
            rec.update({"facts_found": sum(found), "facts_total": len(facts),
                        "score": round(sum(found) / len(facts), 3) if facts else 0,
                        "correct": bool(facts) and all(found),
                        "missing_facts": "; ".join(f"{c}={v}" for (c, v), f in zip(facts, found) if not f)})
        if ok:
            bn, bw = faithfulness_flags(a.text, rec["x"]["turn"], rec["x"]["t"]["question"])
            rec.update({"flagged": bool(bn or bw), "flagged_numbers": ", ".join(f"{n:g}" for n in bn),
                        "flagged_names": ", ".join(bw)})

    # ---- outputs
    os.makedirs(out, exist_ok=True)
    call_fields = ["id", "model", "prompt", "status", "failure_code", "first_pass_status", "first_pass_code", "retry_pass",
                   "cached", "retries", "retry_wait_ms", "latency_ms", "input_tokens", "output_tokens", "scored_correctness",
                   "correct", "score", "facts_found", "facts_total", "missing_facts", "flagged", "flagged_numbers",
                   "flagged_names", "answer"]
    with open(os.path.join(out, "calls.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=call_fields, lineterminator="\n")
        w.writeheader()
        for rec in recs:
            a = rec["a"]
            w.writerow({**{k: rec.get(k, "") for k in call_fields}, "failure_code": rec["code"], "cached": a.cached,
                        "retries": a.retries, "retry_wait_ms": a.retry_wait_ms, "latency_ms": a.latency_ms,
                        "input_tokens": a.input_tokens, "output_tokens": a.output_tokens,
                        "answer": a.text if rec["status"] == "ok" else ""})
    flagged = [r for r in recs if r["flagged"]]
    reuse = {}
    if args.reuse_verdicts:
        for x in read_csv(args.reuse_verdicts):
            if x["verdict"].strip().upper() in ("TP", "FP") and x["reviewer"].strip():
                reuse[(x["model"], x["prompt"], x["id"], x["answer"], x["flagged_numbers"], x["flagged_names"])] = (
                    x["verdict"].strip().upper(), x["reviewer"].strip())
    n_reused = 0
    with open(os.path.join(out, "faithfulness_review.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "prompt", "id", "question", "flagged_numbers", "flagged_names", "answer", "verdict", "reviewer",
                    "verdict_source"])
        for r in flagged:
            hit = reuse.get((r["model"], r["prompt"], r["id"], r["a"].text, r["flagged_numbers"], r["flagged_names"]))
            n_reused += hit is not None
            w.writerow([r["model"], r["prompt"], r["id"], r["x"]["t"]["question"], r["flagged_numbers"], r["flagged_names"],
                        r["a"].text, hit[0] if hit else "", hit[1] if hit else "",
                        "reused from " + os.path.relpath(args.reuse_verdicts, ROOT).replace(os.sep, "/") if hit else "new"])
    err_rows = []
    for rec in recs:
        if rec["scored_correctness"] and rec["correct"] is not True and not stage_of(rec["x"]["r"])[0]:
            detail = (f"call failed ({rec['status']} failure: {rec['code']})" if rec["status"] != "ok"
                      else f"facts missing from the model's text: {rec['missing_facts']}")
            err_rows.append({"model": rec["model"], "prompt": rec["prompt"], "id": rec["id"], "stage": "answer_text",
                             "detail": detail, "question": rec["x"]["t"]["question"]})
    with open(os.path.join(out, "error_analysis_llm.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "prompt", "id", "stage", "detail", "question"], lineterminator="\n")
        w.writeheader()
        w.writerows(err_rows)

    cells, table = {}, []
    n_scored = sum(1 for x in call_turns if x["r"]["scored_correctness"])
    for mid in models:
        for arm, _ in PROMPT_ARMS:
            cell = [r for r in recs if r["model"] == mid and r["prompt"] == arm]
            ok = [r for r in cell if r["status"] == "ok"]
            fresh = [r for r in ok if not r["a"].cached]
            retried = [r for r in fresh if r["a"].retries > 0 or r["retry_pass"]]
            plain = [r for r in fresh if r not in retried]
            scored = [r for r in cell if r["scored_correctness"]]
            c = {"calls": len(cell), "ok": len(ok), "cached_hits": sum(r["a"].cached for r in cell),
                 "provider_failures_first_pass": sum(r["first_pass_status"] == "provider" for r in cell),
                 "provider_failures_after_retry_pass": sum(r["status"] == "provider" for r in cell),
                 "model_failures": dict(Counter(r["code"] for r in cell if r["status"] == "model")),
                 "correct": f"{sum(r['correct'] is True for r in scored)}/{len(scored)}",
                 "mean_score": round(statistics.mean(r["score"] for r in scored), 3) if scored else None,
                 "latency_ms_fresh_all": _lat([r["a"].latency_ms for r in fresh]),
                 "latency_ms_fresh_without_retried": _lat([r["a"].latency_ms for r in plain]),
                 "retried_calls": [{"id": r["id"], "retries": r["a"].retries, "retry_wait_ms": r["a"].retry_wait_ms,
                                    "retry_pass": r["retry_pass"]} for r in retried],
                 "mean_input_tokens_fresh": _mean([r["a"].input_tokens for r in fresh]),
                 "mean_output_tokens_fresh": _mean([r["a"].output_tokens for r in fresh]),
                 "answers_for_faithfulness": len(ok), "flagged_by_detector": sum(r["flagged"] for r in cell),
                 "faithfulness": "pending review"}
            cells[f"{mid} | {arm}"] = c
            table.append((mid, arm, c))
    summary = {"commit": commit, "working_tree_dirty_at_start": dirty, "started": started, "models": models,
               "prompts": [a for a, _ in PROMPT_ARMS], "turns_with_rows": len(call_turns),
               "scored_correctness_items": n_scored, "planned_calls": len(recs),
               "pipeline_differences_from_committed_no_llm_run": mism, "rules": RULES_TEXT,
               "flags_to_review": len(flagged), "answer_text_failures_listed": len(err_rows), "cells": cells}
    with open(os.path.join(out, "summary_llm.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print("\n" + "=" * 118)
    print(f"RUN1 WITH MODELS   commit {commit}   dirty at start: {dirty}   scored items per cell: {n_scored}")
    print("=" * 118)
    print(f"{'model':14s} {'prompt':9s} {'ok/calls':9s} {'prov1':>5s} {'provN':>5s} {'modelfail':>9s} {'cached':>6s} "
          f"{'correct':>8s} {'score':>6s} {'lat mean/med/max (fresh ms)':>30s} {'tok in/out':>11s} {'flags':>5s}")
    for mid, arm, c in table:
        L = c["latency_ms_fresh_all"]
        lat = f"{L['mean']}/{L['median']}/{L['max']} (n={L['n']})" if L else "-"
        print(f"{mid:14s} {arm:9s} {str(c['ok']) + '/' + str(c['calls']):9s} {c['provider_failures_first_pass']:5d} "
              f"{c['provider_failures_after_retry_pass']:5d} {sum(c['model_failures'].values()):9d} {c['cached_hits']:6d} "
              f"{c['correct']:>8s} {str(c['mean_score']):>6s} {lat:>30s} "
              f"{str(c['mean_input_tokens_fresh']) + '/' + str(c['mean_output_tokens_fresh']):>11s} {c['flagged_by_detector']:5d}")
    print(f"\nModel failures by cell: " + "; ".join(f"{k}: {v['model_failures']}" for k, v in cells.items() if v["model_failures"]))
    print(f"answer_text failures (model-dependent stage, rows where no earlier stage failed): {len(err_rows)}")
    print(f"Flags in faithfulness_review.csv: {len(flagged)}; verdict reused from the earlier review: {n_reused}; "
          f"NEW flags to review by hand: {len(flagged) - n_reused} (faithfulness is NOT computed until all are filled)")


def finalize_faithfulness(out_base):
    """No network. Reads the hand-filled faithfulness_review.csv and computes the pass rate per model x prompt."""
    d = os.path.join(out_base, "llm")
    calls = read_csv(os.path.join(d, "calls.csv"))
    review = read_csv(os.path.join(d, "faithfulness_review.csv"))
    unfilled = [r for r in review if r["verdict"].strip().upper() not in ("TP", "FP") or not r["reviewer"].strip()]
    if unfilled:
        sys.exit(f"STOP: {len(unfilled)} of {len(review)} flagged answers have no verdict (TP/FP) or no reviewer. "
                 "Faithfulness is not computed until the file is complete.")
    verdict = {(r["model"], r["prompt"], r["id"]): r["verdict"].strip().upper() for r in review}
    cells, rows = {}, []
    for c in calls:
        if c["status"] != "ok":
            continue
        k = (c["model"], c["prompt"])
        cell = cells.setdefault(k, {"answers": 0, "flagged": 0, "true_positive": 0, "overturned_false_positive": 0})
        cell["answers"] += 1
        if c["flagged"] == "True":
            cell["flagged"] += 1
            v = verdict.get((c["model"], c["prompt"], c["id"]))
            if v == "TP":
                cell["true_positive"] += 1
                rows.append({"model": c["model"], "prompt": c["prompt"], "id": c["id"], "stage": "hallucination",
                             "detail": f"numbers {c['flagged_numbers']}; names {c['flagged_names']}"})
            else:
                cell["overturned_false_positive"] += 1
    final = {}
    print(f"{'model':14s} {'prompt':9s} {'answers':>7s} {'flagged':>7s} {'TP':>4s} {'FP':>4s} {'faithful':>16s}")
    for (m, p), c in sorted(cells.items()):
        c["pass_rate"] = round((c["answers"] - c["true_positive"]) / c["answers"], 3) if c["answers"] else None
        final[f"{m} | {p}"] = c
        print(f"{m:14s} {p:9s} {c['answers']:7d} {c['flagged']:7d} {c['true_positive']:4d} {c['overturned_false_positive']:4d} "
              f"{c['answers'] - c['true_positive']}/{c['answers']} = {100 * c['pass_rate']:.1f}%")
    with open(os.path.join(d, "faithfulness_final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=1)
    with open(os.path.join(d, "error_analysis_hallucination.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "prompt", "id", "stage", "detail"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
