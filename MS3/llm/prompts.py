"""Prompts for the grounded answer (persona / context / task) and the direct-reading fallback."""
import json

PERSONA = ("You are Gridlytics, the statistics analyst of a Formula 1 fan assistant. You turn rows retrieved from a "
           "Formula 1 knowledge graph (World Championship races 1950-2024) into short, friendly, exact answers. "
           "You are careful: you never add a fact that is not in the rows you are given.")

TASK_V1 = """Task:
- Answer the user's question using ONLY the retrieved results in the context. Do not use your own knowledge.
- Quote every number exactly as it appears in the results.
- Do not add any count, name, date or ranking that is not in the results.
- If the results do not contain what the question asks, say that the knowledge graph data you were given does not answer it.
- State the scope of the figures in one short sentence (what the data covers and excludes), using the scope notes.
- Be conversational but precise: 1-4 sentences, no headings, no tables."""

# Version 2 (the before-and-after improvement): stricter wording on the failure seen in the first run.
TASK_V2 = TASK_V1 + """
- Copy numbers digit for digit: never round, convert or re-compute them (no percentages unless a percentage is in the results; a value like 0.931 stays 0.931).
- Mention only drivers, teams and races that appear in the results. If the results are a top-N list, do not claim anything about places outside that list.
- Never use words such as 'champion' or 'title' unless the results say so; summed points are not the official championship.
- If a row has a value of 0, say 0; do not say 'no data'."""

FEW_SHOT = [
    {
        "question": "How many podiums did Leclerc get in 2022?",
        "intent": "driver_performance",
        "entities": {"drivers": ["Charles Leclerc"], "seasons": "2022"},
        "results": [{"template": "driver_stats",
                     "scope": "Counts come from race results only (no sprint races). A podium is position 1-3.",
                     "rows": [{"driver": "Charles Leclerc", "races": 22, "points": 291.0, "wins": 3, "podiums": 11,
                               "starts_from_pole": 9, "avg_finish_position": 5.5, "best_finish": 1,
                               "first_season": 2022, "last_season": 2022, "circuit": "all circuits"}]}],
        "answer": "Charles Leclerc finished on the podium 11 times in 2022, including 3 wins, from 22 races. "
                  "These counts come from Grand Prix results only, so sprint races are not included.",
    },
    {
        "question": "Who won the 2019 German Grand Prix?",
        "intent": "race_result",
        "entities": {"grand_prix": "German Grand Prix", "seasons": "2019"},
        "results": [{"template": "race_result",
                     "scope": "Race-result data only. grid 0 means a pit-lane start.",
                     "rows": [{"season": 2019, "race": "German Grand Prix", "finish_order": 1, "position": "1",
                               "driver": "Max Verstappen", "constructor": "Red Bull", "grid": 2, "points": 26.0, "status": "Finished"},
                              {"season": 2019, "race": "German Grand Prix", "finish_order": 2, "position": "2",
                               "driver": "Sebastian Vettel", "constructor": "Ferrari", "grid": 20, "points": 18.0, "status": "Finished"},
                              {"season": 2019, "race": "German Grand Prix", "finish_order": 3, "position": "3",
                               "driver": "Daniil Kvyat", "constructor": "Toro Rosso", "grid": 14, "points": 15.0, "status": "Finished"}]}],
        "answer": "Max Verstappen won the 2019 German Grand Prix for Red Bull, starting from grid slot 2. "
                  "Sebastian Vettel (Ferrari) was second from grid slot 20 and Daniil Kvyat (Toro Rosso) third. "
                  "This is the race classification from the results data.",
    },
    {
        "question": "How reliable was Haas in 2030?",
        "intent": "constructor_performance",
        "entities": {"constructor": "Haas F1 Team", "seasons": "2030"},
        "results": [{"template": "constructor_stats", "scope": "Reliability = share of entries classified.", "rows": []}],
        "answer": "The knowledge graph has no Haas results for 2030, so I can't answer that. The data covers 1950-2024.",
    },
]


def context_block(question, intent, entities, results):
    payload = [{"template": r["template"], "scope": r.get("scope", ""), "note": r.get("note", ""), "rows": r["rows"]}
               for r in results]
    return (f"User question: {question}\n"
            f"Detected intent: {intent}\n"
            f"Extracted entities: {json.dumps(entities, ensure_ascii=False)}\n"
            f"Retrieved results (from the knowledge graph):\n{json.dumps(payload, ensure_ascii=False, default=str)}")


def build_messages(question, intent, entities, results, few_shot=False, version="v1"):
    task = TASK_V2 if version == "v2" else TASK_V1
    system = PERSONA + "\n\n" + task
    msgs = [{"role": "system", "content": system}]
    if few_shot:
        for ex in FEW_SHOT:
            msgs.append({"role": "user", "content": "Context:\n" + context_block(ex["question"], ex["intent"], ex["entities"], ex["results"])})
            msgs.append({"role": "assistant", "content": ex["answer"]})
    msgs.append({"role": "user", "content": "Context:\n" + context_block(question, intent, entities, results)
                 + "\n\nWrite the answer now, following the task rules."})
    return msgs


def results_for_prompt(retrieval_results):
    return [{"template": r.template_id, "scope": r.scope, "note": r.note, "rows": r.rows} for r in retrieval_results]


def _fmt(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return "–" if v is None else str(v)


def direct_reading(retrieval_results, max_rows=10):
    """The answer shown when a model call fails or no key is set: the retrieved facts, read out directly."""
    parts = []
    for r in retrieval_results:
        if not r.rows:
            continue
        lines = [f"From the knowledge graph ({r.description[0].lower() + r.description[1:]})"]
        for row in r.rows[:max_rows]:
            lines.append("• " + "; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in row.items()))
        if r.scope:
            lines.append(f"Scope: {r.scope}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts) if parts else "The knowledge graph has no data for that question."
