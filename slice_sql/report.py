"""Create a portable, offline HTML view from real CLI traces and run summaries."""

import argparse
import json
from html import escape
from pathlib import Path


def h(value):
    return escape(str(value))


def quantity(n, unit):
    return f"{int(n)} {unit}" + ("" if int(n) == 1 else "s")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def evaluation_trace(run, index, questions, root):
    from .evaluation import VALID, equal
    from .execution import execute
    from .replay import saved_cases

    meta = load(run / "manifest.json")
    case, trace = next(saved_cases(run, questions, root, meta, index))
    cfg = meta["config"]

    def check(sql):
        return execute(case.task.db, sql, cfg["timeout"], cfg["limit"])

    gold = check(case.gold)
    if gold.status != trace["gold_status"]:
        raise ValueError("Gold execution mismatch")
    for candidate in trace["candidates"]:
        for step in candidate["history"]:
            out = check(step["sql"])
            if (out.status, len(out.rows)) != (step["status"], step["rows"]):
                raise ValueError("Saved SQL execution mismatch")
            match = None
            if gold.status in VALID:
                match = out.status in VALID and equal(
                    out.rows, gold.rows, gold.ordered, meta["dataset"]
                )
            if match is not None and out.status in VALID:
                step["verdict"] = "Local match" if match else "Different result"
            if trace["winner"] == candidate["index"] and step["sql"] == trace["sql"]:
                if match != trace["correct"] or out.status != trace["status"]:
                    raise ValueError("Saved result mismatch")
                trace["rows"] = out.rows
    if "rows" not in trace:
        raise ValueError("Missing selected query")
    trace.update(model=meta["model"], dataset=meta["dataset"])
    return trace


def comparison(runs):
    if not runs:
        return ""
    rows = []
    for run in runs:
        meta = load(run / "manifest.json")
        metrics = load(run / "metrics.json")
        ex = metrics["local_ex"]
        rate = "N/A" if ex is None else f"{ex:.1%}"
        scored = metrics["total"] - metrics["unscored"]
        correct = f"{round(ex * scored)} of {scored}" if ex is not None else "N/A"
        tokens = metrics["mean_tokens"]
        count = "N/A" if tokens is None else f"{tokens:,.0f}"
        profile = meta["profile"] + (" + embeddings" if meta["embedding"] else "")
        rows.append(f"""<tr><td>{h(meta["dataset"].upper())}</td><td>{h(profile)}</td>
        <td>{h(meta["model"])}</td><td>{correct}</td>
        <td><meter min="0" max="1" value="{float(ex or 0)}"></meter> {rate}</td>
        <td>{count}</td><td>{float(metrics["mean_seconds"]):.1f}s</td></tr>""")
    return f"""<section><h2>Execution checks on saved runs</h2>
    <p>Local EX compares results on the supplied databases. Small samples only test the pipeline.
    Tokens and online time are averages per question.</p>
    <div class="scroll"><table><thead><tr><th>Dataset</th><th>Profile</th><th>Model</th><th>Correct of scored</th>
    <th>Local EX</th><th>Tokens</th><th>Time</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>"""


def render(trace, runs=()):
    columns = "".join(
        f"<p><b>{h(t)}</b> &nbsp; {h(', '.join(cols))}</p>" for t, cols in trace["schema"].items()
    )
    joins = "".join(f"<code>{h(a)}.{h(b)} = {h(c)}.{h(d)}</code>" for a, b, c, d in trace["joins"])
    values = "".join(
        f"""<tr><td>{h(m["key"])}</td><td>{h(m["table"])}.{h(m["column"])}</td><td><b>{h(m["value"])}</b></td></tr>"""
        for m in trace["matches"]
    )
    candidates = []
    for item in trace["candidates"]:
        history = item["history"]
        steps = ""
        for i, step in enumerate(history):
            title = f"Repair {i}" if i else "Initial query"
            verdict = " · " + h(step["verdict"]) if "verdict" in step else ""
            steps += f"""<b>{title} · {h(step["status"])}{verdict}</b>
            <pre>{h(step["sql"])}</pre><p class="error">{h(step["error"])}</p>"""
        label = "Selected" if trace["winner"] == item["index"] else "Candidate"
        candidates.append(f"""<details><summary>{label} #{int(item["index"]) + 1}
            <span>{quantity(len(history) - 1, "repair")} &nbsp; / &nbsp; {quantity(item["votes"], "vote")}</span></summary>{steps}</details>""")
    generated = sum(c["stage"] == "generate" for c in trace["calls"])
    result = json.dumps(trace["rows"][:10], ensure_ascii=False)
    if len(trace["rows"]) == 1 and len(trace["rows"][0]) == 1:
        result = str(trace["rows"][0][0])
    tag = "SAVED QUERY"
    if "dataset" in trace and "index" in trace:
        tag = f"{h(trace['dataset'].upper())} · #{int(trace['index'])} · {h(trace['db'])}"
    evidence = f"<p>{h(trace['evidence'])}</p>" if trace.get("evidence") else ""
    if not values:
        values = '<tr><td colspan="3">No matched values</td></tr>'
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>SLICE-SQL · Query replay</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f5f7f6;color:#122f34;font:16px/1.5 'Segoe UI',sans-serif}}
    header{{background:#103239;color:#fff;padding:32px 0 48px}}main,article{{width:min(1100px,91%);margin:auto}}
    nav,summary span,small{{font:600 13px/1.6 'Consolas',monospace;letter-spacing:.04em}}
    nav{{color:#9de6cb}}nav span,summary span{{float:right}}
    h1{{font-size:clamp(28px,3.3vw,44px);line-height:1.16;letter-spacing:-.03em;max-width:900px;margin:36px 0 18px}}
    h2{{font-size:23px;margin:0 0 14px;letter-spacing:-.02em}}section{{border-bottom:1px solid #cad6d4;padding:28px 0}}
    .split{{display:grid;grid-template-columns:1fr 1fr;gap:4%}}p{{margin:8px 0;color:#465f65;overflow-wrap:anywhere}}
    b,summary{{color:#00634f}}strong{{font-size:26px;color:#a9f4d7;overflow-wrap:anywhere}}
    pre,code{{display:block;white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.55 Consolas,monospace}}
    pre{{background:#e3eeeb;padding:18px;border-radius:6px}}code{{font-size:14px;margin-top:8px}}
    .scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;border-bottom:1px solid #d4deda;padding:9px 10px 9px 0;white-space:nowrap}}
    th{{font-size:13px;color:#4d6366}}summary{{padding:13px 0;cursor:pointer;font-weight:600}}details{{border-top:1px solid #d4deda}}
    summary span,small{{color:#4f696c}}.error{{color:#984025}}footer{{padding:24px 0 50px}}meter{{width:74px;vertical-align:middle}}
    @media(max-width:760px){{.split{{display:block}}nav span,summary span{{display:block;float:none}}}}
    header p{{color:#d9ebe8}}strong{{word-break:break-word}}
    </style><header><article><nav>SLICE-SQL &nbsp; / &nbsp; {tag} <span>{h(trace["model"])}</span></nav>
    <h1>{h(trace["question"])}</h1><strong>{h(result)}</strong> &nbsp; {h(trace["status"])} &nbsp; · &nbsp; {quantity(len(trace["rows"]), "row")}, up to 10 shown
    {evidence}</article></header><main><div class="split">
    <section><h2>A. Selected schema</h2>{columns}{joins}</section>
    <section><h2>B. Matched values</h2><div class="scroll"><table><tr><th>Question</th><th>Column</th><th>Value</th></tr>
    {values}</table></div></section></div>
    <section><h2>C. Execution and voting</h2>
    <p>{generated} generated queries, {len(candidates)} unique candidates. Expand each candidate to inspect its execution history.</p>
    <pre>{h(trace["sql"])}</pre>{"".join(candidates)}</section>
    {comparison(runs)}<footer><small>Saved query &nbsp; / &nbsp; {len(trace["calls"])} model calls &nbsp; / &nbsp; {float(trace["timing"]["online"]):.2f}s online</small></footer></main></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument(
        "--index", type=int, help="Zero-based dataset index when trace is a run directory"
    )
    p.add_argument("--questions", type=Path)
    p.add_argument("--db-root", type=Path)
    p.add_argument("--runs", nargs="*", type=Path, default=[])
    p.add_argument("--output", type=Path, default=Path("results/demo.html"))
    args = p.parse_args()
    if args.trace.is_dir():
        if args.index is None or not args.questions or not args.db_root:
            p.error("A run directory requires --index, --questions and --db-root")
        trace = evaluation_trace(args.trace, args.index, args.questions, args.db_root)
    else:
        trace = load(args.trace)
    html = render(trace, args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf8")
    print(args.output.resolve())
