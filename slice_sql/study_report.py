"""Build a local, self-contained study report with expandable SQL comparisons."""

import argparse
from pathlib import Path

from .report import h, load
from .study import RUNS, collect, summarize

STYLE = """
:root {color-scheme:light; --ink:#153638; --muted:#50686a; --green:#00664f; --rule:#d7e0dc}
*{box-sizing:border-box}body{margin:0;background:#f8f9f6;color:var(--ink);
font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#103638;color:white;padding:38px 0}
main,article{margin:auto;width:min(1090px,92%)}
nav,small,caption{font:600 13px/1.6 Consolas,monospace;letter-spacing:.04em}
nav{color:#a5e1c7}a{color:inherit;text-underline-offset:4px}
h1{font-size:clamp(25px,4vw,40px);line-height:1.2;margin:24px 0}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
strong{font-size:clamp(22px,3vw,37px);color:#aff1ce;display:block;line-height:1.35}
section{padding:24px 0;border-bottom:1px solid var(--rule)}
h2,h3{margin:0 0 12px}h2{font-size:23px}h3{font-size:17px}
p{margin:10px 0;color:var(--muted)}.note{font-size:14px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{text-align:right;padding:9px 12px;border-bottom:1px solid var(--rule)}
th:first-child,td:first-child{text-align:left}th{font-size:14px;color:var(--muted)}
.final{background:#e5f2e9;font-weight:600}meter{width:66px;vertical-align:middle;margin-right:12px}
summary{cursor:pointer;color:var(--green);font-weight:600;padding:11px 0}
details{border-top:1px solid var(--rule)}details details{margin:0 0 6px 13px}
details details summary{color:var(--ink);font-weight:500;overflow-wrap:anywhere}
.fail{color:#973e2e}.queries{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
pre{font:14px/1.55 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;
margin:6px 0 17px;background:#e9eeeb;border-radius:5px;padding:14px}
footer{padding:24px 0 42px;color:var(--muted);font-size:14px}
@media(max-width:820px){.grid,.queries{grid-template-columns:1fr}.grid{gap:12px}
strong{display:inline-block;margin-right:14px}header{padding:25px 0}th,td{padding:8px}}
"""


def _table(stats):
    size = stats["total"]
    rows = []
    for p in RUNS:
        r = stats["profiles"][p]
        ex = r["upstream_ex"]
        tokens = "—" if r["mean_tokens"] is None else f"{r['mean_tokens']:,.0f}"
        css = "final" if p == "full" else ""
        rows.append(f"""<tr class="{css}"><td>{p.upper()}</td><td>{round(ex * size)} / {size}</td>
        <td><meter value="{ex}" min="0" max="1"></meter>{ex:.2%}</td>
        <td>{r["local_ex"]:.1%}</td><td>{r["valid_rate"]:.1%}</td>
        <td>{tokens}</td><td>{r["mean_seconds"]:.2f} s</td></tr>""")
    return f"""<div class="scroll"><table><thead><tr><th>方案</th><th>上游答对</th><th>上游单库 EX</th>
    <th>本地 EX（{stats["scored"]} 题）</th><th>可执行率</th><th>Token / 题</th><th>在线延迟 / 题</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>"""


def _effect(stats, baseline):
    e = stats[f"upstream_full_vs_{baseline}"]
    low, high = [100 * x for x in e["ci95"]]
    return f"""<p>相对 {baseline.upper()}，完整流程新增答对 {e["gains"]} 题，另有 {e["losses"]} 题由对变错。
    上游单库 EX 相差 {100 * e["difference"]:+.2f} 个百分点，95% 配对置信区间为 [{low:.2f}, {high:.2f}]，
    McNemar 双侧精确检验 p = {e["pvalue"]:.3g}。</p>"""


def _results(stats):
    return _table(stats) + _effect(stats, "b0") + _effect(stats, "b1")


def _ves(folder):
    paths = [folder / p / "upstream.json" for p in RUNS]
    if not all(path.is_file() for path in paths):
        return ""
    runs = [load(path) for path in paths]
    if any(r.get("ves_percent") is None for r in runs):
        return ""
    settings = {(r.get("iterations"), r.get("workers", 1), r.get("ves_clock")) for r in runs}
    if len(settings) != 1:
        return "<p>三组计时设置不同，未并列展示 BIRD VES。</p>"
    iterations, workers, _ = settings.pop()
    scores = "，".join(
        f"{p.upper()} {r['ves_percent']:.2f}" for p, r in zip(RUNS, runs, strict=True)
    )
    return f"""<p>BIRD 效率分 VES（百分制）为 {scores}。
    使用 {int(workers)} 个 CPU 进程，对答对的 SQL 重复计时 {int(iterations)} 轮。分数受硬件和负载影响。</p>"""


def _replay(groups):
    names = ["no_c", "repair_only", "vote_only", "full", "any_final"]
    rows = []
    for name, stats in groups:
        cells = "".join(f"<td>{stats['replay'][p]:.1%}</td>" for p in names)
        rows.append(
            f"<tr><td>{name} · {stats['scored']} 题</td>{cells}<td>{stats['missed_final']}</td></tr>"
        )
    return f"""<section><h2>执行反馈改变了哪些答案</h2>
    <p>在本地可评分的题目上，固定同一批候选 SQL，分别检查首条初稿、修复首条、初稿投票和修复后投票。</p>
    <div class="scroll"><table><thead><tr><th>样本</th><th>初始首条</th><th>仅修复</th>
    <th>仅投票</th><th>完整流程</th><th>候选含正确答案</th><th>有正确答案却未选中</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
    <p class="note">最后两列依据标准答案检查修复后的候选集合，仅用于离线诊断。回放复用原生成结果，没有重新采样。</p></section>"""


def _case(folder, row):
    i = row["index"]
    sql = []
    identity = None
    for p in RUNS:
        trace = load(folder / p / "traces" / f"{i:06}.json")
        key = trace["db"], trace["question"]
        if trace["index"] != i or trace["correct"] != row[p] or identity not in (None, key):
            raise ValueError("Mismatched case in report")
        identity = key
        ok = row[p + "_upstream"]
        label = "答对" if ok else "答错"
        css = "" if ok else "fail"
        sql.append(f"""<div><small class="{css}">{p.upper()} · {label} · {h(trace["status"])}</small>
            <pre>{h(trace["sql"])}</pre></div>""")
    return f"""<details><summary><small>{row["dataset"].upper()} #{i} · {h(trace["db"])}</small>
    &nbsp;{h(trace["question"])}</summary><div class="queries">{"".join(sql)}</div></details>"""


def render(folders):
    items = collect(folders)
    pooled = summarize(items)
    roots = {load(path / "full" / "manifest.json")["dataset"]: path for path in folders}
    if len(roots) != len(folders):
        raise ValueError("Use one matrix per dataset")
    models = sorted({load(path / "full" / "manifest.json")["model"] for path in folders})
    groups = [(ds.upper(), summarize([r for r in items if r["dataset"] == ds])) for ds in roots]
    sections = "".join(
        f"<section><h2>{ds} · {s['total']} 题</h2>{_results(s)}"
        f"{_ves(roots['bird']) if ds == 'BIRD' else ''}</section>"
        for ds, s in groups
    )
    changes = []
    for before, after, label in [
        (True, False, "由对变错"),
        (False, True, "新增答对"),
        (False, False, "两组都错"),
        (True, True, "两组都对"),
    ]:
        cases = [
            _case(roots[r["dataset"]], r)
            for r in items
            if bool(r["b1_upstream"]) == before and bool(r["full_upstream"]) == after
        ]
        changes.append(
            f"<details><summary>{label} · {len(cases)} 题</summary>{''.join(cases)}</details>"
        )
    stats = pooled["profiles"]
    delta = pooled["upstream_full_vs_b1"]["difference"] * 100
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>SLICE-SQL · 配对实验</title><style>{STYLE}</style>
    <header><article><nav>SLICE-SQL &nbsp; / &nbsp; {" + ".join(roots).upper()} &nbsp; / &nbsp;
    {h(" + ".join(models))} &nbsp; / &nbsp; <a href="#cases">查看逐题对比 ↓</a></nav>
    <h1>加入检索、修复和投票后，答对了多少题？</h1>
    <div class="grid"><div><strong>{pooled["total"]:,}</strong>上游评分题数</div>
    <div><strong>{stats["full"]["upstream_ex"]:.2%}</strong>完整流程上游单库 EX</div>
    <div><strong>{delta:+.2f}</strong>相对 B1 的百分点变化</div></div></article></header>
    <main><section><h2>按题合并</h2><p>B0 直接生成 SQL。B1 增加训练示例。Full 再加入结构和值检索、执行修复与投票。</p>
    {_results(pooled)}
    <p class="note">上游单库 EX 按本次全部题目统计，表示预测与标准 SQL 在原始数据库上执行结果一致的比例。
    本地 EX 仅含三组都可评分的 {pooled["scored"]:,} 题。超出本地限制的预测按无效 SQL 导出。
    并发时各题耗时会重叠，表内为单题延迟。Token 包含所有模型调用的输入和输出。</p></section>
    {sections}{_replay([*groups, ("合并", pooled)])}
    <section id="cases"><h2>三组逐题对比</h2><p>按 B1 到 Full 的上游单库评分变化分组。
    点开问题可并排查看 B0、B1 和 Full 的最终 SQL。题号从 0 开始。</p>
    {"".join(changes)}</section>
    <footer>SLICE-SQL · 离线报告含验证题和模型生成的 SQL，仅供本地复盘。</footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    page = render(args.folders)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf8")
    print(args.output.resolve())
