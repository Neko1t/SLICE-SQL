# 复现 100 题配对实验

本实验在同一批验证题上比较三种方案。B0 使用全库结构直接生成一条 SQL。B1 在全库结构上加入训练例检索。Full 使用结构检索、值检索、训练例检索、多候选执行、修复与投票。三组均使用同一个本地模型，无外部推理请求。

## 抽样与环境

- 在 [README](../README.md) 所列数据布局上使用 Python 3.11。对两个 dev 文件分别初始化 `random.Random(42)`，按文件顺序无放回抽取 50 个下标，再按升序运行。题号均为从 0 开始的行索引。Spider 覆盖 16 个数据库，BIRD 覆盖 11 个。BIRD 包含 34 道 simple、11 道 moderate、5 道 challenging。
- 排查训练题重复时，按大小写折叠并将连续空白压为单个空格。两套抽样均与对应训练集的数据库 ID 不相交。Spider #191 与另一数据库中的训练问题文字相同。原抽样完整保留。此前调试用的 Spider 前 6 题和 BIRD 前 3 题均未抽中。
- Qwen2.5-Coder-7B-Instruct Q4_K_M，llama.cpp Vulkan b13263，单槽位，上下文 8,192，最长输出 512。RTX 4060 Laptop 8 GB。BGE-large-en-v1.5 在 CPU 编码。提示保留 BIRD evidence 和字段描述。示例来自对应训练集，Spider 取 5 个，BIRD 取 3 个。
- 生成种子从 42 开始。Full 每题生成 5 次，首条贪心，其余温度 0.7 并轮换示例、递增种子。SQL 经解析规范化后去重，每条最多修复两轮。启用执行结果投票，未请求 logprobs。详情见 [pipeline.py](../slice_sql/pipeline.py) 和 [feedback.py](../slice_sql/feedback.py)。
- 原始推理基于提交 `51f5f47` 的流程。后续提交增加了重评分、报告和 BIRD 计时修复。抽样前后未调整推理参数。GPU 解码、缓存、系统负载和软件版本变化均可能影响复测结果。

## 复现命令

先按 README 准备权重、数据库、训练集和包含可选依赖的虚拟环境。以下 PowerShell 命令从项目根目录执行。若已跑完三组推理，可以跳至第二段，复用已有的 `results/pilot100` 目录。复用时需保留数据路径和文件时间戳。

```powershell
$py = ".venv/Scripts/python.exe"
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "6"
$env:PYTHONUTF8 = "1"

& $py local_demo.py matrix --dataset spider --questions data/spider/dev.json --db-root data/spider/database --train data/spider/train.json --embedding .local/bge-large-en-v1.5 --profiles b1 b0 full --sample-seed 42 --take 50 --output results/pilot100/spider
& $py local_demo.py matrix --dataset bird --questions data/bird/dev.json --db-root data/bird/dev_databases --tables data/bird/dev_tables.json --train data/bird/train.json --embedding .local/bge-large-en-v1.5 --profiles b1 b0 full --sample-seed 42 --take 50 --output results/pilot100/bird
```

在本地重算上游评分与候选回放。首次使用 `--fetch` 获取锁定 SHA256 的评分脚本。脚本已缓存时可以省略此选项。

```powershell
$py = ".venv/Scripts/python.exe"
foreach ($d in "spider", "bird") {
    $root = if ($d -eq "bird") { "data/bird/dev_databases" } else { "data/spider/database" }
    foreach ($p in "b1", "b0", "full") {
        & $py -m slice_sql.official "results/pilot100/$d/$p" --db-root $root --iterations 100 --fetch
        if ($LASTEXITCODE) { throw "Scoring failed for $d/$p" }
    }
    & $py -m slice_sql.replay "results/pilot100/$d/full" --questions "data/$d/dev.json" --db-root $root
    if ($LASTEXITCODE) { throw "Replay failed for $d" }
}
& $py -m slice_sql.study results/pilot100/spider results/pilot100/bird --output results/pilot100
& $py -m slice_sql.study_report results/pilot100/spider results/pilot100/bird --output results/pilot100/report.html
& $py -m slice_sql.report results/pilot100/spider/full --index 13 --questions data/spider/dev.json --db-root data/spider/database --output results/pilot100/spider-13.html
& $py -m slice_sql.report results/pilot100/bird/full --index 1330 --questions data/bird/dev.json --db-root data/bird/dev_databases --output results/pilot100/bird-1330.html
```

- `study.json` 包含按数据集与合并统计，`scores.csv` 只导出题号、评分、耗时和用量。HTML 含问题和生成的 SQL，请留在本地。
- `replay.json` 复用 Full 的模型输出，按同一题的首条初稿、首条修复结果、初始候选投票、最终投票分别计分。首条与投票之间还改变了参与的候选数量。回放只评价固定候选上的选择效果，不能替代独立重跑各消融组的延迟或费用测量。
- 评测阶段才使用标准答案。每条查询限制 30 秒和 10,000 行。超限或无效预测导出为必定失败的占位查询。Spider 在原库上调用上游比较函数，没有额外蒸馏库。BIRD 另对匹配结果按上游公式重复计时 100 轮。本机封装将计时源改用高精度的单调时钟，记录在 `upstream.json` 中。

## 课堂演示

推荐从 `bird-1330.html` 开始。所问的学院名称保存在专业表的一个字段中，模型最初却多次生成并不存在的表或字段。展开候选 3 可以看到两次结构错误，第二次修复才获得匹配结果。五条初稿都执行失败，修复后五个结果一致。这是本次 100 题中，相比只投票，加入修复后独有的一道新增答对题。

打开本地 `spider-13.html`。这一题要找年龄高于平均值的歌手所唱的歌曲。先指出 5 次生成去重后留下 3 条不同的 SQL，再展开候选 3 和候选 5。两条都引用了不存在的字段，首次执行状态为 SCHEMA。

修复后两条都返回了 3 行，但候选 3 仍包含多余的连接，结果与标准答案不同。候选 5 和首条 SQL 的结果相同，组成两票的获胜组。这个例子可以解释为什么要分别统计可执行率和执行准确率。首条本来就正确，所以这一题不计作修复新增答对。

## 本次文件校验值

| 文件 | SHA256 |
|---|---|
| Spider dev | `b9cceafe584db66a4b7875ae71828d89e6e5125addd1392f6154d90dffeaa228` |
| Spider train | `88abe7975dcab5c8097a2c3fe5044c7c82452c55f51ed2cb737bfed66e0aa70c` |
| BIRD dev | `630272f2b1c44d8cef2c3b246f623355cf0bbc1e832c81061df895530dfc2f06` |
| BIRD train | `2905c3e8b0c81ddf500a6b6432562ffb42feecd96c22c48880160482fcbd0a52` |
| BIRD dev_tables | `35e7f73f2bc3a3bc4def9466215f7617ff8b37e9b2837f03539a42c9e9c69d97` |
| Qwen GGUF | `509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c` |
| BGE model.safetensors | `45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7` |
