# SLICE-SQL

一个面向 SQLite 的 Text2SQL 课程项目。给定数据库、自然语言问题和可选的 BIRD evidence，程序选择表和列、查找存储值、检索训练示例，生成候选 SQL，检查执行结果并投票。每题保留完整过程，可单独开关各模块。

## 在当前 Windows 工作区运行

在项目根目录打开 PowerShell。本机已准备 Python 3.11 虚拟环境、llama.cpp、Qwen 量化模型、BGE 和验证集。快速演示使用词法检索，第二条命令加上语义检索并保存日志。只需选一条。

```powershell
.\.venv\Scripts\python.exe local_demo.py
.\.venv\Scripts\python.exe local_demo.py --embedding .local/bge-large-en-v1.5 --output results/my-demo.json
```

默认问题查询选修人工智能课的香港女生人数。样例在 [school.sql](examples/school.sql)，有 3 位香港女生，其中 2 位选了这门课。修改问题可使用 `--question "List the students who take Database Systems."`。本地启动器只监听回环地址，结束时关闭本次启动的服务。首次加载模型有额外开销。

现成离线回放保存在 `results/demo.html`。可以直接用浏览器打开，无需模型服务。生成新的回放可运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m slice_sql.report results/my-demo.json --output results/my-demo.html
```

## 从新的 Git 检出开始

1. 安装 Python 3.11 和 uv。在项目目录执行 `uv sync --locked --python 3.11 --all-extras`。只用词法检索和本地指标可省略 `--all-extras`。额外依赖组为 `embeddings` 和 `official`。
2. 选一种推理方式。模型权重、数据集和第三方可执行文件均未提交。
   - **Ollama** 在已启动的本地服务中准备 `qwen2.5-coder:7b`，使用 `python main.py`。默认地址是 `http://127.0.0.1:11434`。
   - **llama.cpp** 将 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) 对应平台的服务端程序和动态库放在 `.local/llama/`，将 [Qwen2.5-Coder-7B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) 的 Q4_K_M 文件保存为 `.local/qwen.gguf`，使用 `python local_demo.py`。实测使用 Windows Vulkan b13263，单槽位，8192 上下文。长提示词可另行启动更大上下文的服务。
   - **OpenAI 兼容服务** 使用 `python main.py --backend openai --endpoint http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-Coder-7B-Instruct`。需要鉴权时显式指定 `--key-env 环境变量名`。B2 和 Ours-mini 需要分别选择 b1、full 并指定参考模型与服务端。支持时用 `--logprobs` 开启概率平票规则。
3. 在已激活的虚拟环境内运行下文的 `python` 命令。Windows 也可以始终使用 `.venv\Scripts\python.exe`。向量检索需传入 `--embedding BAAI/bge-large-en-v1.5` 或本地模型目录。本机使用 `.local/bge-large-en-v1.5`，在 CPU 上编码。
4. 仅离线检查可运行 `python main.py prepare`、`python -m pytest -q` 和 `ruff check .`。自动测试使用小型 SQLite 数据和可控的模型响应，不访问外部模型。

模型服务会收到检索到的数据、字段、问题和训练示例。日志也包含这些信息。使用公开实验库和本地服务时无需密钥。请勿把私有数据库或包含凭据的配置提交到仓库。

## 数据目录与开源来源

```text
data/
  spider/
    train.json
    dev.json
    database/<db_id>/<db_id>.sqlite
  bird/
    train.json
    dev.json
    dev_tables.json
    dev_databases/<db_id>/<db_id>.sqlite
    dev_databases/<db_id>/database_description/<table>.csv
```

- [Spider](https://yale-lily.github.io/spider) 的训练和验证问题来自 [xlangai/spider](https://huggingface.co/datasets/xlangai/spider)，分别有 7,000 和 1,034 条记录。使用 [target-benchmark/spider-corpus](https://huggingface.co/datasets/target-benchmark/spider-corpus) 的 20 个 validation_database 数据库。官方包内的 train_spider.json 也可直接传给 `--train`。支持可选的 `--tables tables.json`。
- [BIRD](https://bird-bench.github.io/) 的本机训练示例来自 [BIRD-SQL-data-train](https://huggingface.co/datasets/xu3kev/BIRD-SQL-data-train)，有 9,428 条记录。1,534 道验证题和元数据来自 [NL2SQL-Benchmark 的 BIRD 数据目录](https://github.com/Artessay/NL2SQL-Benchmark/tree/main/data/bird)，11 个数据库和 75 份描述来自 [target-benchmark/bird-corpus](https://huggingface.co/datasets/target-benchmark/bird-corpus)。11 个数据库均已核对镜像 SHA256。镜像版本可能与后续修订的官方数据不同。
- JSON 输入是对象数组。必填字段为 db_id、question、Spider 的 query 或 BIRD 的 SQL，BIRD 可附 evidence 和 difficulty。训练集仅用于选择示例，每道题的 gold SQL 仅交给评测器。不要混用训练集与验证集。示例池按问题和 SQL 去重。若从 Parquet 转换，请保留原始字段名和行顺序。
- 本机未下载 Spider 额外的蒸馏测试库。仅在原库上运行上游比较函数时，结果仍是单库执行匹配率。

## 真实数据与消融实验

在 GPU 服务器上可通过 [A800 运行说明](docs/a800.md) 复用本地模型。给 `eval` 或 `matrix` 加上 `--workers 8 --max-inflight 16` 后，最多同时处理 8 题，合计最多发出 16 个模型请求。单题 `ask` 也可用 `--max-inflight 5` 并发生成候选。默认仍按顺序运行，适用于本地单槽位演示。

```powershell
python main.py prepare --db data/spider/database/concert_singer/concert_singer.sqlite
python local_demo.py --db data/spider/database/concert_singer/concert_singer.sqlite --train data/spider/train.json --question "How many singers do we have?"
python local_demo.py eval --questions data/spider/dev.json --db-root data/spider/database --train data/spider/train.json --profile full --take 6 --embedding .local/bge-large-en-v1.5 --output results/new-spider
python local_demo.py eval --dataset bird --questions data/bird/dev.json --db-root data/bird/dev_databases --tables data/bird/dev_tables.json --train data/bird/train.json --embedding .local/bge-large-en-v1.5 --profile full --take 3 --output results/new-bird
python local_demo.py matrix --profiles b1 full b0 no_a no_b no_c repair_only vote_only no_paths no_inferred --questions data/spider/dev.json --db-root data/spider/database --train data/spider/train.json --take 1 --output results/new-matrix
```

`--take N` 默认取前 N 题，和 `--sample-seed 42` 同用可固定随机子集。去掉 `--take` 后处理整个验证集。采样模型种子由 `--seed` 控制。可使用 `--config` 指向只含 Config 字段的扁平 YAML 文件，例如 `top_tables: 6`。单独变更候选数可用 `--candidates 3`。不同设置请使用不同输出目录。

`eval` 按题原子保存 `traces/*.json`。命令中断后重复运行即可跳过完成的题目。manifest.json 记录题目、训练文件、数据库时间戳、模型和配置。修改实现、替换同名权重或更新字段描述后请使用全新目录。矩阵模式输出 comparison.csv 和 comparison.json，第一组为统计比较基准。合并已完成的独立运行可执行 `python main.py compare --runs results/verify-spider-b1 results/verify-spider-full`。

| [配置](configs/profiles.yaml) | 行为 |
|---|---|
| b0 | 全库结构，零示例，单次贪心生成 |
| b1 | 全库结构，DAIL 风格示例检索，单候选，无修复 |
| full | 检索、生成、修复和投票。语义检索由 --embedding 启用 |
| no_a / no_b / no_c | 分别停用结构检索、值检索、纠错与多候选投票 |
| repair_only / vote_only | 单候选修复，或多候选投票且不修复 |
| no_paths / no_inferred | 保留裁剪，分别关闭路径补全或推断外键 |

所有模式都执行最终预测以展示和评分。b0、b1、no_c 不把执行信息返回模型。A 在 30 列以内保留完整库结构。B 的索引文件保存在 `.cache/index/`，首次处理大库可能耗时并占用较多磁盘。C 每题默认生成 5 条，按解析后的 SQL 去重，每条最多修复两轮。超时、超过行数或大小限制的结果不参与投票。空结果可能正确，会被保留。

## 评测说明

- metrics.json 给出单库 local_ex、耗时、调用和 Token 数、检索诊断与修复情况。预测失败计错，标准 SQL 超限或失败时单列为 unscored。Spider 本地比较保留重复行，按标准查询的排序要求比较，BIRD 使用行集合。基于语法树提取的列指标对嵌套别名和通配符是近似值。修复为可执行不保证答案正确。
- 使用上游评测函数时，下面的命令只读入已保存的预测。加 `--fetch` 可下载缺少的脚本并验证 SHA256。结果写入 upstream.json，EX 按 0 到 1 记录。BIRD VES 使用百分制，受环境负载影响。Spider 不回填标准值，保留 DISTINCT。若有蒸馏库可以设置相应的 --db-root。
- BIRD 效率计时使用 `time.perf_counter`。本机 Python 3.11 的系统时钟对短查询会记录零耗时。封装只替换已加载的 VES 模块中的计时器，保留上游循环、过滤和计分公式。若匹配的查询计时失败，`ves_failed_ids` 列出题号，`ves_percent` 留空，EX 仍有效。
- `compare` 对评分有效的配对题目计算 McNemar 精确检验和 10,000 次配对 bootstrap 的 95% 置信区间。小样本只用于功能检查。

```powershell
python -m slice_sql.official results/new-spider --db-root data/spider/database --fetch
python -m slice_sql.official results/new-bird --db-root data/bird/dev_databases --fetch
python -m slice_sql.report results/my-demo.json --runs results/new-spider results/new-bird --output results/report.html
```

## A800 全量验证集实验

[完整实验报告与 P3 回放分析](docs/a800-results.md) · [A800 运行说明](docs/a800.md)

三组使用同一份 Qwen3.5-9B，在 Spider 和 BIRD 的 2,568 道验证题上逐题对比。按上游原始单库执行准确率，B0 为 59.38%，B1 为 58.06%，Full 为 **65.54%**。正式预测用时 55 分 29 秒。以下本机小样本使用另一款模型，单独统计。

## 本机实测

**[100 题对比报告](docs/pilot100.md)** · [逐题分数](docs/pilot100-scores.csv) · [复现步骤和演示](docs/pilot-runbook.md)

Spider 和 BIRD 各随机抽取 50 题，B0 答对 69 题，B1 和 Full 各答对 70 题。Full 相比 B1 在 Spider 少答对 3 题，在 BIRD 多答对 3 题，可执行率从 89% 提升至 99%。对 Full 的同批候选做回放，首条初稿答对 61 题，修复加投票后答对 70 题。完整结果、成本和统计限制见报告。

### 早期运行检查

使用 Qwen2.5-Coder-7B-Instruct Q4_K_M，full 加载 BGE。以下是开发期间查看过的前缀样例，不能作为独立验证集上的最终成绩。表内每格为答对题数和平均总 Token 数。三组运行的本地 EX 均与上游函数输出一致。

| 小样本 | b0 | b1 | full |
|---|---|---|---|
| Spider 前 6 题，concert_singer | 6/6，373 | 6/6，904 | 6/6，3,717 |
| BIRD 前 3 题，california_schools | 1/3，2,453 | 1/3，5,125 | 1/3，12,471 |

此次 full 耗时和 Token 用量更高，未观察到准确率提升。十组配置另在同一条 Spider 问题上跑通。完整消融、跨种子统计、GPT-4o-mini 参考组和人工错题标注尚未开展。

## 实现与归属

- [DAIL-SQL](https://github.com/BeachWang/DAIL-SQL) 提供方法参考。本项目用 rank-bm25 筛选遮蔽问题，再用 SQLGlot 的结构特征重排，属于简化复现。Spider 默认选 5 个示例，BIRD 选 3 个。
- [CHESS](https://github.com/ShayanTalaei/CHESS) 和 [OpenSearch-SQL](https://github.com/OpenSearch-AI/OpenSearch-SQL) 提供检索与纠错思路。本项目使用 NetworkX 近似 Steiner 树、datasketch MinHash、SQLite FTS5 BM25、RapidFuzz、Sentence Transformers 和 SQLGlot 实现各模块。外键推断仅在单列主键或唯一索引目标上执行，值覆盖率检查限制在疑似键且不超过一万个不同值的列。
- [Spider Test Suite](https://github.com/taoyds/test-suite-sql-eval) 和 [BIRD EX / VES](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/bird/llm/src) 的评分函数由 [official.py](slice_sql/official.py) 加载，数据库连接改为只读。各上游仓库、模型和数据保留各自的许可证和使用条款。
