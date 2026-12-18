#  Data-Juicer: The Data Operating System for the Foundation Model Era
<p align="center">
  <a href="https://pypi.org/project/py-data-juicer"><img src="https://img.shields.io/pypi/v/py-data-juicer?logo=pypi&color=026cad" alt="PyPI"></a>
  <a href="https://pepy.tech/projects/py-data-juicer"><img src="https://static.pepy.tech/personalized-badge/py-data-juicer?period=total&units=INTERNATIONAL_SYSTEM&left_color=grey&right_color=green&left_text=downloads" alt="Downloads"></a>
   <a href="https://hub.docker.com/r/datajuicer/data-juicer"><img src="https://img.shields.io/docker/v/datajuicer/data-juicer?logo=docker&label=Docker&color=498bdf" alt="Docker"></a>
  <br>
  <a href="https://datajuicer.github.io/data-juicer/"><img src="https://img.shields.io/badge/📖_Docs-Website-026cad" alt="Docs"></a>
  <a href="https://datajuicer.github.io/data-juicer/en/main/docs/Operators.html"><img src="https://img.shields.io/badge/🧩_Operators-200+-blue" alt="Operators"></a>
  <a href="https://github.com/datajuicer/data-juicer-hub"><img src="https://img.shields.io/badge/🍳_Recipes-50+-brightgreen" alt="Recipes"></a>
  <br>
  <a href="https://datajuicer.github.io/data-juicer/zh_CN/main/index_ZH.html"><img src="https://img.shields.io/badge/🇨🇳_文档-主页-red" alt="Chinese"></a>
  <a href="https://arxiv.org/abs/2501.14755"><img src="https://img.shields.io/badge/NeurIPS'25_Spotlight-2.0-B31B1B?logo=arxiv" alt="Paper"></a>
  <a href="https://github.com/datajuicer/data-juicer">
    <img src="https://img.shields.io/endpoint?style=flat&url=https%3A%2F%2Fgist.githubusercontent.com%2FHYLcool%2Ff856b14416f08f73d05d32fd992a9c29%2Fraw%2Ftotal_cov.json&label=coverage&logo=codecov&color=4c1" alt="Coverage">
  </a>
</p>

<p align="center">
  <b>Multimodal | Cloud-Native | AI-Ready | Large-Scale </b>
</p>

Data-Juicer (DJ) transforms raw data chaos into AI-ready intelligence. It treats data processing as *composable infrastructure*—providing modular building blocks to clean, synthesize, and analyze data across the entire AI lifecycle, unlocking latent value in every byte.

Whether you're deduplicating web-scale pre-training corpora, curating agent interaction traces, or preparing domain-specific RAG indices, DJ scales seamlessly from your laptop to thousand-node clusters—no glue code required.

---

## 🚀 Quick Start

**Zero-install exploration**:
- [JupyterLab Playground with Tutorials](http://8.138.149.181/)
- [Ask DJ Copilot](https://datajuicer.github.io/data-juicer/en/main/docs_index.html)

**Install & run**:
```bash
uv pip install py-data-juicer
dj-process --config demos/process_simple/process.yaml
```

**Or compose in Python**:
```python
from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter import TextLengthFilter
from data_juicer.ops.mapper import WhitespaceNormalizationMapper

ds = NestedDataset.from_dict({
    "text": ["Short", "This passes the filter.", "Text   with   spaces"]
})
res_ds = ds.process([
    TextLengthFilter(min_len=10),
    WhitespaceNormalizationMapper()
])

for s in res_ds:
    print(s)
```


Start with `catalog.overview()` for commands, job utilities and Python signatures. Follow a field’s `option_keys` to inspect registered variants. Check an operator’s `capabilities` for supported executors and whether it produces statistics or metadata. Requirements and accelerator settings describe declarations and inferred dependencies. Availability depends on the environment.

```python
from data_juicer import catalog

catalog.overview()["groups"]
catalog.global_config.list("input")
catalog.global_config.describe("executor_type")["details"]
dataset = catalog.global_config.describe("dataset")
dataset["options"]                           # ["local", "remote"]
catalog.global_config.describe(dataset["option_keys"][0])
catalog.global_config.describe("validators[].type")
catalog.global_config.describe("checkpoint.strategy")["options"]
catalog.operators.search("text length", op_type="filter")
catalog.operators.search(op_type="mapper", tags=["video"])
catalog.operators.search("^video_", mode="regex", fields=["name"])
catalog.operators.search()
catalog.operators.describe("text_length_filter")["capabilities"]
catalog.operators.describe("text_length_filter", include_common=True)
scene = catalog.operators.describe("video_split_by_scene_mapper")
scene["parameters"]["detector"]["extra_params_by_value"]
```

In `dj-mcp recipe-flow`, pass `include_details=True` to `search_ops` to get the same structured operator descriptions with shared parameters. The default response contains help text.

Check a recipe before starting a job. The result contains a status (`valid`, `invalid`, or `incomplete`) and issues with field paths. Use `validate(mapping)` for an in-memory recipe. A step parameter that preflight cannot identify produces an issue with `severity: warning`. Warnings alone give `valid`. Execution passes the key and value to the operator unchanged.

```python
from data_juicer import recipe

result = recipe.validate("recipe.yaml")
print(result["status"], result["issues"])
```

Process a recipe with `recipe.run("recipe.yaml")` or analyze it with `recipe.analyze("recipe.yaml")`. Both accept recipe dictionaries, too. Execution checks the effective operator parameters once using the same rules as preflight.

### Observe local processing and analysis

Choose a fresh job ID. Run the first command in one terminal and the queries in another terminal with access to the same working directory.

```bash
dj-process --config recipe.yaml --work_dir jobs --job_id trial-01

dj-observe status jobs/trial-01
dj-observe events jobs/trial-01 --limit 10
dj-observe logs jobs/trial-01 --tail 20
dj-observe metrics jobs/trial-01 --limit 5
dj-observe traces jobs/trial-01 --operator text_length_filter --limit 3
```

Each query reads files and returns JSON. In Python, use the resolved job directory including the job ID.

```python
from data_juicer import observe

job = "jobs/trial-01"
print(observe.status(job))
page = observe.events(job, limit=10)
print(page["events"])
next_page = observe.events(job, after=page["cursor"])
print(observe.logs(job, tail=20))
print(observe.metrics(job, limit=5))
print(observe.traces(job, operator="text_length_filter", limit=3))
```

Use the same queries for a local `dj-analyze` job. Check `observe.status(job)["artifacts"]` for statistics and the analysis report. Filter statistics are computed without removing rows. Look up observed checkpoint saves and loads with `dj-observe events jobs/trial-01 --kind checkpoint`. A recorded path alone cannot establish that recovery will work.

- **Metrics.** Completed local operators report rows, elapsed seconds and input rows per second through the event log. To collect CPU, memory and GPU samples during execution, set `open_monitor: true` before starting. Samples describe the host and can include other processes. Utilization uses fractions, memory uses MiB and GPU arrays follow device order. The limit applies separately to samples and completed operators.
- **Traces.** For local processing, enable `open_tracer: true` only when sample access is authorized. Select operators with `op_list_to_trace` and set `trace_num` to bound collection. Traces can contain original content, discarded rows or duplicate pairs. The status query lists trace paths without reading their contents. For analysis use the statistics report.
- Both options default to off. In the metrics and traces responses, `enabled` reports the collection setting when known. Older directories without evidence return `null`. Distributed backends may provide only a subset of these signals.

The status reflects the latest event stream. `unknown` means no recorded state. `started` can be stale after a crash. Check the host process and verify the output before accepting a completed job. Local step counts cover the operators actually run after fusion or checkpoint loading. Event indices start at zero. Unavailable counts are `null`. The reader never treats a partition index as global progress.

Use `--after CURSOR` to read new events in order. A new stream requires a fresh cursor. For a custom `event_log_dir`, pass `--log-dir` or Python's `log_dir`. Logs can contain sensitive data. See the [Data-Juicer skill](.agents/skills/data-juicer/SKILL.md) for the agent workflow.

---

## ✨ Why Data-Juicer?

### 1. Modular & Extensible Architecture
- **200+ operators** spanning text, image, audio, video, and multimodal data
- **Recipe-first**: Reproducible YAML pipelines you can version, share, and fork like code
- **Composable**: Drop in a single operator, chain complex workflows, or orchestrate full pipelines
- **Hot-reload**: Iterate on operators without pipeline restarts

### 2. Full-Spectrum Data Intelligence
- **Foundation Models**: Pre-training, fine-tuning, RL, and evaluation-grade curation
- **Agent Systems**: Clean tool traces, structure context, de-identification, and quality gating
- **RAG & Analytics**: Extraction, normalization, semantic chunking, deduplication, and data profiling


### 3. Production-Ready Performance
- **Scale**: Process 70B samples in 2h on 50 Ray nodes (6400 cores)
- **Efficiency**: Deduplicate 5TB in 2.8h using 1280 cores
- **Optimization**: Automatic OP fusion (2-10x speedup), adaptive parallelism, CUDA acceleration, robustness
- **Observability**: Built-in tracing for debugging, auditing, and iterative improvement

> *⭐ If Data-Juicer saved you time or improved your data work, please consider starring the repo.* It helps more people discover the project and keeps you notified of new releases and features.

---

## 📰 News

<details open>
<summary>[2026-12-10] Release v1.6.4: <b>Robot & Video Operators; Ray Image Deduplication; Native MinHash Wheels</b></summary>

* **Robot & video operators** — Six new DROID operators cover tracking, depth and interaction geometry; four video operators add normal maps, optical flow, segmentation and 3D human pose.
* **Ray support** — Adds image MinHash deduplication and `key_value_grouper` support; fixes state sharing between MinHash runs.
* **Processing improvements** — Reduces intermediate allocations and repeated scans in text cleaning, deduplication, selectors, loading and export.
* **Operator fixes** — Corrects video frame caching, image orientation, audio retention, tool-call PII redaction and selector/filter boundaries. Existing frame caches will be regenerated.
* **Native wheels** — Ships MinHash extensions for Linux x86_64 on Python 3.10–3.13, with a pure Python fallback for other platforms.
</details>

<details open>
<summary>[2026-11-24] Piccolo Model Release: <b>Multimodal Data Decisions; Data-Driven Recursive Self-Improvement</b></summary>

The team has released **Piccolo**, a family of powerful System-1 decision models developed through **data-driven recursive self-improvement (RSI)**: Piccolo-27B ***ranks first*** by Private score on [Decision Index Vision](https://huggingface.co/spaces/multimodalart/jev-decision-index) (as of November 24, 2026), with strong results on [DataJevBench](https://github.com/datajuicer/DataJevBench), a benchmark developed by us for data-processing decisions. Read the [technical report](https://arxiv.org/abs/2611.24651v1), explore the [demos](https://decisionplayground.agentscope.io/blog.html), try the [open models](https://huggingface.co/collections/agentscope-ai/piccolo), and visit the [repository](https://github.com/agentscope-ai/Piccolo)!

</details>

<details open>
<summary>[2026-11-24] Release v1.6.3: <b>Benchmark Contamination Filter; Lower-Memory Processing; Export & Operator Fixes</b></summary>

* 🧪 *Benchmark Contamination Filter* — New `benchmark_contamination_filter` checks character or word n-gram overlap against a reference benchmark in JSONL, JSON, or TXT format, optionally gzipped. Set `benchmark_path` to enable it. The default `threshold: 0.0` drops any sample with a matching n-gram; tune it for same-domain data. Use distinct stats keys for each benchmark when chaining these filters.
* 📝 *LLM Extraction Output* — Seven extraction mappers consistently remove the configured source field with `drop_text: true`, including nested and literal dotted paths, cached results, and batched output. Attribute and event extraction retain generated metadata when the source text is inside that metadata. Empty parent structs are removed so Parquet export works; sibling fields and `drop_text: false` remain intact.
* 🧮 *Lower-Memory Processing* — Top-k and range selectors maintain bounded heaps; the frequency selector counts values before collecting selected indices; image OHEM removes a redundant scan. MinHash folds shingles and permutations in bounded blocks, and `words_num_filter` counts words in chunks on its default path. Tokenization can still retain the document's token list.
* 🗄️ *Export & Loading Fixes* — Local shard names retain the full file stem, stats files stay separate from data exports, and shard write failures reach the caller. Hugging Face IDs work through `dataset_path`. LeRobot exports use contiguous global row indices independently of source frame IDs.
* 🛡️ *PII & Text Fixes* — PII redaction preserves media paths in ordinary lists, recognizes more prefixed secret/ID keys, and skips regex scans when required markers are absent. Text processing preserves fullwidth digits and dots inside words, compares repeated sentences across scripts, avoids recursive chunking, and matches LaTeX appendix commands at command boundaries.
* 🔧 *Deduplication, Video & Diagnostics* — Invalid MinHash band settings and SimHash block/distance settings fail early. Ray image/video deduplication keeps samples without media. Video captioning forwards backend-specific generation settings and returns generated batches. Tracing skips positional pairing when a mapper changes the batch row count, and the log summary counts current OP error messages. The MinHash extension build uses C++17 and compiler-specific OpenMP flags for GCC/MSVC.
</details>

<details>
<summary>[2026-11-03] Release v1.6.2: <b>Selector & Filter Boundary Fixes; Broader PII Redaction; Faster Dedup & Field Selectors</b></summary>

* 🎯 *Boundary-Correct Selectors & Filters* — explicit `top_ratio: 0` and zero-row random selections now keep zero rows; single-sided `range_specified_field_selector` bounds apply instead of returning the whole dataset; `topk_specified_field_selector` ranks top-level numeric strings numerically and tolerates `None`; `specified_numeric_field_filter` keeps `0` and `0.0`; `suffix_filter` normalizes `txt`, `.TXT` and `.txt` alike.
* 🛡️ *Broader PII Redaction* — `pii_redaction_mapper` also redacts JWTs, international phone numbers, MAC addresses, Feishu/DingTalk open IDs and bracketed IPv6 addresses; CN phone and ID numbers and these tokens are caught when they sit directly next to CJK text; secret and ID values (`user_id: 42`, `{"user_id": "u-123"}`, `Authorization: Bearer ...`) are redacted whole while keeping the key, separator and quotes, full-width `：` is accepted, and values no longer run onto the next line unless it is indented. `clean_email_mapper` matches uppercase domains; `clean_ip_mapper` matches compressed IPv6 and IPv6-embedded IPv4 addresses.
* ⚡ *Faster Dedup, Loading & Field Selectors* — exact, simhash, image and video deduplication compute kept rows from the hash columns instead of decoding every column; line dedup counts line hashes from the hash column; MinHash band collisions are unioned during the scan; `unify_format` skips the None-text filter when no text column has nulls; four field selectors read their column in 10,000-row batches.
* 🔧 *Media, Loading & Job Fixes* — image OPs write results back as PNG bytes so chained image OPs can read them; video frame processing keeps the audio track; lenient JSONL keeps the BOM-prefixed first record and loads `.jsonl.gz`/`.jsonl.zst` shards whose suffixes are uppercase or mixed-case; inline LaTeX comments no longer consume the preceding character; `expand_macro_mapper` expands macros at the end of the text or directly followed by another macro; job progress reads metrics from completion-event metadata; `nltk` upgraded to 3.10.4 and GitPython to 3.2.1.
</details>

<details>
<summary>[2026-10-19] Release v1.6.1: <b>Throughput-Aware GPU Actor Planning; Adaptive GPU Microbatching; Leaner Ray MinHash Dedup</b></summary>

* 🎛️ *Throughput-Aware GPU Actor Planning* — `ray_partitioned` runs a GPU preflight that measures each GPU operator's memory, steady-state throughput, and output ratio, then plans actor counts independently of the partition count. Partitions in one execution group share an actor pool to avoid repeated model loading. Enabled by default; set `partition.gpu_preflight_enabled: false` to keep explicitly configured GPU resources.
* 🪄 *Adaptive GPU Microbatching (opt-in)* — With `elastic_juicer_adaptive_batching: true`, eligible CUDA mappers retry the same rows in smaller microbatches after an OOM and cautiously grow back once input pressure eases. `elastic_juicer_profile_seed: true` reuses compatible batch bounds across execution groups and replacement actors within one `ray_partitioned` run. Both are off by default.
* 🧮 *Leaner Ray MinHash Dedup* — `ray_bts_minhash_deduplicator` keeps edge buffers and hash keys in packed NumPy arrays instead of Python objects, reducing memory overhead with unchanged configuration and results.
* 🔧 *Operator Fixes* — `clean_html_mapper` works with selectolax 1.0; `remove_specific_chars_mapper` escapes regex characters and no longer strips `|`; `remove_header_mapper` now applies its default `drop_no_head=True` and clears texts without a LaTeX header; the entity-relation and support-text extractors honour `drop_text`; `general_field_filter` accepts negative numbers in conditions; local Hugging Face embeddings in `text_embd_similarity_filter` no longer mix the model's repr into the input text.
* 🗂️ *Loading, Analysis & Tool Fixes* — The HuggingFace load strategy applies `limit` after loading; datasets allotted zero samples under `max_sample_num` are skipped; the lenient JSONL cache refreshes when source files change; overall analysis keeps stats columns whose first value is null; the visualization app no longer raises `KeyError` when no filter has tunable stats; the GPT evaluator excludes failed judge calls from averages and reports their count.
</details>

<details>
<summary>[2026-09-08] Release v1.6.0: <b>Juicer Model Release; Cluster-Aware Partitioning; Config Validation; LiteLLM Backend</b></summary>

* 🧮 *Cluster-Aware Partitioning* — Automatic partition counts use live Ray cluster resources. Manual `partition.size` targets split data at row boundaries, including inputs with fewer blocks than partitions.
* ✅ *Config Validation* — Pipeline preflight catches invalid operator settings and executor/schema mismatches before processing. Reader defaults now apply consistently across execution and analysis.
* 🔌 *LiteLLM Backend* — Select `api_backend="litellm"` in `prepare_api_model` for chat, embedding, and Responses requests through provider-specific model routing; the existing OpenAI-compatible backend remains the default.
* 📚 *Documentation Refresh* — Rewritten English and Chinese guides cover installation, processing, analysis, configuration, export, and the playground. Added documentation for 28 existing operators, corrected examples, and separated guide and API navigation with incremental versioned documentation builds.
* 🗄️ *Unified Remote Export* — Local, S3, and HDFS export share filesystem dispatch; JSONL export now serializes Python dates and datetimes in ISO format.
* 🖼️ *Image OHEM Selector* — New `image_ohem_selector` selects high-loss image samples using a user-supplied scoring function and a top-k or ratio budget.
* ⚡ *Bounded Tokenizer Batches* — Token-count filters limit tokenizer batch sizes to reduce peak memory on long inputs.
* 🔧 *Robustness Fixes* — Fixed fused-filter cache isolation, MinHash state reuse and empty inputs, deduplicator execution-mode declarations, empty text chunks, gzip JSONL HPO sampling, and pandas extension-dtype handling. HPO modules can now be imported without starting a sweep.
</details>

<details>
<summary>[2026-08-25] Juicer Model Release: <b>Natural-Language Data Refinement; Local Deployment; Playground</b></summary>

* 🧃 *Natural-Language Data Refinement* — [Juicer](docs/Juicer.md) follows natural-language instructions for text cleaning, filtering, and semantic labeling.
* 🏠 *Local Deployment* — Download the [model](https://huggingface.co/datajuicer/Juicer-35B-A3B) for local deployment.
* 🧪 *Playground* — Try data-refinement recipes in the [Juicer Playground](https://github.com/datajuicer/data-juicer-hub/tree/main/juicer_playground).
</details>

<details>
<summary>[2026-08-07] Release v1.5.5: <b>External OP Plugins; HDFS I/O & Ray Data Optimizations; Elastic Multi-node Sharding</b></summary>

* 🧩 *External OP Plugins* — Third-party operators can now be shipped as standalone pip packages and auto-registered via Python entry points.
* 🗄️ *HDFS I/O* — Added `hdfs://` support for dataset loading and exporting, aligned with the existing S3 path.
* ⚡ *Ray Data Optimizations* — Removed eager actions that forced premature execution, migrated to the public `TaskPoolStrategy`/`ActorPoolStrategy` APIs, parallelized partitioned execution, preserved elastic actor pool concurrency, and kept partition checkpoints valid across block-layout changes.
* 🌐 *Elastic Multi-node Sharding* — New runnable reference workflow under `demos/elastic_sharding/` that shards large JSONL datasets across nodes via node-local Ray executors, with retries and ordered merge.
* 📊 *Distributed RayAnalyzer* — New `RayAnalyzer` computes and aggregates dataset stats with Ray native operators, avoiding pandas materialization.
* 🧮 *Memory Optimizations* — Streamed n-gram counting in repetition filters and block-wise MinHash permutations cut peak memory (768 → 272 MiB RSS) without changing results.
* 🔧 *Robustness & Dependency Fixes* — Fixed `text_chunk_mapper` delimiter leakage, `calibrate_response_mapper` `output_pattern` handling, and null captions in `image_diffusion_mapper`; added membership operators to `general_field_filter`; relaxed `numpy`/`fsspec`/`pandas` bounds for Python 3.13+ and pyarrow>=17.
</details>

<details>
<summary>[2026-07-17] Release v1.5.4: <b>HumanVBench Video OPs; Batch-local Stage Fusion; Robustness Fixes</b></summary>

* 🧑‍🤝‍🧑 *New OPs* — Added 9 human-centric video understanding operators (human track extraction, active-speaker detection, audio ASR, speech emotion & age/gender detection, face demographic & attribute/emotion captioning, face-ratio filtering) for building HumanVBench (CVPR'26)-style pipelines.
* ⚡ *Batch-local Stage Fusion* — New `FusedSequentialBatchOp` fuses consecutive OPs within a batch to cut inter-op overhead and speed up sequential processing.
* 🔧 *Robustness & Install Fixes* — Fixed Ray deduplicator shared-state handling, resolved a relative-path issue in the Ray checkpoint writer, made `clean_html_mapper` robust to null text values, handled boolean stat columns in `ColumnWiseAnalysis`, and unblocked ARM64 (aarch64) installation via precise `decord`/`torchcodec` platform markers.
* 🧪 *Test Coverage & Cleanup* — Expanded tests for utility functions and model handling, plus assorted code cleanup.
</details>

<details>
<summary>[2026-06-26] Release v1.5.3: <b>VLA Ops Enhancements; Ray Repartition Pipeline; Scalability & Robustness</b></summary>

* 🤖 *VLA Ops Enhancements* — Expanded embodied-AI processing with 10+ new/renamed VLA operators (camera calibration via DeepCalib/DroidCalib/MoGe, atomic action segmentation, hand action computation & motion smoothing, clip reassembly, trajectory overlay, LeRobot export) and a complete VLA pipeline demo.
* 🔄 *Ray Repartition Pipeline* — New `ray_repartition_pipeline` for dataset-level block repartitioning in Ray mode.
* ⚡ *Scalable Ray Data Reads* — Wired `override_num_blocks` through the full call chain for controlling block parallelism on PB-scale datasets.
* 🧪 *Test Coverage Expansion* — Added 409 new test cases across 18 test files.
* 🐳 *Stability & Robustness Fixes* — JSONStreamDatasource schema unification, OP env version resolution, FUSE-safe rmtree for PartitionedRayExecutor, deprecated model name updates, and num_proc handling fixes.
</details>

<details>
<summary>[2026-05-29] Release v1.5.2: <b>Semantic LLM OPs, Cross-doc Line Dedup & Leaner Dependencies</b></summary>

* 🧹 *New Deduplicator* — Added `DocumentLineDeduplicator` for cross-document line-level dedup, removing boilerplate lines (templates, copyright notices, navigation bars) by global document frequency.
* 🤖 *Agent Data Quality Toolkit* — Shipped interaction-quality OPs & recipe, a bad-case HTML report, and more robust JSONL / HuggingFace meta loading.
* 📦 *Leaner & Faster Install* — Slimmed the default dependency set (Ray, audio, spaCy, av, etc. moved to on-demand extras) to speed up installation.
* 🐳 *Stability & Robustness Fixes* — Library-safe error handling (raise over `exit(1)`), Ray init/temp-dir fixes, valid API params (drop invalid `max_new_tokens`), PyArrow 20+ batch JSON reading, local-path aesthetics model support, and more performance/bug fixes.
* 🧠 *Semantic LLM Operators* — Introduced `llm_extract_mapper`, `llm_condition_filter`, and `llm_structured_ops` with unified `llm_*` naming and configurable inference strategies (join/agg/top-k planned).
</details>

View [All Release](https://github.com/datajuicer/data-juicer/releases) and [News Archive](docs/news.md)

---

## 🔌 Users & Ecosystems
> The below list focuses on *developer-facing integration and usages* in *alphabetical order*.
> Missing your project / name? Feel free to [open a PR](https://github.com/datajuicer/data-juicer/pulls) or [reach out](#contributing--community).

Data-Juicer plugs into your existing stack and evolves with community contributions:

### Extensions
- **[data-juicer-agents](https://github.com/datajuicer/data-juicer-agents)** — DJ Copilot and agentic workflows
- **[data-juicer-hub](https://github.com/datajuicer/data-juicer-hub)** — Community recipes and best practices
- **[data-juicer-sandbox](https://github.com/datajuicer/data-juicer-sandbox)** — Data-model co-development with feedback loops
- **[piccolo-models](https://github.com/agentscope-ai/Piccolo)** — Open-source System-1 models for multimodal and data-processing decisions, trained via data-driven recursive self-improvement (RSI); see the [models](https://huggingface.co/agentscope-ai/models), [demos](https://decisionplayground.agentscope.io/blog.html) and [technical report](https://arxiv.org/abs/2611.24651v1)


### Frameworks & Platforms
[AgentScope](https://github.com/agentscope-ai/agentscope) · [Apache Arrow](https://github.com/apache/arrow) · [Apache HDFS](https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-hdfs/HdfsUserGuide.html) · [Apache Hudi](https://hudi.apache.org/) · [Apache Iceberg](https://iceberg.apache.org/) · [Apache Paimon](https://paimon.apache.org/) · [Alibaba PAI](https://www.alibabacloud.com/en/product/machine-learning?_p_lc=1) · [Delta Lake](https://delta.io/) · [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) · [EasyAnimate](https://github.com/aigc-apps/EasyAnimate) · [Eval-Scope](https://github.com/modelscope/evalscope) · [Huawei Ascend](https://www.huawei.com/en/products/cloud-computing-dc/atlas/ascend) · [Hugging Face](https://huggingface.co/) · [LanceDB](https://lancedb.github.io/lance/) · [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) · [ModelScope](https://modelscope.cn/) · [ModelScope Swift](https://github.com/modelscope/ms-swift) · [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) · [Ray](https://docs.ray.io/) · [RM-Gallery](https://github.com/modelscope/RM-Gallery) · [Trinity-RFT](https://github.com/modelscope/Trinity-RFT) · [Volcano Engine](https://www.volcengine.com/)

### Industry
Alibaba Group, Ant Group, BYD Auto, ByteDance, DTSTACK, JD.com, NVIDIA, OPPO, Xiaohongshu, Xiaomi, Ximalaya, and more.

### Academia
CAS, Nanjing University, Peking University, RUC, Tsinghua University, UCAS, Zhejiang University, and more.


###  Contributing & Community
We believe in *building together*. Whether you're fixing a typo, crafting a new operator, or sharing a breakthrough recipe, every contribution shapes the future of data processing.

We welcome contributions at all levels:
- **[Good First Issues](https://github.com/datajuicer/data-juicer/labels/good%20first%20issue)** — Add operators, improve docs, report issues, or fix bugs
- **[Developer Guide](https://datajuicer.github.io/data-juicer/en/main/docs/DeveloperGuide.html)** — Optimize engines, add features, or enhance core infrastructure
- **[DJ-Hub](https://github.com/datajuicer/data-juicer-hub)** — Share knowledge: recipes, papers, and best practices
- **Connect**: [Slack](https://join.slack.com/t/data-juicer/shared_invite/zt-23zxltg9d-Z4d3EJuhZbCLGwtnLWWUDg) · [DingTalk](https://qr.dingtalk.com/action/joingroup?code=v1,k1,QPUAIQ6cNI07gJP5aMC95EtT1/pmbvYSIgTzX+gf52g=&_dt_no_comment=1&origin=11) · [Discord](https://discord.gg/ngQbB9hEVK)

| Discord | DingTalk |
|:---:|:---:|
| <img src="https://gw.alicdn.com/imgextra/i1/O1CN011Oj8CB1f8Bw5JpgJA_!!6000000003961-0-tps-762-769.jpg" width="100"> | <img src="https://github.com/user-attachments/assets/3a378106-c99a-4242-8bfb-6759dbd077ff" width="100" alt="Data-Juicer DingTalk group QR code"> |


Data-Juicer is made possible by the users and community:
- **Initiated by**: Alibaba Tongyi Lab
- **Co-developed with**: Alibaba Cloud PAI, Anyscale (Ray team), Sun Yat-sen University, NVIDIA (NeMo team), and [contributors worldwide](https://github.com/datajuicer/data-juicer/graphs/contributors)
- **Inspired by**: Apache Arrow, Ray, Hugging Face Datasets, BLOOM, RedPajama-Data, ...

---


## Documentation

For detailed documentation, please see [here](https://datajuicer.github.io/data-juicer/en/main/docs_index.html).

**Quick Links:**
- **[operator zoo](https://datajuicer.github.io/data-juicer/en/main/docs/Operators.html)** — Browse 200+ operators with examples
- **[Agent interaction quality & bad-case](demos/agent/README.md)** — In-repo recipe, JSONL pipeline, HTML report (`demos/agent/`; operators such as `agent_bad_case_signal_mapper` are also listed in [docs/Operators.md](docs/Operators.md))
- **[data-juicer-hub](https://github.com/datajuicer/data-juicer-hub)** — Community-driven recipes and best practices
- **[developer guide](https://datajuicer.github.io/data-juicer/en/main/docs/DeveloperGuide.html)** — Build your own code and contribute to DJ
- **[data-juicer-cookbook](https://datajuicer.github.io/data-juicer/en/main/docs/tutorial/DJ-Cookbook.html)** — resource archive
- **[awesome_llm_data](https://datajuicer.github.io/data-juicer/en/main/docs/awesome_llm_data)** —  “Awesome List” for data-model co-development


---

## 📄 License & Attribution

Data-Juicer is released under the [Apache License 2.0](LICENSE).
Attribution is appreciated: please use our [badge](https://dail-wlcb.oss-cn-wulanchabu.aliyuncs.com/data_juicer/assets/DJ-Org-Logo.jpeg), or text as "This project uses Data-Juicer: https://github.com/datajuicer".

---

## 📖 Citation
If you find Data-Juicer useful in your work, please cite:

```bibtex
@inproceedings{djv1,
  title={Data-Juicer: A One-Stop Data Processing System for Large Language Models},
  author={Chen, Daoyuan and Huang, Yilun and Ma, Zhijian and Chen, Hesen and Pan, Xuchen and Ge, Ce and Gao, Dawei and Xie, Yuexiang and Liu, Zhaoyang and Gao, Jinyang and Li, Yaliang and Ding, Bolin and Zhou, Jingren},
  booktitle={SIGMOD},
  year={2024}
}

@article{djv2,
  title={Data-Juicer 2.0: Cloud-Scale Adaptive Data Processing for and with Foundation Models},
  author={Chen, Daoyuan and Huang, Yilun and Pan, Xuchen and Jiang, Nana and Wang, Haibin and Zhang, Yilei and Ge, Ce and Chen, Yushuo and Zhang, Wenhao and Ma, Zhijian and Huang, Jun and Lin, Wei and Li, Yaliang and Ding, Bolin and Zhou, Jingren},
  journal={NeurIPS},
  year={2025}
}
```

<details>
<summary><b>More Publications</b> (Click to expand)</summary>

- (ICML'25 Spotlight) [Data-Juicer Sandbox: A Feedback-Driven Suite for Multimodal Data-Model Co-development](https://arxiv.org/abs/2407.11784)

- (CVPR'25) [ImgDiff: Contrastive Data Synthesis for Vision Large Language Models](https://arxiv.org/abs/2408.04594)

- (TPAMI'25) [The Synergy between Data and Multi-Modal Large Language Models: A Survey from Co-Development Perspective](https://arxiv.org/abs/2407.08583)

- (NeurIPS'25) [Diversity as a Reward: Fine-Tuning LLMs on a Mixture of Domain-Undetermined Data](https://arxiv.org/abs/2502.04380)

- (NeurIPS'25) [MindGYM: What Matters in Question Synthesis for Thinking-Centric Fine-Tuning?](https://arxiv.org/abs/2503.09499)

- (CVPR'26) [HumanVBench: Exploring Human-Centric Video Understanding Capabilities of MLLMs with Synthetic Benchmark Data](https://arxiv.org/abs/2412.17574)

- (ICML'26) [DetailMaster: Can Your Text-to-Image Model Handle Long Prompts?](https://www.arxiv.org/abs/2505.16915)

- (Data Scaling) [BiMix: A Bivariate Data Mixing Law for Language Model Pretraining](https://arxiv.org/abs/2405.14908)

</details>
