# ray_semantic_contamination_filter

Detect multimodal benchmark overlap on Ray with a shared reference index.

The driver builds or loads one index and shares it through Ray's object store. Workers score text, images, video frames or precomputed embeddings. The closest match and the decision stage appear in each row's stats.

在 Ray 上使用共享索引检测多模态数据与评测集的重合。驱动进程构建或加载一次索引，通过 Ray 对象存储共享。工作进程对文本、图像、视频帧或预计算向量打分，并将最近邻和判定阶段写入每行的统计字段。

**Type 算子类型** filter

**Tags 标签** multimodal, gpu, hf

## 🔧 Parameter Configuration 参数配置

All [semantic_contamination_filter](semantic_contamination_filter.md) scoring options, defaults and stats keys apply. Start with `audit_only: true` to review hits before filtering. Workers need access to the encoder and query media. GPU actors stage the reference vectors once if they fit within `max_gpu_index_bytes`. Set this to zero to stream tiles.

打分参数、默认值和统计字段同[单机算子](semantic_contamination_filter.md)。建议先开启 `audit_only` 检查命中情况。工作进程需能读取编码器和待测媒体。若参考向量大小未超过 `max_gpu_index_bytes`，每个 GPU Actor 会预先加载一份向量。设为零可逐块传输。

| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|---|---|---|---|
| `audit_report_path` | str | null | Driver-local JSON file for `run` or `summarize_audit`. 由驱动进程写入的全局审计文件。 |
| `ray_execution_mode` | str | null | Defaults to actors on CUDA and tasks on CPU. 默认在 GPU 上使用 actor，在 CPU 上使用 task。 |

## 📊 Effect demonstration 效果演示

Save `{"id":7,"v":[1,0]}` in `exam.jsonl`. 将该记录保存至 `exam.jsonl`。

```yaml
executor_type: ray
process:
  - ray_semantic_contamination_filter:
      modality: embedding
      embedding_key: v
      eval_datasets:
        exam: exam.jsonl
      accelerator: cpu
      audit_only: true
```

For a global report, call `run` directly. It materializes the scores once and atomically publishes the report before filtering. The example flags the first row and keeps the second.

如需全局报告，请直接调用 `run`。算子将打分结果物化一次，在过滤前原子写入报告。下例中第一行命中，第二行保留。

```python
import ray
from data_juicer.ops.filter import RaySemanticContaminationFilter

rows = ray.data.from_items([{"v": [2, 0]}, {"v": [0, 1]}])
op = RaySemanticContaminationFilter(
    modality="embedding", embedding_key="v", eval_datasets={"exam": "exam.jsonl"},
    accelerator="cpu", audit_report_path="audit.json",
)
clean = op.run(rows)
```

`RayDataset.process` is lazy and does not write the global report. For partitioned jobs, retain all scored rows with `audit_only: true`, combine the partitions, then call `op.summarize_audit(scored_dataset, "audit.json")`. Each hit counts toward one winning benchmark. Rates use all input rows as the denominator. Score percentiles use the lower edges of 20,000 bins over [−1, 1].

`RayDataset.process` 延迟执行，不会生成全局报告。分区运行时，开启 `audit_only` 保留全部打分结果，合并分区后再调用 `op.summarize_audit(scored_dataset, "audit.json")`。每次命中只计入最佳匹配的评测集，命中率以全部输入行为分母。分数分位数使用 [−1, 1] 上 20,000 个等宽区间的左端点估算。
