# DJ 服务化

为了进一步提升Data-Juicer用户体验，我们新增了基于 API 的服务功能（Service API）和 MCP 服务，使用户能够以更便捷的方式集成和使用 Data-Juicer 的强大算子池。通过服务功能，用户无需深入了解框架的底层实现细节，即可快速构建数据处理流水线，并与现有系统无缝对接。用户也可通过该服务实现不同project之间的环境隔离。本文档将详细介绍如何启动和使用这两种服务功能，帮助您快速上手并充分发挥 Data-Juicer 的潜力。

## API服务化
### 启动服务
执行如下代码：
```bash
uvicorn service:app
```

### API调用
API支持调用Data-Juicer所有`__init__.py`中的函数和类（调用类的某个函数）。函数调用GET调用，类通过POST调用。

#### 协议

#### url路径
采用GET调用函数，url路径与Data-Juicer库中函数引用路径一致，如`from data_juicer.config import init_configs`对应路径为`data_juicer/config/init_configs`。采用POST调用类的某个函数，url路径与Data-Juicer库中类路径拼接上函数名，如调用`TextLengthFIlter`算子的`compute_stats_batched`函数，对应路径为`data_juicer/ops/filter/TextLengthFilter/compute_stats_batched`。

##### 参数
进行GET和POST调用时，会自动将参数转化为list，同时，查询参数不支持字典传输。于是，如果传递的参数的value是list或dict，我们统一用`json.dumps`传输，并在前面添加特殊符号`<json_dumps>`与一般的string进行区分。

##### 特例
1. 针对`cfg`参数，我们默认采用`json.dumps`传输，无需添加特殊符号`<json_dumps>`。
2. 针对`dataset`参数，允许用户传输`dataset`在服务器上的路径，sever将加载dataset。
3. 允许用户设定`skip_return`参数，为`True`时将不返回函数调用的结果，避免一些网络无法传输带来的错误。

#### 函数调用
采用GET调用，url路径与Data-Juicer库中函数引用路径一致，查询参数用来传递函数的参数。

例如，可用如下python代码调用Data-Juicer的参数init函数`init_configs`，获取Data-Juicer所有参数。

```python
import requests
import json

json_prefix = '<json_dumps>'
url = 'http://localhost:8000/data_juicer/config/init_configs'
params = {"args": json_prefix + json.dumps(['--config', './demos/process_simple/process.yaml'])}
response = requests.get(url, params=params)
print(json.loads(response.text))
```

对应的curl代码如下：

```bash
curl -G "http://localhost:8000/data_juicer/config/init_configs" \
     --data-urlencode "args=--config" \
     --data-urlencode "args=./demos/process_simple/process.yaml"
```

#### 类的函数调用
采用POST调用，url路径与Data-Juicer库中类路径拼接上函数名，查询参数用来传递函数的参数，JSON字段用来传递类构造函数所需参数。

例如，可用如下python代码调用Data-Juicer的`TextLengthFIlter`算子。
```python
import requests
import json

json_prefix = '<json_dumps>'
url = 'http://localhost:8000/data_juicer/ops/filter/TextLengthFilter/compute_stats_batched'
params = {'samples': json_prefix + json.dumps({'text': ['12345', '123'], '__dj__stats__': [{}, {}]})}
init_json = {'min_len': 4, 'max_len': 10}
response = requests.post(url, params=params, json=init_json)
print(json.loads(response.text))
```

对应的curl代码如下：

```bash
curl -X POST \
  "http://localhost:8000/data_juicer/ops/filter/TextLengthFilter/compute_stats_batched?samples=%3Cjson_dumps%3E%7B%22text%22%3A%20%5B%2212345%22%2C%20%22123%22%5D%2C%20%22__dj__stats__%22%3A%20%5B%7B%7D%2C%20%7B%7D%5D%7D" \
  -H "Content-Type: application/json" \
  -d '{"min_len": 4, "max_len": 10}'
```


注：如果需要调用`Executor`类或`Analyzer`类的`run`函数进行数据处理和数据分析，需要先调用`init_configs`或`get_init_configs`函数获取完整的Data-Juicer参数来构造这两个类。具体可参考如下演示。

### 演示
我们结合[AgentScope](https://github.com/agentscope-ai/agentscope)实现了用户通过自然语言调用Data-Juicer算子进行数据清洗的功能，算子采用API服务的方式进行调用。具体代码请参考[这里](../demos/api_service)。

## MCP服务器

```bash
uv pip install 'py-data-juicer[tools]'
dj-mcp
```

默认使用 Streamable HTTP，地址为 `http://127.0.0.1:8080/mcp`，可用 `--port` 修改端口。由客户端启动本地进程时，使用 stdio 配置。

```json
{"mcpServers":{"data-juicer":{"command":"dj-mcp","args":["--transport","stdio"]}}}
```

仅将服务提供给受信任的客户端。配方拥有服务进程的文件和网络访问能力，日志和样本追踪可能包含敏感信息。

1. 调用 `overview` 了解 Python 能力。当前服务实际开放的操作以 MCP 工具列表为准。
2. 用 `ops_search` 搜索算子，传入配方的 `executor_type` 可在排序前筛选兼容算子，调用 `ops_describe` 并传入 `include_common=true` 查看完整参数。用 `config_list` 枚举字段，沿 `config_describe` 返回的 `option_keys` 查询嵌套选项。
3. 向 `recipe_validate` 传入配方对象。设置 `operation` 为 `analysis` 可提前识别不产生统计或标签的步骤。即使状态是 `valid`，也要检查告警。
4. 调用 `recipe_dependencies` 查看服务端解释器中的直接依赖。此工具只读，无法远程安装依赖。
5. 将同一份 `source` 传给 `recipe_run` 或 `recipe_analyze`。每次调用在独立解释器中运行，完成后返回结果。

工作进程失败时，检查 `isError`，从 `structuredContent` 读取 `stage`、`error_type` 和 `error`。若阶段为 `configuration`，修正配方后重新校验。若为 `execution`，响应包含 `job_id` 和 `work_dir`，重试前可用该目录查询 `job_status`。尚未记录事件时状态可能为 `unknown`。若为 `worker`，检查 `exit_code` 和服务日志，确认是否已写入部分输出。启动工作进程前拒绝的请求可能只有文本错误。

```json
{"source":{"dataset_path":"input.jsonl","process":[{"text_length_filter":{"min_len":10}}]}}
```

返回值含 `job_id` 和 `work_dir`。用该目录调用 `job_status`、`job_events`、`job_logs`、`job_metrics` 和 `job_traces`。事先指定作业 ID 后也可以在运行中查询。分析报告见状态结果的 `artifacts`。进程是否存活需在执行环境确认。

处理前在配方中设置 `open_tracer: true`，可用 `job_traces` 查看过滤器丢弃的样本。`trace_num` 默认每个算子最多记录 10 条。样本数不能用作过滤总数。Ray 去重步骤不会生成重复样本对。

作业目录相对于 `--job-root` 解析，默认根目录为 `outputs`。绝对作业目录必须位于根目录内。默认使用单进程，导出到 `<root>/{job_id}/processed_data.jsonl`。根目录限制作业查询范围，配方显式指定的输入和导出路径仍可访问其他位置。

算子插件需预先安装到服务环境。可通过 `DJ_OPS_LIST_PATH` 指定算子名单文件，每行一个名称。服务在搜索排名前筛选候选项，也会核对配方步骤。旧版 `recipe-flow` 和 `granular-ops` 模式保留原工具名供迁移，新客户端可省略模式名。
