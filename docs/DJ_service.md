# DJ Service

To further enhance the user experience of Data-Juicer, we have introduced a new service features based on API (Service API) and a MCP server, This enables users to integrate and utilize Data-Juicer's powerful operator pool in a more convenient way. With these service features, users can quickly build data processing pipelines without needing to delve into the underlying implementation details of the framework, and seamlessly integrate with existing systems. Additionally, users can achieve environment isolation between different projects through this service. This document will provide a detailed explanation of how to launch and use this service feature, helping you get started quickly and fully leverage the potential of Data-Juicer.

## API Service
### Start the Service
Run the following code:
```bash
uvicorn service:app
```

### API Calls
The API supports calling all functions and classes in Data-Juicer's `__init__.py` (including calling specific functions of a class). Functions are called via GET, while classes are called via POST.

#### Protocol

##### URL Path
For GET requests to call functions, the URL path corresponds to the function reference path in the Data-Juicer library. For example, `from data_juicer.config import init_configs` maps to the path `data_juicer/config/init_configs`. For POST requests to call a specific function of a class, the URL path is constructed by appending the function name to the class path in the Data-Juicer library. For instance, calling the `compute_stats_batched` function of the `TextLengthFilter` operator corresponds to the path `data_juicer/ops/filter/TextLengthFilter/compute_stats_batched`.

##### Parameters
When making GET and POST calls, parameters are automatically converted into lists. Additionally, query parameters do not support dictionary transmission. Therefore, if the value of a parameter is a list or dictionary, we uniformly transmit it using `json.dumps` and prepend a special symbol `<json_dumps>` to distinguish it from regular strings.

##### Special Cases
1. For the `cfg` parameter, we default to transmitting it using `json.dumps`, without needing to prepend the special symbol `<json_dumps>`.
2. For the `dataset` parameter, users can pass the path of the dataset on the server, and the server will load the dataset.
3. Users can set the `skip_return` parameter. When set to `True`, the result of the function call will not be returned, avoiding errors caused by network transmission issues.

#### Function Calls
GET requests are used for function calls, with the URL path corresponding to the function reference path in the Data-Juicer library. Query parameters are used to pass the function arguments.

For example, the following Python code can be used to call Data-Juicer's `init_configs` function to retrieve all parameters of Data-Juicer:

```python
import requests
import json

json_prefix = '<json_dumps>'
url = 'http://localhost:8000/data_juicer/config/init_configs'
params = {"args": json_prefix + json.dumps(['--config', './demos/process_simple/process.yaml'])}
response = requests.get(url, params=params)
print(json.loads(response.text))
```

The corresponding curl command is as follows:

```bash
curl -G "http://localhost:8000/data_juicer/config/init_configs" \
     --data-urlencode "args=--config" \
     --data-urlencode "args=./demos/process_simple/process.yaml"
```

#### Class Function Calls
POST requests are used for class function calls, with the URL path constructed by appending the function name to the class path in the Data-Juicer library. Query parameters are used to pass the function arguments, while JSON fields are used to pass the arguments required for the class constructor.

For example, the following Python code can be used to call Data-Juicer's `TextLengthFilter` operator:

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

The corresponding curl command is as follows:

```bash
curl -X POST \
  "http://localhost:8000/data_juicer/ops/filter/TextLengthFilter/compute_stats_batched?samples=%3Cjson_dumps%3E%7B%22text%22%3A%20%5B%2212345%22%2C%20%22123%22%5D%2C%20%22__dj__stats__%22%3A%20%5B%7B%7D%2C%20%7B%7D%5D%7D" \
  -H "Content-Type: application/json" \
  -d '{"min_len": 4, "max_len": 10}'
```

**Note**: If you need to call the `run` function of the `Executor` or `Analyzer` classes for data processing and data analysis, you must first call the `init_configs` or `get_init_configs` function to obtain the complete Data-Juicer parameters to construct these two classes. For more details, refer to the demonstration below.

### Demonstration
We have integrated [AgentScope](https://github.com/agentscope-ai/agentscope) to enable users to invoke Data-Juicer operators for data cleaning through natural language. The operators are invoked via an API service. For the specific code, please refer to [here](../demos/api_service).

## MCP Server

```bash
uv pip install 'py-data-juicer[tools]'
dj-mcp
```

The default is Streamable HTTP at `http://127.0.0.1:8080/mcp`. Change the port with `--port`. For a client that launches a local server, configure stdio.

```json
{"mcpServers":{"data-juicer":{"command":"dj-mcp","args":["--transport","stdio"]}}}
```

Use a trusted environment. Recipes run with the server user's file and network access. Job logs and sample traces can contain sensitive data.

1. Call `overview` for Python capabilities. Use the MCP tool list for the operations exposed by this server.
2. Pass the recipe’s `executor_type` to `ops_search` to filter compatible operators before ranking. Then use `ops_describe` with `include_common=true`. Follow `option_keys` from `config_describe` to inspect nested choices. Use `config_list` to enumerate fields.
3. Send an inline object to `recipe_validate`. Set `operation` to `analysis` to identify steps that produce no statistics or tags. Check warnings even when the status is `valid`.
4. Call `recipe_dependencies` with the same inline object to inspect direct dependencies in the server interpreter. This tool cannot install packages.
5. Pass the same `source` to `recipe_run` or `recipe_analyze`. Each call runs in a separate interpreter and waits for completion.

If the worker fails, check `isError` and read `stage`, `error_type` and `error` from `structuredContent`. For `configuration`, correct the recipe and validate again. For `execution`, pass the returned `work_dir` to `job_status` before retrying. The response also includes `job_id`. Status can be `unknown` if no events were recorded. For `worker`, check `exit_code` and the server log. Do not assume that no output was written. Errors rejected before a worker starts may only have text.

```json
{"source":{"dataset_path":"input.jsonl","process":[{"text_length_filter":{"min_len":10}}]}}
```

The response includes `job_id` and `work_dir`. Use that directory with `job_status`, `job_events`, `job_logs`, `job_metrics` and `job_traces`. Use a known job ID to query while it runs. For analysis, check the status artifacts for reports. A recorded event alone cannot establish process liveness.

Set `open_tracer: true` before processing to inspect rejected filter samples with `job_traces`. The default `trace_num` caps collection at 10 samples per operator. Sample counts do not measure total removals. Ray deduplication does not emit duplicate pairs.

Job directories are relative to `--job-root` (default `outputs`). Absolute job directories must be inside it. The default export path is `<root>/{job_id}/processed_data.jsonl`, with one process by default. The root limits job queries. Explicit recipe inputs and exports can use other server paths.

Install operator plugins in the server environment. An optional `DJ_OPS_LIST_PATH` file selects operators by name, one per line, before ranking. The server also checks submitted steps. The legacy `recipe-flow` and `granular-ops` modes keep their previous tool names for migration. New clients can omit the mode.
