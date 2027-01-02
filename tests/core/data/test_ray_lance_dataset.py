"""Integration checks for the optional Lance adapter and Ray executor."""

import importlib.util
import os
from unittest.mock import DEFAULT, MagicMock, patch

import pyarrow as pa
import pytest
import yaml
from jsonargparse import Namespace

ray = pytest.importorskip("ray")

from data_juicer.core.data.dataset_builder import DatasetBuilder  # noqa: E402
from data_juicer.core.data.load_strategy import (  # noqa: E402
    RayHdfsDataLoadStrategy,
    RayS3DataLoadStrategy,
)
from data_juicer.core.data.ray_dataset import RayDataset  # noqa: E402
from data_juicer.core.data.ray_lance import (  # noqa: E402
    RayLanceDatasink,
    RayLanceDatasource,
    _scan,
)
from data_juicer.core.ray_exporter import RayExporter  # noqa: E402
from data_juicer.utils.constant import Fields, HashKeys  # noqa: E402
from data_juicer.utils.file_utils import byte_size_to_size_str  # noqa: E402
from data_juicer.utils.lance_utils import (  # noqa: E402
    load_lance_module,
    open_lance_dataset,
    read_lance_table,
    write_lance_dataset,
)
from data_juicer.utils.lazy_loader import LazyLoader  # noqa: E402


@pytest.fixture(scope="module")
def cluster():
    owned = not ray.is_initialized()
    if owned:
        ray.init(num_cpus=4, include_dashboard=False)
    yield
    if owned:
        ray.shutdown()


@pytest.fixture
def lance():
    if importlib.util.find_spec("lance") is None:
        pytest.skip("requires pylance")
    return load_lance_module()


@pytest.fixture
def table():
    return pa.table(
        {
            "id": range(8),
            "text": [" β "] * 8,
            "images": [[bytes([i, 255])] for i in range(8)],
            "videos": pa.array([b"\x00"] * 8, type=pa.large_binary()),
            "audios": [b"sound"] * 8,
            "embedding": pa.array([[i] * 128 for i in range(8)], type=pa.list_(pa.float32(), 128)),
            Fields.stats: [{"quality": i, "tags": [str(i)]} for i in range(8)],
            HashKeys.hash: ["abc"] * 8,
        }
    )


def collect(dataset):
    return pa.concat_tables(list(dataset.iter_batches(batch_format="pyarrow", batch_size=None))).sort_by("id")


@pytest.mark.parametrize(
    "get_tasks",
    [
        lambda source: source.get_read_tasks(2),
        lambda source: source.get_read_tasks(2, None, ray.data.DataContext.get_current()),
        lambda source: source.get_read_tasks(2, data_context=ray.data.DataContext.get_current()),
    ],
    ids=["no-context", "positional-context", "keyword-context"],
)
def test_read_task_callbacks(lance, table, tmp_path, get_tasks):
    path = tmp_path / "read.lance"
    lance.write_dataset(table, path, max_rows_per_file=4, max_rows_per_group=4)
    tasks = get_tasks(RayLanceDatasource(path))
    assert pa.concat_tables([block for task in tasks for block in task()]).equals(table)


@pytest.mark.parametrize(
    "start",
    [
        lambda sink, schema: sink.on_write_start(),
        lambda sink, schema: sink.on_write_start(schema),
        lambda sink, schema: sink.on_write_start(schema=schema),
        lambda sink, schema: sink.on_write_start(data_context=ray.data.DataContext.get_current()),
    ],
    ids=["no-args", "positional-schema", "keyword-schema", "keyword-context"],
)
def test_write_start_callbacks(lance, table, tmp_path, start):
    path = tmp_path / "write.lance"
    explicit = table.schema.with_metadata({"source": "user"})
    sink = RayLanceDatasink(path, schema=explicit)
    start(sink, table.schema)
    assert sink.schema.equals(explicit, check_metadata=True)
    sink.on_write_complete([sink.write([table], None)])
    assert read_lance_table(path).equals(table)


def test_projection_filter_and_snapshot(lance, cluster, table, tmp_path):
    path = str(tmp_path / "data.lance")
    lance.write_dataset(table, path, max_rows_per_file=2, max_rows_per_group=2)
    options = {"filter": "id >= 2", "columns": ["text", "id"], "batch_size": 1, "use_scalar_index": False}
    source = RayLanceDatasource(path, scanner_options=options)
    tasks = source.get_read_tasks(3)
    assert len(tasks) == 3
    dataset = RayDataset.read("lance", path, scanner_options=options, override_num_blocks=4, concurrency=2)
    assert dataset.columns() == ["text", "id"]
    lance.write_dataset(table.slice(0, 1), path, mode="overwrite")
    assert source.resolved_version == 1
    expected = table.slice(2).select(["text", "id"])
    assert collect(dataset).equals(expected)
    with patch.object(lance.LanceDataset, "scanner", autospec=True, side_effect=lance.LanceDataset.scanner) as spy:
        blocks = [block for task in tasks for block in task()]
        assert pa.concat_tables(blocks).sort_by("id").equals(expected)
        for call in spy.call_args_list:
            assert call.kwargs["columns"] == ["text", "id"]
            assert call.kwargs["filter"] == "id >= 2"
            assert call.kwargs["fragments"]
        assert spy.call_count == 3
    assert "fragments" not in options
    scan = dict(version=1, limit=3, offset=2, filter="id >= 1", scan_in_order=True)
    assert len(RayLanceDatasource(path, **scan).get_read_tasks(4)) == 1
    assert collect(RayDataset.read_lance(path, **scan)).equals(read_lance_table(path, **scan))
    with pytest.raises(ValueError):
        RayDataset.read_lance(path, columns=["absent"])


def test_count_from_fragment_metadata(lance, cluster, table, tmp_path):
    path = tmp_path / "count.lance"
    ds = lance.write_dataset(table, path, max_rows_per_file=2, max_rows_per_group=2)
    ds.delete("id = 1")
    tasks = RayLanceDatasource(path).get_read_tasks(2)
    assert len(tasks) == 2
    counts = [task.metadata.num_rows for task in tasks]

    # Ray workers run in separate processes, so a driver-only mock would miss scans.
    calls = tmp_path / "scan_calls"
    calls.touch()

    def track_scan(*args, **kwargs):
        with calls.open("a") as log:
            log.write("scan\n")
        return _scan(*args, **kwargs)

    with patch("data_juicer.core.data.ray_lance._scan", track_scan):
        assert RayDataset.read_lance(path).count() == 7
    call_count = len(calls.read_text().splitlines())
    assert call_count == 0, f"{call_count} scans with task row counts {counts}"
    assert sum(counts) == 7


@pytest.mark.parametrize(
    "options, expected",
    [({"filter": "id >= 2"}, 6), ({"limit": 3}, 3), ({"offset": 2}, 6), ({"limit": 3, "offset": 2}, 3)],
)
def test_count_with_scanner_options(lance, cluster, table, tmp_path, options, expected):
    path = tmp_path / "count.lance"
    lance.write_dataset(table, path, max_rows_per_file=2, max_rows_per_group=2)
    tasks = RayLanceDatasource(path, scanner_options=options).get_read_tasks(2)
    assert all(task.metadata.num_rows is None for task in tasks)
    assert RayDataset.read_lance(path, scanner_options=options).count() == expected


def test_retry(lance, table, tmp_path):
    path = str(tmp_path / "retry.lance")
    ds = lance.write_dataset(table, path)
    task = RayLanceDatasource(path).get_read_tasks(1)[0]
    with patch("data_juicer.core.data.ray_lance.open_lance_dataset", side_effect=[OSError("LanceError(IO)"), ds]):
        assert pa.concat_tables(list(task())).equals(table)


def test_retry_partial_stream(lance, table, tmp_path):
    path = tmp_path / "partial.lance"
    ds = lance.write_dataset(table, path)
    task = RayLanceDatasource(path).get_read_tasks(1)[0]
    partial = MagicMock()

    def interrupted():
        yield table.slice(0, 3).to_batches()[0]
        raise OSError("LanceError(IO)")

    partial.scanner.return_value.to_reader.return_value = interrupted()
    with patch("data_juicer.core.data.ray_lance.open_lance_dataset", side_effect=[partial, ds]):
        assert pa.concat_tables(list(task())).equals(table)


def test_builder(lance, cluster, table, tmp_path):
    path = str(tmp_path / "in.lance")
    lance.write_dataset(table, path)
    cfg = Namespace(dataset_path=path + "/", load_dataset_kwargs={"columns": ["id", "images"], "num_proc": 3})
    with patch("os.listdir", wraps=os.listdir) as listing:
        ds = DatasetBuilder(cfg, "ray").load_dataset()
        assert not any(c.args and c.args[0] in (path, path + "/") for c in listing.call_args_list)
    assert collect(ds.data).equals(table.select(["id", "images"]))
    cfg.dataset_path = None
    cfg.dataset = {"configs": [dict(type="lance", path=path, columns=["id"], version=1, override_num_blocks=1)]}
    builder = DatasetBuilder(cfg, "ray")
    assert builder.load_dataset().data.columns() == ["id"]
    assert collect(builder.load_dataset(columns=["id", "text"]).data).equals(table.select(["id", "text"]))


@pytest.mark.parametrize("source_type", ["local", "lance"])
@pytest.mark.parametrize("prefix", ["file://", "FILE://LOCALHOST"])
def test_file_uri_media_paths(lance, cluster, tmp_path, source_type, prefix):
    path = tmp_path / "my lance dir" / "data.lance"
    uri = path.as_uri().replace("file://", prefix) + "/"
    rows = [None, ["a.jpg", None], [], [None, "b.jpg"]]
    table = pa.table(
        {
            "id": range(len(rows)),
            "images": pa.array(rows, type=pa.list_(pa.string())),
            "videos": pa.array(rows, type=pa.list_(pa.large_string())),
        }
    )
    RayExporter(uri).export(ray.data.from_arrow(table))
    assert read_lance_table(path).equals(table)
    cfg = Namespace(dataset={"configs": [dict(type=source_type, path=uri)]})
    data = DatasetBuilder(cfg, "ray").load_dataset().data
    expected = [None, [str(path / "a.jpg"), None], [], [None, str(path / "b.jpg")]]
    resolved = collect(data)
    assert resolved.schema.equals(table.schema)
    for key in ("images", "videos"):
        assert resolved[key].to_pylist() == expected


def test_media_paths(cluster, table, tmp_path):
    ds = ray.data.from_arrow(table)
    path = str(tmp_path / "data.lance")
    assert RayDataset(ds, path).data is ds
    assert RayDataset(ds, path, Namespace()).data is ds
    paths = pa.table({"images": pa.array([["image.jpg", None]], type=pa.large_list(pa.large_string()))})
    resolved = RayDataset(ray.data.from_arrow(paths), path, Namespace()).data
    assert resolved.take(1)[0]["images"] == [os.path.join(path, "image.jpg"), None]


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/data/shards/", "/data/shards/a.jpg"),
        ("s3://bucket/shards/", "s3://bucket/shards/a.jpg"),
        ("/data/input.jsonl", "/data/a.jpg"),
        ("/tmp/dir/data.lance/", "/tmp/dir/data.lance/a.jpg"),
        ("s3://bucket/data.lance", "s3://bucket/data.lance/a.jpg"),
        ("s3://bucket/data.lance/", "s3://bucket/data.lance/a.jpg"),
    ],
)
def test_media_path_roots(cluster, path, expected):
    data = ray.data.from_arrow(pa.table({"images": [["a.jpg"]]}))
    resolved = RayDataset(data, path, Namespace()).data
    assert resolved.take(1)[0]["images"] == [expected]


@pytest.mark.parametrize("image", ["image.jpg", b"\xff\x00"])
def test_pandas_media_lists(cluster, tmp_path, image):
    import pandas as pd

    with patch.object(ray.data.DataContext.get_current(), "enable_pandas_block", True):
        data = ray.data.from_pandas(pd.DataFrame({"images": [[image, None]]}))
        ds = RayDataset(data, dataset_path=str(tmp_path / "input.jsonl"), cfg=Namespace())
        expected = str(tmp_path / image) if isinstance(image, str) else image
        assert ds.data.take(1)[0]["images"] == [expected, None]


@pytest.mark.parametrize(
    "dtype, image",
    [
        (pa.list_(pa.string(), 2), ["a.jpg", None]),
        (pa.dictionary(pa.int32(), pa.string()), "a.jpg"),
        (pa.list_(pa.dictionary(pa.int32(), pa.string())), ["a.jpg", None]),
        (pa.list_(pa.binary(), 2), [b"\xff", None]),
        (pa.dictionary(pa.int32(), pa.binary()), b"\xff"),
    ],
)
def test_parquet_media_paths(cluster, tmp_path, dtype, image):
    import pyarrow.parquet as pq

    path = str(tmp_path / "input.parquet")
    # Older Parquet readers cannot round-trip null fixed-size list rows.
    rows = [image] if pa.types.is_fixed_size_list(dtype) else [image, None]
    pq.write_table(pa.table({"images": pa.array(rows, type=dtype)}), path)
    data = ray.data.read_parquet(path, override_num_blocks=1)
    resolved = RayDataset(data, path, Namespace()).data
    images = pa.concat_tables(list(resolved.iter_batches(batch_format="pyarrow")))["images"]
    assert images.type == dtype
    if pa.types.is_binary(dtype.value_type):
        assert resolved is data
        expected = image
    else:
        absolute = str(tmp_path / "a.jpg")
        expected = [absolute, None] if isinstance(image, list) else absolute
    assert images.to_pylist() == [expected, *rows[1:]]


def test_sliced_nested_write(lance, cluster, tmp_path):
    path = tmp_path / "slice.lance"
    table = pa.table({"id": range(8), "meta": [{"nested": {"tags": [str(i)]}} for i in range(8)]})
    data = ray.data.from_arrow(table).map_batches(
        lambda batch: batch.slice(5, 1), batch_format="pyarrow", zero_copy_batch=True, batch_size=None
    )
    RayDataset(data).to_lance(path)
    assert read_lance_table(path).equals(table.slice(5, 1))


def test_cross_engine_versions(lance, cluster, table, tmp_path):
    from datasets import Dataset

    path = tmp_path / "out.lance"
    ds = RayDataset(ray.data.from_arrow([table.slice(0, 4), table.slice(4)]))
    result = ds.to_lance(path, mode="create", max_rows_per_file=2, max_rows_per_group=2, concurrency=2)
    assert result.version == 1
    assert len(result.get_fragments()) >= 4
    with pytest.raises(FileExistsError):
        ds.to_lance(path, mode="create")
    delta = table.slice(0, 2)
    RayExporter(path.as_uri() + "/", keep_hashes_in_res_ds=True, mode="overwrite").export(ray.data.from_arrow(delta))
    ds.to_lance(path, mode="append")
    assert lance.dataset(path).version == 3
    assert read_lance_table(path, version=1).sort_by("id").equals(table)
    assert read_lance_table(path, version=2).equals(delta)
    assert read_lance_table(path, version=3).sort_by("id").equals(pa.concat_tables([delta, table]).sort_by("id"))
    other = tmp_path / "standalone.lance"
    write_lance_dataset(Dataset(table), other)
    assert collect(RayDataset.read_lance(other, version=1)).equals(table)


def test_staging_and_commit(lance, tmp_path):
    path = tmp_path / "atomic.lance"
    table = pa.table({"id": range(4)})
    sink = RayLanceDatasink(path, data_storage_version="stable", schema=table.schema)
    sink.on_write_start()
    first = sink.write([table.slice(0, 2).to_pandas()], None)
    second = sink.write([table.slice(2)], None)
    assert not list(path.glob("_versions/*.manifest"))
    sink.on_write_complete([first, second])
    assert sink.committed_dataset.version == 1
    assert read_lance_table(path).equals(table)
    overwrite = RayLanceDatasink(path)
    overwrite.on_write_start()
    assert overwrite.read_version == 1
    pending = overwrite.write([table.slice(0, 1)], None)
    assert read_lance_table(path).equals(table)
    overwrite.on_write_complete([pending])
    assert read_lance_table(path).equals(table.slice(0, 1))
    assert read_lance_table(path, version=1).equals(table)


def _stage_concurrent_writes(path, mode, first_table, second_table):
    first = RayLanceDatasink(path, mode=mode)
    second = RayLanceDatasink(path, mode=mode)
    first.on_write_start()
    second.on_write_start()
    first_result = first.write([first_table], None)
    second_result = second.write([second_table], None)
    first.on_write_complete([first_result])
    assert first.committed_dataset.version == 1
    return second, second_result


@pytest.mark.parametrize("mode", ["create", "append"])
@pytest.mark.parametrize("stale_probe", [False, True])
def test_concurrent_initial_writes(lance, table, tmp_path, mode, stale_probe):
    path = tmp_path / "race.lance"
    first = table.slice(0, 4)
    second, result = _stage_concurrent_writes(path, mode, first, table.slice(4))
    with patch("data_juicer.core.data.ray_lance.open_lance_dataset", wraps=open_lance_dataset) as probe:
        if stale_probe:
            # Hide v1 only for the pre-check. Let Lance reject the real conflicting commit.
            probe.side_effect = [FileNotFoundError, DEFAULT]
        if mode == "create":
            with pytest.raises(FileExistsError) as error:
                second.on_write_complete([result])
            assert lance.dataset(path).version == 1
            assert read_lance_table(path).equals(first)
            if stale_probe:
                assert error.value.__cause__ is not None
        else:
            second.on_write_complete([result])
            assert second.committed_dataset.version == 2
            assert read_lance_table(path).equals(table)
        if stale_probe:
            assert probe.call_count == 2
    assert read_lance_table(path, version=1).equals(first)


def test_concurrent_initial_append_schema_mismatch(lance, table, tmp_path):
    path = tmp_path / "race.lance"
    first = table.slice(0, 4)
    second, result = _stage_concurrent_writes(path, "append", first, table.slice(4).select(["id"]))
    with pytest.raises(ValueError, match="Lance append schema differs from existing dataset"):
        second.on_write_complete([result])
    assert lance.dataset(path).version == 1
    assert read_lance_table(path).equals(first)


@pytest.mark.parametrize("export_type", ["lance", "LANCE"])
def test_explicit_export_type(lance, cluster, tmp_path, export_type):
    path = tmp_path / "result"
    exporter = RayExporter(path, export_type=export_type)
    assert exporter.export_format == "lance"
    assert exporter.max_shard_size_str == byte_size_to_size_str(0)
    table = pa.table({"id": [1, 2]})
    exporter.export(ray.data.from_arrow(table))
    assert read_lance_table(path).equals(table)


def test_export_flags(lance, cluster, table, tmp_path):
    path = str(tmp_path / "out")
    RayExporter(path, export_type="lance", mode="append", keep_stats_in_res_ds=False).export(ray.data.from_arrow(table))
    assert read_lance_table(path).equals(table.drop([Fields.stats, HashKeys.hash]))
    target = str(tmp_path / "output.LANCE")
    RayExporter(target + "/", keep_hashes_in_res_ds=True, min_rows_per_file=2).export(ray.data.from_arrow(table))
    assert read_lance_table(target).equals(table)


def test_empty(lance, cluster, table, tmp_path):
    path = str(tmp_path / "empty.lance")
    ds = ray.data.from_arrow(table.slice(0, 0))
    RayExporter(path, keep_hashes_in_res_ds=True).export(ds)
    assert read_lance_table(path).equals(table.slice(0, 0))
    projected = RayDataset.read_lance(path, columns=["id"])
    assert projected.columns() == ["id"]
    assert projected.count() == 0
    RayDataset(ds).to_lance(path, mode="append")
    assert lance.dataset(path).version == 2
    target = tmp_path / "blank.lance"
    with pytest.raises(ValueError, match="schema-less"):
        RayExporter(str(target)).export(ray.data.from_items([]))
    assert not target.exists()
    RayDataset(ray.data.from_items([])).to_lance(target, schema=table.schema)
    assert read_lance_table(target).equals(table.slice(0, 0))


def test_empty_projection_roundtrip(lance, cluster, table, tmp_path):
    source = tmp_path / "typed.lance"
    lance.write_dataset(table.slice(0, 0), source)
    ds = RayDataset.read_lance(source, columns=["images", "id"])
    target = tmp_path / "copy.lance"
    RayDataset(ds).to_lance(target)
    assert read_lance_table(target).equals(table.select(["images", "id"]).slice(0, 0))


@pytest.mark.parametrize("mode", ["create", "overwrite", "append"])
def test_missing_remote_target(mode):
    uri = "s3://bucket/new.lance"
    sink = RayLanceDatasink(uri, mode=mode)
    with (
        patch("data_juicer.core.data.ray_lance.load_lance_module"),
        patch("data_juicer.core.data.ray_lance.open_lance_dataset", side_effect=FileNotFoundError) as probe,
    ):
        sink.on_write_start()
        probe.assert_called_once_with(uri, storage_options=None)
    assert sink.read_version is None


def test_bad_target(lance, tmp_path):
    path = tmp_path / "file.lance"
    path.touch()
    with pytest.raises(ValueError, match="directory"):
        RayLanceDatasink(path).on_write_start()
    with pytest.raises(FileExistsError):
        RayLanceDatasink(tmp_path, mode="create").on_write_start()


@pytest.mark.parametrize(
    "options",
    [
        dict(export_shard_size=1),
        dict(encrypt_before_export=True),
        dict(mode="delete"),
        dict(concurrency=0),
        dict(ray_remote_args=[]),
        dict(min_rows_per_file=False),
        dict(max_rows_per_group=-1),
        dict(filesystem="bad"),
    ],
)
def test_invalid_write(options):
    with pytest.raises(ValueError):
        RayExporter("test.lance", **options)


@pytest.mark.parametrize(
    "options",
    [
        dict(columns="x"),
        dict(version=0),
        dict(limit=-1),
        dict(scanner_options={"bad": True}),
        dict(scanner_options={"filter": "id < 1"}, filter="id > 1"),
    ],
)
def test_invalid_read(options):
    with pytest.raises(ValueError):
        RayLanceDatasource("test.lance", **options)


def test_cloud():
    path = "s3://bucket/path.lance/"
    native = {"aws_region": "native"}
    args = dict(endpoint_url="endpoint", storage_options=native)
    expected = dict(
        aws_access_key_id="key",
        aws_secret_access_key="secret",
        aws_session_token="token",
        aws_region="native",
        aws_endpoint="endpoint",
    )
    with (
        patch("data_juicer.utils.s3_utils.get_aws_credentials", return_value=("key", "secret", "token", "region")),
        patch.object(RayDataset, "read_lance") as read,
        patch("data_juicer.core.data.ray_lance.write_lance_ray_dataset") as write,
    ):
        RayS3DataLoadStrategy(dict(path=path, **args), Namespace(load_dataset_kwargs={"version": 2})).load_data()
        assert read.call_args.kwargs == dict(storage_options=expected, version=2)
        RayExporter(path, **args).export(MagicMock())
        assert write.call_args.kwargs == dict(storage_options=expected, mode="overwrite")
        assert native == {"aws_region": "native"}
    with pytest.raises(ValueError, match="Supported schemes"):
        RayHdfsDataLoadStrategy({"path": "hdfs://cluster/data.lance"}, None).load_data()


def test_missing_dependency(tmp_path):
    with (
        patch.object(LazyLoader, "_install_package") as install,
        patch("data_juicer.utils.lance_utils._LANCE_LOADER._load", side_effect=ModuleNotFoundError(name="lance")),
    ):
        for call in [lambda: RayDataset.read_lance(tmp_path), lambda: RayDataset(MagicMock()).to_lance(tmp_path)]:
            with pytest.raises(ImportError, match="pip install pylance.*uv pip install pylance"):
                call()
        install.assert_not_called()


def test_executor(lance, cluster, tmp_path):
    from data_juicer.config import init_configs
    from data_juicer.core.executor.ray_executor import RayExecutor

    source = str(tmp_path / "in.lance")
    out = str(tmp_path / "result.lance")
    lance.write_dataset(pa.table({"text": ["  Alpha ", " β "], "images": [b"one", b"two"]}), source)
    recipe = tmp_path / "job.yaml"
    recipe.write_text(
        yaml.safe_dump(
            dict(
                dataset_path=source,
                export_path=out,
                work_dir=str(tmp_path / "job"),
                np=1,
                override_num_blocks=1,
                use_cache=False,
                use_checkpoint=False,
                open_monitor=False,
                executor_type="ray",
                process=[{"whitespace_normalization_mapper": {}}],
            )
        )
    )
    cfg = init_configs(["--config", str(recipe)], load_configs_only=True)
    RayExecutor(cfg).run()
    written = read_lance_table(out)
    assert written["text"].to_pylist() == ["Alpha", "β"]
    assert written["images"].to_pylist() == [b"one", b"two"]
