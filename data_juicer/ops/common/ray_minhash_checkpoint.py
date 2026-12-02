"""Write and validate the UID checkpoint used by the automatic Ray MinHash operators."""

import pyarrow as pa

from data_juicer.utils.lazy_loader import LazyLoader

ray = LazyLoader("ray")


def write_uid_checkpoint(dataset, path, *, parquet_options=None, ray_remote_args=None):
    from ray.data._internal.datasource.parquet_datasink import ParquetDatasink

    # The public write API returns None. The sink callback distinguishes a
    # successful zero-row write from a nonempty checkpoint with missing files.
    class UIDCheckpointDatasink(ParquetDatasink):
        def on_write_complete(self, write_result):
            super().on_write_complete(write_result)
            self.rows_written = write_result.num_rows

        def get_name(self):
            return "Parquet"

    sink = UIDCheckpointDatasink(path, arrow_parquet_args=parquet_options)
    dataset.write_datasink(sink, ray_remote_args=ray_remote_args)
    return sink.rows_written


def empty_checkpoint_result(dataset, error_budget):
    if error_budget != 0:
        # The caller's input is already materialized under its error budget.
        return dataset
    known_schema = dataset.schema(fetch_if_missing=False)
    schema = known_schema.base_schema if known_schema is not None else None
    table = schema.empty_table() if isinstance(schema, pa.Schema) else pa.table({})
    empty = ray.data.from_arrow(table)
    empty.context.max_errored_blocks = error_budget
    return empty
