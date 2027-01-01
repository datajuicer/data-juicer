import json
import os

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Features, LargeList, List
from datasets.fingerprint import update_fingerprint
from datasets.info import DatasetInfo
from datasets.table import InMemoryTable

from data_juicer.utils.constant import Fields
from data_juicer.utils.file_utils import create_directory_if_not_exists

from ..base_op import OPERATORS, Grouper, convert_dict_list_to_list_dict


def _unbatch_arrow(table, features, fingerprint):
    """Split an Arrow table of batched samples without converting rows to Python.

    Every column must hold a non-null list per batched sample, and the lists of
    one batched sample must have the same length in every column. Returns None
    for any other table so that the caller can use the row-wise conversion.
    The new fingerprint is derived from the input one, because hashing the
    new table would serialize all of its data.
    """
    columns, lengths = {}, None
    for name in table.column_names:
        column = table.column(name)
        feature = features.get(name)
        if not isinstance(feature, (List, LargeList)) or column.null_count:
            return None
        column_lengths = pc.list_value_length(column)
        if lengths is None:
            lengths = column_lengths
        elif not pc.all(pc.equal(lengths, column_lengths), min_count=0).as_py():
            return None
        columns[name] = pc.list_flatten(column)
    if not columns:
        return None
    item_features = Features({name: features[name].feature for name in columns})
    return Dataset(
        InMemoryTable(pa.table(columns)),
        info=DatasetInfo(features=item_features),
        fingerprint=update_fingerprint(fingerprint, "naive_reverse_grouper", {}),
    )


@OPERATORS.register_module("naive_reverse_grouper")
class NaiveReverseGrouper(Grouper):
    """Split batched samples into individual samples.

    This operator processes a dataset by splitting each batched sample into
    individual samples. It also handles and optionally exports batch metadata.
    - If a sample contains 'batch_meta', it is separated and can be exported
    to a specified path.
    - The operator converts the remaining data from a dictionary of lists
    to a list of dictionaries, effectively unbatching the samples.
    - Batched samples whose fields are all lists of the same length are split
    in Arrow without converting rows to Python objects, which keeps the
    field types; other inputs are split row by row.
    - If `batch_meta_export_path` is provided, the batch metadata is written
    to this file in JSON format, one entry per line.
    - If no samples are present in the dataset, the original dataset is returned."""

    def __init__(self, batch_meta_export_path=None, *args, **kwargs):
        """
        Initialization method.

        :param batch_meta_export_path: the path to export the batch meta.
            Just drop the batch meta if it is None.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.batch_meta_export_path = batch_meta_export_path

    @staticmethod
    def _unbatch_rows(dataset):
        samples = []
        batch_metas = []
        for sample in dataset:
            if Fields.batch_meta in sample:
                batch_metas.append(sample[Fields.batch_meta])
                sample = {k: sample[k] for k in sample if k != Fields.batch_meta}
            samples.extend(convert_dict_list_to_list_dict(sample))
        return samples, batch_metas

    def process(self, dataset):
        if len(dataset) == 0:
            return dataset

        samples = None
        if isinstance(dataset, Dataset) and dataset.format["type"] is None:
            table = dataset.with_format("arrow")[:]
            batch_metas = []
            if Fields.batch_meta in table.column_names:
                if self.batch_meta_export_path is not None:
                    batch_metas = table.column(Fields.batch_meta).to_pylist()
                table = table.drop_columns([Fields.batch_meta])
            samples = _unbatch_arrow(table, dataset.features, dataset._fingerprint)
        if samples is None:
            samples, batch_metas = self._unbatch_rows(dataset)

        if self.batch_meta_export_path is not None:
            create_directory_if_not_exists(os.path.dirname(self.batch_meta_export_path))
            with open(self.batch_meta_export_path, "w") as f:
                for batch_meta in batch_metas:
                    f.write(json.dumps(batch_meta, ensure_ascii=False) + "\n")

        return samples
