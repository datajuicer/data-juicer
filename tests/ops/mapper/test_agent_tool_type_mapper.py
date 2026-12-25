# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import pyarrow as pa
from datasets import List, Value

from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper.agent_tool_type_mapper import AgentToolTypeMapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class AgentToolTypeMapperTest(DataJuicerTestCaseBase):
    def test_sets_empty_fields_when_meta_or_tool_list_is_missing(self):
        op = AgentToolTypeMapper()

        out = op.process_single({})
        self.assertIn(Fields.meta, out)
        self.assertIsNone(out[Fields.meta][MetaKeys.primary_tool_type])
        self.assertEqual(out[Fields.meta][MetaKeys.dominant_tool_types], [])

        out = op.process_single({Fields.meta: {MetaKeys.agent_tool_types: "search"}})
        self.assertIsNone(out[Fields.meta][MetaKeys.primary_tool_type])
        self.assertEqual(out[Fields.meta][MetaKeys.dominant_tool_types], [])

    def test_null_tool_names_are_not_counted_as_the_string_none(self):
        op = AgentToolTypeMapper()
        for values, expected in (([None, None, "search"], ["search"]), ([None], []), (["None"], ["None"])):
            with self.subTest(values=values):
                meta = op.process_single({Fields.meta: {MetaKeys.agent_tool_types: values}})[Fields.meta]
                self.assertEqual(meta[MetaKeys.dominant_tool_types], expected)
                self.assertEqual(meta[MetaKeys.primary_tool_type], expected[0] if expected else None)

    def test_all_null_metadata_shard_declares_tool_types(self):
        op = AgentToolTypeMapper(num_proc=1)
        dataset = op.run(NestedDataset.from_list([{Fields.meta: None}]))
        meta = dataset.features[Fields.meta]
        self.assertEqual(meta[MetaKeys.primary_tool_type], Value("string"))
        self.assertEqual(meta[MetaKeys.dominant_tool_types], List(Value("string")))

    def test_sparse_tool_metadata_across_batches(self):
        rows = [
            {Fields.meta: {"run": 1, "tools": [""]}},
            {Fields.meta: None},
            {Fields.meta: {"run": 3, "tools": ["search", None]}},
        ]
        op = AgentToolTypeMapper(
            tool_types_meta_key="tools", primary_key="first", dominant_key="top", batch_size=1, num_proc=1
        )
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        self.assertEqual([row[Fields.meta]["first"] for row in result], [None, None, "search"])
        self.assertEqual([row[Fields.meta]["top"] for row in result], [[], [], ["search"]])
        self.assertEqual([row[Fields.meta]["run"] for row in result], [1, None, 3])

        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)

    def test_counts_tools_and_strips_blank_values(self):
        op = AgentToolTypeMapper(top_k_dominant=2)
        sample = {
            Fields.meta: {
                MetaKeys.agent_tool_types: [
                    " search ",
                    "python",
                    "search",
                    "",
                    None,
                    "browser",
                    "python",
                    "search",
                ],
            },
        }

        out = op.process_single(sample)

        self.assertEqual(out[Fields.meta][MetaKeys.primary_tool_type], "search")
        self.assertEqual(
            out[Fields.meta][MetaKeys.dominant_tool_types],
            ["search", "python"],
        )


if __name__ == "__main__":
    unittest.main()
