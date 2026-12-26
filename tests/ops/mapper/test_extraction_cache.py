"""Resume extraction on partially annotated datasets without refreshing complete rows."""

import unittest
from unittest.mock import Mock, patch

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper import (
    extract_entity_attribute_mapper,
    extract_entity_relation_mapper,
    extract_keyword_mapper,
)
from data_juicer.utils.constant import Fields, MetaKeys


class ExtractionCacheTest(unittest.TestCase):
    def test_keywords_resume_only_missing_rows_before_dropping_text(self):
        dataset = NestedDataset.from_list(
            [
                {"text": "cached", Fields.meta: {"tags": ["saved"], "id": 1}},
                {"text": "fresh", Fields.meta: {"id": 2}},
                {"text": "empty cache", Fields.meta: {"tags": [], "id": 3}},
            ]
        )
        self.assertIsNone(dataset[1][Fields.meta]["tags"])
        op = extract_keyword_mapper.ExtractKeywordMapper(
            api_model="fake", keyword_key="tags", drop_text=True, num_proc=1, prompt_template="{input_text}"
        )
        client = Mock(return_value='("content_keywords" "new, words")')
        with patch.object(extract_keyword_mapper, "get_model", return_value=client):
            result = op.run(dataset)
        self.assertEqual(
            result.to_list(),
            [
                {Fields.meta: {"tags": ["saved"], "id": 1}},
                {Fields.meta: {"tags": ["new", "words"], "id": 2}},
                {Fields.meta: {"tags": [], "id": 3}},
            ],
        )
        client.assert_called_once_with([{"role": "user", "content": "fresh"}])

    def test_empty_keyword_cache_does_not_lock_the_item_type(self):
        op = extract_keyword_mapper.ExtractKeywordMapper(api_model="fake", num_proc=1, drop_text=True)
        dataset = NestedDataset.from_list(
            [
                {"text": "cached", Fields.meta: {MetaKeys.keyword: []}},
                {"text": "fresh", Fields.meta: {}},
            ]
        )
        client = Mock(return_value='("content_keywords" "new")')
        with patch.object(extract_keyword_mapper, "get_model", return_value=client):
            result = op.run(dataset)
        self.assertEqual(
            result.to_list(), [{Fields.meta: {MetaKeys.keyword: []}}, {Fields.meta: {MetaKeys.keyword: ["new"]}}]
        )
        client.assert_called_once()

    def test_arrow_empty_cache_preserves_drop_text_projection(self):
        op = extract_keyword_mapper.ExtractKeywordMapper(api_model="fake", batch_mode=True, drop_text=True)
        dataset = pa.table({"text": ["cached", "fresh"], Fields.meta: [{MetaKeys.keyword: []}, {}]})
        client = Mock(return_value='("content_keywords" "new")')
        with patch.object(extract_keyword_mapper, "get_model", return_value=client):
            result = op.process(dataset)
        self.assertEqual(result, {Fields.meta: [{MetaKeys.keyword: []}, {MetaKeys.keyword: ["new"]}]})
        client.assert_called_once()

    def test_null_metadata_parent(self):
        op = extract_keyword_mapper.ExtractKeywordMapper(api_model="fake", num_proc=1)
        dataset = NestedDataset.from_list(
            [
                {"text": "cached", Fields.meta: {MetaKeys.keyword: ["saved"]}},
                {"text": "fresh", Fields.meta: None},
            ]
        )
        client = Mock(return_value='("content_keywords" "new")')
        with patch.object(extract_keyword_mapper, "get_model", return_value=client):
            result = op.run(dataset)
        self.assertEqual(result[1][Fields.meta], {MetaKeys.keyword: ["new"]})
        client.assert_called_once()

    def test_attribute_cache_requires_all_output_fields(self):
        op = extract_entity_attribute_mapper.ExtractEntityAttributeMapper(
            api_model="fake", query_entities=["Alex"], query_attributes=["role"], support_text_key="quotes", num_proc=1
        )
        cached = {
            MetaKeys.main_entities: ["Alex"],
            MetaKeys.attributes: ["role"],
            MetaKeys.attribute_descriptions: ["pilot"],
            "quotes": [[]],
        }
        partial = {key: value for key, value in cached.items() if key != "quotes"}
        dataset = NestedDataset.from_list(
            [
                {"text": "cached", Fields.meta: cached},
                {"text": "Alex teaches.", Fields.meta: partial},
            ]
        )
        client = Mock(return_value="## role：teacher\n### 代表性示例摘录1：\n```\nAlex teaches.\n```")
        with patch.object(extract_entity_attribute_mapper, "get_model", return_value=client):
            result = op.run(dataset)
        self.assertEqual(result[0][Fields.meta], cached)
        self.assertEqual(
            result[1][Fields.meta],
            {
                **cached,
                MetaKeys.attribute_descriptions: ["teacher"],
                "quotes": [["Alex teaches."]],
            },
        )
        client.assert_called_once()

    def test_relation_cache_requires_both_output_fields(self):
        op = extract_entity_relation_mapper.ExtractEntityRelationMapper(
            api_model="fake", max_gleaning=0, relation_key="edges", num_proc=1
        )
        entity = {MetaKeys.entity_name: "Alex", MetaKeys.entity_type: "person", MetaKeys.entity_description: "Pilot"}
        cached = {MetaKeys.entity: [entity], "edges": []}
        dataset = NestedDataset.from_list(
            [
                {"text": "cached", Fields.meta: cached},
                {"text": "fresh", Fields.meta: {MetaKeys.entity: [entity]}},
            ]
        )
        client = Mock(
            return_value=(
                '("entity"<|>Alex<|>person<|>Teacher)##' '("relationship"<|>Alex<|>Sam<|>Colleagues<|>work<|>8)'
            )
        )
        with patch.object(extract_entity_relation_mapper, "get_model", return_value=client):
            result = op.run(dataset)
        self.assertEqual(result[0][Fields.meta], cached)
        self.assertEqual(result[1][Fields.meta][MetaKeys.entity][0][MetaKeys.entity_description], "Teacher")
        self.assertEqual(result[1][Fields.meta]["edges"][0][MetaKeys.relation_description], "Colleagues")
        client.assert_called_once()

    def test_resume_after_reloading_an_entity_without_relations(self):
        op = extract_entity_relation_mapper.ExtractEntityRelationMapper(
            api_model="fake", max_gleaning=0, try_num=1, num_proc=1, prompt_template="{input_text}"
        )
        source = NestedDataset.from_list([{"text": "cached", Fields.meta: {"origin": "old"}}])
        with patch.object(
            extract_entity_relation_mapper, "get_model", return_value=lambda _: '("entity"<|>Z<|>person<|>Pilot)'
        ):
            saved = op.run(source).to_list()[0]
        self.assertEqual(saved[Fields.meta][MetaKeys.relation][0][MetaKeys.relation_keywords], [])

        fresh = {"text": "fresh", Fields.meta: {"origin": "new"}}
        response = '("entity"<|>X<|>person<|>Teacher)##("relationship"<|>X<|>Y<|>Colleagues<|>work<|>8.5)'
        for rows in ([saved, fresh], [fresh, saved]):
            with self.subTest(first=rows[0]["text"]):
                dataset = NestedDataset.from_list(rows)
                client = Mock(return_value=response)
                with patch.object(extract_entity_relation_mapper, "get_model", return_value=client):
                    result = op.run(dataset).to_list()
                self.assertEqual([row["text"] for row in result], [row["text"] for row in rows])
                self.assertEqual(result[rows.index(saved)], saved)
                meta = result[rows.index(fresh)][Fields.meta]
                self.assertEqual(meta["origin"], "new")
                self.assertEqual(meta[MetaKeys.relation][0][MetaKeys.relation_keywords], ["work"])
                client.assert_called_once_with([{"role": "user", "content": "fresh"}])

    def test_resume_with_integral_strength_and_extra_relation_fields(self):
        op = extract_entity_relation_mapper.ExtractEntityRelationMapper(
            api_model="fake", relation_key="edges", max_gleaning=0, num_proc=1, drop_text=True
        )
        entity = '("entity"<|>X<|>person<|>Teacher)'
        response = entity + '##("relationship"<|>X<|>Y<|>Colleagues<|>work<|>8.5)'
        entities, edges = op.parse_output(response)
        cached = {**edges[0], MetaKeys.relation_strength: 7, "source_id": 12}
        dataset = NestedDataset.from_list(
            [
                {"text": "cached", Fields.meta: {MetaKeys.entity: entities, "edges": [cached], "origin": None}},
                {"text": "fresh", Fields.meta: {MetaKeys.entity: entities, "origin": "new"}},
            ]
        )
        initial = dataset.to_list()
        client = Mock(return_value=response)
        with patch.object(extract_entity_relation_mapper, "get_model", return_value=client):
            result = op.run(dataset)
        self.assertEqual(dataset.to_list(), initial)
        self.assertEqual(result.column_names, [Fields.meta])
        self.assertEqual(result[0][Fields.meta], initial[0][Fields.meta])
        self.assertEqual(result[1][Fields.meta]["origin"], "new")
        self.assertEqual(result[1][Fields.meta]["edges"], [{**edges[0], "source_id": None}])
        self.assertEqual(result[1][Fields.meta]["edges"][0][MetaKeys.relation_strength], 8.5)
        client.assert_called_once()

    def test_sparse_metadata_sibling_before_first_keyword(self):
        dataset = NestedDataset.from_list(
            [
                {"text": "first", Fields.meta: None},
                {"text": "next", Fields.meta: {"origin": "keep"}},
            ]
        )
        op = extract_keyword_mapper.ExtractKeywordMapper(api_model="fake", num_proc=1, drop_text=True)
        client = Mock(return_value='("content_keywords" "new")')
        with patch.object(extract_keyword_mapper, "get_model", return_value=client):
            result = op.run(dataset)
        self.assertEqual(
            result.to_list(),
            [
                {Fields.meta: {MetaKeys.keyword: ["new"], "origin": None}},
                {Fields.meta: {MetaKeys.keyword: ["new"], "origin": "keep"}},
            ],
        )
        self.assertEqual(client.call_count, 2)

    def test_complete_legacy_records_are_not_rewritten(self):
        cached = {MetaKeys.entity: [{"existing": True}], MetaKeys.relation: [{"existing": True}]}
        dataset = NestedDataset.from_list([{"text": "cached", Fields.meta: cached}])
        op = extract_entity_relation_mapper.ExtractEntityRelationMapper(api_model="fake", num_proc=1)
        with patch.object(extract_entity_relation_mapper, "get_model") as get_model:
            self.assertEqual(op.run(dataset).to_list(), dataset.to_list())
        get_model.assert_not_called()
