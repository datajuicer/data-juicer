import pathlib
import tempfile
import unittest
from unittest.mock import patch

import datasets as hf_ds
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import ClassLabel, Dataset, Features, Json, LargeList, List, Value
from jsonargparse import Namespace

from data_juicer.core.data import dataset_builder
from data_juicer.core.data.dataset_builder import DatasetBuilder
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

_D = Dataset.from_dict


def _concat(dsets):
    fn = getattr(dataset_builder, "_concatenate_datasets_with_alignment", None)
    return fn(dsets) if fn else dataset_builder.concatenate_datasets(dsets)


def _load_local(paths):
    ds_cfg = {"configs": [{"type": "local", "path": str(p)} for p in paths]}
    return DatasetBuilder(Namespace(dataset=ds_cfg, text_keys=["text"], process=[], np=1), "default").load_dataset()


def _w(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def _pq(path, data):
    pq.write_table(pa.table(data), path)
    return path


def _tbl(vals, dtype):
    return Dataset(pa.table({"v": pa.array(vals, dtype)}))


class DatasetBuilderSchemaAlignmentTest(DataJuicerTestCaseBase):
    """Offline CPU tests for multi-source schema alignment in DatasetBuilder."""

    def test_nested_missing_fields_align_across_chunk_boundaries(self):
        dtype = pa.struct([("score", pa.int32()), ("source", pa.string())])
        chunks = [pa.array([None, {"score": None, "source": "a"}], type=dtype),
                  pa.array([{"score": 1, "source": "b"}], type=dtype)]
        left = Dataset(pa.table({"meta": pa.chunked_array(chunks)}))
        right = _D({"meta": [{"score": 0.5, "source": "c"}]})
        result = _concat([left, right])
        self.assertEqual(result.to_list(), left.to_list() + right.to_list())
        self.assertEqual(result.features["meta"]["score"], Value("float64"))

    def test_single_source_and_compatible_inputs_use_native_concat(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            f1, f2 = _w(p / "a.csv", "text,tag\na,\n"), _w(p / "b.csv", "text,tag\nb,\n")
            with patch.object(dataset_builder, "concatenate_datasets", wraps=dataset_builder.concatenate_datasets) as m:
                self.assertEqual(len(_load_local([f1])), 1)
                self.assertEqual(m.call_count, 1)
                ds_two = _load_local([f1, f2])
                self.assertEqual(ds_two.features["tag"], Value("float64"))
                self.assertEqual(ds_two.to_list(), [{"text": "a", "tag": None}, {"text": "b", "tag": None}])
                self.assertEqual(m.call_count, 2)

    def test_multi_source_numeric_string_binary_and_nested_list_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            ji = _w(p / "i.jsonl", '{"text":"a","score":1}\n')
            jf = _w(p / "f.jsonl", '{"text":"b","score":1.5}\n')
            for pair, exp in (([ji, jf], [1.0, 1.5]), ([jf, ji], [1.5, 1.0])):
                ds = _load_local(pair)
                self.assertEqual((ds.features["score"], [r["score"] for r in ds.to_list()]), (Value("float64"), exp))

            p_s = _pq(p / "s.parquet", {"text": pa.array(["a"], pa.string()), "raw": pa.array([b"\x01"], pa.binary())})
            t_ls = {"text": pa.array(["b"], pa.large_string()), "raw": pa.array([b"\x02"], pa.large_binary())}
            p_ls = _pq(p / "ls.parquet", t_ls)
            for pair in ([p_s, p_ls], [p_ls, p_s]):
                ds = _load_local(pair)
                self.assertEqual(ds.features["text"], Value("large_string"))
                self.assertEqual(ds.features["raw"], Value("large_binary"))

            p_li = _pq(p / "li.parquet", {"text": ["a"], "vec": pa.array([[1, 2]], pa.list_(pa.int32()))})
            p_lf = _pq(p / "lf.parquet", {"text": ["b"], "vec": pa.array([[1.5]], pa.list_(pa.float32()))})
            p_t1 = _pq(p / "t1.parquet", {"text": ["a"], "tags": pa.array([["x"]], pa.list_(pa.string()))})
            p_t2 = _pq(p / "t2.parquet", {"text": ["b"], "tags": pa.array([["y"]], pa.large_list(pa.large_string()))})
            self.assertEqual(_load_local([p_li, p_lf]).features["vec"], List(Value("float64")))
            self.assertEqual(_load_local([p_t1, p_t2]).features["tags"], LargeList(Value("large_string")))

    def test_multi_source_null_csv_missing_and_nested_struct_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            jn = _w(p / "n.jsonl", '{"text":"a","meta":null}\n')
            jo = _w(p / "o.jsonl", '{"text":"b","meta":{"lang":"zh"}}\n')
            for pair in ([jn, jo], [jo, jn]):
                self.assertEqual(_load_local(pair).features["meta"], {"lang": Value("string")})

            jn2 = _w(p / "n2.jsonl", '{"text":"a","meta":{"inner":null}}\n')
            jo2 = _w(p / "o2.jsonl", '{"text":"b","meta":{"inner":{"k":"v"}}}\n')
            self.assertEqual(_load_local([jn2, jo2]).to_list()[1]["meta"], {"inner": {"k": "v"}})

            st_t = pa.struct([("tag", pa.float64()), ("n", pa.int64())])
            c_list = [
                pa.array([{"tag": None, "n": 1}, None], st_t),
                pa.array([], st_t),
                pa.array([{"tag": None, "n": 2}], st_t),
            ]
            st_o = pa.struct([("tag", pa.struct([("k", pa.string())])), ("n", pa.int64())])
            p1 = _pq(p / "p1.parquet", {"text": ["a1", "a2", "a3"], "meta": pa.chunked_array(c_list)})
            p2 = _pq(p / "p2.parquet", {"text": ["b"], "meta": pa.array([{"tag": {"k": "v"}, "n": 3}], st_o)})
            rows = _load_local([p1, p2]).to_list()
            self.assertEqual(
                (rows[0]["meta"], rows[1]["meta"], rows[3]["meta"]),
                ({"tag": None, "n": 1}, None, {"tag": {"k": "v"}, "n": 3}),
            )

            p_ln = _pq(p / "ln.parquet", {"text": ["c1", "c2"], "items": pa.array([[], [None]], pa.list_(pa.null()))})
            t_ls1 = pa.list_(pa.struct([("k", pa.null())]))
            t_ls2 = pa.list_(pa.struct([("k", pa.struct([("x", pa.string())]))]))
            p_ls1 = _pq(p / "ls1.parquet", {"text": ["a"], "items": pa.array([[{"k": None}]], t_ls1)})
            p_ls2 = _pq(p / "ls2.parquet", {"text": ["b"], "items": pa.array([[{"k": {"x": "y"}}]], t_ls2)})
            l_rows = _load_local([p_ln, p_ls1, p_ls2]).to_list()
            self.assertEqual(
                (l_rows[0]["items"], l_rows[1]["items"], l_rows[3]["items"]), ([], [None], [{"k": {"x": "y"}}])
            )

            c_empty = _w(p / "e.csv", "text,tag\na,\n")
            for fn, body, feat, val in [
                ("s.csv", "text,tag\nb,news\n", Value("string"), "news"),
                ("i.csv", "text,tag\nb,42\n", Value("int64"), 42),
                ("b.csv", "text,tag\nb,true\n", Value("bool"), True),
                ("st.jsonl", '{"text":"b","tag":{"k":"v"}}\n', {"k": Value("string")}, {"k": "v"}),
                ("ls.jsonl", '{"text":"b","tag":["x"]}\n', List(Value("string")), ["x"]),
            ]:
                source = _w(p / fn, body)
                if fn == "s.csv":
                    # pandas 3 can infer large_string for the non-empty source.
                    feat = _load_local([source]).features["tag"]
                    self.assertIn(feat, (Value("string"), Value("large_string")))
                ds = _load_local([c_empty, source])
                self.assertEqual(
                    (ds.features["tag"], ds.to_list()[0]["tag"], ds.to_list()[1]["tag"]), (feat, None, val)
                )

    def test_column_order_struct_union_and_indices_sampling(self):
        d1 = _D({"b": ["x"], "a": [1], "meta": [{"score": 1}]})
        d2 = _D({"a": [2], "c": [True], "meta": [{"score": 1.5, "tag": "ok"}]})
        merged = _concat([d1, d2])
        self.assertEqual(merged.column_names, ["b", "a", "meta", "c"])
        self.assertEqual(merged.features["meta"], {"score": Value("float64"), "tag": Value("string")})
        self.assertEqual(merged.to_list()[0], {"b": "x", "a": 1.0, "meta": {"score": 1.0, "tag": None}, "c": None})

        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            s1 = _w(p / "s1.jsonl", '{"text":"a","score":1,"meta":{"v":1}}\n')
            s2 = _w(p / "s2.jsonl", '{"text":"b","score":1.5,"meta":{"v":2.5}}\n')
            cfg = Namespace(dataset_path=f"1.0 {s1} 1.0 {s2}", text_keys=["text"], process=[], np=1)
            builder = DatasetBuilder(cfg, "default")
            builder.max_sample_num, builder.sample_numbers = 4, [2, 2]
            ds = builder.load_dataset()
            self.assertEqual([r["score"] for r in ds.to_list()], [1.0, 1.0, 1.5, 1.5])
            self.assertEqual(ds.select([0, 2, 2, 1]).to_list()[1], ds.to_list()[2])

    def test_classlabel_preservation_and_conflict_rejection(self):
        cl_pos, cl_pet, ft = ClassLabel(names=["neg", "pos"]), ClassLabel(names=["cat", "dog"]), Value("string")
        f_i = Features({"text": ft, "label": cl_pos, "score": Value("int64")})
        f_f = Features({"text": ft, "label": cl_pos, "score": Value("float64")})
        d1 = _D({"text": ["a"], "label": [0], "score": [1]}, features=f_i)
        d2 = _D({"text": ["b"], "label": [1], "score": [1.5]}, features=f_f)
        d_no = _D({"text": ["c"], "score": [2]})
        with tempfile.TemporaryDirectory() as tmp:
            c_miss = _w(pathlib.Path(tmp) / "m.csv", "text,label,score\nd,,3\n")
            d_csv = hf_ds.load_dataset("csv", data_files=str(c_miss))["train"]
        merged = _concat([d_no, d_csv, d1, d2])
        self.assertEqual((merged.features["label"], merged._data.schema.field("label").type), (cl_pos, pa.int64()))
        self.assertEqual(merged.features["label"].int2str(merged[3]["label"]), "pos")

        for other in [
            _D({"text": ["e"], "label": [0]}, features=Features({"text": ft, "label": cl_pet})),
            _D({"text": ["f"], "label": [None]}, features=Features({"text": ft, "label": cl_pet})),
            _D({"text": ["g"], "label": [0]}, features=Features({"text": ft, "label": Value("int64")})),
        ]:
            with self.subTest(bad=other.features["label"]), self.assertRaises(ValueError):
                _concat([d1, other])

    def test_rejects_silent_coercion_incompatible_and_ambiguous_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            cf, cs = _w(p / "f.csv", "text,v\na,1.5\n"), _w(p / "s.csv", "text,v\nb,news\n")
            je, jo = _w(p / "e.jsonl", '{"text":"a","meta":{}}\n'), _w(
                p / "o.jsonl", '{"text":"b","meta":{"lang":"zh"}}\n'
            )
            pn = _pq(p / "n.parquet", {"text": ["a"], "v": pa.array([float("nan")], pa.float64())})
            ps = _pq(p / "p.parquet", {"text": ["b"], "v": pa.array(["news"], pa.string())})
            for pair in ([cf, cs], [pn, ps], [je, jo]):
                with self.assertRaises(ValueError):
                    _load_local(pair)

        sb_s, sb_b = pa.struct([("x", pa.string())]), pa.struct([("x", pa.binary())])
        fj = Features({"v": Json()})
        bad_pairs = [
            (_D({"v": [True]}), _D({"v": [1]})),
            (_tbl(["hi"], pa.string()), _tbl([b"\xff"], pa.binary())),
            (_tbl([["hi"]], pa.list_(pa.string())), _tbl([[b"\xff"]], pa.list_(pa.binary()))),
            (_tbl([{"x": "hi"}], sb_s), _tbl([{"x": b"\xff"}], sb_b)),
            (_tbl([[{"x": "hi"}]], pa.list_(sb_s)), _tbl([[{"x": b"\xff"}]], pa.list_(sb_b))),
            (_D({"v": [[]]}), _D({"v": ["x"]})),
            (_D({"v": [[]]}), _D({"v": [{"k": 1}]})),
            (_tbl([[]], pa.list_(pa.float64())), _tbl([["x"]], pa.list_(pa.string()))),
            (_D({"v": [{"a": {"k": 1}}]}), _D({"v": [{"a": "x"}]})),
            (_D({"v": [{"k": 1}]}, features=fj), _D({"v": ["123"]})),
            (_D({"v": [[1, 2]]}, features=fj), _D({"v": [{"k": 1}]})),
            (_tbl([2**63 + 1], pa.uint64()), _tbl([-1], pa.int64())),
        ]
        for dl, dr in bad_pairs:
            with self.subTest(left=dl.features, right=dr.features), self.assertRaises((ValueError, pa.ArrowInvalid)):
                _concat([dl, dr])


if __name__ == "__main__":
    unittest.main()
