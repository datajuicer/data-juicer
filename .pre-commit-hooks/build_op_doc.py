import ast
import json
import os
import re
from pathlib import Path
from typing import List

DOC_PATH = "docs/Operators.md"


ROOT = Path(__file__).resolve().parents[1]
DOC_OP_PATH = ROOT / "docs/operators"


# >>> some constant doc contents
DOC_ABSTRACT = """
# Operator Schemas 算子提要

Operators are a collection of basic processes that assist in data modification,
cleaning, filtering, deduplication, etc. We support a wide range of data
sources and file formats, and allow for flexible extension to custom datasets.

算子 (Operator) 是协助数据修改、清理、过滤、去重等基本流程的集合。我们支持广泛的数据来源和文件格式，并支持对自定义数据集的灵活扩展。

This page offers a basic description of the operators (OPs) in Data-Juicer.
Users can consult the
[API documentation](https://datajuicer.github.io/data-juicer/en/main/api.html)
for the operator API reference. To learn more about each operator, click its
adjacent 'info' link to access the operator's details page, which includes its
detailed parameters, effect demonstrations, and links to relevant unit tests
and source code.

Additionally, the 'Reference' column in the table is intended to cite research,
libraries, or resource links that the operator's design or implementation is
based on. We welcome contributions of known or relevant reference sources to
enrich this section.

Users can also refer to and run the unit tests (`tests/ops/...`) for
[examples of operator-wise usage](../tests/ops) as well as the effects of each
operator when applied to built-in test data samples. Besides, you can try to
use agent to automatically route suitable OPs and call them. E.g., refer to
[Agentic Filters of DJ](../demos/api_service/react_data_filter_process.ipynb), [Agentic Mappers of DJ](../demos/api_service/react_data_mapper_process.ipynb)

这个页面提供了Data-Juicer中算子的基本描述。算子的API参考，用户可以直接查阅[API文档](https://datajuicer.github.io/data-juicer/en/main/api.html)。
要详细了解每个算子，请点击其旁的info链接进入算子详情页，其中包含了算子参数、效果演示，以及相关单元测试和源码的链接。

此外，表格中的『参考』（Reference）列则用于注明算子设计或实现所依据的研究、库或资料链接，欢迎您提供已知或相关的参考来源，共同完善此部分内容。

用户还可以查看、运行单元测试 (`tests/ops/...`)，来体验[各OP的用法示例](../tests/ops)以及每个OP作用于内置测试数据样本时的效果。例如，参考[Agentic Filters of DJ](../demos/api_service/react_data_filter_process.ipynb), [Agentic Mappers of DJ](../demos/api_service/react_data_mapper_process.ipynb)
"""

DOC_CONTRIBUTING = """
## Contributing  贡献

We welcome contributions of adding new operators. Please refer to [How-to Guide
for Developers](DeveloperGuide.md).

我们欢迎社区贡献新的算子，具体请参考[开发者指南](DeveloperGuide_ZH.md)。
"""

OP_TYPE_DESC = {
    "formatter": "Discovers, loads, and canonicalizes source data. 发现、加载、规范化原始数据。",
    "mapper": "Edits and transforms samples. 对数据样本进行编辑和转换。",
    "filter": "Filters out low-quality samples. 过滤低质量样本。",
    "deduplicator": "Detects and removes duplicate samples. 识别、删除重复样本。",
    "selector": "Selects top samples based on ranking. 基于排序选取高质量样本。",
    "grouper": "Group samples to batched samples. 将样本分组，每一组组成一个批量样本。",
    "aggregator": "Aggregate for batched samples, such as summary or conclusion. "
    "对批量样本进行汇总，如得出总结或结论。",
    "pipeline": "Applies dataset-level processing; both input and output are datasets. 执行数据集级别的操作，输入和输出均为完整数据集。",
}
# <<<

# >>> OP code/test paths and exclusive files/dirs
OP_CODE_PREFIX = "data_juicer/ops/"
OP_TEST_PREFIX = "tests/ops/"
OP_EXCLUDE = {
    "__init__.py",
    "common",
    "__pycache__",
    # Helper module under mapper/ (not a registered OP)
    "dialog_llm_input_utils.py",
    "dialog_quality_llm_utils.py",
}

FORMATTER_CODE_PREFIX = "data_juicer/format/"
FORMATTER_TEST_PREFIX = "tests/format/"
FORMATTER_EXCLUDE = {"__init__.py", "load.py"}
# <<<

# load OP tag mappings
ALL_TAG_MAPPING = json.load(open(os.path.join(os.path.dirname(os.path.realpath(__file__)), "tag_mappings.json")))


def find_md(pattern: str):
    matches = list(DOC_OP_PATH.rglob(pattern))
    return matches[0] if matches else None


def replace_tags_with_icons(tags, lang="en"):
    icons = []
    for tag in tags:
        for tag_type in ALL_TAG_MAPPING:
            tag_mapping = ALL_TAG_MAPPING[tag_type]
            if tag in tag_mapping:
                icons.append(tag_mapping[tag]["icon"])
                break
    return icons


def remove_emojis(text):
    # This pattern includes a wide range of emoji characters
    emoji_pattern = re.compile(
        "["  # Start of character class
        "\U0001f600-\U0001f64f"  # Emoticons
        "\U0001f300-\U0001f5ff"  # Misc Symbols and Pictographs
        "\U0001f680-\U0001f6ff"  # Transport and Map Symbols
        "\U0001f700-\U0001f77f"  # Alchemical Symbols
        "\U0001f780-\U0001f7ff"  # Geometric Shapes Extended
        "\U0001f800-\U0001f8ff"  # Supplemental Arrows-C
        "\U0001f900-\U0001f9ff"  # Supplemental Symbols and Pictographs
        "\U0001fa00-\U0001fa6f"  # Chess Symbols
        "\U0001f000-\U0001f02f"  # Mahjong Tiles
        "\U0001f0a0-\U0001f0ff"  # Playing Cards
        "\U00002700-\U000027bf"  # Dingbats
        "\U0001f1e6-\U0001f1ff"  # Regional Indicator Symbols
        "]+",  # One or more of the above
        flags=re.UNICODE,
    )
    return emoji_pattern.sub(r"", text)  # Replace emojis with an empty string


# OP tag analysis functions
def analyze_modality_tag(code, op_prefix):
    """
    Analyze the modality tag for the given code content string. Should be one
    of the "Modality Tags" in `tagging_mappings.json`. It makes the choice by
    finding the usages of attributes `{modality}_key` and the prefix of the OP
    name. If there are multiple modality keys are used, the 'multimodal' tag
    will be returned instead.
    """
    tags = []
    if "self.text_key" in code or op_prefix == "text":
        tags.append("text")
    if "self.image_key" in code or op_prefix == "image":
        tags.append("image")
    if "self.audio_key" in code or op_prefix == "audio":
        tags.append("audio")
    if "self.video_key" in code or op_prefix == "video":
        tags.append("video")
    if len(tags) > 1:
        tags = ["multimodal"]
    return tags


def analyze_resource_tag(code):
    """
    Analyze the resource tag for the given code content string. Should be one
    of the "Resource Tags" in `tagging_mappings.json`. It makes the choice
    according to their assigning statement to attribute `_accelerator`.
    """
    if '_accelerator = "cuda"' in code or "_accelerator = 'cuda'" in code:
        return ["gpu"]
    else:
        return ["cpu"]


def analyze_model_tags(code):
    """
    Analyze the model tag for the given code content string. SHOULD be one of
    the "Model Tags" in `tagging_mappings.json`. It makes the choice by finding
    the `model_type` arg in `prepare_model` method invocation.
    """
    pattern = r"model_type=[\'|\"](.*?)[\'|\"]"
    groups = re.findall(pattern, code)
    tags = []
    for group in groups:
        tag = None
        if group == "api":
            tag = "api"
        elif group == "vllm":
            tag = "vllm"
        elif group in {"huggingface", "diffusion", "simple_aesthetics", "video_blip"}:
            tag = "hf"
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def analyze_tag_from_code(code_path):
    """
    Analyze the tags for the OP from the given code path.
    """
    tags = []
    op_prefix = code_path.split("/")[-1].split("_")[0]
    with open(code_path, "r", encoding="utf-8") as fin:
        content = fin.read()
        # analyze modality
        tags.extend(analyze_modality_tag(content, op_prefix))
        tags.extend(analyze_resource_tag(content))
        tags.extend(analyze_model_tags(content))
    return tags


# <<<


class OPRecord:
    """
    OP record class to represent the OP record to be shown in the OP list of
    the doc.
    """

    def __init__(
        self,
        type: str,
        name: str,
        desc: str,
        desc_zh: str = None,
        tags: List[str] = None,
        test: str = None,
        info: str = None,
        ref: str = None,
    ):
        self.type = type
        self.name = name
        self.tags = tags if tags else []
        self.desc = desc
        self.desc_zh = desc_zh
        self.test = test
        self.info = info
        self.ref = ref

    def __repr__(self):
        return f"{self.type}, {self.name}, {self.tags}, {self.desc}, {self.desc_zh}, {self.info}, {self.ref}"

    def __eq__(self, other):
        # Do not compare test properties
        # And do not compare the Chinese description
        return (
            self.type == other.type
            and self.name == other.name
            and set(self.tags) == set(other.tags)
            and self.desc == other.desc
            and self.info == other.info
            and self.ref == other.ref
        )

    def __ne__(self, other):
        return not self.__eq__(other)


def _compact_class_or_module_name(name: str) -> str:
    """Normalize for matching OP module stem to PascalCase class (e.g. ray_bts <-> RayBTS)."""
    return re.sub(r"[^a-zA-Z0-9]", "", name).lower()


_OP_CLASS_SUFFIXES = (
    "Mapper",
    "Filter",
    "Deduplicator",
    "Formatter",
    "Grouper",
    "Selector",
    "Aggregator",
    "Pipeline",
)


def pick_doc_for_op(docstrings: List[tuple], op_stem: str) -> str:
    """Pick the docstring row for the public OP class, not helper classes in the same file."""
    if not docstrings:
        raise ValueError(f"No class-level docstrings found for op stem {op_stem!r}")
    target = _compact_class_or_module_name(op_stem)
    for cls_name, doc in docstrings:
        if _compact_class_or_module_name(cls_name) == target:
            return doc
    for cls_name, doc in reversed(docstrings):
        if any(cls_name.endswith(suffix) for suffix in _OP_CLASS_SUFFIXES):
            return doc
    return docstrings[-1][1]


def get_registered_op_name(code_path):
    """Read the primary OP's recipe name without importing its dependencies."""
    tree = ast.parse(Path(code_path).read_text(encoding="utf-8"))
    constants = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for decorator in node.decorator_list:
            if not (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "OPERATORS"
                and decorator.func.attr == "register_module"
            ):
                continue
            name = (
                decorator.args[0]
                if decorator.args
                else next((kw.value for kw in decorator.keywords if kw.arg == "module_name"), ast.Constant(value=None))
            )
            if isinstance(name, ast.Name):
                name = constants.get(name.id)
            if isinstance(name, ast.Constant):
                if name.value is None:
                    return node.name
                if isinstance(name.value, str):
                    return name.value
            raise ValueError(f"Cannot statically resolve registered OP name in {code_path}:{decorator.lineno}")
    return None


def get_class_and_docstring(code_path):
    """
    Get (class_name, first-sentence doc) for each ClassDef in the file that has a class docstring.

    Helper classes without docstrings are skipped silently (no CI noise).
    """
    with open(code_path, "r", encoding="utf-8") as fin:
        code = fin.read()
        tree = ast.parse(code)
        docs: List[tuple] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            node_info = ast.get_docstring(node)
            if node_info is None:
                continue
            docstring = " ".join(node_info.split()).split(". ")[0]
            if not docstring.endswith("."):
                docstring += "."
            docs.append((node.name, docstring))
        return docs


def get_op_list_from_code_for_formatter():
    """
    Get the OP record list for Formatters specifically.
    """
    op_record_list = []
    type = "formatter"
    for formatter in os.listdir(FORMATTER_CODE_PREFIX):
        if formatter in FORMATTER_EXCLUDE:
            continue
        if formatter == "formatter.py":
            # add record for local/remote_formatter
            code_path = os.path.join(FORMATTER_CODE_PREFIX, formatter)
            test_path = os.path.join(FORMATTER_TEST_PREFIX, "test_formatter.py")
            docstrings = get_class_and_docstring(code_path)
            for cls, doc in docstrings:
                if cls == "LocalFormatter":
                    name = "local_formatter"
                elif cls == "RemoteFormatter":
                    name = "remote_formatter"
                else:
                    continue
                op_record_list.append(
                    OPRecord(
                        type=type,
                        name=name,
                        desc=doc,
                        test=test_path,
                        info=info_link(name),
                        ref=ref_link(name),
                    )
                )
        else:
            code_path = os.path.join(FORMATTER_CODE_PREFIX, formatter)
            test_path = os.path.join(FORMATTER_TEST_PREFIX, f"test_{formatter}")
            if os.path.isdir(code_path):
                continue
            if "_cpp" in code_path:
                continue
            docstrings = get_class_and_docstring(code_path)
            stem = formatter.replace(".py", "")
            doc = pick_doc_for_op(docstrings, stem)
            op_record_list.append(
                OPRecord(
                    type=type,
                    name=stem,
                    desc=doc,
                    test=test_path if os.path.exists(test_path) else "-",
                    info=info_link(stem),
                    ref=ref_link(stem),
                )
            )
    return op_record_list


def get_op_list_from_code():
    """
    Get the OP record list for regular OPs (except Formatters).
    """
    # get docs for formatters first
    op_record_list = get_op_list_from_code_for_formatter()
    # get docs for other ops
    op_num_dict = {}
    for type in os.listdir(OP_CODE_PREFIX):
        if type in OP_EXCLUDE:
            continue
        type_dir = os.path.join(OP_CODE_PREFIX, type)
        if os.path.isfile(type_dir):
            continue
        # Only count types that have at least one OP file, so op_num_dict matches
        # parse_op_num_from_doc() (overview table has no row for empty type dirs).
        for op in os.listdir(type_dir):
            if op in OP_EXCLUDE:
                continue
            code_path = os.path.join(type_dir, op)
            test_path = os.path.join(OP_TEST_PREFIX, type, f"test_{op}")
            if os.path.isdir(code_path):
                continue
            if not code_path.endswith(".py") or "_cpp" in code_path:
                continue
            name = get_registered_op_name(code_path)
            if name is None:
                continue
            docstrings = get_class_and_docstring(code_path)
            stem = op.replace(".py", "")
            doc = pick_doc_for_op(docstrings, stem)
            info = info_link(stem)
            op_record_list.append(
                OPRecord(
                    type=type,
                    name=name,
                    desc=doc,
                    tags=analyze_tag_from_code(code_path),
                    test=test_path if os.path.exists(test_path) else "-",
                    info=info,
                    ref=ref_link(stem),
                )
            )
            op_num_dict[type] = op_num_dict.get(type, 0) + 1
    op_record_list.sort(key=lambda record: (record.type, record.name))
    return op_record_list, op_num_dict


def generate_new_doc(op_record_list, old_op_record_list):
    """
    Generate new docs for the updated OP records.
    """
    reference_op_record_dict = {record.name: record for record in old_op_record_list}

    op_record_dict = {}
    for record in op_record_list:
        op_record_dict.setdefault(record.type, []).append(record)
    # initialize with abstraction
    doc = [DOC_ABSTRACT]
    # make overview
    doc.append(generate_overview(op_record_dict))
    # make OP tables
    for op_type, op_records in op_record_dict.items():
        doc.append(generate_op_table_section(op_type, op_records, reference_op_record_dict))
    # add
    doc.append(DOC_CONTRIBUTING)

    # write to doc file
    output_doc_path = DOC_PATH
    with open(output_doc_path, "w", encoding="utf-8") as fout:
        fout.write("\n\n".join(doc))


def generate_overview(op_record_dict):
    """
    Generate the overview section according to the OP record dict categorized
    by their types.
    """
    # make the header
    doc = ["## Overview  概览"]
    # make the summarization.
    doc.append(
        f"The operators in Data-Juicer are categorized into "
        f"{len(op_record_dict)} types.\nData-Juicer 中的算子分为以下 "
        f"{len(op_record_dict)} 种类型。"
    )
    # make the type table.
    table = [
        "| Type 类型 | Number 数量 | Description 描述 |",
        "|------|:------:|-------------|",
    ]
    for type in op_record_dict:
        table.append(f"| [{type}](#{type}) | {len(op_record_dict[type])} | " f"{OP_TYPE_DESC[type]} |")
    doc.append("\n".join(table))
    # make tag description
    tag_intro = [
        "All the specific operators are listed below, each featured with "
        "several capability tags. \n下面列出所有具体算子，每种算子都通过多个标签来注明其主要功能。"
    ]
    for tag_type in ALL_TAG_MAPPING:
        tag_intro.append(f"* {tag_type}")
        tag_mapping = ALL_TAG_MAPPING[tag_type]
        for tag in tag_mapping:
            tag_icon = tag_mapping[tag]["icon"]
            tag_desc = tag_mapping[tag]["desc"]
            tag_intro.append(f"  - {tag_icon}: {tag_desc}")
    doc.append("\n".join(tag_intro))
    return "\n\n".join(doc)


def info_link(name):
    rd_link = find_md(f"{name}.md")
    if rd_link:
        rd_link = os.path.relpath(rd_link.relative_to(ROOT), "docs")
        return f"[info]({rd_link})"
    else:
        return "-"


def ref_link(name):
    return "-"


def generate_op_table_section(op_type, op_record_list, reference_op_record_dict):
    """
    Generate the OP table section for the given OP type and the OP record list.

    For Chinese descriptions of OPs, if any of the following condition meets, it will keep the old version:
    1. the English description is unchanged
    2. the translation procedure is failed
    """
    # make the header
    doc = [f'## {op_type} <a name="{op_type}"/>']
    # make the OP table
    table = [
        "| Operator 算子 | Tags 标签 | Description 描述 | Details 详情 | Reference 参考 |",
        "|----------|------|-------------|-------------|-------------|",
    ]
    # only translate for the different descriptions
    dif_indices = [
        i
        for i, record in enumerate(op_record_list)
        if record.name not in reference_op_record_dict or record.desc != reference_op_record_dict.get(record.name).desc
    ]
    zh_update_map = {}
    if len(dif_indices) > 0:
        dif_descs = [op_record_list[i].desc for i in dif_indices]
        trans_zh_descs = get_op_desc_in_en_zh_batched(dif_descs)
        if trans_zh_descs is None:
            # translation failed --> keep the old version
            trans_zh_descs = [
                (
                    reference_op_record_dict.get(op_record_list[i].name).desc_zh
                    if reference_op_record_dict.get(op_record_list[i].name)
                    else "-"
                )
                for i in dif_indices
            ]
        zh_update_map = dict(zip(dif_indices, trans_zh_descs))
    for i, record in enumerate(op_record_list):
        tags = " ".join(replace_tags_with_icons(record.tags))
        info = record.info
        ref = record.ref
        old_record = reference_op_record_dict.get(record.name)
        zh_desc = zh_update_map.get(i, old_record.desc_zh if old_record else "-")
        op_row = f"| {record.name} " f"| {tags} " f"| {record.desc} {zh_desc.strip()} " f"| {info} " f"| {ref} |"
        table.append(op_row)
    doc.append("\n".join(table))
    return "\n\n".join(doc)


def get_op_desc_in_en_zh_batched(descs):
    # Reading metadata and checking unchanged docs must not initialize a network
    # translator (or require its dependencies).
    import translators as ts

    separator = "\n"
    limit = int(5e3)
    batch = separator.join(descs)
    if len(batch) > limit:
        # split
        split_idx = int(len(descs) / 2)
        res1 = get_op_desc_in_en_zh_batched(descs[:split_idx])
        res2 = get_op_desc_in_en_zh_batched(descs[split_idx:])
        return res1 + res2
    else:
        try:
            res = ts.translate_text(batch, translator="alibaba", from_language="en", to_language="zh")
        except Exception:
            return None
    zhs = res.split(separator)
    assert len(zhs) == len(descs)
    return zhs


def parse_op_num_from_doc(doc_content):
    pattern = r"\| +(.*?) +\| +(.*?) +\| +(.*?) +\|"
    link_pattern = r"\[(.*?)\]\(.*\)"
    overview_section = doc_content.split("## Overview  概览")[1].split("##")[0]
    res = re.findall(pattern, overview_section)
    num_dict = {}
    for type, num, desc in res:
        if type == "Type 类型":
            continue
        type = re.findall(link_pattern, type)[0]
        if type == "formatter":
            continue
        num_dict[type] = int(num)
    return num_dict


def parse_op_record_from_current_doc():
    """
    Parse the old-version OP records from the existing OP doc.
    """
    # patterns
    tab_pattern = r"\| +(.*?) +\| +(.*?) +\| +(.*?) +\| +(.*?) +\| +(.*?) +\|"

    if os.path.exists(DOC_PATH):
        op_record_list = []
        with open(DOC_PATH, "r", encoding="utf-8") as fin:
            content = fin.read()
            op_num_dict = parse_op_num_from_doc(content)
            res = re.findall(tab_pattern, content)
            for name, tags, desc, info, ref in res:
                # skip table header
                if name == "Operator 算子":
                    continue
                # extract tags
                type = name.split("_")[-1]
                tags = [remove_emojis(tag.lower()) for tag in tags.split(" ")]
                # only need English description
                desc_parts = desc.split(". ")
                desc = desc_parts[0] + "."
                desc_zh = ". ".join(desc_parts[1:])
                test_path = os.path.join(OP_TEST_PREFIX, type, f"test_{name}.py")
                op_record_list.append(
                    OPRecord(
                        type=type,
                        name=name,
                        desc=desc,
                        desc_zh=desc_zh,
                        tags=tags,
                        test=test_path if os.path.exists(test_path) else "-",
                        info=info,
                        ref=ref if len(ref) > 0 else "-",
                    )
                )
        op_record_list.sort(key=lambda record: (record.type, record.name))
        return op_record_list, op_num_dict
    else:
        return [], {}


def check_and_update_op_record(old_op_record_list, new_op_record_list):
    """
    Update states in the new OP records based on the old version.

    The update categories cover:
    1. usability tags update
        1.1 If there is no unittest for this OP, set it to alpha;
            otherwise, set it to beta.
        1.2 Then if it's beta in the new version, but it's *mannally* checked
            and set to be stable in the old version,
            the final tag will be overrided as stable.

    | old tag | new tag | res tag |
    |---|---|---|
    | alpha | alpha | alpha |
    | alpha | beta | beta |
    | beta | alpha | alpha |
    | beta | beta | beta |
    | stable | alpha | alpha |
    | stable | beta | **stable** |
    """
    usability_tag_set = set(ALL_TAG_MAPPING["Usability Tags"].keys())
    old_op_record_dict = {record.name: record for record in old_op_record_list}
    updated_op_record_list = []

    for record in new_op_record_list:
        # check unittest
        test = record.test
        if not test or test == "-" or not os.path.exists(test):
            usability_tag = "alpha"
        else:
            usability_tag = "beta"

        if record.name in old_op_record_dict:
            # get the old usability tag
            old_record = old_op_record_dict[record.name]
            old_usability_tag = None
            for tag in old_record.tags:
                if tag in usability_tag_set:
                    old_usability_tag = tag
                    break
            if old_usability_tag and old_usability_tag == "stable" and usability_tag == "beta":
                print(f"{record.name} kept stable")
                usability_tag = "stable"

            new_ref = record.ref if record.ref is not None else "-"
            old_ref = old_record.ref if old_record.ref is not None else "-"
            if (new_ref == "-" or new_ref == "") and (old_ref != "-" and old_ref != ""):
                record.ref = old_ref
        else:
            pass

        curr_tags = [tag for tag in record.tags if tag not in usability_tag_set]
        curr_tags.append(usability_tag)
        record.tags = curr_tags

        updated_op_record_list.append(record)

    return updated_op_record_list


def print_op_doc_diff(old_op_num_dict, new_op_num_dict, old_op_record_list, updated_op_record_list):
    """
    Print the difference between the old and new op_num_dict and op_record_list.
    """
    all_types = set(old_op_num_dict) | set(new_op_num_dict)
    for t in sorted(all_types):
        old_cnt = old_op_num_dict.get(t)
        new_cnt = new_op_num_dict.get(t)
        if old_cnt != new_cnt:
            print(f"  [op_num] type={t}: {old_cnt} -> {new_cnt}")

    old_record_dict = {r.name: r for r in old_op_record_list}
    new_record_dict = {r.name: r for r in updated_op_record_list}
    old_names = set(old_record_dict)
    new_names = set(new_record_dict)
    for name in sorted(new_names - old_names):
        print(f"  [op_record] ADDED:   {new_record_dict[name]}")
    for name in sorted(old_names - new_names):
        print(f"  [op_record] REMOVED: {old_record_dict[name]}")
    for name in sorted(old_names & new_names):
        old_r, new_r = old_record_dict[name], new_record_dict[name]
        if old_r != new_r:
            print(f"  [op_record] CHANGED: {name}")
            if old_r.type != new_r.type:
                print(f"    type:  {old_r.type!r} -> {new_r.type!r}")
            if set(old_r.tags) != set(new_r.tags):
                print(f"    tags:  {old_r.tags} -> {new_r.tags}")
            if old_r.desc != new_r.desc:
                print(f"    desc:  {old_r.desc!r} -> {new_r.desc!r}")
            if old_r.info != new_r.info:
                print(f"    info:  {old_r.info!r} -> {new_r.info!r}")
            if old_r.ref != new_r.ref:
                print(f"    ref:   {old_r.ref!r} -> {new_r.ref!r}")


def main():
    old_op_record_list, old_op_num_dict = parse_op_record_from_current_doc()
    new_op_record_list, new_op_num_dict = get_op_list_from_code()
    updated_op_record_list = check_and_update_op_record(old_op_record_list, new_op_record_list)
    # if the doc is changed, exit with non-zero value
    if new_op_num_dict == old_op_num_dict and old_op_record_list == updated_op_record_list:
        exit(0)
    else:
        print_op_doc_diff(old_op_num_dict, new_op_num_dict, old_op_record_list, updated_op_record_list)
        generate_new_doc(updated_op_record_list, old_op_record_list)
        print("Operator document is updated.")
        exit(1)


if __name__ == "__main__":
    main()
