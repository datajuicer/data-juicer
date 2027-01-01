# Some code here has been modified from:
# https://huggingface.co/spaces/huggingface/text-data-filtering
# --------------------------------------------------------

from typing import List

from pydantic import PositiveInt

from data_juicer.utils.asset_utils import ASSET_DIR, load_words_asset
from data_juicer.utils.constant import Fields, InterVars, StatsKeys
from data_juicer.utils.model_utils import get_model, prepare_model

from ..base_op import OPERATORS, Filter
from ..common import SPECIAL_CHARACTERS, get_words_from_document, words_refinement
from ..common.helper_func import word_list_ratio
from ..common.special_characters import SENTENCEPIECE_STRIP_CHARS
from ..op_fusion import INTER_WORDS

OP_NAME = "stopwords_filter"


@OPERATORS.register_module(OP_NAME)
@INTER_WORDS.register_module(OP_NAME)
class StopWordsFilter(Filter):
    """Filter to keep samples with stopword ratio within a specified range.

    This operator calculates the ratio of stopwords in a sample and keeps samples where this
    ratio is between the specified minimum and maximum values. The stopword ratio is
    computed as the number of stopwords divided by the total number of words. If the
    `tokenization` parameter is set, a Hugging Face tokenizer is used to tokenize the text.
    The stopwords are loaded from a directory, and if the language is set to "all", it
    merges stopwords from all available languages. The key metric is `stopwords_ratio`,
    which is character-based by default. The operator also supports word augmentation for
    specific languages."""

    _batched_op = True

    def __init__(
        self,
        lang: str = "en",
        tokenization: bool = False,
        min_ratio: float = 0.3,
        max_ratio: float = 1.0,
        stopwords_dir: str = ASSET_DIR,
        use_words_aug: bool = False,
        words_aug_group_sizes: List[PositiveInt] = [2],
        words_aug_join_char: str = "",
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param lang: Consider stopwords in what language. If lang ==
            "all", we will adopt the one merged from all the available
            languages
        :param tokenization: whether to use model to tokenize documents
        :param min_ratio: The min filter ratio in this op.
        :param max_ratio: The max filter ratio in this op.
        :param stopwords_dir: The directory storing the stopwords
            file(s) whose name includes "stopwords" and in json format
        :param use_words_aug: Whether to augment words, especially for
            Chinese and Vietnamese
        :param words_aug_group_sizes: The group size of words to augment
        :param words_aug_join_char: The join char between words to
            augment
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.lang = lang
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.use_words_aug = use_words_aug
        self.words_aug_group_sizes = words_aug_group_sizes
        self.words_aug_join_char = words_aug_join_char
        self.model_key = None

        self.STOPWORDS = load_words_asset(words_dir=stopwords_dir, words_type="stopwords")
        # Convert lists to lowercase sets for O(1) membership lookup performance.
        # Words are lower-cased before matching in compute_stats, so the entries
        # in the word list must be lower-cased as well.
        for key in self.STOPWORDS:
            self.STOPWORDS[key] = set(word.lower() for word in self.STOPWORDS[key])
        if "all" not in self.STOPWORDS:
            self.STOPWORDS["all"] = set(val for vals in self.STOPWORDS.values() for val in vals)
        if tokenization:
            self.model_key = prepare_model(model_type="sentencepiece", lang=lang)

    def compute_stats_single(self, sample, context=False):
        # check if it's computed already
        if StatsKeys.stopwords_ratio in sample[Fields.stats]:
            return sample

        if not context and self.model_key is None and not self.use_words_aug:
            sample[Fields.stats][StatsKeys.stopwords_ratio] = word_list_ratio(
                sample[self.text_key], self.STOPWORDS, self.lang
            )
            return sample

        # try to get words from context
        words_key = f"{InterVars.words}-{self.model_key}-{self.text_key}"
        if context and words_key in sample[Fields.context]:
            words = sample[Fields.context][words_key]
        else:
            tokenizer = get_model(self.model_key)
            words = get_words_from_document(
                sample[self.text_key], token_func=tokenizer.encode_as_pieces if tokenizer else None
            )
            if context:
                sample[Fields.context][words_key] = words

        # try to get refined words from context
        refined_words_key = (
            f"{InterVars.refined_words}"
            f"-{self.model_key}-{self.text_key}"
            "-True-SPECIAL_CHARS-"
            f"{self.use_words_aug}-"
            f"{self.words_aug_group_sizes}-"
            f"{self.words_aug_join_char}"
        )
        if self.model_key is not None:
            refined_words_key += "-sentencepiece"
        if context and refined_words_key in sample[Fields.context]:
            words = sample[Fields.context][refined_words_key]
        else:
            words = words_refinement(
                words,
                lower_case=True,
                strip_chars=SENTENCEPIECE_STRIP_CHARS if self.model_key is not None else SPECIAL_CHARACTERS,
                use_words_aug=self.use_words_aug,
                words_aug_group_sizes=self.words_aug_group_sizes,
                words_aug_join_char=self.words_aug_join_char,
            )
            if context:
                sample[Fields.context][refined_words_key] = words

        stopwords_ratio = (
            (sum(map(self.STOPWORDS[self.lang].__contains__, words)) / len(words)) if len(words) != 0 else 0.0
        )

        if stopwords_ratio > 1.0:
            stopwords_ratio = 1.0

        sample[Fields.stats][StatsKeys.stopwords_ratio] = stopwords_ratio
        return sample

    def process_single(self, sample):
        return self.get_keep_boolean(sample[Fields.stats][StatsKeys.stopwords_ratio], self.min_ratio, self.max_ratio)
