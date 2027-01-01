from collections import namedtuple

import numpy as np

from data_juicer.utils.lazy_loader import LazyLoader

torch = LazyLoader("torch")
td = LazyLoader("torch.distributions")
F = LazyLoader("torch.nn.functional")
stats = LazyLoader("scipy.stats")

# result of a significance test that found no evidence of a difference, used
# when the test is undefined (empty inputs, or two identical constant inputs)
NoEvidenceResult = namedtuple("NoEvidenceResult", ["statistic", "pvalue"])


def _is_missing(value):
    return value is None or (isinstance(value, (float, np.floating)) and bool(np.isnan(value)))


class Measure(object):
    """Base class for Measure distribution."""

    name = "base"

    def measure(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return self.measure(*args, **kwargs)

    def _convert_to_tensor(self, p):
        """
        Convert input data to torch tensor.
        :param p: input data, now support
            [`scalar`,`list`, `tuple`, `torch binary file`, and `Categorical`].
        :return: torch tensor
        """
        if isinstance(p, torch.Tensor):
            return p
        elif isinstance(p, td.Categorical):
            return p.probs
        elif isinstance(p, str):
            return torch.load(p)
        else:
            return torch.tensor(p)

    def _convert_to_categorical(self, p):
        """
        Convert input data to torch Categorical.
        :param p: input data, now support
            [`scalar`,`list`, `tuple`, `torch binary file`, and `Categorical`].
        :return: torch Categorical
        """
        if isinstance(p, td.Categorical):
            return p
        elif isinstance(p, torch.Tensor):
            return td.Categorical(p)
        elif isinstance(p, str):
            return td.Categorical(torch.load(p))
        else:
            return td.Categorical(torch.tensor(p))

    def _convert_to_ndarray(self, p):
        """
        Convert input data to torch tensor.
        :param p: input data, now support
            [`scalar`,`list`, `tuple`, `torch binary file`, and `Categorical`].
        :return: torch tensor
        """
        return self._convert_to_tensor(p).numpy()


class KLDivMeasure(Measure):
    """
    Measure Kullback-Leibler divergence.
    """

    name = "kl_divergence"

    def measure(self, p, q):
        p = self._convert_to_categorical(p)
        q = self._convert_to_categorical(q)
        assert p.probs.shape == q.probs.shape, (
            "The two inputs have different shape:" f"{p.probs.shape} != {q.probs.shape} in {self.name}"
        )
        return F.kl_div(q.logits, p.probs, log_target=False, reduction="sum")


class JSDivMeasure(Measure):
    """
    Measure Jensen-Shannon divergence.
    """

    name = "js_divergence"

    def measure(self, p, q):
        p = self._convert_to_categorical(p)
        q = self._convert_to_categorical(q)
        assert p.probs.shape == q.probs.shape, (
            "The two inputs have different shape:" f"{p.probs.shape} != {q.probs.shape} in {self.name}"
        )

        # Give each distribution equal weight even when the input counts have different totals.
        m = 0.5 * (p.probs + q.probs)
        kl_p = KLDivMeasure()(p, m)
        kl_q = KLDivMeasure()(q, m)
        js = 0.5 * (kl_p + kl_q)
        return js


class CrossEntropyMeasure(Measure):
    """
    Measure Cross-Entropy.
    """

    name = "cross_entropy"

    def measure(self, p, q):
        p = self._convert_to_categorical(p)
        q = self._convert_to_categorical(q)
        assert p.probs.shape == q.probs.shape, (
            "The two inputs have different shape: " f"{p.probs.shape} != {q.probs.shape} in {self.name}"
        )
        return F.cross_entropy(q.logits, p.probs, reduction="sum")


class EntropyMeasure(Measure):
    """
    Measure Entropy.
    """

    name = "entropy"

    def measure(self, p):
        p = self._convert_to_categorical(p)
        return p.entropy()


class RelatedTTestMeasure(Measure):
    """
    Measure whether two distributions differ significantly, e.g. the stats or
    tags of a dataset before and after an OP.

    For continuous features or distributions, the inputs are the dataset stats
    lists, and Welch's t-test compares their means on the raw values. The two
    lists may have different lengths.
    For discrete features or distributions, the inputs are the tags or the
    categories lists, and the chi-square test of homogeneity compares the
    category proportions.

    Ref:
    https://en.wikipedia.org/wiki/Welch%27s_t-test
    https://en.wikipedia.org/wiki/Chi-squared_test
    """

    name = "t-test"

    @staticmethod
    def stats_to_hist(p, q):
        p = np.array(p)
        q = np.array(q)

        # get common maximum number of data samples, and max/min values
        max_data_num = max(len(p), len(q))
        min_val = min(min(p), min(q))
        max_val = max(max(p), max(q))

        # get a recommended number of bins
        rec_bins = max(int(np.sqrt(max_data_num)), 10)

        # get the common bin edges
        common_p = np.append(p, [min_val, max_val])
        hist_p, bin_edges = np.histogram(common_p, bins=rec_bins)
        # restore the hist of the original p
        hist_p[0] -= 1
        hist_p[-1] -= 1
        # get the hist of the original q using the common bin edges
        hist_q, _ = np.histogram(q, bins=bin_edges)
        return hist_p, hist_q, bin_edges

    @staticmethod
    def flatten_list(lst):
        res = []
        for s in lst:
            if isinstance(s, list):
                res.extend(RelatedTTestMeasure.flatten_list(s))
            else:
                res.append(s)
        return res

    @staticmethod
    def category_to_hist(p, q):
        # flatten the list
        p = RelatedTTestMeasure.flatten_list(p)
        q = RelatedTTestMeasure.flatten_list(q)

        # get the common categories
        cat_p = set(p)
        cat_q = set(q)
        cat_common = cat_p.union(cat_q)

        # get category distributions
        count_p = {cat: 0 for cat in cat_common}
        count_q = {cat: 0 for cat in cat_common}
        for cat in p:
            count_p[cat] += 1
        for cat in q:
            count_q[cat] += 1

        # only keep distribution values sorted by counts
        sorted_cat = list(count_p.items())
        sorted_cat.sort(key=lambda it: it[1], reverse=True)
        sorted_cat = [it[0] for it in sorted_cat]
        # get the value dist
        hist_p = [count_p[cat] for cat in sorted_cat]
        hist_q = [count_q[cat] for cat in sorted_cat]

        return hist_p, hist_q, count_p, count_q, sorted_cat

    def measure(self, p, q):
        """
        :param p: the first feature or distribution. (stats/tags/categories)
        :param q: the second feature or distribution. (stats/tags/categories)
        :return: the test result, with the `statistic` and `pvalue`
            attributes. For stats, it's the result of Welch's t-test
            (`TtestResult`); for tags or categories, it's the result of the
            chi-square test (`Chi2ContingencyResult`). If the test is
            undefined, e.g. an input is empty or both inputs are the same
            constant, it's a `NoEvidenceResult` with statistic 0 and pvalue 1.
            Missing values (`None` and `NaN`) are ignored before testing.
        """
        p = [val for val in self.flatten_list(p) if not _is_missing(val)]
        q = [val for val in self.flatten_list(q) if not _is_missing(val)]
        if len(p) == 0 or len(q) == 0:
            return NoEvidenceResult(statistic=0.0, pvalue=1.0)

        if isinstance(p[0], str):
            # discrete tags or categories: chi-square test of homogeneity on
            # the category counts
            hist_p, hist_q = self.category_to_hist(p, q)[:2]
            return stats.chi2_contingency([hist_p, hist_q])

        # continuous stats: Welch's t-test on the raw values
        ttest_res = stats.ttest_ind(np.asarray(p, dtype=float), np.asarray(q, dtype=float), equal_var=False)
        if np.isnan(ttest_res.pvalue):
            return NoEvidenceResult(statistic=0.0, pvalue=1.0)
        return ttest_res
