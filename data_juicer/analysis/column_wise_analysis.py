import logging
import math
import os

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from data_juicer.utils.constant import DEFAULT_PREFIX, Fields
from data_juicer.utils.lazy_loader import LazyLoader

from .overall_analysis import OverallAnalysis

fm = LazyLoader("matplotlib.font_manager")
plt = LazyLoader("matplotlib.pyplot")


def get_row_col(total_num, factor=2):
    """
    Given the total number of stats figures, get the "best" number of rows and
    columns. This function is needed when we need to store all stats figures
    into one image.

    :param total_num: Total number of stats figures
    :param factor: Number of sub-figure types in each figure. In
        default, it's 2, which means there are histogram and box plot
        for each stat figure
    :return: "best" number of rows and columns, and the grid list
    """
    if factor <= 0 or total_num <= 0:
        return 0, 0, []
    n = total_num * factor  # actual number of figures
    now_col = factor  # search from the minimum number of columns
    now_row = total_num
    for col in range(factor, n + 1, factor):
        row = n * 1.0 / col
        if row != int(row):  # skip non-integer results
            continue
        if col > row:
            # object: minimum the difference between number of columns and rows
            if abs(col - row) > abs(now_col - now_row):
                break
            else:
                now_row = row
                now_col = col
                break
        now_row = row
        now_col = col

    # different sub-figures of the same stats should be in the same row
    now_col = now_col // factor

    # get grid indexes
    grids = []
    for i in range(total_num):
        grids.append((i // now_col, i % now_col))

    return int(now_row), int(now_col), grids


class ColumnWiseAnalysis:
    """Apply analysis on each column of stats respectively."""

    def __init__(self, dataset, output_path, overall_result=None, save_stats_in_one_file=True):
        """
        Initialization method

        :param dataset: the dataset to be analyzed
        :param output_path: path to store the analysis results
        :param overall_result: optional precomputed overall stats result
        :param save_stats_in_one_file: whether save all analysis figures of all
            stats into one image file
        """
        # setup matplotlib
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
        self.font = os.environ.get("ANALYZER_FONT", "Heiti SC")

        plt.rcParams["font.sans-serif"] = [self.font]
        plt.rcParams["axes.unicode_minus"] = False

        self.stats = pd.DataFrame(dataset[Fields.stats])
        self.meta = pd.DataFrame(dataset[Fields.meta])
        # remove non-tag columns
        meta_columns = self.meta.columns
        for col_name in meta_columns:
            if not col_name.startswith(DEFAULT_PREFIX):
                self.meta = self.meta.drop(col_name, axis=1)
        self.output_path = output_path
        if not os.path.exists(self.output_path):
            os.makedirs(self.output_path)

        # if no overall description provided, analyze it from scratch
        if overall_result is None:
            oa = OverallAnalysis(dataset, output_path)
            overall_result = oa.analyze()
        self.overall_result = overall_result

        self.save_stats_in_one_file = save_stats_in_one_file

    def analyze(self, show_percentiles=False, show=False, skip_export=False):
        """
        Apply analysis and draw the analysis figure for stats.

        :param show_percentiles: whether to show the percentile line in
            each sub-figure. If it's true, there will be several red
            lines to indicate the quantiles of the stats distributions
        :param show: whether to show in a single window after drawing
        :param skip_export: whether save the results into disk
        :return:
        """
        # number of sub-figures for each stat. There are histogram and box plot
        # for now, so it's 2.
        num_subcol = 2

        # Default width and height unit for each sub-figure
        width_unit = 4
        height_unit = 6

        stats_and_meta = pd.concat([self.stats, self.meta], axis=1)
        all_columns = [
            col_name for col_name in stats_and_meta.columns.to_list() if col_name in self.overall_result.columns
        ]
        num = len(all_columns)
        if num == 0:
            # e.g. only tagging OPs whose meta fields are not analyzed
            logger.warning("There is no stats or meta column to plot, so the column-wise analysis is skipped.")
            return

        # get the recommended "best" number of columns and rows
        rec_row, rec_col, grid_indexes = get_row_col(num, num_subcol)

        if self.save_stats_in_one_file:
            # if save_stats_in_one_file is opened, use recommended "best"
            # number of columns and rows to initialize the image panel.
            rec_width = rec_col * num_subcol * width_unit
            rec_height = rec_row * height_unit
            fig = plt.figure(figsize=(rec_width, rec_height), layout="constrained")
            subfigs = fig.subfigures(rec_row, rec_col, wspace=0.01)
        for i, column_name in enumerate(tqdm(all_columns, desc="Column")):
            data = stats_and_meta[column_name]
            # explode data to flatten inner list. Samples without a value (None or
            # an empty list) become NaN, which matplotlib and wordcloud can't handle
            data = data.explode().infer_objects().dropna()
            grid = grid_indexes[i]
            if self.save_stats_in_one_file:
                if rec_col == 1:
                    grid = grid[0]
                elif rec_row == 1:
                    grid = grid[1]

                if rec_col == 1 and rec_row == 1:
                    subfig = subfigs
                else:
                    subfig = subfigs[grid]
                subfig.set_facecolor("0.85")

            # numeric or string via nan. Apply different plot method for them.
            # Boolean columns (numpy, pandas nullable, or pyarrow-backed) have
            # a non-NaN `top` in overall_result but must be treated as numeric
            # for histogram/boxplot — numpy.histogram does not support boolean
            # subtraction, and wordcloud requires string keys.
            is_bool = pd.api.types.is_bool_dtype(data) or (
                data.dtype == object and pd.api.types.infer_dtype(data, skipna=False) == "boolean"
            )
            sampled_top = self.overall_result[column_name].get("top")
            if pd.isna(sampled_top) or is_bool:
                if is_bool:
                    data = data.astype(int)
                # numeric or numeric list -- draw histogram and box plot for
                # this stat
                percentiles = self.overall_result[column_name] if show_percentiles else None

                # get axes for each subplot
                if self.save_stats_in_one_file:
                    axes = subfig.subplots(1, num_subcol)
                else:
                    axes = [None] * num_subcol

                if not skip_export:
                    # draw histogram
                    self.draw_hist(
                        axes[0],
                        data,
                        os.path.join(self.output_path, f"{column_name}-hist.png"),
                        percentiles=percentiles,
                    )

                    # draw box
                    self.draw_box(
                        axes[1], data, os.path.join(self.output_path, f"{column_name}-box.png"), percentiles=percentiles
                    )
            else:
                # object (string) or string list -- only draw histogram for
                # this stat
                if self.save_stats_in_one_file:
                    axes = subfig.subplots(1, num_subcol)
                else:
                    axes = [None] * num_subcol

                if not skip_export:
                    self.draw_hist(axes[0], data, os.path.join(self.output_path, f"{column_name}-hist.png"))

                    self.draw_wordcloud(axes[1], data, os.path.join(self.output_path, f"{column_name}-wordcloud.png"))

            # add a title to the figure of this stat
            if self.save_stats_in_one_file:
                subfig.suptitle(f"{data.name}", fontsize="x-large", fontweight="bold")

        if self.save_stats_in_one_file:
            if not skip_export:
                fig.savefig(os.path.join(self.output_path, "all-stats.png"))
            if show:
                plt.show()
            # TODO: (fixme) the saved png sometime are blank
            plt.close(fig)

    @staticmethod
    def _release_figure(ax, own_fig, show):
        """
        Release the figure of a plot after it is saved to its own file.

        :param ax: the axes that was drawn
        :param own_fig: the figure created for this plot, or None if the axes
            was given by the caller
        :param show: whether to show in a single window before releasing
        """
        if show:
            plt.show()
        if own_fig is not None:
            # close it, otherwise pyplot keeps it as the current figure and
            # later plots, e.g. of the next analysis in this process, would be
            # drawn on it
            plt.close(own_fig)
        elif not show:
            # if no showing, we need to clear this axes to avoid
            # accumulated overlapped figures in different draw_xxx function
            # calling
            ax.clear()

    def draw_hist(self, ax, data, save_path, percentiles=None, show=False):
        """
        Draw the histogram for the data.

        :param ax: the axes to draw
        :param data: data to draw
        :param save_path: the path to save the histogram figure
        :param percentiles: the overall analysis result of the data
            including percentile information
        :param show: whether to show in a single window after drawing
        :return:
        """
        if pd.api.types.is_numeric_dtype(data):
            # recommended number of bins
            data_num = len(data)
            rec_bins = max(int(math.sqrt(data_num)), 10)
        else:
            # matplotlib places the categories at 0, 1, 2, ... on the x axis.
            # Give each one its own bin, otherwise a bar would sum up the counts
            # of several categories but show only one label
            rec_bins = np.arange(max(data.nunique(), 1) + 1) - 0.5

        # if ax is None, draw on a new figure using plot method in pandas
        own_fig = None
        if ax is None:
            own_fig, ax = plt.subplots(figsize=(20, 16))
            data.hist(bins=rec_bins, ax=ax)
        else:
            ax.hist(data, bins=rec_bins)

        # set axes
        ax.set_xlabel(data.name)
        ax.set_ylabel("Count")

        # draw percentile lines if it's not None
        if percentiles is not None:
            ymin, ymax = ax.get_ylim()
            for percentile in percentiles.keys():
                # skip other information
                if percentile in {"count", "unique", "top", "freq", "std"}:
                    continue
                value = percentiles[percentile]

                ax.vlines(x=value, ymin=ymin, ymax=ymax, colors="r")
                ax.text(x=value, y=ymax, s=percentile, rotation=30, color="r")
                ax.text(x=value, y=ymax * 0.97, s=str(round(value, 3)), rotation=30, color="r")

        if not self.save_stats_in_one_file:
            # save into file
            ax.figure.savefig(save_path)
            self._release_figure(ax, own_fig, show)
        else:
            # add a little rotation on labels of x axis to avoid overlapping
            ax.tick_params(axis="x", rotation=25)

    def draw_box(self, ax, data, save_path, percentiles=None, show=False):
        """
        Draw the box plot for the data.

        :param ax: the axes to draw
        :param data: data to draw
        :param save_path: the path to save the box figure
        :param percentiles: the overall analysis result of the data
            including percentile information
        :param show: whether to show in a single window after drawing
        :return:
        """
        # if ax is None, draw on a new figure using plot method in pandas
        own_fig = None
        if ax is None:
            own_fig, ax = plt.subplots(figsize=(20, 16))
            data.plot.box(ax=ax)
        else:
            ax.boxplot(data)

        # set axes
        ax.set_ylabel(data.name)

        # draw percentile lines if it's not None
        if percentiles is not None:
            xmin, xmax = ax.get_xlim()
            for percentile in percentiles.keys():
                # skip other information
                if percentile in {"count", "unique", "top", "freq", "std"}:
                    continue
                value = percentiles[percentile]

                ax.hlines(y=value, xmin=xmin, xmax=xmax, colors="r")
                ax.text(y=value, x=xmin + (xmax - xmin) * 0.6, s=f"{percentile}: {round(value, 3)}", color="r")

        if not self.save_stats_in_one_file:
            # save into file
            ax.figure.savefig(save_path)
            self._release_figure(ax, own_fig, show)

    def draw_wordcloud(self, ax, data, save_path, show=False):
        word_list = data.tolist()
        word_nums = {}
        for w in word_list:
            if w is None:
                continue
            if w in word_nums:
                word_nums[w] += 1
            else:
                word_nums[w] = 1

        wordcloud = LazyLoader("wordcloud")
        wc = wordcloud.WordCloud(font_path=fm.findfont(self.font), width=400, height=320)
        wc.generate_from_frequencies(word_nums)

        own_fig = None
        if ax is None:
            own_fig, ax = plt.subplots(figsize=(20, 16))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")

        if not self.save_stats_in_one_file:
            # save into file
            wc.to_file(save_path)
            self._release_figure(ax, own_fig, show)
