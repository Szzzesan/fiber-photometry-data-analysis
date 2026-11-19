import os
import time

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib import lines
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.transforms import ScaledTranslation
import seaborn as sns

import config
import data_loader
import helper

mpl.rcParams['figure.dpi'] = 300

# --- shared colors (same as fig_dopamine / elife_fig2) ---
BLOCK_PALETTE = {'0.4': sns.color_palette('Set2')[0], '0.8': sns.color_palette('Set2')[1]}
BLOCK_LABELS = {'0.4': 'low', '0.8': 'high'}
TIME_PALETTE = 'Reds_r'  # palette used for the different time ranges
SUMMARY_COLOR = 'dimgray'  # pooled (not block-split) summary curves
ANIMAL_ORDER = ['SZ036', 'SZ037', 'SZ038', 'SZ039', 'SZ042', 'SZ043', 'RK007', 'RK008']

# --- text / line styles: same as elife_fig1 and elife_fig2 (STYLE_FIG1) ---
# 9 in wide, matplotlib default 10-pt text, 'large' bold panel letters, 1-pt data lines.
STYLE = dict(lw=1, marker_size=3, capsize=2, swarm_size=1)
QUANTILE_COLOR = 'red'  # quintile dots + error bars in D and H, distinct from the gray curves


# ======================================================================================================================
# A: example trial
# ======================================================================================================================
def figa_example_trial_1d_traces(zscore, trial_df, example_trial_id, ax=None):
    assert example_trial_id in set(
        trial_df['trial']), f"example_trial_id {example_trial_id} not found in trial_df['trial']"
    row_id_bool = trial_df['trial'] == example_trial_id
    snippet_begin = trial_df.loc[row_id_bool, 'bg_entry'].values[0]
    snippet_end = trial_df.loc[row_id_bool, 'exp_exit'].values[0]
    in_snippet = (zscore['time_recording'] > snippet_begin) & (zscore['time_recording'] < snippet_end)
    timestamps_to_plot = zscore.loc[in_snippet, 'time_recording'].values
    DA_trace_to_plot = zscore.loc[in_snippet, 'green_left'].values

    bg_entry = trial_df.loc[row_id_bool, 'bg_entry'].values[0]
    bg_exit = trial_df.loc[row_id_bool, 'bg_exit'].values[0] - bg_entry
    exp_entry = trial_df.loc[row_id_bool, 'exp_entry'].values[0] - bg_entry
    exp_exit = trial_df.loc[row_id_bool, 'exp_exit'].values[0] - bg_entry
    entries = [0, exp_entry]
    exits = [bg_exit, exp_exit]
    rewards = trial_df.loc[row_id_bool, 'rewards'].values[0] - bg_entry
    licks = trial_df.loc[row_id_bool, 'licks'].values[0] - bg_entry
    relative_time = timestamps_to_plot - bg_entry
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 2))
        return_handle = True
        ax.set_title(f'Example trial: {example_trial_id}')
    else:
        fig = None
        return_handle = False
        ax.set_title('Example Trial')
    ax.axvspan(0, bg_exit, ymin=0.89, ymax=1, facecolor='skyblue', alpha=0.6, edgecolor='none', label='Context Port')
    ax.axvspan(exp_entry, exp_exit, ymin=0.89, ymax=1, facecolor='lightcoral', alpha=0.6, edgecolor='none',
               label='Investment Port')
    draw_vertical_lines(ax, licks, ymin=0.9, ymax=1, color='grey', alpha=0.1)
    draw_vertical_lines(ax, entries, color='g', linestyle='--')
    draw_vertical_lines(ax, exits, color='r', linestyle='--')
    draw_vertical_lines(ax, rewards, color='b')
    ax.plot(relative_time, DA_trace_to_plot, color='black', linewidth=STYLE['lw'])
    ax.set_xlabel('Time since Trial Starts (s)')
    ax.set_ylabel('DA (z-score)')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, ax


def figa_example_trial_legend(ax=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(2, 1))
        show = True
    else:
        show = False

    lines_for_legend = [
        lines.Line2D([0, 0], [0, 10], color='g', linestyle=(0, (3, 1.5)), label='Entry'),
        lines.Line2D([0, 0], [0, 10], color='b', linestyle='solid', label='Reward'),
        lines.Line2D([0, 0], [0, 10], color='r', linestyle=(0, (3, 1.5)), label='Exit'),
        lines.Line2D([0, 0], [0, 10], color='grey', linestyle='solid', label='Lick Times'),
    ]
    context_port_patch = mpatches.Patch(facecolor='skyblue', alpha=0.6, edgecolor='none', label='Context Port')
    investment_port_patch = mpatches.Patch(facecolor='lightcoral', alpha=0.6, edgecolor='none', label='Investment Port')

    all_handles = lines_for_legend + [context_port_patch, investment_port_patch]
    legend = ax.legend(handles=all_handles, loc='center left', bbox_to_anchor=(0, 0.5), prop={'size': 7.5},
                       frameon=False)

    # make the lines in the legend vertical
    legend.legend_handles[0].set_data([8, 8], [-1, 8])
    legend.legend_handles[1].set_data([8, 8], [0, 6])
    legend.legend_handles[2].set_data([8, 8], [-1, 8])
    legend.legend_handles[3].set_data([8, 8], [0, 6])
    legend.legend_handles[3].set_linewidth(1)
    ax.axis('off')

    if show:
        plt.tight_layout()
        plt.show()
    else:
        return ax


# ======================================================================================================================
# B: histology
# ======================================================================================================================
def figb_histology(title, ax=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(3, 2))
        return_handle = True
    else:
        fig = None
        return_handle = False
    img = mpimg.imread(title)
    ax.imshow(img)
    ax.axis("off")
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, ax


# ======================================================================================================================
# C, E, G: example-session heatmaps + mean traces
# ======================================================================================================================
def resample_data_for_heatmap(zscore, zscore_branch, reward_df, cutoff_pre_reward=-0.5, cutoff_post_reward=2,
                              bin_size_s=0.05, category_by='time_in_port'):
    """
    Put the time series data on a canvas aligned to each reward in the investment port.
    Each row runs until the next reward (or port exit), whichever comes first.
    Returns:
        1. a uniform time vector from cutoff_pre_reward to cutoff_post_reward with bin_size_s steps;
        2. category code array telling which category each heatmap row belongs to
        3. category labels
        4. heatmap matrix for directly putting into the seaborn heatmap function
    Arguments:
        category_by: 'time_in_port' (quartiles of reward time from entry) or 'block'
    """
    valid_df = reward_df[
        reward_df['time_in_port'].notna() & (reward_df['IRI_prior'] > 1) & (reward_df['IRI_post'] >= 0.6)].copy()

    if category_by == 'time_in_port':
        qt1, qt2, qt3 = [np.round(valid_df['time_in_port'].quantile(q), 1) for q in (0.25, 0.5, 0.75)]
        bins = [0, qt1, qt2, qt3, np.inf]
        cat_labels = [f'{bins[i]}-{bins[i + 1]}' for i in range(len(bins) - 1)]
        cat_labels[-1] = f'>{bins[-2]}'
        valid_df['cat_code'] = pd.cut(valid_df['time_in_port'], bins=bins, labels=False, right=False)
        sorted_df = valid_df.sort_values(by='time_in_port').reset_index(drop=True)
    elif category_by == 'block':
        cat_labels = ['low', 'high']
        valid_df['cat_code'] = np.nan
        valid_df.loc[valid_df['block'] == '0.4', 'cat_code'] = 0
        valid_df.loc[valid_df['block'] == '0.8', 'cat_code'] = 1
        sorted_df = valid_df.sort_values(by=['block', 'time_in_port']).reset_index(drop=True)
    else:
        raise ValueError("category_by must be 'time_in_port' or 'block'")

    original_timestamps = zscore['time_recording'].values
    original_zscore = zscore[zscore_branch].values

    uniform_time_vector = np.arange(cutoff_pre_reward, cutoff_post_reward + bin_size_s, bin_size_s)
    heatmap_matrix = np.full((len(sorted_df), len(uniform_time_vector)), np.nan)

    for idx, row in sorted_df.iterrows():
        start_time = row['reward_time'] + cutoff_pre_reward
        end_time = row['exit_time'] if pd.isna(row['next_reward_time']) else row['next_reward_time']
        if end_time - start_time < 0:
            continue
        target_timestamps_absolute = np.arange(start_time, end_time, bin_size_s)
        search_start_idx = max(0, helper.find_closest_value(original_timestamps, start_time))
        search_end_idx = min(len(original_timestamps), helper.find_closest_value(original_timestamps, end_time))
        source_timestamps = original_timestamps[search_start_idx:search_end_idx]
        source_zscores = original_zscore[search_start_idx:search_end_idx]
        if source_timestamps.size == 0:
            print(f"Source timestamps empty: {start_time}, {end_time}")
            continue
        resampled_zscores = np.interp(target_timestamps_absolute, source_timestamps, source_zscores)
        n = min(len(resampled_zscores), len(uniform_time_vector))
        heatmap_matrix[idx, :n] = resampled_zscores[:n]
    category_codes = sorted_df['cat_code'].values
    return uniform_time_vector, category_codes, cat_labels, heatmap_matrix


def resample_data_for_IRI_heatmap(zscore, zscore_branch, reward_df, cutoff_pre=-0.5, cutoff_post=2, bin_size_s=0.05):
    """
    Same as resample_data_for_heatmap, but rows are sorted and split into tertiles by the interval from the prior
    reward (IRI_prior). Ported from fig4-4_heatmap_and_summary_DA_vs_IRI.py.
    """
    valid_df = reward_df[
        reward_df['IRI_prior'].notna()
        & (reward_df['IRI_prior'] > 1)
        & (reward_df['IRI_post'] >= 0.6)].copy()

    tt1 = np.round(valid_df['IRI_prior'].quantile(0.33), 2)
    tt2 = np.round(valid_df['IRI_prior'].quantile(0.67), 2)
    bins = [1, tt1, tt2, np.inf]
    cat_labels = [f'{bins[i]}-{bins[i + 1]}' for i in range(len(bins) - 1)]
    cat_labels[-1] = f'>{bins[-2]}'

    valid_df['cat_code'] = pd.cut(valid_df['IRI_prior'], bins=bins, labels=False, right=False)
    sorted_df = valid_df.sort_values(by='IRI_prior').reset_index(drop=True)

    original_t = zscore['time_recording'].values
    original_v = zscore[zscore_branch].values
    uniform_t = np.arange(cutoff_pre, cutoff_post + bin_size_s, bin_size_s)
    heatmap_matrix = np.full((len(sorted_df), len(uniform_t)), np.nan)

    for idx, row in sorted_df.iterrows():
        t_rew = row['reward_time']
        t_next = row['next_reward_time']
        time_to_next = t_next - t_rew if pd.notna(t_next) else cutoff_post
        target_t = t_rew + uniform_t
        idx_s = helper.find_closest_value(original_t, t_rew + cutoff_pre)
        idx_e = helper.find_closest_value(original_t, t_rew + cutoff_post)
        if (idx_e - idx_s) > 1:
            resampled = np.interp(target_t, original_t[idx_s:idx_e], original_v[idx_s:idx_e])
            resampled[uniform_t > time_to_next] = np.nan  # stop each row at the next reward
            heatmap_matrix[idx, :len(resampled)] = resampled

    return uniform_t, sorted_df['cat_code'].values, cat_labels, heatmap_matrix


def plot_heatmap_and_mean_traces(time_vector, category_codes, cat_labels, heatmap_matrix, palette=TIME_PALETTE,
                                 split_cat=0, legend_title='Time in Port', animal=None, hemi=None, session_name=None,
                                 axes=None):
    """
    Plot a heatmap (with a category bar on its left) and the mean +/- SEM trace of each category side by side.
    axes = [category bar, heatmap, colorbar, mean traces]
    """
    if heatmap_matrix.size == 0:
        print("No data to plot after filtering.")
        return None, None
    # --- 1. Calculate mean and sems ---
    trace_stats = {}
    for i, label in enumerate(cat_labels):
        sub_matrix = heatmap_matrix[category_codes == i]
        if sub_matrix.shape[0] > 0:
            mean_trace = np.nanmean(sub_matrix, axis=0)
            n_samples = np.sum(~np.isnan(sub_matrix), axis=0)
            with np.errstate(divide='ignore', invalid='ignore'):
                sem_trace = np.nanstd(sub_matrix, axis=0) / np.sqrt(n_samples)
            sem_trace[np.isnan(sem_trace)] = 0
            trace_stats[label] = {'mean': mean_trace, 'lower_bound': mean_trace - sem_trace,
                                  'upper_bound': mean_trace + sem_trace}

    # --- 2. Prepare axes ---
    if axes is None:
        fig = plt.figure(figsize=(8, 4))
        gs_outer = GridSpec(1, 2, width_ratios=[21.5, 20], wspace=0.3)
        gs_inner = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], width_ratios=[0.5, 20, 1], wspace=0.05)
        ax_bars = fig.add_subplot(gs_inner[0, 0])
        ax_heatmap = fig.add_subplot(gs_inner[0, 1])
        ax_cbar = fig.add_subplot(gs_inner[0, 2])
        ax_mean = fig.add_subplot(gs_outer[0, 1])
        return_handle = True
    else:
        fig = None
        return_handle = False
        ax_bars, ax_heatmap, ax_cbar, ax_mean = axes

    # --- 3. Plotting ---
    if split_cat:  # add a blank row between categories
        change_indices = np.where(np.diff(category_codes) != 0)[0] + 1
        for i in reversed(change_indices):
            heatmap_matrix = np.insert(heatmap_matrix, i, np.nan, axis=0)
            category_codes = np.insert(category_codes, i, np.nan)

    if np.all(np.isnan(heatmap_matrix)):
        print("No valid epochs were found to plot.")
        ax_heatmap.text(0.5, 0.5, 'No Data', ha='center', va='center')
        if return_handle:
            fig.show()
            return fig, ax_heatmap

    cat_num = len(cat_labels)
    palette_to_use = list(sns.color_palette(palette, n_colors=cat_num + 1))[:cat_num]
    custom_cat_cmap = ListedColormap(palette_to_use)
    nodes = [0.0, 0.5, 0.75, 1.0]
    colors = ["blue", "black", "red", "yellow"]
    custom_cmap = LinearSegmentedColormap.from_list("my_cmap", list(zip(nodes, colors)))

    sns.heatmap(category_codes[:, np.newaxis], ax=ax_bars, cmap=custom_cat_cmap, cbar=False, xticklabels=False,
                yticklabels=False)
    ax_bars.set_ylabel(None)

    sns.heatmap(heatmap_matrix, ax=ax_heatmap, cmap=custom_cmap, center=0, cbar=True, yticklabels=False,
                cbar_ax=ax_cbar)
    ax_cbar.set_ylabel('DA (z-score)', fontsize='small', rotation=-90, labelpad=3, va="bottom")
    ax_cbar.tick_params(direction='in', color='white', labelsize='small')

    # x ticks in seconds
    cutoff_pre_reward = round(time_vector[0], 1)
    cutoff_post_reward = round(time_vector[-1], 1)
    bin_size_s = round((time_vector[-1] - time_vector[0]) / (len(time_vector) - 1), 2)
    xtick_labels = [cutoff_pre_reward, 0, 1, int(cutoff_post_reward)]
    zero_pos = np.abs(time_vector - 0).argmin()
    xtick_positions = [0, zero_pos, zero_pos + int(1 / bin_size_s), len(time_vector) - 1]

    ax_heatmap.axvline(x=zero_pos, color='white', linestyle='--')
    ax_heatmap.set_xticks(xtick_positions)
    ax_heatmap.set_xticklabels(xtick_labels, rotation=0)
    ax_heatmap.set_ylabel(None)

    for i, label in enumerate(cat_labels):
        ax_mean.plot(time_vector, trace_stats[label]['mean'], label=label, color=palette_to_use[i], linewidth=STYLE['lw'])
        ax_mean.fill_between(time_vector, trace_stats[label]['lower_bound'], trace_stats[label]['upper_bound'],
                             color=palette_to_use[i], alpha=0.4, edgecolor='none')
    ax_mean.axvline(x=0, color='blue', linestyle='--')
    ax_mean.spines['top'].set_visible(False)
    ax_mean.spines['right'].set_visible(False)
    ax_mean.set_xlim([cutoff_pre_reward, cutoff_post_reward])
    ax_mean.set_xticks(xtick_labels)
    ax_mean.xaxis.set_major_formatter(mticker.FormatStrFormatter('%g'))
    ax_mean.set_ylabel('Mean DA (z-score)', labelpad=2)
    # legend sits in the flat post-transient region (right, middle height) so it does not cover the peaks
    leg = ax_mean.legend(title=legend_title, loc='center right', bbox_to_anchor=(1.05, 0.52),
                         prop={'weight': 'normal', 'size': 'x-small'},
                         title_fontproperties={'weight': 'normal', 'size': 'x-small'},
                         handlelength=1.2, labelspacing=0.25, borderpad=0.3, frameon=False)
    leg.get_title().set_ha('center')

    for ax in [ax_heatmap, ax_mean]:
        ax.set_xlabel('Time from Reward (s)')

    if return_handle:
        fig.suptitle(f'{animal}{hemi}: {session_name}')
        fig.tight_layout()
        fig.show()


def figc_example_session_heatmap_split_by_NRI(zscore, zscore_branch, reward_df, animal=None, hemi=None, session=None,
                                              axes=None):
    time_vec, cat_codes, cat_labels, heatmap_mat = resample_data_for_heatmap(
        zscore, zscore_branch, reward_df, cutoff_pre_reward=-0.5, cutoff_post_reward=2, bin_size_s=0.05,
        category_by='time_in_port')
    plot_heatmap_and_mean_traces(time_vec, cat_codes, cat_labels, heatmap_mat, palette=TIME_PALETTE, split_cat=0,
                                 legend_title='Reward Time\nfrom Entry (s)', animal=animal, hemi=hemi,
                                 session_name=session, axes=axes)


def fige_example_session_heatmap_split_by_block(zscore, zscore_branch, reward_df, animal=None, hemi=None, session=None,
                                                axes=None):
    time_vec, cat_codes, cat_labels, heatmap_mat = resample_data_for_heatmap(
        zscore, zscore_branch, reward_df, cutoff_pre_reward=-0.5, cutoff_post_reward=2, bin_size_s=0.05,
        category_by='block')
    plot_heatmap_and_mean_traces(time_vec, cat_codes, cat_labels, heatmap_mat, palette='Set2', split_cat=1,
                                 legend_title='Context\nReward Rate', animal=animal, hemi=hemi, session_name=session,
                                 axes=axes)


def figg_example_session_heatmap_split_by_IRI(zscore, zscore_branch, reward_df, animal=None, hemi=None, session=None,
                                              axes=None):
    time_vec, cat_codes, cat_labels, heatmap_mat = resample_data_for_IRI_heatmap(
        zscore, zscore_branch, reward_df, cutoff_pre=-0.5, cutoff_post=2, bin_size_s=0.05)
    plot_heatmap_and_mean_traces(time_vec, cat_codes, cat_labels, heatmap_mat, palette=TIME_PALETTE, split_cat=0,
                                 legend_title='IRI (s)', animal=animal, hemi=hemi,
                                 session_name=session, axes=axes)


# ======================================================================================================================
# D, F, H: population summaries as continuous curves + quintile overlay
# ======================================================================================================================
def _sliding_window_curve(df, x, y='DA', unit_cols=('animal', 'session'), window_s=0.5, step_s=0.05,
                          min_units=15, x_max_quantile=0.95):
    """
    Continuous summary of y vs. x.
    For every window center c on a grid, each session contributes the mean y of its rewards with |x - c| <= window/2;
    the curve is the mean across sessions (all animals pooled) and the band is the SEM across sessions.
    The curve stops at the `x_max_quantile` quantile of x, and centers supported by fewer than `min_units` sessions
    are dropped, so the sparse tail is not over-interpreted.
    """
    centers = np.arange(np.floor(df[x].min() / step_s) * step_s, df[x].quantile(x_max_quantile) + step_s / 2, step_s)
    unit_means = []
    for _, g in df.groupby(list(unit_cols), observed=True):
        xv = g[x].to_numpy()
        yv = g[y].to_numpy()
        in_window = np.abs(xv[:, None] - centers[None, :]) <= window_s / 2
        counts = in_window.sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            unit_means.append((yv @ in_window) / counts)  # NaN where the session has no rewards in the window
    unit_means = np.vstack(unit_means)
    n_units = np.sum(~np.isnan(unit_means), axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.nanmean(unit_means, axis=0)
        sem = np.nanstd(unit_means, axis=0, ddof=1) / np.sqrt(n_units)
    keep = n_units >= min_units
    return pd.DataFrame({'x': centers[keep], 'mean': mean[keep], 'sem': sem[keep], 'n_units': n_units[keep]})


def _quantile_summary(df, x, y='DA', n_quantiles=5, unit_cols=('animal', 'session')):
    """
    Split rewards into quantiles of x (quintiles by default), average y within each session x quantile, then
    report mean +/- SEM across sessions. The x position is the median x of each quantile.
    """
    df = df.copy()
    df['q'] = pd.qcut(df[x], q=n_quantiles, labels=False)
    unit_summary = df.groupby(list(unit_cols) + ['q'], observed=True)[y].mean().reset_index()
    summary = unit_summary.groupby('q')[y].agg(mean='mean', sem='sem', n_units='count').reset_index()
    summary['x'] = df.groupby('q')[x].median().values
    return summary


def _plot_curve(ax, df, x, color, label=None, window_s=0.5, min_units=15, x_range=None):
    """x_range: optional (lo, hi); the curve is only drawn inside it."""
    curve = _sliding_window_curve(df, x, window_s=window_s, min_units=min_units)
    if x_range is not None:
        curve = curve[(curve['x'] >= x_range[0]) & (curve['x'] <= x_range[1])]
    ax.plot(curve['x'], curve['mean'], color=color, linewidth=STYLE['lw'], label=label, zorder=2)
    ax.fill_between(curve['x'], curve['mean'] - curve['sem'], curve['mean'] + curve['sem'],
                    color=color, alpha=0.3, edgecolor='none', zorder=1)
    return curve


def _darken(color, factor=0.6):
    """Darker shade of a color (factor < 1 scales RGB toward black)."""
    return tuple(np.array(mpl.colors.to_rgb(color)) * factor)


def _plot_quantiles(ax, df, x, color=QUANTILE_COLOR, bar_color=None, edge_color=None, n_quantiles=5,
                    marker_size=None, edge_width=0.75, x_range=None):
    """Quintile mean +/- SEM, drawn above every curve and band in the panel.
    color: marker fill; edge_color: marker border; bar_color: error bars (both default to color)."""
    bar_color = color if bar_color is None else bar_color
    edge_color = color if edge_color is None else edge_color
    marker_size = STYLE['marker_size'] if marker_size is None else marker_size
    q = _quantile_summary(df, x, n_quantiles=n_quantiles)
    if x_range is not None:
        q = q[(q['x'] >= x_range[0]) & (q['x'] <= x_range[1])]
    ax.errorbar(q['x'], q['mean'], yerr=q['sem'], fmt='o', markersize=marker_size,
                markerfacecolor=color, markeredgecolor=edge_color, markeredgewidth=edge_width,
                ecolor=bar_color, elinewidth=STYLE['lw'], capsize=STYLE['capsize'], zorder=10)
    return q


def _set_axes_for_summary_curve(ax, xlabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Peak Amplitude')
    ax.set_xlim(left=0)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)


def figd_DA_vs_NRI_curve(master_df, window_s=0.5, min_units=15, axes=None):
    """D: peak amplitude vs. reward time from entry, pooled across contexts."""
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(4, 3))
        return_handle = True
    else:
        fig = None
        return_handle = False
    data = master_df[master_df['IRI'] > 1]
    _plot_curve(axes, data, 'NRI', color=SUMMARY_COLOR, window_s=window_s, min_units=min_units)
    _plot_quantiles(axes, data, 'NRI')
    _set_axes_for_summary_curve(axes, 'Reward Time from Entry (s)')
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, axes


def figf_DA_vs_NRI_block_split_curve(master_df, window_s=0.5, min_units=15, axes=None):
    """F: same as D, split by context; quintiles are computed within each context.
    Curves and quintiles are only drawn over the reward times where both contexts have a curve, so the two contexts
    are compared over the same range.
    Quintile markers are a darker shade of their context's curve (slightly larger, thin black border) with black
    error bars (red in D and H)."""
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(4, 3))
        return_handle = True
    else:
        fig = None
        return_handle = False
    data = master_df[master_df['IRI'] > 1]
    blocks = ['0.4', '0.8']
    # reward-time range covered by both contexts' curves
    full_curves = [_sliding_window_curve(data[data['block'] == b], 'NRI', window_s=window_s, min_units=min_units)
                   for b in blocks]
    shared_range = (max(c['x'].min() for c in full_curves), min(c['x'].max() for c in full_curves))
    for block in blocks:
        _plot_curve(axes, data[data['block'] == block], 'NRI', color=BLOCK_PALETTE[block],
                    label=BLOCK_LABELS[block], window_s=window_s, min_units=min_units, x_range=shared_range)
    for block in blocks:  # after all curves, so every marker sits on top
        _plot_quantiles(axes, data[data['block'] == block], 'NRI', color=_darken(BLOCK_PALETTE[block]),
                        bar_color='black', edge_color='black', marker_size=STYLE['marker_size'] + 1,
                        edge_width=0.3, x_range=shared_range)
    axes.relim()
    axes.autoscale_view()  # y axis fits the clipped curves
    _set_axes_for_summary_curve(axes, 'Reward Time from Entry (s)')
    axes.legend(title='Context\nReward Rate', fontsize='small', title_fontsize='small', loc='lower right',
                handlelength=1.2, labelspacing=0.25, frameon=False)
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, axes


def figh_DA_vs_IRI_curve(master_df, window_s=0.25, min_units=15, axes=None):
    """
    H: peak amplitude vs. time from the prior reward. Only rewards that follow another reward in the same visit
    (NRI > IRI) and IRI > 1 s, matching the IRI heatmap and the LMEM.
    """
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(4, 3))
        return_handle = True
    else:
        fig = None
        return_handle = False
    data = master_df[(master_df['IRI'] > 1) & (master_df['NRI'] > master_df['IRI'])]
    _plot_curve(axes, data, 'IRI', color=SUMMARY_COLOR, window_s=window_s, min_units=min_units)
    _plot_quantiles(axes, data, 'IRI')
    _set_axes_for_summary_curve(axes, 'IRI (s)')
    axes.set_xlim(left=1)
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, axes


# ======================================================================================================================
# D, F alternative: box + swarm plots of NRI bins (kept for comparison; use summary_style='box' in main)
# ======================================================================================================================
NRI_BINS = [0, 0.8, 1.8, 2.9, 4.1, 5.5, 7.3, 9.6, np.inf]


def _prepare_binned_data(master_df, group_by_cols):
    data = master_df[master_df['IRI'] > 1].copy()
    bin_labels = [f'{NRI_BINS[i]}-{NRI_BINS[i + 1]}' for i in range(len(NRI_BINS) - 1)]
    bin_labels[-1] = f'>{NRI_BINS[-2]}'
    data['cat_code'] = pd.cut(data['NRI'], bins=NRI_BINS, labels=bin_labels)
    return data.groupby(group_by_cols, observed=True).agg(NRI=('NRI', 'median'), DA=('DA', 'mean')).reset_index()


def _p_to_stars(p_value):
    if p_value < 0.0001:
        return "****"
    elif p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    return 'ns'


def _draw_bracket(ax, x1, x2, y, annot, h=0.1, inset=0.05):
    x1, x2 = x1 + inset, x2 - inset
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1, c='k')
    ax.text((x1 + x2) * 0.5, y + h / 2, annot, ha='center', va='bottom', color='k', fontsize=10)


def _paired_t_for_NRI_bins(summary_data):
    cat_code = summary_data['cat_code'].unique()
    p_values = []
    for i in range(len(cat_code) - 1):
        pivot = summary_data[summary_data['cat_code'].isin([cat_code[i], cat_code[i + 1]])].pivot_table(
            index=['animal', 'session'], columns='cat_code', values='DA', observed=True).dropna()
        p_values.append(stats.ttest_rel(pivot[cat_code[i]], pivot[cat_code[i + 1]]).pvalue)
    return p_values


def _paired_t_for_blocks(summary_data):
    p_values = []
    for cat in summary_data['cat_code'].unique():
        pivot = summary_data[summary_data['cat_code'] == cat].pivot_table(
            index='session', columns='block', values='DA', observed=True).dropna()
        p_values.append(stats.ttest_rel(pivot['0.4'], pivot['0.8']).pvalue)
    return p_values


def _fade_collections(ax, fill_alpha=0.5):
    for collection in ax.collections:
        face_colors = collection.get_facecolors()
        face_colors[:, 3] = fill_alpha
        collection.set_facecolors(face_colors)


def _set_axes_for_box_and_swarm(axes):
    axes.set_xticks(axes.get_xticks())
    axes.set_xticklabels(axes.get_xticklabels(), rotation=15, ha='right')
    axes.set_xlabel('Reward Time from Entry (s)', labelpad=2)
    axes.set_ylabel('Peak Amplitude')
    axes.spines['right'].set_visible(False)
    axes.spines['top'].set_visible(False)


def figd_DA_vs_NRI_box(master_df, axes=None):
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(10, 4))
        return_handle = True
    else:
        fig = None
        return_handle = False

    session_summary_data = _prepare_binned_data(master_df, ['animal', 'session', 'cat_code'])
    sns.boxplot(data=session_summary_data, x='cat_code', y='DA', linewidth=1, showfliers=False, notch=True, width=0.9,
                boxprops=dict(facecolor='lightgrey', alpha=0.4), medianprops={'linewidth': 2, 'color': 'black'},
                ax=axes)
    y_bar_current = 4.5
    stagger = {'****': 0.4, '***': 0.3, '**': 0.2, '*': 0.1, 'ns': 0}
    for center, p in enumerate(_paired_t_for_NRI_bins(session_summary_data)):
        annot = _p_to_stars(p)
        y_bar_current += stagger[annot]
        _draw_bracket(axes, center, center + 1, y_bar_current, annot)

    for patch in axes.patches:
        r, g, b, a = patch.get_facecolor()
        patch.set_facecolor((r, g, b, 0.6))
    sns.swarmplot(data=session_summary_data, x='cat_code', y='DA', hue='animal', hue_order=ANIMAL_ORDER, size=STYLE['swarm_size'],
                  dodge=True, legend=False, ax=axes, linewidth=0.5, edgecolor='face')
    _fade_collections(axes)
    _set_axes_for_box_and_swarm(axes)
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, axes


def figf_DA_vs_NRI_block_split_box(master_df, axes=None):
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(10, 4))
        return_handle = True
    else:
        fig = None
        return_handle = False

    session_summary_data = _prepare_binned_data(master_df, ['session', 'cat_code', 'block'])
    hue_order = ['0.4', '0.8']
    sns.boxplot(data=session_summary_data, x='cat_code', y='DA', hue='block', notch=True, gap=0.1,
                hue_order=hue_order, palette=BLOCK_PALETTE, boxprops=dict(alpha=0.4),
                medianprops={'linewidth': 1, 'color': 'black'}, legend=False, showfliers=False, ax=axes)
    y_bars = [4.2, 4.8, 4.8, 5.0, 5.3, 5.5, 5.8, 6.25]
    for center, p in enumerate(_paired_t_for_blocks(session_summary_data)):
        _draw_bracket(axes, center - 0.2, center + 0.2, y_bars[center], _p_to_stars(p))

    # drop extreme outliers from the swarm only
    std = session_summary_data.groupby(['cat_code', 'block'], observed=True)['DA'].transform('std')
    mean = session_summary_data.groupby(['cat_code'], observed=True)['DA'].transform('mean')
    swarm_data = session_summary_data[(session_summary_data['DA'] > mean - 3 * std) &
                                      (session_summary_data['DA'] < mean + 3 * std)]
    sns.swarmplot(data=swarm_data, x='cat_code', y='DA', hue='block', hue_order=hue_order, size=STYLE['swarm_size'],
                  palette=BLOCK_PALETTE, dodge=True, legend=False, ax=axes, linewidth=0.5, edgecolor='face')
    _fade_collections(axes)
    _set_axes_for_box_and_swarm(axes)
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, axes


# ======================================================================================================================
# I: LMEM coefficients
# ======================================================================================================================
# EC50s (s) of the selected model (NRI Emax + IRI Emax | session_RE) in lmem_best_model_parameters.csv.
# Profile-likelihood 95% CIs: NRI 7.08-60.2 s, IRI 0.22-1.81 s.
LMEM_EC50 = {'NRI': 20.0, 'IRI': 0.425}

LMEM_NAME_MAP = {
    "C(block, Treatment('0.8'))[T.0.4]": 'context',
    'emaxNRI_c': 'time',
    'emaxIRI_c': 'IRI',
    "C(side_relative, Treatment('ipsi'))[T.contra]": 'side',
    "emaxNRI_c:C(side_relative, Treatment('ipsi'))[T.contra]": 'time * side',
    'emaxNRI_c:emaxIRI_c': 'time * IRI',
    "emaxNRI_c:C(block, Treatment('0.8'))[T.0.4]": 'time * context',
    "emaxIRI_c:C(block, Treatment('0.8'))[T.0.4]": 'IRI * context',
    "emaxIRI_c:C(side_relative, Treatment('ipsi'))[T.contra]": 'IRI * side',
    "C(block, Treatment('0.8'))[T.0.4]:C(side_relative, Treatment('ipsi'))[T.contra]": 'context * side',
}
# Terms shown in the figure (top to bottom). The side terms stay in the model as nuisance regressors but are not shown.
LMEM_MAIN_TERMS = ['time', 'context', 'IRI']  # panel I
LMEM_INTERACTION_TERMS = ['time * IRI', 'time * context', 'IRI * context']  # panel J


def fit_DA_LMEM(master_df):
    df = master_df[(master_df['IRI'] > 1) & (master_df['NRI'] > master_df['IRI'])].copy()
    df['animal_hemisphere'] = df['animal'].astype(str) + '_' + df['hemisphere'].astype(str)
    # Emax terms (lowest OFV/AIC in lmem_predictor_transform_comparison.py): emaxX = X / (EC50_X + X), with the EC50s
    # fixed at their profile-likelihood estimates from that comparison (LMEM_EC50). The fixed-effect coefficient of
    # each term is its Emax. Terms are mean-centered (not scaled) so main effects describe a typical reward.
    for col, src in [('emaxNRI', 'NRI'), ('emaxIRI', 'IRI')]:
        x = df[src] / (LMEM_EC50[src] + df[src])
        df[f'{col}_c'] = x - x.mean()

    model_formula = (
        "DA ~ (emaxNRI_c + emaxIRI_c "
        "+ C(block, Treatment('0.8')) "
        "+ C(side_relative, Treatment('ipsi')))**2 "  # main effects + all pairwise interactions among these 4
        "+ C(hemisphere, Treatment('right'))")  # technical/systematic bias
    random_slopes = "1 + emaxNRI_c + emaxIRI_c + C(block, Treatment(reference='0.8'))"

    model = smf.mixedlm(model_formula, data=df, groups=df["animal"], re_formula=random_slopes,
                        vc_formula={"session": "0 + C(session)", "site": "0 + C(animal_hemisphere)"})
    model_results = model.fit(method="powell", reml=False)
    print(model_results.summary())
    return model_results


def figij_LMEM_coefficients(master_df, model_results=None, orientation='vertical', axes=None):
    """I: main effects, J: interactions, from one model fit. axes = [ax_I, ax_J]."""
    if model_results is None:
        model_results = fit_DA_LMEM(master_df)
    if axes is None:
        axes = [None, None]
    figi_LMEM_coefficients(master_df, model_results, terms=LMEM_MAIN_TERMS, title='Main Effects',
                           orientation=orientation, axes=axes[0])
    figi_LMEM_coefficients(master_df, model_results, terms=LMEM_INTERACTION_TERMS, title='Interactions',
                           orientation=orientation, axes=axes[1])
    return model_results


def figi_LMEM_coefficients(master_df, model_results=None, terms=LMEM_MAIN_TERMS + LMEM_INTERACTION_TERMS,
                           title='Coefficient (95% CI)', orientation='vertical', axes=None):
    """
    Coefficient plot (estimate +/- 95% CI) of the regressors in `terms`.
    orientation: 'vertical'   -> regressors listed top to bottom (panels on the right of rows 2-4)
                 'horizontal' -> regressors listed left to right (panels in a bottom row)
    """
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(3, 6) if orientation == 'vertical' else (8, 2.5))
        return_handle = True
    else:
        fig = None
        return_handle = False
    if model_results is None:
        model_results = fit_DA_LMEM(master_df)

    conf = model_results.conf_int()
    conf.columns = ['lower', 'upper']
    conf['estimate'] = model_results.params
    conf = conf.rename(index=LMEM_NAME_MAP)
    conf = conf.reindex([name for name in terms if name in conf.index])

    pos = np.arange(len(conf))
    err = [conf['estimate'] - conf['lower'], conf['upper'] - conf['estimate']]
    errorbar_kws = dict(fmt='o', color='black', capsize=STYLE['capsize'], linewidth=STYLE['lw'], linestyle='None',
                        markersize=STYLE['marker_size'], ecolor='red')
    if orientation == 'vertical':
        axes.errorbar(x=conf['estimate'], y=pos, xerr=err, **errorbar_kws)
        axes.axvline(x=0, color='grey', linestyle='--')
        axes.set_yticks(pos, conf.index)
        axes.set_ylim(len(conf) - 0.5, -0.5)  # first term on top
        axes.set_xlabel('Coefficient (95% CI)')
    elif orientation == 'horizontal':
        axes.errorbar(x=pos, y=conf['estimate'], yerr=err, **errorbar_kws)
        axes.axhline(y=0, color='grey', linestyle='--')
        axes.set_xticks(pos, conf.index)
        axes.set_xlim(-0.5, len(conf) - 0.5)
        axes.set_ylabel('Coefficient\n(95% CI)')
    else:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")
    axes.set_title(title, fontsize='medium')
    axes.spines['right'].set_visible(False)
    axes.spines['top'].set_visible(False)

    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, axes


# ======================================================================================================================
# layout
# ======================================================================================================================
def setup_axes_v4(fig_width=9, lmem_position='right'):
    """
    Same approach as elife_fig2.setup_axes_2col: every size is in inches and the figure height is their sum,
    so text and lines keep their physical size (pt) and match Fig. 1 / Fig. 2 when pasted at the same scale.
    lmem_position='right':
        Row 1: A example trial | legend | B histology
        Row 2: C heatmap (reward time from entry) + mean traces | D DA vs. time from entry       | I LMEM main effects
        Row 3: E heatmap (context)                + mean traces | F DA vs. time from entry, by context |
        Row 4: G heatmap (time from prior reward) + mean traces | H DA vs. time from prior reward  | J LMEM interactions
    lmem_position='bottom': rows 2-4 widen to the full figure width, and I and J sit side by side in row 5
    (regressors along x).
    Returns (fig, axes) where axes is a dict; C/E/G are lists [category bar, heatmap, colorbar, mean traces].
    """
    if lmem_position not in ('right', 'bottom'):
        raise ValueError("lmem_position must be 'right' or 'bottom'")
    # --- horizontal (in), left to right ---
    left = 0.35  # room for the C/E/G letters
    bar_w, bar_gap, heat_w, cbar_gap, cbar_w = 0.08, 0.03, 1.30, 0.04, 0.08
    cbar_to_mean = 1.0  # colorbar ticks + label, then the mean-trace y ticks + label
    mean_w = 1.30
    mean_to_summary = 0.60  # summary y ticks + label
    summary_w = 1.55
    summary_to_lmem = 1.10  # LMEM regressor names
    right = 0.12
    if lmem_position == 'bottom':
        # no LMEM column: share its width (~2.5 in) between the heatmaps, mean traces and summaries
        heat_w, mean_w, summary_w, summary_to_lmem = 1.65, 1.65, 2.8, 0
    lmem_w = fig_width - (left + bar_w + bar_gap + heat_w + cbar_gap + cbar_w + cbar_to_mean + mean_w +
                          mean_to_summary + summary_w + summary_to_lmem + right)
    x_bar = left
    x_heat = x_bar + bar_w + bar_gap
    x_cbar = x_heat + heat_w + cbar_gap
    x_mean = x_cbar + cbar_w + cbar_to_mean
    x_summary = x_mean + mean_w + mean_to_summary
    x_lmem = x_summary + summary_w + summary_to_lmem

    # --- vertical (in), top to bottom ---
    top = 0.30  # room for the A/B letters
    row1_h = 1.55
    gap_after_row1 = 0.80  # x-axis label of A + C/D letters
    row_h = 1.85
    gap_rows = 0.80  # x tick labels + x-axis label + next letters
    bottom = 0.55
    lmem_row_h = 1.6 if lmem_position == 'bottom' else 0
    fig_height = top + row1_h + gap_after_row1 + 3 * row_h + 2 * gap_rows + bottom
    if lmem_position == 'bottom':
        fig_height += gap_rows + lmem_row_h

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=300)

    def _add(x0, y_top, w, h):
        """Adds an axes from inch coordinates measured from the top-left corner of the figure."""
        return fig.add_axes([x0 / fig_width, 1 - (y_top + h) / fig_height, w / fig_width, h / fig_height])

    axes = {}
    trial_x, trial_w = 0.55, 5.55
    legend_gap, legend_w = 0.05, 1.05  # legend is left-aligned in its axes, so it sits right next to the trace
    hist_gap = 0.15
    x_legend = trial_x + trial_w + legend_gap
    x_hist = x_legend + legend_w + hist_gap
    axes['A'] = _add(trial_x, top, trial_w, row1_h)
    axes['A_legend'] = _add(x_legend, top, legend_w, row1_h)
    axes['B'] = _add(x_hist, top - 0.1, fig_width - x_hist - right, row1_h + 0.1)

    y_rows = [top + row1_h + gap_after_row1 + i * (row_h + gap_rows) for i in range(3)]
    for (heat_key, summary_key), y in zip([('C', 'D'), ('E', 'F'), ('G', 'H')], y_rows):
        axes[heat_key] = [_add(x_bar, y, bar_w, row_h), _add(x_heat, y, heat_w, row_h),
                          _add(x_cbar, y, cbar_w, row_h), _add(x_mean, y, mean_w, row_h)]
        axes[summary_key] = _add(x_summary, y, summary_w, row_h)
    if lmem_position == 'right':
        # I (main effects) above J (interactions), together spanning rows 2-4
        total_h = y_rows[2] + row_h - y_rows[0]
        ij_gap = 0.8  # J's title + I's x-axis label
        panel_h = (total_h - ij_gap) / 2
        axes['I'] = _add(x_lmem, y_rows[0], lmem_w, panel_h)
        axes['J'] = _add(x_lmem, y_rows[0] + panel_h + ij_gap, lmem_w, panel_h)
    else:
        lmem_left = 1.0  # y tick labels + two-line y-axis label
        # I (main effects) and J (interactions) side by side in their own row
        ij_gap = 1.0  # J's y tick labels + y-axis label
        panel_w = (fig_width - lmem_left - right - ij_gap) / 2
        y_lmem = y_rows[2] + row_h + gap_rows
        axes['I'] = _add(lmem_left, y_lmem, panel_w, lmem_row_h)
        axes['J'] = _add(lmem_left + panel_w + ij_gap, y_lmem, panel_w, lmem_row_h)

    # lettering: same size / offset as elife_fig1 and elife_fig2
    letter_axes = [('A', axes['A']), ('B', axes['B']), ('C', axes['C'][0]), ('D', axes['D']),
                   ('E', axes['E'][0]), ('F', axes['F']), ('G', axes['G'][0]), ('H', axes['H']), ('I', axes['I']), ('J', axes['J'])]
    for letter, ax in letter_axes:
        i_offset = -75 if lmem_position == 'right' else -50
        x_offset = {'C': -12, 'E': -12, 'G': -12, 'I': i_offset, 'J': i_offset}.get(letter, -20)  # C/E/G: no y-axis on the bar
        ax.text(0.0, 1.0, letter, transform=(
                ax.transAxes + ScaledTranslation(x_offset / 72, +7 / 72, fig.dpi_scale_trans)),
                fontsize='large', va='bottom', fontfamily='sans-serif', weight='bold')
    return fig, axes


# --- helper functions ---
def draw_vertical_lines(ax, x_npy, ymin=0, ymax=1, color='r', alpha=1, linestyle='-', linewidth=1):
    for x_value in x_npy:
        ax.axvline(x_value, ymin=ymin, ymax=ymax, color=color, linestyle=linestyle, linewidth=linewidth)


def _share_ylim(axes_list):
    lims = np.array([ax.get_ylim() for ax in axes_list])
    for ax in axes_list:
        ax.set_ylim(lims[:, 0].min(), lims[:, 1].max())


# ======================================================================================================================
def main(summary_style='curve', lmem_position='right', save_fig=True):
    """
    summary_style: 'curve' -> D/F as continuous curves with quintile overlays (default)
                   'box'   -> D/F as the earlier box + swarm plots of NRI bins
    lmem_position: 'right'  -> I as a tall panel to the right of rows 2-4 (default)
                   'bottom' -> I as a wide panel in its own bottom row
    """
    # --- example data ---
    # A: example trial (SZ036 '2024-01-08T13_52', trial 32)
    zscore_example_trial = data_loader.load_session_dataframe('SZ036', 'zscore', session_long_name='2024-01-08T13_52')
    trial_df = data_loader.load_session_dataframe('SZ036', 'trial_df', session_long_name='2024-01-08T13_52')
    # C: NRI heatmap
    zscore_figc = data_loader.load_session_dataframe('SZ036', 'zscore', session_long_name='2023-12-30T19_57')
    reward_df_figc = data_loader.load_session_dataframe('SZ036', 'expreward_df', session_long_name='2023-12-30T19_57')
    # E: block heatmap
    zscore_fige = data_loader.load_session_dataframe('SZ042', 'zscore', session_long_name='2023-12-11T21_06')
    reward_df_fige = data_loader.load_session_dataframe('SZ042', 'expreward_df', session_long_name='2023-12-11T21_06')
    # G: IRI heatmap (other candidates are listed in fig4-4_heatmap_and_summary_DA_vs_IRI.py)
    zscore_figg = data_loader.load_session_dataframe('SZ036', 'zscore', session_long_name='2024-01-05T16_35')
    reward_df_figg = data_loader.load_session_dataframe('SZ036', 'expreward_df', session_long_name='2024-01-05T16_35')

    # --- population data ---
    master_df1 = data_loader.load_dataframes_for_animal_summary(["SZ036", "SZ037", "SZ038", "SZ039", "SZ042", "SZ043"],
                                                                'DA_vs_features', day_0='2023-11-30', hemisphere_qc=1)
    master_df2 = data_loader.load_dataframes_for_animal_summary(["RK007", "RK008"], 'DA_vs_features',
                                                                day_0='2025-06-17', hemisphere_qc=1)
    master_DA_features_df = pd.concat([master_df1, master_df2], ignore_index=True)

    # --- plotting ---
    fig, axes = setup_axes_v4(lmem_position=lmem_position)

    tic = time.time()
    figa_example_trial_1d_traces(zscore_example_trial, trial_df, example_trial_id=32, ax=axes['A'])
    figa_example_trial_legend(ax=axes['A_legend'])
    figb_histology('merged_histology.png', ax=axes['B'])
    figc_example_session_heatmap_split_by_NRI(zscore_figc, 'green_left', reward_df_figc, axes=axes['C'])
    fige_example_session_heatmap_split_by_block(zscore_fige, 'green_left', reward_df_fige, axes=axes['E'])
    figg_example_session_heatmap_split_by_IRI(zscore_figg, 'green_left', reward_df_figg, axes=axes['G'])
    print(f'example panels took {time.time() - tic:.2f} seconds')

    tic = time.time()
    if summary_style == 'curve':
        figd_DA_vs_NRI_curve(master_DA_features_df, axes=axes['D'])
        figf_DA_vs_NRI_block_split_curve(master_DA_features_df, axes=axes['F'])
        figh_DA_vs_IRI_curve(master_DA_features_df, axes=axes['H'])
        _share_ylim([axes['D'], axes['H']])  # F keeps its own y range, fitted to the reward times shared by both contexts
    elif summary_style == 'box':
        figd_DA_vs_NRI_box(master_DA_features_df, axes=axes['D'])
        figf_DA_vs_NRI_block_split_box(master_DA_features_df, axes=axes['F'])
        figh_DA_vs_IRI_curve(master_DA_features_df, axes=axes['H'])
        _share_ylim([axes['D'], axes['F']])
    else:
        raise ValueError("summary_style must be 'curve' or 'box'")
    print(f'summary panels took {time.time() - tic:.2f} seconds')

    tic = time.time()
    figij_LMEM_coefficients(master_DA_features_df, axes=[axes['I'], axes['J']],
                            orientation='vertical' if lmem_position == 'right' else 'horizontal')
    print(f'LMEM took {time.time() - tic:.2f} seconds')

    if save_fig:
        save_dir = os.path.join(config.MAIN_DATA_ROOT, config.PAPER_OUTPUT_SUBDIR)
        os.makedirs(save_dir, exist_ok=True)
        suffix = ('' if summary_style == 'curve' else '_box') + ('' if lmem_position == 'right' else '_lmem_bottom')
        for ext in ['png', 'pdf']:
            save_path = os.path.join(save_dir, f'elife_fig3{suffix}.{ext}')
            fig.savefig(save_path, dpi=300)  # no bbox_inches='tight': keeps the figure exactly 9 in wide
            print(f'saved {save_path}')
    plt.show()


if __name__ == '__main__':
    main(summary_style='curve', lmem_position='bottom', save_fig=True)
