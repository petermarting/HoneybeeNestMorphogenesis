"""Descriptive statistics quoted in the paper text (Figures 1–5).

Derived from the "Descriptions and Stats" section of the paper's
``CombContent_Analysis.ipynb``.  Each function reproduces one group of
that section's cells and returns the numbers as a table instead of
printing them, so the notebook, the tests and ``RESULTS.md`` share one
implementation.

Conventions (as in the notebook):

* "mean ± SD" is the mean and the sample standard deviation (``ddof=1``)
  over the listed units — usually the six control (DD) colonies.  The one
  exception, kept for fidelity, is :func:`comb_specialist_stats`, whose
  share of specialized combs uses ``numpy.std`` (``ddof=0``).
* The first ten weeks are ``week < 11``; seasonal windows use ``true_week``
  (summer dearth: weeks 11–22, fall flow: week 23 onwards).
* Group-wise aggregations are named (``'sum'``, ``'max'``, ``'min'``).  The
  notebook passes the Python builtins to ``transform``, which pandas < 3
  maps to the NaN-skipping aggregations; on pandas >= 3 the builtins are
  called as-is and the half-of-nest statistics change, so the named forms
  are what reproduce the published values on every pandas version.

Two results differ from what the notebook prints and are documented where
they are computed: the dead-out filter of the "after week 4" cluster
metric (:func:`deadout_mask`) and the class labels of the pooled comb
specialization rates (:func:`comb_specialist_stats`).  See ``RESULTS.md``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from . import util
from .constants import colony_deadout_week

#: Contents that occupy a cell (neighbourhood / transition summaries).
CELL_CONTENTS = ['empty_comb', 'eggs', 'larvae', 'pupae', 'nectar', 'pollen',
                 'honey']

#: Comb-specialist ids assigned by ``util.comb_specialists``.
COMB_CLASS_NAMES = {0: 'generalists', 2: 'empty specialists',
                    5: 'brood specialists', 6: 'pollen specialists',
                    7: 'nectar specialists'}

#: Combs built by the control colonies in the first ten weeks: 6 nests x 10
#: frames minus the DD6 frame-10 comb, which was never built.
N_BUILT_CONTROL_COMBS = 59


def _summary(rows: dict) -> pd.DataFrame:
    """``{statistic: values}`` -> table of mean, sample SD and n."""
    out = []
    for name, vals in rows.items():
        vals = pd.Series(vals, dtype=float).dropna()
        out.append({'statistic': name, 'mean': vals.mean(),
                    'sd': vals.std(), 'n': len(vals)})
    return pd.DataFrame(out).set_index('statistic')


def _nest_totals(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Sum comb-level counts to one row per colony and ``true_week``."""
    return df.groupby(['colony', 'true_week'])[cols].sum().reset_index()


# ---------------------------------------------------------------------------
# Seasonality (Figure 1)
# ---------------------------------------------------------------------------

def seasonality_stats(df_mergedinsp: pd.DataFrame, treatment: str = 'DD',
                      week: int = 10) -> pd.DataFrame:
    """Nest composition at week 10 and in the dearth / fall-flow windows.

    All values are percentages, summarized as mean ± SD over colonies:
    comb built by ``week`` relative to the colony's maximum; drone comb,
    brood, nectar & honey, pollen and empty comb as shares of the nest at
    ``week``; contents of the drone comb at ``week``; the highest share of
    empty comb during the summer dearth; and the mean share of empty comb
    and the highest shares of stores, brood and drone-comb stores during
    the fall flow.
    """
    df = df_mergedinsp[df_mergedinsp['treatment'] == treatment]
    cols = ['totalcomb', 'totaldronecomb', 'allbrood', 'nectar_honey',
            'pollen', 'empty_comb', 'drone_allbrood', 'drone_pollen',
            'drone_nectar', 'drone_honey']
    nest = _nest_totals(df, cols)
    nest['drone_nectar_honey'] = nest['drone_nectar'] + nest['drone_honey']

    def share(frame, num, den='totalcomb'):
        return (frame[num] / frame[den] * 100).set_axis(frame['colony'])

    def by_colony(frame, num, how, den='totalcomb'):
        return share(frame, num, den).groupby(level=0).agg(how)

    at = nest[nest['true_week'] == week]
    built = nest['totalcomb'] / nest.groupby('colony')['totalcomb'].transform(
        'max') * 100
    dearth = nest[(nest['true_week'] > 10) & (nest['true_week'] < 23)]
    fall = nest[nest['true_week'] >= 23]
    return _summary({
        f'comb built by week {week} (% of colony maximum)':
            built[nest['true_week'] == week],
        f'drone comb, week {week}': share(at, 'totaldronecomb'),
        f'brood, week {week}': share(at, 'allbrood'),
        f'nectar & honey, week {week}': share(at, 'nectar_honey'),
        f'pollen, week {week}': share(at, 'pollen'),
        f'empty comb, week {week}': share(at, 'empty_comb'),
        f'brood in drone comb, week {week}':
            share(at, 'drone_allbrood', 'totaldronecomb'),
        f'nectar & honey in drone comb, week {week}':
            share(at, 'drone_nectar_honey', 'totaldronecomb'),
        f'pollen in drone comb, week {week}':
            share(at, 'drone_pollen', 'totaldronecomb'),
        'empty comb, summer-dearth maximum':
            by_colony(dearth, 'empty_comb', 'max'),
        'empty comb, fall-flow mean': by_colony(fall, 'empty_comb', 'mean'),
        'nectar & honey, fall-flow maximum':
            by_colony(fall, 'nectar_honey', 'max'),
        'pollen, fall-flow maximum': by_colony(fall, 'pollen', 'max'),
        'brood, fall-flow maximum': by_colony(fall, 'allbrood', 'max'),
        'nectar & honey in drone comb, fall-flow maximum':
            by_colony(fall, 'drone_nectar_honey', 'max', 'totaldronecomb'),
    })


def drone_pollen_pooled(df_mergedinsp: pd.DataFrame, treatment: str = 'DD',
                        week: int = 10) -> dict:
    """Pollen cells in drone comb, pooled over colonies at ``week``."""
    df = df_mergedinsp[(df_mergedinsp['treatment'] == treatment)
                       & (df_mergedinsp['true_week'] == week)]
    cells = int(df['drone_pollen'].sum())
    total = int(df['totaldronecomb'].sum())
    return {'drone_pollen_cells': cells, 'drone_comb_cells': total,
            'percent': cells / total * 100}


# ---------------------------------------------------------------------------
# Cell level (Figure 2)
# ---------------------------------------------------------------------------

def _first10(df: pd.DataFrame, treatment: str, min_focal: int | None = 10):
    keep = (df['treatment'] == treatment) & (df['week'] < 11)
    if min_focal is not None:
        keep &= df['nfocalcells'] > min_focal
    return df[keep]


def _by_group(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    out = df.groupby(by)[value].agg(['mean', 'std', 'count']).reset_index()
    return out.rename(columns={'std': 'sd', 'count': 'n'})


def neighbour_stats(df_cellneib: pd.DataFrame,
                    treatment: str = 'DD') -> pd.DataFrame:
    """Share of a cell's neighbours with the same / a different content.

    Mean ± SD over comb-side observations of each focal content with more
    than ten focal cells, first ten weeks.  The "different" share sums the
    other occupied-cell contents per observation.
    """
    df = _first10(df_cellneib, treatment)
    same = df[df['focalcontent'] == df['neibcontent']]['neibperc']
    other = df[(df['focalcontent'] != df['neibcontent'])
               & df['neibcontent'].isin(CELL_CONTENTS)]
    other = other.groupby(['colony', 'week', 'frame', 'side',
                           'focalcontent'])['neibperc'].sum()
    return _summary({'neighbours with the same content (%)': same,
                     'neighbours with a different content (%)': other})


def neighbour_composition(df_cellneib: pd.DataFrame, treatment: str = 'DD',
                          self_only: bool = True) -> pd.DataFrame:
    """Neighbourhood composition (%) by focal content.

    ``self_only`` keeps the same-content share, sorted from the most to the
    least self-associated content; otherwise every focal × neighbour pair
    of occupied-cell contents is returned.
    """
    df = _first10(df_cellneib, treatment)
    if self_only:
        df = df[df['focalcontent'] == df['neibcontent']]
        out = _by_group(df, ['focalcontent'], 'neibperc')
        return out.sort_values('mean', ascending=False).reset_index(drop=True)
    df = df[df['neibcontent'].isin(CELL_CONTENTS)]
    return _by_group(df, ['focalcontent', 'neibcontent'], 'neibperc')


def transition_composition(df_cellfuture: pd.DataFrame,
                           treatment: str = 'DD',
                           self_only: bool = True) -> pd.DataFrame:
    """Week-to-week fate (%) of each focal content.

    ``self_only`` keeps the share of cells that hold the same content a
    week later, sorted from the most to the least persistent content;
    otherwise every focal × next-content pair is returned.
    """
    df = _first10(df_cellfuture, treatment)
    if self_only:
        df = df[df['focalcontent'] == df['nextself']]
        out = _by_group(df, ['focalcontent'], 'nextperc')
        return out.sort_values('mean', ascending=False).reset_index(drop=True)
    df = df[df['nextself'].isin(CELL_CONTENTS)]
    return _by_group(df, ['focalcontent', 'nextself'], 'nextperc')


def nonbrood_persistence(df_cellfuture: pd.DataFrame,
                         treatment: str = 'DD') -> dict:
    """Mean ± SD of the persistence of every content but eggs and larvae.

    Summarizes the one-decimal content means of
    :func:`transition_composition`, as the notebook does.
    """
    tab = transition_composition(df_cellfuture, treatment)
    tab = tab[~tab['focalcontent'].isin(['eggs', 'larvae'])]
    means = tab['mean'].round(1)
    return {'mean': float(means.mean()), 'sd': float(means.std()),
            'n': len(means)}


def deadout_mask(df: pd.DataFrame,
                 df_mergedinsp: pd.DataFrame | None = None) -> pd.Series:
    """Rows of ``df`` kept by the dead-colony filter.

    With ``df_mergedinsp=None`` the filter is evaluated on ``df`` itself:
    rows whose ``true_week`` is in ``constants.colony_deadout_week`` are
    dropped.

    Passing ``df_mergedinsp`` reproduces the notebook's cluster-metric
    cells, which build the filter from *that* table
    (``~df_mergedinsp.true_week.isin(colony_deadout_week)``) and apply it
    to the cluster table.  pandas aligns the two by row label, so each
    cluster-table row is kept or dropped according to the unrelated comb
    with the same row number, and every row beyond the length of
    ``df_mergedinsp`` is dropped.  For the control colonies this removes
    all of DD6 and DD7 and part of DD5 and keeps the dead-out weeks.  The
    published "after week 4" value comes from this subset.
    """
    if df_mergedinsp is None:
        return ~df['true_week'].isin(colony_deadout_week)
    keep = ~df_mergedinsp['true_week'].isin(colony_deadout_week)
    return keep.reindex(df.index, fill_value=False)


def _after_week4(df_nearestdist, treatment, df_mergedinsp):
    keep = ((df_nearestdist['treatment'] == treatment)
            & (df_nearestdist['week'] > 4)
            & deadout_mask(df_nearestdist, df_mergedinsp))
    return df_nearestdist[keep]


def cluster_metric_summary(df_nearestdist: pd.DataFrame,
                           df_nearestdist_nest: pd.DataFrame,
                           df_mergedinsp: pd.DataFrame | None = None,
                           treatment: str = 'DD') -> pd.DataFrame:
    """Cluster metric (mean ± SD over observations) at comb and nest level.

    ``df_mergedinsp`` selects the dead-out filter of the "after week 4"
    row; see :func:`deadout_mask`.
    """
    comb = df_nearestdist[df_nearestdist['treatment'] == treatment]
    nest = df_nearestdist_nest[df_nearestdist_nest['treatment'] == treatment]
    comb10, nest10 = comb[comb['week'] < 11], nest[nest['week'] < 11]
    m = 'dispersion_metric'
    return _summary({
        'comb level, all weeks': comb[m],
        'comb level, first 10 weeks': comb10[m],
        'comb level, first 10 weeks, honey':
            comb10[comb10['content'] == 'honey'][m],
        'comb level, week 1': comb[comb['week'] == 1][m],
        'comb level, week 4': comb[comb['week'] == 4][m],
        'comb level, after week 4':
            _after_week4(df_nearestdist, treatment, df_mergedinsp)[m],
        'nest level, first 10 weeks': nest10[m],
        'nest level, all weeks': nest[m],
        'nest level, week 1': nest[nest['week'] == 1][m],
    })


def week4_vs_later_test(df_nearestdist: pd.DataFrame,
                        df_mergedinsp: pd.DataFrame | None = None,
                        treatment: str = 'DD') -> dict:
    """Welch t-test of the comb-level cluster metric, week 4 vs later weeks.

    The Bonferroni factor is the number of distinct later ``true_week``
    values, as in the notebook.
    """
    week4 = df_nearestdist[(df_nearestdist['treatment'] == treatment)
                           & (df_nearestdist['week'] == 4)]
    later = _after_week4(df_nearestdist, treatment, df_mergedinsp)
    t, p = stats.ttest_ind(week4['dispersion_metric'],
                           later['dispersion_metric'], equal_var=False)
    n = later['true_week'].nunique()
    return {'t': float(t), 'p': float(p), 'n_comparisons': int(n),
            'p_bonferroni': float(p * n)}


def weekly_cluster_metric_pairwise(df_nearestdist: pd.DataFrame,
                                   df_mergedinsp: pd.DataFrame | None = None,
                                   treatment: str = 'DD', alpha: float = 0.05):
    """Pairwise week-to-week comparison of the comb-level cluster metric.

    Fits the one-way model ``dispersion_metric ~ C(true_week)`` and tests
    every pair of weeks with the pooled residual variance and a Bonferroni
    correction — the same quantities as the notebook's
    ``smf.ols(...).fit().t_test_pairwise(..., method='bonferroni')``,
    computed directly.  Returns ``(weekly, pairwise)``: the weekly mean,
    SD and n sorted by mean, and one row per pair of weeks
    (``coef`` = later-week mean minus earlier-week mean).
    """
    df = df_nearestdist[(df_nearestdist['treatment'] == treatment)
                        & deadout_mask(df_nearestdist, df_mergedinsp)]
    groups = df.groupby('true_week')['dispersion_metric']
    weekly = groups.agg(['mean', 'std', 'count'])
    resid_df = len(df) - len(weekly)
    mse = ((df['dispersion_metric'] - groups.transform('mean')) ** 2
           ).sum() / resid_df
    rows = []
    for a, b in itertools.combinations(weekly.index, 2):
        coef = weekly.at[b, 'mean'] - weekly.at[a, 'mean']
        se = np.sqrt(mse * (1 / weekly.at[a, 'count']
                            + 1 / weekly.at[b, 'count']))
        t = coef / se
        rows.append({'week': b, 'reference_week': a, 'coef': coef,
                     'se': se, 't': t,
                     'p': 2 * stats.t.sf(abs(t), resid_df)})
    pairwise = pd.DataFrame(rows)
    pairwise['p_bonferroni'] = (pairwise['p'] * len(pairwise)).clip(upper=1)
    pairwise['reject'] = pairwise['p_bonferroni'] < alpha
    weekly = weekly.rename(columns={'std': 'sd', 'count': 'n'}).sort_values(
        'mean', ascending=False).reset_index()
    return weekly, pairwise


# ---------------------------------------------------------------------------
# Comb level (Figure 3A, B)
# ---------------------------------------------------------------------------

def small_comb_nectar_stats(df_mergedinsp: pd.DataFrame,
                            treatment: str = 'DD', min_cells: int = 10,
                            max_cells: int = 448) -> pd.DataFrame:
    """Nectar & honey on small combs (first size bin, <= 448 cells).

    Mean ± SD over comb sides, as a share of all cells and of the filled
    (non-empty) cells; combs with no filled cell are left out of the latter.
    """
    df = df_mergedinsp[(df_mergedinsp['treatment'] == treatment)
                       & (df_mergedinsp['totalcomb'] > min_cells)
                       & (df_mergedinsp['totalcomb'] <= max_cells)]
    filled = (df['totalcomb'] - df['empty_comb']).where(lambda s: s > 0)
    return _summary({
        'nectar & honey, small combs (% of cells)':
            df['nectar_honey'] / df['totalcomb'] * 100,
        'nectar & honey, small combs (% of filled cells)':
            df['nectar_honey'] / filled * 100,
    })


# ---------------------------------------------------------------------------
# Nest level (Figure 3C, D)
# ---------------------------------------------------------------------------

_COMBPROP_CONTENTS = ['empty_comb', 'eggs', 'larvae', 'pupae', 'pollen',
                      'nectar', 'honey', 'totaldronecomb', 'totalcomb']


def comb_proportions(df_mergedinsp: pd.DataFrame,
                     min_cells: int = 20) -> pd.DataFrame:
    """Share of the nest's contents held by each comb (``df_combprop``).

    One row per colony, week and frame (both sides summed) with, for each
    content, the nest total (``*_nest``) and the comb's share of it
    (``*_nest_prop``).  ``frame_RO`` orders the combs from the wall where
    the nest was started; ``nframes_with_comb`` counts the combs with more
    than ``min_cells`` cells that week and ``frame_RO_min`` is the first of
    them.
    """
    keys = ['colony', 'treatment', 'week', 'true_week', 'frame']
    df = df_mergedinsp[keys + _COMBPROP_CONTENTS].groupby(keys).sum(
        numeric_only=True).reset_index()
    nest = df.groupby(['colony', 'week'])
    for content in _COMBPROP_CONTENTS:
        df[content + '_nest'] = nest[content].transform('sum')
        df[content + '_nest_prop'] = df[content] / df[content + '_nest']
    df['frame_RO'] = np.where(df['colony'].isin(['DD6', 'DD7', 'SH4']),
                              df['frame'], 11 - df['frame'])
    built = df['totalcomb'] > min_cells
    by_nest = [df['colony'], df['week']]
    df['nframes_with_comb'] = df['frame'].where(built).groupby(
        by_nest).transform('count')
    df['frame_RO_min'] = df['frame_RO'].where(built).groupby(
        by_nest).transform('min')
    df['frame_RO_prop'] = ((df['frame_RO'] - (df['frame_RO_min'] - 1))
                           / df['nframes_with_comb'])
    return df


def nest_polarization_stats(df_mergedinsp: pd.DataFrame,
                            treatment: str = 'DD',
                            week: int = 10) -> pd.DataFrame:
    """How unevenly pollen, nectar and drone comb are spread across combs.

    Percentages, mean ± SD over colonies.  "nest pollen on ..." is the
    share of the nest's pollen found there (likewise nectar and drone
    comb).  Comb 1 is the comb nearest the wall where the nest was started
    (``frame_RO == 1``).  "Half of the nest" is the first five frames at a
    fixed week, and the first half of the built combs
    (``frame_RO <= nframes_with_comb / 2``) when averaged over the weeks up
    to ``week``.
    """
    cp = comb_proportions(df_mergedinsp)
    cp = cp[cp['treatment'] == treatment]
    wk, wk3 = cp[cp['true_week'] == week], cp[cp['true_week'] == 3]
    upto = cp[cp['true_week'] <= week]
    first_half = upto['frame_RO'] <= upto['nframes_with_comb'] / 2

    def total(frame, col):
        return frame.groupby('colony')[col].sum() * 100

    def weekly_mean(frame, col):
        return frame.groupby(['colony', 'week'])[col].sum().groupby(
            'colony').mean() * 100

    edge = df_mergedinsp[(df_mergedinsp['treatment'] == treatment)
                         & (df_mergedinsp['true_week'] == week)
                         & (df_mergedinsp['frame_RO'] == 1)
                         & (df_mergedinsp['side'] == 'a')]
    others_wk3 = wk3[(wk3['frame_RO'] > 1) & (wk3['totalcomb'] > 20)]
    last = wk[wk['frame_RO'] == wk['nframes_with_comb']]
    return _summary({
        f'nest pollen on comb 1, week {week}':
            wk[wk['frame_RO'] == 1]['pollen_nest_prop'] * 100,
        'nest pollen on comb 1, week 3':
            wk3[wk3['frame_RO'] == 1]['pollen_nest_prop'] * 100,
        'nest pollen per other comb, week 3':
            others_wk3.groupby('colony')['pollen_nest_prop'].mean() * 100,
        f'nest nectar on last comb, week {week}':
            last['nectar_nest_prop'] * 100,
        f'nest pollen on frames 1-5, week {week}':
            total(wk[wk['frame_RO'] < 6], 'pollen_nest_prop'),
        f'nest nectar on frames 6-10, week {week}':
            total(wk[wk['frame_RO'] > 5], 'nectar_nest_prop'),
        f'nest pollen on first half of nest, weeks 1-{week}':
            weekly_mean(upto[first_half], 'pollen_nest_prop'),
        f'nest nectar on second half of nest, weeks 1-{week}':
            weekly_mean(upto[~first_half], 'nectar_nest_prop'),
        f'comb 1 (side a) cells holding pollen, week {week}':
            edge['perc_pollen'],
        f'nest drone comb on frames 1-5, week {week}':
            total(wk[wk['frame_RO'] < 6], 'totaldronecomb_nest_prop'),
        f'nest drone comb on frames 6-10, week {week}':
            total(wk[wk['frame_RO'] > 5], 'totaldronecomb_nest_prop'),
    })


# ---------------------------------------------------------------------------
# Specialization (Figure 4)
# ---------------------------------------------------------------------------

def cell_specialist_summary(df_class_props: pd.DataFrame) -> pd.DataFrame:
    """Share of cells per specialization class, observed vs randomized.

    Mean ± SD over colonies of the output of
    ``specialization.cell_specialization_comparison``, plus an "all
    specialists" row that sums the four specialist classes per colony.
    """
    spec = df_class_props[df_class_props['specialization'] != 'generalists']
    spec = spec.groupby(['colony', 'treatment'])['class_props'].sum(
        ).reset_index().assign(specialization='all specialists')
    both = pd.concat([df_class_props, spec], ignore_index=True)
    return _by_group(both, ['treatment', 'specialization'], 'class_props')


def specialization_paired_tests(df_class_props: pd.DataFrame) -> pd.DataFrame:
    """Paired t-tests (by colony) of observed vs randomized class shares."""
    rows = []
    for name, grp in df_class_props.groupby('specialization', sort=False):
        wide = grp.pivot(index='colony', columns='treatment',
                         values='class_props')
        t, p = stats.ttest_rel(wide['observed'], wide['randomized'])
        rows.append({'specialization': name,
                     'mean_observed': wide['observed'].mean(),
                     'mean_randomized': wide['randomized'].mean(),
                     't': t, 'p': p})
    return pd.DataFrame(rows)


def comb_specialist_stats(comb_ids,
                          n_built: int = N_BUILT_CONTROL_COMBS) -> dict:
    """Comb-specialization rates for a ``(colony, frame)`` array of ids.

    ``comb_ids`` is ``util.comb_specialists(...).comb_ids`` for the control
    colonies.  Returns

    * ``'pooled'`` — combs per class as a share of the ``n_built`` combs;
    * ``'specialized'`` — share of each colony's ten frames classed as
      specialist, with its mean and ``numpy.std`` (``ddof=0``);
    * ``'by_class'`` — per class, mean ± SD of the share of a colony's ten
      frames, over the colonies that have at least one comb of the class
      (``n``).

    Classes are named after the ids ``util.comb_specialists`` assigns
    (2 empty, 5 brood, 6 pollen, 7 nectar).  The notebook's pooled-rates
    cell prints the same percentages under shifted labels (id 2 as brood,
    5 as nectar/honey, 7 as empty comb).

    The never-built DD6 frame-10 comb is classed by the pipeline (as a
    nectar specialist) and counted in ``'specialized'`` and ``'by_class'``,
    as in the notebook.
    """
    ids = np.asarray(comb_ids)
    pooled = pd.DataFrame({
        'comb_id': list(COMB_CLASS_NAMES),
        'specialization': list(COMB_CLASS_NAMES.values()),
        'combs': [int((ids == i).sum()) for i in COMB_CLASS_NAMES]})
    pooled['percent'] = pooled['combs'] / n_built * 100

    per_colony = np.count_nonzero(ids, axis=1) / ids.shape[1] * 100
    rows = []
    for i, name in COMB_CLASS_NAMES.items():
        share = (ids == i).sum(axis=1) / ids.shape[1] * 100
        share = pd.Series(share[share > 0])
        rows.append({'comb_id': i, 'specialization': name,
                     'mean': share.mean(), 'sd': share.std(),
                     'n': len(share)})
    by_class = pd.DataFrame(rows).sort_values(
        'mean', ascending=False).reset_index(drop=True)
    return {'pooled': pooled,
            'specialized': {'per_colony': per_colony.tolist(),
                            'mean': float(per_colony.mean()),
                            'sd': float(per_colony.std())},
            'by_class': by_class}


# ---------------------------------------------------------------------------
# Shuffled vs control (Figure 5)
# ---------------------------------------------------------------------------

def brood_failure_summary(df_outcomes: pd.DataFrame) -> pd.DataFrame:
    """Failed egg and larval progressions per colony, control vs shuffled.

    ``df_outcomes`` is ``shuffled.brood_outcomes(shuffled.brood_flow(...))``.
    Mean ± SD over colonies of the number of failed transitions, and the
    difference of the shuffled mean from the control mean in percent.
    """
    df = df_outcomes[df_outcomes['source_name'].isin(['eggs', 'larvae'])
                     & (df_outcomes['target_outcome'] == 'failed')]
    counts = df.groupby(['colony', 'treatment', 'source_name']).size(
        ).reset_index(name='value')
    out = _by_group(counts, ['treatment', 'source_name'], 'value')
    control = out[out['treatment'] == 'DD'].set_index('source_name')['mean']
    out['percent_diff_from_DD'] = (
        (out['mean'] / out['source_name'].map(control) - 1) * 100)
    return out


def fluctuation_means(df_changes: pd.DataFrame, maxweek: int = 11,
                      min_worker_comb: float = 200.) -> pd.Series:
    """Mean weekly change in comb contents (% of cells) per treatment.

    ``df_changes`` is ``shuffled.content_change_frames(df_mergedinsp)``.
    """
    df = df_changes[(df_changes['week'] > 1) & (df_changes['week'] < maxweek)
                    & (df_changes['totalworkercomb'] > min_worker_comb)]
    return df.groupby('treatment')['perc_ttl_abs_change'].mean()


def shuffle_comb_specialist_counts(comb_ids,
                                   unbuilt: tuple = ((4, 9),)) -> dict:
    """Specialist combs in control vs shuffled nests.

    ``comb_ids`` is ``shuffled.comb_specialization_all(...).comb_ids``
    (six control rows, then six shuffled rows).  ``percent_fewer`` counts
    every classed comb, as the notebook does (35 vs 15, 57.1%);
    ``percent_fewer_built`` leaves out the combs listed in ``unbuilt`` —
    by default the DD6 frame-10 comb — which gives the published 55.9%.
    """
    spec = np.asarray(comb_ids) != 0
    control, shuffled = int(spec[:6].sum()), int(spec[6:].sum())
    built = control - sum(int(spec[c, f]) for c, f in unbuilt if c < 6)
    return {'control': control, 'shuffled': shuffled,
            'percent_fewer': (control - shuffled) / control * 100,
            'control_built': built,
            'percent_fewer_built': (built - shuffled) / built * 100}


def _difference_bootstrap(data: pd.DataFrame, target: str,
                          n_bootstraps: int) -> dict:
    boot = util.comparative_hierarchical_bootstrap(
        data, 'treatment', ['DD', 'SH'], ['colony'], method='mean',
        n_bootstraps=n_bootstraps)
    return util.bootstrap_summary_stats(boot.dropna(subset=[target])[target]
                                        .values)


def life_stage_difference_bootstraps(df_mergedinsp: pd.DataFrame,
                                     stages=('eggs', 'larvae', 'pupae',
                                             'bees_onframe'),
                                     maxweek: int = 11,
                                     n_bootstraps: int = 4000) -> pd.DataFrame:
    """Bootstrapped control − shuffled difference in life-stage amounts.

    Colony-level hierarchical bootstrap of the colony-week totals of the
    first ``maxweek - 1`` weeks; one row per stage with the median
    difference and its 95% interval.  A negative value means more in the
    shuffled nests.  Uses the global ``numpy.random`` stream.
    """
    rows = {}
    for stage in stages:
        data = df_mergedinsp[df_mergedinsp['week'] < maxweek]
        data = data[['colony', 'week', 'treatment', stage]].groupby(
            ['colony', 'week', 'treatment']).sum(numeric_only=True
                                                 ).reset_index()
        rows[stage] = _difference_bootstrap(data, stage, n_bootstraps)
    return _interval_table(rows)


def content_change_difference_bootstrap(df_changes: pd.DataFrame,
                                        variables=('ttl_abs_change',
                                                   'perc_ttl_abs_change'),
                                        maxweek: int = 11,
                                        min_worker_comb: float = 200.,
                                        n_bootstraps: int = 4000,
                                        ) -> pd.DataFrame:
    """Bootstrapped control − shuffled difference in content fluctuation.

    ``df_changes`` is ``shuffled.content_change_frames(df_mergedinsp)``;
    ``ttl_abs_change`` is the number of cells that changed per comb side
    and week, ``perc_ttl_abs_change`` the same as a share of the comb.
    Uses the global ``numpy.random`` stream.
    """
    rows = {}
    for var in variables:
        data = df_changes[(df_changes['week'] < maxweek)
                          & (df_changes['totalworkercomb'] > min_worker_comb)]
        rows[var] = _difference_bootstrap(
            data[['colony', 'treatment', var]], var, n_bootstraps)
    return _interval_table(rows)


def _interval_table(rows: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [{'variable': k, 'median': v['median'], 'lower': v['lower_bounds'],
          'upper': v['upper_bounds']} for k, v in rows.items()]
    ).set_index('variable')


__all__ = [
    'CELL_CONTENTS', 'COMB_CLASS_NAMES', 'N_BUILT_CONTROL_COMBS',
    'seasonality_stats', 'drone_pollen_pooled', 'neighbour_stats',
    'neighbour_composition', 'transition_composition',
    'nonbrood_persistence', 'deadout_mask', 'cluster_metric_summary',
    'week4_vs_later_test', 'weekly_cluster_metric_pairwise',
    'small_comb_nectar_stats', 'comb_proportions',
    'nest_polarization_stats', 'cell_specialist_summary',
    'specialization_paired_tests', 'comb_specialist_stats',
    'brood_failure_summary', 'fluctuation_means',
    'shuffle_comb_specialist_counts', 'life_stage_difference_bootstraps',
    'content_change_difference_bootstrap',
]
