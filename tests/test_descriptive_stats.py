"""Check the descriptive statistics of ``combinator.content.descriptive``.

The expected values are the outputs saved in the "Descriptions and Stats"
section of the paper's ``CombContent_Analysis.ipynb``, at the precision it
prints (one decimal for percentages, three for the cluster metric).
"""

from __future__ import annotations

import numpy as np
import pytest

from combinator.content import descriptive, shuffled


def check(table, expected, abs_tol=0.05):
    """Compare ``mean``/``sd`` rows of a summary table with printed values."""
    assert list(table.index) == list(expected)
    for name, (mean, sd) in expected.items():
        assert table.at[name, "mean"] == pytest.approx(mean, abs=abs_tol), name
        assert table.at[name, "sd"] == pytest.approx(sd, abs=abs_tol), name


# --------------------------------------------------------------------------
# Seasonality
# --------------------------------------------------------------------------

def test_seasonality_stats(tabs):
    stats = descriptive.seasonality_stats(tabs["df_mergedinsp"])
    check(stats, {
        "comb built by week 10 (% of colony maximum)": (99.7, 0.6),
        "drone comb, week 10": (11.7, 4.8),
        "brood, week 10": (32.7, 7.7),
        "nectar & honey, week 10": (14.5, 3.2),
        "pollen, week 10": (8.5, 5.5),
        "empty comb, week 10": (44.3, 8.5),
        "brood in drone comb, week 10": (38.8, 12.5),
        "nectar & honey in drone comb, week 10": (10.2, 6.8),
        "pollen in drone comb, week 10": (0.0, 0.0),
        "empty comb, summer-dearth maximum": (89.2, 4.6),
        "empty comb, fall-flow mean": (77.4, 13.0),
        "nectar & honey, fall-flow maximum": (18.2, 10.8),
        "pollen, fall-flow maximum": (5.5, 2.9),
        "brood, fall-flow maximum": (12.9, 7.4),
        "nectar & honey in drone comb, fall-flow maximum": (22.5, 14.9),
    })
    assert (stats["n"] == 6).all()
    pooled = descriptive.drone_pollen_pooled(tabs["df_mergedinsp"])
    assert pooled["drone_pollen_cells"] == 18
    assert pooled["drone_comb_cells"] == 45642


def test_fall_drone_comb_use(tabs):
    """Drone comb holds almost no brood or pollen during the fall flow."""
    df = tabs["df_mergedinsp"]
    fall = df[(df["treatment"] == "DD") & (df["true_week"] >= 23)]
    assert int(fall["totaldronecomb"].sum()) == 192618
    assert int(fall["drone_allbrood"].sum()) == 366
    assert int(fall["drone_pollen"].sum()) == 453


# --------------------------------------------------------------------------
# Cell level
# --------------------------------------------------------------------------

def test_neighbour_stats(tabs):
    check(descriptive.neighbour_stats(tabs["df_cellneib"]), {
        "neighbours with the same content (%)": (51.5, 19.9),
        "neighbours with a different content (%)": (47.9, 20.1),
    })
    own = descriptive.neighbour_composition(tabs["df_cellneib"])
    assert list(own["focalcontent"]) == ["pupae", "honey", "larvae",
                                         "nectar", "pollen", "eggs"]
    assert np.allclose(own["mean"], [62.7, 61.4, 56.5, 49.7, 41.6, 40.4],
                       atol=0.05)
    assert np.allclose(own["sd"], [13.1, 17.1, 17.2, 20.1, 21.3, 17.5],
                       atol=0.05)
    assert list(own["n"]) == [811, 522, 872, 1000, 766, 826]
    pairs = descriptive.neighbour_composition(tabs["df_cellneib"],
                                              self_only=False)
    pairs = pairs.set_index(["focalcontent", "neibcontent"])
    assert len(pairs) == 6 * 7
    assert pairs.at[("eggs", "empty_comb"), "mean"] == pytest.approx(
        40.7, abs=0.05)
    # secondary relationships quoted in the paper
    for pair, mean, sd in ((("pollen", "nectar"), 18.4, 13.3),
                           (("nectar", "pollen"), 10.6, 11.1),
                           (("nectar", "pupae"), 10.6, 10.7),
                           (("honey", "nectar"), 19.2, 13.6)):
        assert pairs.at[pair, "mean"] == pytest.approx(mean, abs=0.05), pair
        assert pairs.at[pair, "sd"] == pytest.approx(sd, abs=0.05), pair


def test_transition_stats(tabs):
    own = descriptive.transition_composition(tabs["df_cellfuture"])
    assert list(own["focalcontent"]) == ["honey", "empty_comb", "pollen",
                                         "pupae", "nectar", "larvae", "eggs"]
    assert np.allclose(own["mean"],
                       [63.7, 52.5, 47.1, 42.2, 39.6, 2.4, 0.9], atol=0.05)
    assert np.allclose(own["sd"],
                       [31.0, 20.6, 28.6, 22.9, 23.9, 4.6, 2.6], atol=0.05)
    persist = descriptive.nonbrood_persistence(tabs["df_cellfuture"])
    assert persist["mean"] == pytest.approx(49.0, abs=0.05)
    assert persist["sd"] == pytest.approx(9.6, abs=0.05)
    pairs = descriptive.transition_composition(tabs["df_cellfuture"],
                                               self_only=False)
    pairs = pairs.set_index(["focalcontent", "nextself"])
    assert pairs.at[("eggs", "pupae"), "mean"] == pytest.approx(51.7, abs=0.05)
    assert pairs.at[("larvae", "pupae"), "mean"] == pytest.approx(
        79.0, abs=0.05)
    # secondary transitions quoted in the paper
    for pair, mean, sd in ((("pollen", "larvae"), 9.2, 14.9),
                           (("pollen", "nectar"), 12.3, 16.5),
                           (("nectar", "honey"), 7.8, 12.6),
                           (("nectar", "pollen"), 8.8, 11.3),
                           (("honey", "nectar"), 15.3, 16.8)):
        assert pairs.at[pair, "mean"] == pytest.approx(mean, abs=0.05), pair
        assert pairs.at[pair, "sd"] == pytest.approx(sd, abs=0.05), pair


def test_cluster_metric_summary(tabs):
    args = (tabs["df_nearestdist"], tabs["df_nearestdist_nest"])
    published = descriptive.cluster_metric_summary(
        *args, df_mergedinsp=tabs["df_mergedinsp"])
    check(published, {
        "comb level, all weeks": (0.780, 0.152),
        "comb level, first 10 weeks": (0.803, 0.145),
        "comb level, first 10 weeks, honey": (0.959, 0.066),
        "comb level, week 1": (0.912, 0.077),
        "comb level, week 4": (0.801, 0.144),
        "comb level, after week 4": (0.785, 0.146),
        "nest level, first 10 weeks": (0.849, 0.097),
        "nest level, all weeks": (0.846, 0.099),
        "nest level, week 1": (0.928, 0.041),
    }, abs_tol=0.0005)
    assert published.at["comb level, after week 4", "n"] == 3511

    # dead-out weeks filtered on the cluster table itself
    own = descriptive.cluster_metric_summary(*args)
    row = own.loc["comb level, after week 4"]
    assert row["mean"] == pytest.approx(0.766, abs=0.0005)
    assert row["sd"] == pytest.approx(0.152, abs=0.0005)
    assert row["n"] == 6058
    other = own.index != "comb level, after week 4"
    assert own[other].equals(published[other])


def test_deadout_mask(tabs):
    nd = tabs["df_nearestdist"]
    dd = nd[nd["treatment"] == "DD"]
    own = dd[descriptive.deadout_mask(dd)]
    assert not own["true_week"].isin([23, 32, 40]).any()
    assert set(own["colony"]) == {"DD1", "DD2", "DD4", "DD5", "DD6", "DD7"}
    # the notebook's mask is aligned by row label to the comb table
    published = dd[descriptive.deadout_mask(dd, tabs["df_mergedinsp"])]
    assert set(published["colony"]) == {"DD1", "DD2", "DD4", "DD5"}
    assert published["true_week"].isin([32, 40]).any()


def test_week4_vs_later(tabs):
    res = descriptive.week4_vs_later_test(tabs["df_nearestdist"],
                                          tabs["df_mergedinsp"])
    assert res["t"] == pytest.approx(2.336, abs=0.0005)
    assert res["p"] == pytest.approx(0.020, abs=0.0005)
    assert res["n_comparisons"] == 18
    assert res["p_bonferroni"] == pytest.approx(0.356, abs=0.0005)


def test_weekly_trend_with_own_table_filter(tabs):
    """With dead-out weeks filtered on the cluster table, the metric keeps
    falling after week 4 and recovers late in the season."""
    weekly, pairwise = descriptive.weekly_cluster_metric_pairwise(
        tabs["df_nearestdist"])
    means = weekly.set_index("true_week")["mean"]
    assert means[4] == pytest.approx(0.801, abs=0.0005)
    assert means[20] == pytest.approx(0.692, abs=0.0005)
    assert means[30] == pytest.approx(0.802, abs=0.0005)
    later = pairwise[pairwise["reference_week"] == 4]
    assert len(later) == 16
    assert int(later["reject"].sum()) == 8


def test_weekly_cluster_metric_pairwise(tabs):
    weekly, pairwise = descriptive.weekly_cluster_metric_pairwise(
        tabs["df_nearestdist"], tabs["df_mergedinsp"])
    # weekly means, highest first (notebook df_sum)
    assert list(weekly["true_week"][:4]) == [1, 2, 6, 30]
    assert np.allclose(weekly["mean"][:4],
                       [0.928013, 0.895628, 0.816327, 0.812831], atol=1e-6)
    assert list(weekly["n"][:4]) == [163, 242, 358, 103]
    # statsmodels t_test_pairwise(..., method="bonferroni") rows
    assert len(pairwise) == 231
    rows = pairwise.set_index(["week", "reference_week"])
    for pair, coef, se, t, p, p_adj, reject in [
        ((2, 1), -0.032385, 0.014047, -2.305413, 2.118875e-02, 1.0, False),
        ((3, 1), -0.117023, 0.013571, -8.622852, 8.922591e-18,
         2.061119e-15, True),
        ((32, 28), -0.114349, 0.033041, -3.460841, 5.434982e-04,
         1.255481e-01, False),
        ((40, 32), 0.073578, 0.041973, 1.752970, 7.967523e-02, 1.0, False),
    ]:
        row = rows.loc[pair]
        assert row["coef"] == pytest.approx(coef, abs=1e-6)
        assert row["se"] == pytest.approx(se, abs=1e-6)
        assert row["t"] == pytest.approx(t, abs=1e-5)
        assert row["p"] == pytest.approx(p, rel=1e-5)
        assert row["p_bonferroni"] == pytest.approx(p_adj, rel=1e-5)
        assert bool(row["reject"]) is reject


# --------------------------------------------------------------------------
# Comb and nest level
# --------------------------------------------------------------------------

def test_small_comb_nectar_stats(tabs):
    check(descriptive.small_comb_nectar_stats(tabs["df_mergedinsp"]), {
        "nectar & honey, small combs (% of cells)": (5.7, 11.0),
        "nectar & honey, small combs (% of filled cells)": (55.7, 42.4),
    })


def test_nest_polarization_stats(tabs):
    check(descriptive.nest_polarization_stats(tabs["df_mergedinsp"]), {
        "nest pollen on comb 1, week 10": (29.5, 7.0),
        "nest pollen on comb 1, week 3": (39.8, 16.9),
        "nest pollen per other comb, week 3": (8.7, 2.3),
        "nest nectar on last comb, week 10": (4.8, 5.3),
        "nest pollen on frames 1-5, week 10": (93.3, 2.5),
        "nest nectar on frames 6-10, week 10": (42.6, 11.6),
        # quoted in the paper: 89.9% ± 8.3%, 54.7% ± 5.4%, 82.5% ± 32.1%
        "nest pollen on first half of nest, weeks 1-10": (89.9, 8.3),
        "nest nectar on second half of nest, weeks 1-10": (54.7, 5.4),
        "comb 1 (side a) cells holding pollen, week 10": (26.9, 16.2),
        "nest drone comb on frames 1-5, week 10": (17.5, 32.1),
        "nest drone comb on frames 6-10, week 10": (82.5, 32.1),
    })


def test_comb_proportions(tabs):
    cp = descriptive.comb_proportions(tabs["df_mergedinsp"])
    dd1 = cp[(cp["colony"] == "DD1") & (cp["week"] == 1)]
    assert len(dd1) == 10
    assert (dd1["nframes_with_comb"] == 6).all()
    assert (dd1["empty_comb_nest"] == 5881).all()
    assert dd1["pollen_nest_prop"].sum() == pytest.approx(1.0)
    # frame order runs from the nest-initiation wall
    assert dd1.set_index("frame").at[10, "frame_RO"] == 1
    dd6 = cp[(cp["colony"] == "DD6") & (cp["week"] == 1)]
    assert dd6.set_index("frame").at[1, "frame_RO"] == 1


# --------------------------------------------------------------------------
# Specialization
# --------------------------------------------------------------------------

def test_comb_specialist_stats(comb_sp_all):
    ids = np.asarray(comb_sp_all.comb_ids)[:6]
    res = descriptive.comb_specialist_stats(ids)
    pooled = res["pooled"].set_index("specialization")
    assert list(pooled["combs"]) == [25, 3, 13, 10, 9]
    assert np.allclose(pooled["percent"], [42.4, 5.1, 22.0, 16.9, 15.3],
                       atol=0.05)
    assert res["specialized"]["per_colony"] == [40, 60, 60, 100, 40, 50]
    assert res["specialized"]["mean"] == pytest.approx(58.3, abs=0.05)
    assert res["specialized"]["sd"] == pytest.approx(20.3, abs=0.05)
    by_class = res["by_class"].set_index("specialization")
    for name, mean, sd, n in (("generalists", 50.0, 10.0, 5),
                              ("brood specialists", 32.5, 9.6, 4),
                              ("nectar specialists", 22.5, 12.6, 4),
                              ("pollen specialists", 16.7, 8.2, 6),
                              ("empty specialists", 15.0, 7.1, 2)):
        assert by_class.at[name, "mean"] == pytest.approx(mean, abs=0.05)
        assert by_class.at[name, "sd"] == pytest.approx(sd, abs=0.05)
        assert by_class.at[name, "n"] == n


def test_shuffle_comb_specialist_counts(comb_sp_all):
    res = descriptive.shuffle_comb_specialist_counts(comb_sp_all.comb_ids)
    assert (res["control"], res["shuffled"]) == (35, 15)
    assert round(res["percent_fewer"], 1) == 57.1
    assert res["control_built"] == 34
    assert round(res["percent_fewer_built"], 1) == 55.9


# --------------------------------------------------------------------------
# Shuffled vs control
# --------------------------------------------------------------------------

def test_brood_failure_summary(brood_outcomes):
    tab = descriptive.brood_failure_summary(brood_outcomes)
    tab = tab.set_index(["treatment", "source_name"])
    for key, mean, sd, diff in ((("DD", "eggs"), 2862.7, 488.4, 0.0),
                                (("DD", "larvae"), 7260.2, 1003.3, 0.0),
                                (("SH", "eggs"), 5407.0, 1965.6, 88.9),
                                (("SH", "larvae"), 8224.5, 2255.9, 13.3)):
        assert tab.at[key, "mean"] == pytest.approx(mean, abs=0.05)
        assert tab.at[key, "sd"] == pytest.approx(sd, abs=0.05)
        assert tab.at[key, "n"] == 6
        assert tab.at[key, "percent_diff_from_DD"] == pytest.approx(
            diff, abs=0.05)


def test_fluctuation_means(tabs):
    changes = shuffled.content_change_frames(tabs["df_mergedinsp"])
    means = descriptive.fluctuation_means(changes)
    assert means["DD"] == pytest.approx(32.770504, abs=1e-5)
    assert means["SH"] == pytest.approx(46.869965, abs=1e-5)


@pytest.mark.slow
def test_cell_specialist_summary(contents):
    from combinator.content import specialization
    np.random.seed(42)
    dcp = specialization.cell_specialization_comparison(contents)
    tab = descriptive.cell_specialist_summary(dcp).set_index(
        ["treatment", "specialization"])
    for name, mean, sd in (("all specialists", 60.9, 3.9),
                           ("brood specialists", 18.9, 7.7),
                           ("empty specialists", 20.4, 5.9),
                           ("generalists", 39.1, 3.9),
                           ("nectar specialists", 10.6, 5.0),
                           ("pollen specialists", 11.0, 4.9)):
        assert tab.at[("observed", name), "mean"] == pytest.approx(
            mean, abs=0.05)
        assert tab.at[("observed", name), "sd"] == pytest.approx(sd, abs=0.05)
    # the randomized nests are a fresh shuffle on every run
    assert tab.at[("randomized", "all specialists"), "mean"] == pytest.approx(
        28.6, abs=1.5)
    tests = descriptive.specialization_paired_tests(dcp).set_index(
        "specialization")
    assert tests.at["generalists", "mean_observed"] == pytest.approx(
        39.078265, abs=1e-5)
    for name in ("generalists", "empty specialists", "brood specialists",
                 "nectar specialists"):
        assert tests.at[name, "p"] < 0.05
    assert tests.at["pollen specialists", "p"] > 0.05


@pytest.mark.slow
def test_difference_bootstraps(tabs):
    np.random.seed(42)
    stages = descriptive.life_stage_difference_bootstraps(
        tabs["df_mergedinsp"])
    # notebook: eggs -679 [-1203, -143]; paper: 686.1 ± 510 more eggs
    eggs = stages.loc["eggs"]
    assert eggs["median"] == pytest.approx(-686, abs=60)
    assert eggs["upper"] < 0
    for stage in ("larvae", "pupae", "bees_onframe"):
        assert stages.at[stage, "lower"] < 0 < stages.at[stage, "upper"]
    changes = shuffled.content_change_frames(tabs["df_mergedinsp"])
    diff = descriptive.content_change_difference_bootstrap(changes)
    # notebook: -366 cells [-552, -178]; -14.2 points [-19.0, -8.4]
    assert diff.at["ttl_abs_change", "median"] == pytest.approx(-366, abs=30)
    assert diff.at["perc_ttl_abs_change", "median"] == pytest.approx(
        -14.2, abs=1.0)
    assert (diff["upper"] < 0).all()


@pytest.mark.slow
def test_worker_life_stage_and_fluctuation_bootstraps(tabs):
    np.random.seed(42)
    med, _err = shuffled.life_stage_bootstraps(
        tabs["df_mergedinsp"], stages=shuffled.WORKER_LIFE_STAGES)
    # notebook, control: 1,711 worker eggs / 4,523 larvae / 9,216 pupae
    for obs, exp in zip(med[0][:3], (1711, 4523, 9216)):
        assert obs == pytest.approx(exp, abs=200)
    changes = shuffled.content_change_frames(tabs["df_mergedinsp"])
    med, _err = shuffled.content_change_bootstrap(changes,
                                                  var="ttl_abs_change")
    # notebook: 858 (control) vs 1,223 (shuffled) cells changed per comb side
    assert med[0] == pytest.approx(858, abs=40)
    assert med[1] == pytest.approx(1223, abs=40)
