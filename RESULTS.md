# Reproducing the paper's analysis figures (Figures 1–5)

This file records which Figure 1–5 panels and reported values can be
reproduced from the released inputs. [Paper](https://doi.org/10.1016/j.cub.2026.10.064)

The workflows live in `combinator.content`, and the two analysis notebooks
are executable examples with saved outputs. The default tests check selected
statistics, table rows, and figure generation. The `slow` marker includes
the longer bootstrap, figure, and table checks.

The descriptive statistics quoted in the text come from the "Descriptions
and Stats" section of the original `CombContent_Analysis.ipynb`. They are
computed by `combinator.content.descriptive`, shown in the last section of
the analysis notebook, and checked against the original notebook's saved
outputs in `tests/test_descriptive_stats.py`.

## Figure → code map

| Figure | Panel | What it is | Code | Status |
|---|---|---|---|---|
| 1 | A | Photographs / hive-box illustration | — | drawn, no code |
| 1 | B | Image-processing overview | — | segmentation network **not released** |
| 1 | C–F | Seasonality of nest contents | `combinator.content.seasonality` | reproduced + all 5 text stats exact |
| 2 | A | Neighbourhood-composition network | `content.celllevel.neighborhood_network` | reproduced |
| 2 | B | Week-to-week transition network | `content.celllevel.transition_network` | reproduced |
| 2 | C | Cluster-metric schematic | — | drawn, no code |
| 2 | D–G | Comb/nest cluster metrics | `content.celllevel` | reproduced + all 8 text stats exact |
| 3 | A | Comb PCA (10 traits) + loadings | `content.comblevel.comb_pca`, `figure_3_comb_pca` | reproduced (PC1/PC2 = 40%/24%) |
| 3 | B | Vertical stratification by comb size | `content.comblevel` | distributions reproduced; **KS p-values not** (gap 3) |
| 3 | C | Worker/drone comb across the nest | `content.nestlevel.figure_3_combtypes_across_nest` | plot reproduced; polarization % exact (`content.descriptive.nest_polarization_stats`) |
| 3 | D | Simplified contents across the nest | `content.nestlevel.figure_3_contents_across_nest` | plot reproduced; polarization % exact (`content.descriptive.nest_polarization_stats`) |
| 4 | A | Cell-sequence concept schematic | — | drawn, no code |
| 4 | B | Cell content-history sequences | `content.specialization.figure_4_cell_sequences` | reproduced (slow, ~3 min) |
| 4 | C | Specialist kernel densities on the comb | — | **no released code** (gap 5) |
| 4 | D | Specialist densities: vertical/horizontal/across-comb | `content.specialization` | reproduced |
| 4 | E | Observed vs randomized specialization | `content.specialization` | reproduced (paired t-tests via `add_sig_note`) |
| 4 | F | Comb specialization grid | `content.specialization` | reproduced; 2 of 5 comb-class percentages match the text (gap 5) |
| 5 | A | Shuffling-regime schematic | — | drawn, no code |
| 5 | B | Life-stage amounts (bootstrapped) | `content.shuffled` | reproduced (medians within CI) |
| 5 | C | Egg/larva developmental failure | `content.shuffled.brood_flow` | reproduced **exactly** |
| 5 | D | Content fluctuation per comb | `content.shuffled` | reproduced |
| 5 | E | Example control vs shuffled ridgelines | `content.shuffled` | reproduced |
| 5 | F, G | Comb specialization, control vs shuffled | `content.shuffled` | reproduced + 55.9% exact |

Vector PDFs of every reproducible panel: `figures/analysis/*.pdf`
(`uv run python -m combinator.make_analysis_figures`).  Inline rendered
copies live in the baked notebooks.

## Validation against the paper text

The tables below compare selected reported results with their recomputed
values. “Exact” means the values agree at the precision shown in the paper.

### Figure 1 (week 10, mean ± SD over 6 control colonies)

The original notebook computes these as mean ± sample SD.

| Paper | Recomputed | Status |
|---|---|---|
| brood 32.7% ± 7.7% | 0.327 ± 0.077 | exact |
| pollen 8.5% ± 5.5% | 0.085 ± 0.055 | exact |
| nectar & honey 14.5% ± 3.2% | 0.145 ± 0.032 | exact |
| empty 44.3% ± 8.5% | 0.443 ± 0.085 | exact |
| drone comb 11.7% ± 4.8% | 0.117 ± 0.048 | exact |
| fall flow: drone cells "not used for brood or pollen" | 366 brood and 453 pollen cells in 192,618 drone-cell observations (0.19%, 0.24%; control colonies, week 23 onwards) | near zero, not zero |

### Figure 2 (cell-level organization, control colonies)

| Paper | Recomputed | Status |
|---|---|---|
| 0.803 ± 0.145 (first 10 wk) | 0.803 ± 0.145 | exact |
| honey 0.959 ± 0.066 | 0.959 ± 0.066 | exact |
| week 1 0.912 ± 0.077 | 0.912 ± 0.077 | exact |
| week 1 vs week 4, Bonferroni p < 0.0001 | 1.3e-16 (pairwise weekly comparison) | consistent |
| week 4 0.801 ± 0.145 | 0.801 ± 0.144 (SD 0.1445) | exact up to rounding of the SD |
| after week 4 0.785 ± 0.146 | 0.785 ± 0.146 with the original notebook's filter; 0.766 ± 0.152 with the dead-out weeks filtered on the cluster table | exact, but see the note below |
| week 4 vs after week 4, Bonferroni p = 0.36 | 0.36 with the original notebook's filter; 7e-06 with the dead-out weeks filtered on the cluster table | exact, but see the note below |
| p < 0.05 for 7,746 of 7,765 | 7,746 / 7,765 | exact |
| p < 0.05 for 644 of 644 (nest) | 644 / 644 | exact |
| nest metric 0.849 ± 0.097 "across all contents and time points" | 0.849 ± 0.097 for the first 10 weeks; 0.846 ± 0.099 over all weeks | exact for the first 10 weeks |
| same-content neighbours 51.5% ± 19.9% | 51.5% ± 19.9% | exact |
| neighbours: pollen–nectar 18.4% ± 13.3%, nectar–pollen 10.6% ± 11.1%, nectar–pupae 10.6% ± 10.7%, honey–nectar 19.2% ± 13.6% | 18.4 ± 13.3 / 10.6 ± 11.1 / 10.6 ± 10.7 / 19.2 ± 13.6 | exact |
| same content the following week 49.0% ± 9.6% (excluding eggs and larvae) | 49.0% ± 9.6% | exact |
| transitions: pollen→larvae 9.2% ± 14.9%, pollen→nectar 12.3% ± 16.5%, nectar→honey 7.8% ± 12.6%, nectar→pollen 8.8% ± 11.3%, honey→nectar 15.3% ± 16.8% | 9.2 ± 14.9 / 12.3 ± 16.5 / 7.8 ± 12.6 / 8.8 ± 11.3 / 15.3 ± 16.8 | exact |

**Note on "after week 4":** the original notebook's cell selects
`week > 4` rows of the cluster table and combines that with
`~df_mergedinsp.true_week.isin(colony_deadout_week)`, a filter built from
the comb-count table. pandas aligns the two by row label, so each cluster
row is kept or dropped according to an unrelated comb, and rows past the
end of the comb-count table are dropped. The result keeps 3,511
observations from DD1, DD2, DD4 and DD5 only (dead-out weeks included) and
gives the published 0.785 ± 0.146. Filtering the dead-out weeks on the
cluster table itself keeps 6,058 observations from all six colonies and
gives 0.766 ± 0.152. `descriptive.deadout_mask` implements both; the
week-4-vs-later Welch test and the pairwise weekly comparison in the same
notebook section use the same filter (t = 2.34, p = 0.020 as in the
notebook; t = 5.11, p < 0.001 with the filter on the cluster table).
Weeks 5–10 alone give 0.784 ± 0.147 (`celllevel.cluster_metric_stats`).
With the filter on the cluster table, the weekly means do not level off
after week 4: they fall from 0.80 to about 0.69–0.72 in weeks 18–24 and
return to about 0.80 by week 30, and week 4 differs from 8 of the 16
later weeks in the Bonferroni-corrected pairwise comparison
(`descriptive.weekly_cluster_metric_pairwise`).

### Figure 3 (polarization across the nest, control colonies)

| Paper | Recomputed | Status |
|---|---|---|
| 89.9% ± 8.3% of the nest's pollen on one half | 89.9% ± 8.3% (first half of the built combs, weeks 1–10) | exact |
| 54.7% ± 5.4% | 54.7% ± 5.4% (nectar on the second half, weeks 1–10) | exact |
| 82.5% ± 32.1% | 82.5% ± 32.1% (drone comb on frames 6–10, week 10) | exact |

These need named aggregations on pandas 3 or later. The original
notebook passes the builtins `max` and `min` to `transform`; pandas 3
calls them as-is instead of mapping them to the NaN-skipping aggregations,
and the same cells then print 92.1% ± 6.7% and 54.0% ± 9.5%.

### Figure 4 (specialization)

| Paper | Recomputed | Status |
|---|---|---|
| 60.9% ± 3.9% of cells specialized | 60.9% ± 3.9% | exact |
| class spectrum (of nest): nectar 10.6% ± 5.0%, pollen 11.0% ± 4.9%, brood 18.9% ± 7.7%, empty 20.4% ± 5.9%; generalists 39.1% ± 3.9% | 10.6 ± 5.0 / 11.0 ± 4.9 / 18.9 ± 7.7 / 20.4 ± 5.9 / 39.1 ± 3.9 | exact |
| comb classes: pollen 16.7% ± 8.2%, brood 32.5% ± 9.6% | 16.7% ± 8.2%, 32.5% ± 9.6% | exact |
| comb classes: 56.7% ± 17.0% specialized, nectar 17.5% ± 5.0%, empty 13.3% ± 5.8% | 58.3% ± 20.3%, 22.5% ± 12.6%, 15.0% ± 7.1% (original notebook's cells) | **not reproduced** — gap 5 |
| generalist combs 43.3% ± 18.6% | 41.7% ± 22.3% (all six colonies, sample SD) | **not reproduced** — gap 5 |

The paper's 56.7% ± 17.0% and 43.3% ± 18.6% are complements, so their
spread should be equal; 17.0 = 18.6 × √(5/6), i.e. a population SD
(`numpy.std`) and a sample SD of the same six values. Per-colony values
with that mean and spread do not come out of the released pipeline.

### Figure 5 (shuffled vs control)

| Paper | Recomputed | Status |
|---|---|---|
| control eggs 1,825 ± 162; larvae 5,109 ± 404; pupae 10,133 ± 1,259; adults 13,816 ± 1,120 | bootstrap medians 1,827 / 5,105 / 10,122 / 13,805 | within quoted CIs |
| shuffled eggs 2,517 ± 167; larvae 5,831 ± 471; pupae 10,992 ± 1,397; adults 13,806 ± 1,033 | bootstrap medians 2,518 / 5,819 / 10,978 / 13,800 | within quoted CIs |
| egg difference 686.1 ± 510 | about 691 more eggs in shuffled nests, 95% interval about 138 to 1,191 (comparative bootstrap; varies slightly between runs) | reproduced within bootstrap jitter |
| failed eggs: control 2,863 ± 488, shuffled 5,407 ± 1,966 | 2,862.7 ± 488.4 / 5,407.0 ± 1,965.6 | exact |
| failed larvae: control 7,260 ± 1,003, shuffled 8,225 ± 2,256 | 7,260.2 ± 1,003.3 / 8,224.5 ± 2,255.9 | exact (8,224.5 → 8,225) |
| 88.9% higher egg failure, 13.3% higher larval failure | 88.9% / 13.3% | exact |
| fluctuation 32.7% ± 3.1% vs 46.9% ± 1.2%; difference 14% ± 5.1% | medians 32.7 / 47.0; difference about 14.1, 95% interval about 8.6 to 19.2 (comparative bootstrap; varies slightly between runs) | reproduced within bootstrap jitter |
| 55.9% fewer specialized combs (shuffled) | 34 → 15 specialists = 55.9% | exact (see note) |
| binomial test p < 0.01 | 0.009 (15 of 49 specialist combs in shuffled nests) | consistent |

**Note on the failure counts:** the paper's absolute numbers are the
per-colony totals of failed transitions summed over the nine weekly
transitions of the first 10 weeks (total ÷ 6 colonies), computed with
the notebook's transition tracker (`brood_flow`) — this is the only
aggregation that reproduces all four mean±SD pairs to the digit.

**Note on the 55.9%:** it holds when the never-built DD6 frame-10 comb
is excluded from the control count (the notebook classifies that
phantom comb — as nectar — and only blanks it visually in Figure 4F;
including it gives 35 vs 15 = 57.1%, which is what the original
notebook's cell prints). `descriptive.shuffle_comb_specialist_counts`
returns both.

## Gaps — what cannot be reproduced, and why

1. **Figure 1A–B** — photograph/illustration panels, and the neural
   network that segmented comb photographs into the `CombMasks_*.npy`
   arrays (the released data starts *after* segmentation).
2. **`df_combcounts.csv`** — the master per-frame cell-count table
   (from the masks via a pylandstats-based script) has no released
   generator.  All Figures 1–3 statistics that consume counts therefore
   start from this committed table as canonical input.
3. **Figure 3B KS p-values** ("brood–pollen p < 0.01 …") — the notebook
   plots the vertical distributions but never runs any KS test.  No
   released code computes them; likewise the Figure 4C KS tests
   (brood–pollen p < 0.0001 …).  The underlying distributions
   reproduce, the p-values cannot.
4. **Figure 3C/D polarization percentages** — resolved. The original
   notebook now defines the half-split and all three values reproduce
   exactly (see the Figure 3 table above).
5. **Figure 4C and the comb-class percentages** — the 2-D kernel
   density maps of specialist positions (Fig 4C) appear in the paper but
   no notebook cell draws them.  The original notebook now computes the
   per-class comb percentages (share of a colony's ten frames, mean ± SD
   over the colonies that have a comb of the class).  Pollen and brood
   match the text; the share of specialized combs (58.3% ± 20.3% vs
   56.7% ± 17.0%), nectar (22.5% ± 12.6% vs 17.5% ± 5.0%) and empty
   (15.0% ± 7.1% vs 13.3% ± 5.8%) do not.  Its pooled-rates cell also
   prints three classes under shifted labels: `comb_specialists` assigns
   2 = empty, 5 = brood, 7 = nectar, and the cell names them brood,
   nectar/honey and empty comb.  `descriptive.comb_specialist_stats`
   names the classes by the pipeline's ids (empty 5.1%, brood 22.0%,
   pollen 16.9%, nectar 15.3% of the 59 built combs).
6. **Nest-level cluster tables** (`df_nearestdist_nest*.csv`) — the
   generator (`make.nest_nearest_neighbour_table`, ported for
   completeness) needs `df_mergedlandscape.csv`, the per-frame
   landscape-metrics table that is not in the release; it was also
   unseeded.  The committed tables are canonical.
7. **Drawn schematics** (Figs 2C, 4A, 5A) — no code exists or is
   needed.

## Table inputs and rerun checks

The figure code uses the released `df_*.csv` tables as reference inputs.
`python -m combinator.make_content_tables` rebuilds selected tables from
the released masks.

- The fast tests compare rebuilt rows from colony-week subsets for
  `df_cellneib` and `df_cellfuture` with the released CSVs.
- The slow nearest-neighbour test checks deterministic fields against
  `df_nearestdist` and uses wider tolerances for the Monte Carlo statistics.
- The released cell tables use `frame_reoriented = 11 − frame`. The
  generators reproduce that column convention for comparison with the
  CSVs. The figures use `df_mergedinsp["frame_RO"]` for frame orientation.

## Run the checks and regenerate outputs

Run these commands from the repository root.

```bash
uv sync --locked --extra analysis --extra dev
uv run pytest -q
uv run pytest -q -m slow
uv run python -m combinator.make_analysis_figures --outdir figures_out/analysis
uv run python -m combinator.make_content_tables \
    --tables nearestdist --outdir rebuilt-tables
```

The analysis notebook includes the saved figures and can be opened in
Jupyter with `uv run --with notebook jupyter notebook CombContent_Analysis.ipynb`.
