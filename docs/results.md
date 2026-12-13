# Reproducing the reported comparisons

Run `python scripts/reproduce.py` at the project root. This takes the archived scene-level AP values as inputs. It prints the selected competitor for each dataset, recomputes paired intervals, and checks the main reported values to their printed precision.

## Primary Mixed comparison

[Scores](../results/scores.csv) contains 4431 setting, sequence, condition and seed records. Mixed uses 213 records for seeds 84913, 97231 and 108763. Identifiers preserve physical grouping and sequence pairing. The first 16 alternatives are the basic receivers, the four +S columns share a selector and the five /common columns share a ranker. The /common scores are available on four conditions. Empty cells denote unavailable evaluations.

1. Within each physical group and seed, average sequence AP by scored frame count.
2. Give physical groups and seeds equal weight within each dataset.
3. Select the best of 25 alternatives separately for each dataset. Retain that alternative in all paired draws.
4. Average differences equally across datasets: three simulated datasets (OPV2V, V2XSet, V2X-Sim 2.0), all four recorded road datasets (CooperScene, V2X-Real, V2V4Real, V2X-Seq-SPD), and the three unfitted road datasets (V2X-Real, V2V4Real, V2X-Seq-SPD).
5. Apply 10,000 joint draws using shared exponential weights for physical groups and sequence blocks, and multinomial weights for fault seeds. Take the 2.5th and 97.5th percentiles.

## Selection and ranking

[Core effects](../results/core_effects.csv) reports matches added, local matches lost and the change in false positives relative to Ego-Only. Subtract losses from additions to obtain net gains. The calculation compares M14 (SEAL) with rule_heads (analytic scoring).

[Recall curves](../figures/curves.csv) describe common ranking. The exclusive mask identifies vehicles with at least five returns at one unaffected peer and no returns elsewhere. For each sequence, sort detections by score and stop before the first false positive exceeding the budget. Omit sequences with no eligible targets. The API is in [metrics.py](../seal/metrics.py).

## Other outputs

The performance, paired_blocks, gates, refit and qualification files contain aggregate results for the extended comparisons and component studies. The plot scripts render Figures 4–8 from numerical inputs. M14 denotes the frozen receiver. File names in the plotting directory preserve the analysis identifiers, which predate the final figure numbering.

| Figure | Script | Output |
|---|---|---|
| 4 | domains.py | fig4_domains.pdf |
| 5 | spatial.py | spatial.pdf |
| 6 | scan.py | scan.pdf |
| 7 | scales.py | fig6_scales.pdf |
| 8 | domains.py | fig5_blind.pdf |
