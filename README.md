# SEAL

**Learning the Value of Remote Observations for Robust Cooperative 3D Vehicle Detection**

A peer can reveal a vehicle hidden from the ego sensor and simultaneously displace an accurate local detection. SEAL makes that decision per object. It validates the source pose against shared tracks, scores the value of each projection with five logistic models, and fuses selected boxes in the ego frame.

This repository contains the frozen M14 receiver, its fitted weights, a CPU replay example, and the numerical results and code for the main comparisons. The input is a stream of object detections and poses. The receiver needs neither point clouds nor an upstream detection network at inference time.

## Run the receiver

Use Python 3.11 in a fresh environment. From the repository root, run

```sh
python -m pip install -e ".[figures]"
python -m seal.replay --condition Mixed
python -m seal.replay --multi --condition Walk
python -m unittest discover -s tests -v
```

The built-in example generates an intersection-like arrangement of three vehicles. The ego sensor sees two of them. The example checks message scheduling, pose correction and selection. Its scores describe that synthetic sequence only. Use [the input guide](docs/replay.md) to supply prepared detections, export predictions or fit the scoring heads.

## Reproduce the paper results

```sh
python scripts/reproduce.py
python scripts/figures.py
```

The first command recomputes the main comparison from per-sequence scores. The second writes the five quantitative figures to `figures/out/`. Both run offline after installation. The [analysis guide](docs/results.md) describes the files, weighting and comparison pools.

| Mixed, three held-out fault realizations | SEAL | Best of 25 per dataset | Gain in percentage points with 95% interval |
|---|---:|---:|---:|
| Seven datasets | 53.29 | 49.16 | +4.13 [2.87, 5.37] |
| Three simulated datasets | 69.59 | 63.75 | +5.84 [3.33, 8.03] |
| Four recorded road datasets | 41.07 | 38.21 | +2.86 [1.69, 4.12] |
| Three unfitted road datasets | 43.40 | 41.78 | +1.62 [0.55, 2.82] |

The metric is bird's-eye-view AP at 0.70 IoU in percent. The plot below shows the **separate eight-condition comparison** against 16 baselines. Each fault condition uses five realizations and Clean uses one replay.

![SEAL gains by dataset and road condition with paired intervals](docs/domains.png)

## What is included

| Path | Contents |
|---|---|
| [seal/](seal/) | Stateful receiver, packet timing, fault models, matching and training |
| [seal/weights.json](seal/weights.json) | Frozen 31 by 5 coefficients, intercepts and feature order |
| [results/](results/) | Derived AP scores, ablations and paired summaries |
| [figures/](figures/) | Plot inputs and Matplotlib sources |
| [tests/](tests/) | Synthetic replay, metrics and model checks |

The replay tool implements SEAL, Ego-Only and Top-K Late for prepared object lists. The 25-way analysis uses archived scores. Training upstream detectors, rebuilding provider-specific data tapes and rerunning every baseline require additional dataset-specific tooling. The [dataset guide](docs/datasets.md) lists the original providers and evaluation settings.

## Software and citation

The original software in this repository is released under [Apache-2.0](LICENSE). Each dataset remains subject to its provider's terms. See [CITATION.cff](CITATION.cff) for the software citation. The research manuscript and this software release have separate version histories.
