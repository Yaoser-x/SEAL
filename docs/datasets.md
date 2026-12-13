# Benchmark inputs

Obtain each benchmark from its provider and follow its access and use terms. The release contains derived measurements. Raw scans, images, labels, detector checkpoints and cached detection tapes stay with their providers or authorized users.

| Dataset | Domain | Input used in the evaluation |
|---|---|---|
| [OPV2V](https://github.com/DerrickXuNu/OpenCOOD) | Simulated | Two PointPillars settings, including Culver |
| [V2XSet](https://github.com/DerrickXuNu/v2x-vit) | Simulated | Simulated cooperative detections |
| [V2X-Sim 2.0](https://ai4ce.github.io/V2X-Sim/) | Simulated | Keep all footprint corners within 32 m on each horizontal axis |
| [CooperScene](https://cisl.ucr.edu/CooperScene/) | Recorded road | BEVFusion and CoSDH on four scenes. Group both detectors for each scene |
| [V2X-Real](https://github.com/ucla-mobility/V2X-Real) | Recorded road | PointPillars on nine test sequences |
| [V2V4Real](https://github.com/ucla-mobility/V2V4Real) | Recorded road | PointPillars on eight test clips |
| [V2X-Seq-SPD](https://github.com/AIR-THU/DAIR-V2X-Seq) | Recorded road | Single-agent detections on vehicle and roadside point clouds |

For CooperScene the evaluation bounds in the ego frame are ±72 m longitudinally, ±38.4 m laterally and −3 to 1 m vertically. For SPD, segment the 21 validation sequences where both sensors maintain capture intervals of 75–125 ms. The original evaluation yielded 174 contiguous segments. Of these, 23 had a complete Mixed cycle. V2V4Real and SPD each contribute 1640 scored Mixed frames per realization. The Clean counts are 1846 and 3316, respectively.

Fitting used OPV2V Culver and both detector settings on CooperScene test/2 and test/8. The held-out comparison separates the fault draws from fitting and calibration. The original detector outputs and row-level training examples are external inputs. The score files support numerical replication without downloading these datasets.
