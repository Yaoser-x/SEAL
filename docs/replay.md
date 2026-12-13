# Replay prepared detections

Each JSONL file contains one contiguous clip at 10 Hz. Use one frame per line, ordered by integer tick. Keep agent IDs and the roster stable. The wire format uses integer IDs in the range 0 to 65535, written as strings in JSON. At least one peer is required by the fault scheduler.

Generate an example and inspect the first frame before preparing your own adapter.

```sh
python -c "import json; from seal.replay import example; print('\n'.join(map(json.dumps, example())))" > example.jsonl
python -m seal.replay --clip example.jsonl --condition Clean
python -m seal.replay --clip example.jsonl --condition Mixed --predictions detections.jsonl
```

Save JSONL in UTF-8. For a multi-peer clip, pass `--multi` and use a scene name with three numeric fields at the end, such as `urban_00_01_23`. The scheduler uses those fields to initialize the disturbance stream. Use `--no-memory` to disable source mode memory.

| Field | Meaning |
|---|---|
| time | Zero-based integer tick |
| scene | A stable clip identifier |
| roster | Ordered list of all agent IDs |
| ego | Ego ID |
| agents | Mapping from each present agent ID to its pose and boxes |
| agents[id].pose | World x, y, z in metres followed by roll, yaw, pitch in degrees |
| agents[id].boxes | Local x, y, z, height, width, length in metres, yaw in radians, confidence in [0, 1] |
| truth | Ego-local reference boxes in the same eight-column layout. The last column is ignored. Optional when exporting predictions |
| score | Optional Boolean flag for evaluation frames. All frames update receiver state |

Use an empty array for an agent with no detections. Input poses follow the OpenCOOD LiDAR convention. Apply dataset-specific filtering and define eligibility when constructing the clip. The CLI's AP calculation assumes the supplied regions match the intended evaluation. The CLI processes one clip per invocation.

## Packet schedule

Each source gets an equal share of 2000 application bytes per 100 ms. A 40-byte header precedes 32-byte detections sorted by descending score. Clean uses zero delay. Fault schedules draw delays from 0, 100, 200 and 400 ms. The available schedules are Clean, Mixed, Ramp, All, Entry, Walk, AR(1) and Distinct.

Single-peer Mixed alternates 20 nominal ticks with 20 faulty ticks and scores complete cycles. Multi-peer Mixed rotates the affected source every 20 ticks. The local receiver sees only packets delivered by the current tick. Create a new `Receiver` for every sequence. The low-level API takes world-frame ego boxes, the tracked ego history and the latest views in arrival order. See [replay.py](../seal/replay.py) for the conversion.

## Fit the object-value models

The release ships the frozen model. The example below demonstrates the fitting interface on synthetic observations. The original fit used 179,023 candidate projections from five simulation settings, all eight conditions and seed 36017. Build observations from the pre-selection source gate, apply the scoring masks, and supply one physical acquisition group ID per block. The training call weights groups equally and fits five regularized logistic models.

```python
from seal.context import observation
from seal.faults import packets, state_at
from seal.metrics import targets
from seal.pipeline import Confirmed
from seal.protocol import TUNABLE
from seal.replay import example
from seal.training import collect, fit
from seal import Receiver

clip = list(example())
queue, _, _ = packets(clip, "Mixed", seed=36017)
gate = Confirmed(**TUNABLE, modes=True)
blocks = []
for frame, pose, ego, history, _, views, _ in state_at(clip, queue):
    ctx = observation(gate, frame["time"], pose, ego, history, views)
    blocks.append(collect(ctx, targets(frame["truth"]), "synthetic"))
model = fit(blocks)
receiver = Receiver(model)
```

## Reference checks

The packaged receiver was compared with the frozen M14 implementation on three 48-tick synthetic streams for all eight conditions. The streams used one moving peer, one stationary peer and two moving peers. All 1152 prediction arrays matched exactly. The verification environment used Python 3.11 and the direct dependencies in [requirements.txt](../requirements.txt).
