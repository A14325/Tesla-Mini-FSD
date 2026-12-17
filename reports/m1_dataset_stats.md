# Dataset stats: `datasets/v1`

- episodes: 60 (with lead vehicle: 44)
- frames: 52027 (1.45 h of driving at 10 Hz)
- ego speed m/s: mean 5.60, p5 0.17, p95 11.12
- target speed m/s: mean 5.80; frames with target < 2 m/s (stopping): 16.8%
- |lateral offset| m: mean 0.28, p95 1.10
- frames with a lead car within 40 m: 83.3%
- lane departures from injected noise: 69, off-road: 3, collisions: 0

| path direction (15 m ahead) | frames | share |
|---|---|---|
| left | 16517 | 31.7% |
| straight | 31230 | 60.0% |
| right | 4280 | 8.2% |
