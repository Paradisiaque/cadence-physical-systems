# Cadence CPU latency on the XRP policy

**The most useful local change to test is `brain.save(path, compressed=False)` for per-step checkpoints.** The median save fell from 7.03 ms to 1.47 ms. Median file size rose from 264 kB to 739 kB. The benchmark saves after feedback. The time saved applies between decisions and leaves the current proposal’s latency unchanged.

## Reproduce offline

Install the [repository requirements](../../requirements.txt) with Python 3.12. From the repository root, run

```sh
python -B experiments/006-xrp-autonomy/benchmark.py
```

The [benchmark](benchmark.py) uses the [synthetic body from experiment 004](../004-xrp-mapping/sim_transfer.py). It trains a fresh [Policy](autonomy.py), warms up on three simulated decisions, then runs 22 decisions per seed for seeds 880–883. It uses temporary checkpoints and prints JSON. It never reads robot recordings or connects to the XRP.

This run used macOS arm64, Python 3.12.16, NumPy 2.5.5 and cadence-net 0.110.1 on CPU. The network had 268 neurons and 7,840 synapses. It sampled at temperature 0.32 with qualification enabled and tolerance 0.0003. Training took 6.23 s once.

| Operation | Calls | Median ms | 95th percentile ms |
| --- | ---: | ---: | ---: |
| Brain.act | 88 | 2.51 | 2.79 |
| Policy.propose, including act | 88 | 2.62 | 2.90 |
| Brain.learn | 88 | 1.51 | 1.85 |
| Policy.feedback, including learn | 88 | 1.59 | 1.92 |
| Proposal plus feedback | 88 | 4.24 | 5.01 |
| Save compressed | 88 | 7.03 | 7.45 |
| Save plain | 88 | 1.47 | 1.75 |
| Proposal, feedback and compressed save | 88 | 11.25 | 11.77 |
| Proposal, feedback and plain save | 88 | 5.71 | 6.50 |
| Load compressed | 12 | 3.71 | 5.00 |
| Load plain | 12 | 3.26 | 3.51 |

Each post-feedback state was saved both ways in alternating order. Combined times sum the timed calls per decision and exclude the simulator, radio, polling, interlocks, logging and display. Percentiles use nearest rank. Load timings use recently written files. These results measure one host under its current load and cannot establish a robot control frequency.

## Implications

- Both [save modes](https://github.com/muellerberndt/cadence/blob/v0.110.1/src/cadence/generic.py#L9105-L9135) use [temporary files, flush, fsync and replacement](https://github.com/muellerberndt/cadence/blob/v0.110.1/src/cadence/checkpoint.py#L119-L145). The first and last pairs had byte-identical decompressed members. Reloading either format produced the same next sampled action and post-learning weights. Archive hashes depend on the format. Cadence checkpoints cover the brain, while the wrapper's `effects` and `bearings` are separate state.
- For **independent offline checks**, 160 pre-encoded observations took a median 238.80 ms in a loop versus 31.00 ms in one batch over four paired runs. All choices matched. The existing training evaluation already batches. [Brain.predict](https://github.com/muellerberndt/cadence/blob/v0.110.1/src/cadence/generic.py#L6475-L6481) bypasses live memory. Keep the sequential [act](https://github.com/muellerberndt/cadence/blob/v0.110.1/src/cadence/generic.py#L7962-L8003) and [learn](https://github.com/muellerberndt/cadence/blob/v0.110.1/src/cadence/generic.py#L8306-L8331) calls for sampled feedback.
- [Fast settling](https://github.com/muellerberndt/cadence/blob/v0.110.1/src/cadence/generic.py#L500-L510) was already enabled. The optional [fast dependencies](https://github.com/muellerberndt/cadence/blob/v0.110.1/pyproject.toml#L29-L31) Numba and SciPy were absent, and the [fused CPU kernels](https://github.com/muellerberndt/cadence/blob/v0.110.1/src/cadence/fused.py#L1-L32) were inactive. Test that combination separately with compatible pinned dependencies before claiming a gain. The compiled greedy shortcut requires greedy selection without a temperature, which changes the sampled policy used here.
