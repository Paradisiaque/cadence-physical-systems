# Contributing a physical experiment

We welcome replications, disagreements with the published analysis, invalid readings, failed trials and new hardware. To share a result without programming, open a [replication report](https://github.com/Paradisiaque/cadence-physical-systems/issues/new?template=replication.yml). GitHub issues and pull requests here are public.

## Publish a run deliberately

1. Decide what counts as success and choose a simple comparison before measurement. Separate training from evaluation by physical trial where possible. Record the number of independent placements or runs as well as frame counts.
2. Use the [XRP guide](systems/xrp/) or document your own adapter. Capture the hardware and firmware versions, host, Cadence version, network parameters, seed, sampling method, units, motor state and operator interventions.
3. Preserve the original capture locally. Check for personal information, location, device serial numbers, images, credentials and file paths. Share only data you have the right to release. If redaction is needed, describe the changes and checksum the released copy. Do not upload raw private logs to issues.
4. Fork the repository. Add a new directory such as `experiments/002-xrp-boundary/` with a short README, the reviewed CSVs in `raw/`, a machine-readable setup and file hashes. Follow the [first manifest](experiments/001-xrp-distance/manifest.json). Include relevant code and a command to reproduce the numbers without hardware. Update the [index](experiments/README.md).
5. Include missing values, exclusions and negative results. Distinguish actual hardware from simulation, observed from derived fields, and numerical settling from task performance. Keep previously published raw files unchanged.
6. Run `python reproduce.py` and `python -m unittest discover -s tests -v`. Check `git diff --cached --stat` and review the staged changes before pushing. Open a pull request with a summary, limitations and any differences from the reference procedure.

Each contribution should identify the dataset creator for attribution. Submit code and documentation under [GPLv3](LICENSE) and public data under [CC BY 4.0](experiments/DATA-LICENSE.txt). Keep credentials, generated checkpoints, virtual environments, USB identifiers and local run folders out of commits.
