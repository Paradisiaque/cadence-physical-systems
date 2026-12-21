# Cadence 0.110.1 source and provenance

This directory contains the complete installable Python library used by the XRP experiments. [Bernhard Mueller](https://github.com/muellerberndt/cadence/tree/v0.110.1) authored Cadence. The copy in [cadence-net/](cadence-net/) preserves the upstream files byte for byte. Cadence is distributed under the [GNU General Public License version 3](cadence-net/LICENSE). The experiments' dataset license does not apply to the library or its bundled data.

## What is included

- [src/cadence/](cadence-net/src/cadence/) contains all 49 package files declared by the upstream wheel build, including [the public Brain API](cadence-net/src/cadence/generic.py), [the spatial map](cadence-net/src/cadence/space/map.py), the typing marker and the upstream [place module](cadence-net/src/cadence/modules/place.npz). The latter is 2,039 bytes of official package data. It contains no XRP trial data.
- [pyproject.toml](cadence-net/pyproject.toml), [README.md](cadence-net/README.md), [PKG-INFO](cadence-net/PKG-INFO) and [LICENSE](cadence-net/LICENSE) are the original build, package and licensing files.
- [manifest.json](manifest.json) lists SHA-256 digests for all 53 files relative to `vendor/cadence-net/`. [verify.py](verify.py) belongs to this repository and uses only the Python standard library.

The full upstream source archive also includes development and release material outside the Python package. See the tagged [documentation](https://github.com/muellerberndt/cadence/tree/v0.110.1/docs), [tests](https://github.com/muellerberndt/cadence/tree/v0.110.1/tests), [examples](https://github.com/muellerberndt/cadence/tree/v0.110.1/examples), [benchmarks](https://github.com/muellerberndt/cadence/tree/v0.110.1/benchmarks) and [optional browser kernels](https://github.com/muellerberndt/cadence/tree/v0.110.1/kernels). Relative links in the original README refer to that upstream tree.

## Release evidence

The source came from the [official PyPI release](https://pypi.org/project/cadence-net/0.110.1/#files). We compared its SHA-256 against [PyPI's version-specific metadata](https://pypi.org/pypi/cadence-net/0.110.1/json) before copying any files. All 49 runtime files matched the installed 0.110.1 distribution. A clean isolated wheel build from the vendored source also matched the published wheel's entire byte digest.

| PyPI file | Bytes | SHA-256 |
| --- | ---: | --- |
| [cadence_net-0.110.1.tar.gz](https://files.pythonhosted.org/packages/7d/d4/5bb92388b89b28d61d7c3e0779b88abd87cb7e7d5e5ea5939f3adc541632/cadence_net-0.110.1.tar.gz) | 30,412,374 | `131b0d90b8be4b342822310e58c36592197d0dd04f0e1956de1029d32394440a` |
| [cadence_net-0.110.1-py3-none-any.whl](https://files.pythonhosted.org/packages/9c/09/6918411a8cb077eff7495f4536633f604e49d4c96df96/cadence_net-0.110.1-py3-none-any.whl) | 774,550 | `347aef230229331f983501643e4d58832d351a643cde32f63ff9b338d5c15269` |

## Verify offline

Run from the repository root with Python 3.11 or later. The first command checks the entire source tree against the pinned manifest, including missing or extra files and symlinks. The second also checks a locally installed wheel. Neither command downloads or imports Cadence.

```sh
python -B vendor/verify.py
python -B vendor/verify.py --installed
```

For independent verification, supply local copies of the release archives using `--sdist` and `--wheel`. These checks compare the archive digests with the published values above and read their members without extracting them. The wheel check is strict, so a different build environment may fail the archive comparison even if its package files match.

```sh
python -B vendor/verify.py --sdist cadence_net-0.110.1.tar.gz --wheel cadence_net-0.110.1-py3-none-any.whl
```

## Use the local library

With NumPy installed, a macOS or Linux shell can run directly from source. The `-B` flag keeps Python bytecode out of the verified tree.

```sh
PYTHONPATH=vendor/cadence-net/src python -B -c "import cadence; print(cadence.__version__)"
```

Alternatively, in a fresh environment use `python -m pip install ./vendor/cadence-net`. Building requires Hatchling 1.27 or later and the runtime requires NumPy 1.26 or later. Pip may download missing dependencies. The [experiment requirements](../requirements.txt) identify the specific versions used for the recorded results.
