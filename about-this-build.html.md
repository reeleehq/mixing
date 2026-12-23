# About this build

This documentation was built on **2026-12-23 20:19 UTC** from commit 8dd35c6 on branch main, for **mixing 0.0.149** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.149) is behind the latest release on PyPI (0.0.150): `pip install mixing` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 8dd35c695c52c0c5248e94735fcdf8e8d531bbb5 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/reeleehq/mixing       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | reeleehq/mixing                                                               |
| Run          | 51426902414                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 8dd35c695c52c0c5248e94735fcdf8e8d531bbb5 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #8d325a                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.150, newer than the documented version (0.0.149).

## Reproduce

```bash
git clone https://github.com/reeleehq/mixing && cd mixing
git checkout 8dd35c695c52c0c5248e94735fcdf8e8d531bbb5
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
