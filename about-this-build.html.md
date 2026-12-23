# About this build

This documentation was built on **2026-12-23 03:22 UTC** from commit d59109a on branch main, for **mixing 0.0.148** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.148) is behind the latest release on PyPI (0.0.149): `pip install mixing` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | d59109a2d7fda6e7a599f924c5d5eaddc974ebce |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/reeleehq/mixing       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | reeleehq/mixing                                                               |
| Run          | 51235249323                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | d59109a2d7fda6e7a599f924c5d5eaddc974ebce (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.0.149, newer than the documented version (0.0.148).

## Reproduce

```bash
git clone https://github.com/reeleehq/mixing && cd mixing
git checkout d59109a2d7fda6e7a599f924c5d5eaddc974ebce
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
