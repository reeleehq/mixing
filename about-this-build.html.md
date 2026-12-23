# About this build

This documentation was built on **2026-12-23 20:53 UTC** from commit c75af41 on branch main, for **mixing 0.0.150** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.150) is behind the latest release on PyPI (0.0.151): `pip install mixing` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | c75af41e723059afacb1670f1e56d4cd8a319385 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/reeleehq/mixing       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | reeleehq/mixing                                                               |
| Run          | 51433336744                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | c75af41e723059afacb1670f1e56d4cd8a319385 (in the history of the built commit) |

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

Latest release: 0.0.151, newer than the documented version (0.0.150).

## Reproduce

```bash
git clone https://github.com/reeleehq/mixing && cd mixing
git checkout c75af41e723059afacb1670f1e56d4cd8a319385
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
