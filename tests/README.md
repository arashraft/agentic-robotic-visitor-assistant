# Tests

`test_packaging_tools.py` checks source/asset preservation, resumable setup, hash failures and wheel selection. `test_runtime_contracts.py` checks the shared physical flow, roster CLI, atomic session availability, settings and explicit subprocess transport.

Run the repository tests with `python -m unittest discover -s tests`. Run all offline suites with `python scripts/test.py --with-native` after installing `requirements/review.txt`; the native host checks also need Bash and g++.

`check_guide.cjs` checks the generated project documentation using jsdom 26. It covers page/anchor navigation, architecture component links, full-source fidelity, search/filtering, definition jumps, keyboard/menu behavior, copy handlers and the demonstration-video slot. It does not test rendering or real media playback. With jsdom available to Node.js, run `node tests/check_guide.cjs`.

For Jetson build and inference checks, see [installation](../docs/installation.md). For stationary, perception and moving-robot checks, see [usage](../docs/usage.md).
