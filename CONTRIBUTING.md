# Contributing

Use the README module map to locate the responsible component. Keep a change scoped to one behavior and add a regression case for a real bug.

After reviewing source changes, run `python3 scripts/update_checksums.py` and `python scripts/test.py --with-native`. Native source or configuration changes also require the target Jetson build/tests before deployment. A checksum update is not a test result, and a native success marker must be produced by the build gate.

Update the relevant module documentation when changing an interface. Regenerate documentation with `python3 scripts/build_reference.py` and `python3 scripts/build_guide.py`.

Keep private identity galleries, sessions, credentials and generated run artifacts out of commits. KB facts need a source, review date and appropriate contact metadata. Distinguish offline/mocked checks from hardware validation.
