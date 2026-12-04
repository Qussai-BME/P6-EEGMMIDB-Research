# v1.0.1
- Add `.github/workflows/ci.yml` and `tests/` (compile check, config-identity check, audit-script usage checks, pairing-rule test).
- Add compatibility copy `p6/c_mi_r04_primary/configs/p6_mi_r04_mysim.yaml` (byte-identical to the C2 config) so `run_preflight.py` and `run_optional_c2_arms.py` import from a clean checkout; frozen scripts are untouched.
- README: labelled DOI badges, Quickstart, verification status, corrected D4/D5 statement, removed non-existent files from the tree, protocol-specified wording, updated citation section.
- `CITATION.cff`: DOI, version, release date, repository link and related datasets.
- `P6_PROTOCOL_DEVIATIONS.md`: environment-record and compatibility-path notes. `THIRD_PARTY_NOTICES.md`, `LICENSE-DATA-CC-BY-4.0.md`: corrected.
- Add informational English translation of the Arabic execution note (`protocol/FASTTRACK_EXECUTION_AMENDMENT_v1.0.4_EN.md`); the sealed original is unchanged.
