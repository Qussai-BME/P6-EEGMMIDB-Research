# Compatibility path (not a C1 result)
`p6/c2_episode/scripts/c2_runner.py` (byte-identical to the frozen script) loads its controller configuration from `p6/c_mi_r04_primary/configs/p6_mi_r04_mysim.yaml`.
The file here is a **byte-identical copy** of `p6/c2_episode/config/p6_c2_mysim.yaml` (SHA-256 `4f2ad2493d35b2bd8e8d1554fb6660be0f1f69cdd0e4abae8034484316907f36`), so that `run_preflight.py` and `run_optional_c2_arms.py` can be imported from a clean checkout without editing frozen scripts. It contains no historical C1 data.
