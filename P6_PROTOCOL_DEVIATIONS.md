# P6 protocol deviations and release boundaries

This note documents execution differences from the original C2 protocol. It does not alter the reported results.

1. **WP0 historical fixture regression was not executed in the final fast-track campaign.** The historical C1 fixture inputs required for the planned bit-identity check were unavailable in the reduced handoff. The fast-track amendment reordered execution (WP5 first, then Arm E and Arm S). No bit-identical compatibility with the earlier implementation is claimed.
2. **R0 legacy-trace replay was not executed.** Zero of the 60 required historical C1 trace files were available. No R0 rows or outcomes are reported or imputed. The historical C1 traces are not included in this repository.
3. **Audit scope differs by arm.** Arm E received a per-episode provenance audit (27,000/27,000). WP5/R1 were validated separately. Arm S received grid/count integrity validation; it remains exploratory. P3 floor sensitivity and q-equivalent mapping are post hoc and exploratory.
4. **Reproduction scope is limited.** The original pairing/mapping logic is part of `run_wp5.py`. The separate `pairing_reconstruction.py` supplied under `p6/c2_episode/audit/` is an independent verification utility, not the original pipeline. A clean-room end-to-end re-execution from raw EEGMMIDB recordings has not been performed; identity with the historical `p6_mi_core.py` preprocessing reference is not claimed.
5. **R1 is synthetic sample-and-hold replay.** Each epoch-level prediction is repeated across ten 100-ms windows. This is not continuous or online EEG decoding.
6. **D5 is within-subject.** It is a reference configuration and is not directly comparable to cross-subject D1-D4.

See `protocol/FASTTRACK_EXECUTION_AMENDMENT.md`, the original `p6/c2_episode/PROTOCOL_C2.md`, and Supplementary Appendix sections S7-S8 for the detailed provenance and qualifications.
7. **Environment record.** `protocol/ENVIRONMENT_WP5_RECORDED.json` includes a `c1_reexecution` block from an early environment snapshot (no timestamp; PyRiemann 0.12 instead of the 0.10 used for the campaign; inputs not archived). It is not a WP0 execution within the final sequence and is not used for any claim.
8. **Compatibility path.** `p6/c2_episode/scripts/c2_runner.py` is byte-identical to the frozen script and loads its configuration from `p6/c_mi_r04_primary/configs/p6_mi_r04_mysim.yaml`. This repository provides that path as a byte-identical copy of `p6/c2_episode/config/p6_c2_mysim.yaml` so the scripts can be imported from a clean checkout; it contains no historical C1 data.
