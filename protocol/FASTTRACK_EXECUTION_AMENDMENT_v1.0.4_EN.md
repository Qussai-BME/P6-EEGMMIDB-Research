# English translation of the Arabic note in FASTTRACK_EXECUTION_AMENDMENT.md (informational; the sealed original is unchanged)
**Execution note v1.0.4 — 25 November 2026 (does not change the scientific protocol).** This paragraph records execution- and analysis-integrity fixes only; it does not modify the original protocol, thresholds, design or decision criteria.
- The determinism gate re-executes MyoSim in independent runs and compares result + event log, instead of comparing the input list with itself.
- The V4 gate checks the 0.1 s cadence, the 7.0 s episode duration, stale/task-timeout limits, and the actual transition reasons `approach_reached`, `decoded_grasp_command`, `transport_reached` and `object_released_in_target` within ±0.2 s.
- On `invalid_state_detected` one retry is allowed; metrics use the final attempt, and both attempts are stored in a separate audit log with `attempt_index`.
- Arm E is the primary (confirmatory) arm of C2 (54×500); Arm S is an exploratory sensitivity analysis (128×200). A partial Arm S allows no full summaries or sensitivity conclusions.
- C2 relies on WP5_ANALYSIS for the H-R1 decision and does not refit the GEE. If the WP5 gate is not met, H-R1 remains untested.
- The confidence/confirmation thresholds and the files `PROTOCOL_C2.md`, `c2_design.yaml`, `p6_c2_mysim.yaml` and the original C2 protocol are unchanged.
