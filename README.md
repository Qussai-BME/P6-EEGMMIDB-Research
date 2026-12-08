# P6 — EEGMMIDB Decoder Accuracy, Confidence Gating, and Simulated Control Utility

**Research software and protocol repository**

**Software (all versions):** [![DOI](https://zenodo.org/badge/github/1481121959.svg)](https://doi.org/10.5281/zenodo.24759804) · **v1.0.0:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24759805.svg)](https://doi.org/10.5281/zenodo.24759805)

**Derived data and provenance:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24761201.svg)](https://doi.org/10.5281/zenodo.24761201)

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/qussai-bme/p6-eegmmidb-research?utm_source=readme&utm_medium=badge)

[![Architecture diagram of qussai-bme/p6-eegmmidb-research](https://gitdiagram.com/qussai-bme/p6-eegmmidb-research/diagram.png)](https://gitdiagram.com/qussai-bme/p6-eegmmidb-research?utm_source=readme&utm_medium=picture)

**Manuscript:** *Decoder Accuracy Alone Does Not Determine Control Utility: A Full-Cohort EEG Replay and Emulator Study of Confidence Gating in a Simulated Pick-and-Place Controller*

**Author:** Qussai Adlbi
**Institution:** Al-Andalus University for Medical Sciences, Syria
**ORCID:** [0009-0000-7667-1992](https://orcid.org/0009-0000-7667-1992)

---
## Part of the Human Motor Intelligence (HMI) Research Programme

This research repository is part of the **Human Motor Intelligence (HMI)** programme, a coordinated research initiative focused on **Cross-Subject Biosignal Decoding, Generalization, and Reliable Intent-to-Action Systems**.

HMI brings together six independent research studies (P1–P6), organized into three complementary research tracks:

| Research Track | Focus | Studies |
|---|---|---|
| **Track I — sEMG-Based Motor Decoding** | Surface electromyography (sEMG), motor representation, and cross-subject decoding | P1–P3 |
| **Track II — EEG and Multimodal Biosignal Decoding** | EEG-based decoding, multimodal biosignal analysis, and generalization across subjects | P4–P5 |
| **Track III — Reliable Intent-to-Action Systems** | Reliability-oriented approaches connecting decoded intent with dependable action-level systems | P6 |

### Programme Resources

- **Programme Repository:** [Human Motor Intelligence — HMI](https://github.com/Qussai-BME/Human-Motor-Intelligence-Programme-)
- **Programme DOI:** [10.5281/zenodo.24850757](https://doi.org/10.5281/zenodo.24850757)
- **Programme Scope:** Cross-subject biosignal decoding, generalization, research reproducibility, and reliable intent-to-action systems.

### Research Structure and Independence

HMI provides a unified programme-level structure for research organization, study indexing, evidence governance, and cross-study scientific context. However, **P1–P6 remain independent research studies**, each retaining its own repository, methodology, datasets and data provenance, experimental protocols, implementation, results, publications, and study-specific persistent identifiers.

Programme membership does not imply shared datasets, merged implementations, identical experimental protocols, or interchangeable results. Each study's scientific claims and reproducibility boundaries are defined by its own documented evidence.

For the programme-wide research structure, study registry, and documentation, visit the [official HMI repository](https://github.com/Qussai-BME/Human-Motor-Intelligence-Programme-).


## 1. Overview

P6 investigates whether EEG decoder classification accuracy alone is sufficient to predict downstream control utility, or whether confidence calibration, temporal persistence, and controller-level gating materially affect task outcomes.

The study combines:

- Cross-subject EEG decoding using the PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB).
- Controlled emulator experiments with predefined accuracy and confidence regimes.
- Replay of EEG-derived decoder predictions through a simulated pick-and-place controller.
- Exploratory sensitivity analyses of controller confidence and confirmation settings.

The controller experiments use MyoSim, a deterministic simulation environment. The work is an offline, simulation-based investigation of controller-level behavior. It is **not** a demonstration of online BCI, real-time EEG control, clinical performance, or control of a physical surgical robot.

## 2. Main research question

Does decoder accuracy, considered in isolation, adequately characterize the utility and safety of decoder-driven simulated control?

P6 examines this question through several complementary evidence sources:

| Component | Purpose | Evidence role |
|---|---|---|
| WP5 EEG decoding | Evaluate decoder quality across participants | Real EEG-derived classification evidence |
| Arm E | Controlled emulator accuracy, confidence, and persistence experiments | Primary controlled emulator evidence |
| Arm R1 | Replay paired EEG-derived decoder predictions | Real-decoder-derived synthetic replay evidence |
| Arm S | Assess sensitivity to controller gate settings | Exploratory |
| X0 | Sparse-format preflight regression control | Preflight control |

## 3. Dataset

The study uses the public **PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB), version 1.0.0**.

- Dataset page: https://physionet.org/content/eegmmidb/1.0.0/
- Dataset DOI: [10.13026/C28G6P](https://doi.org/10.13026/C28G6P)
- Runs used: `R04`, `R08`, and `R12`
- Expected sampling rate: 160 Hz
- Expected EEG channels: 64
- Motor imagery annotations: `T1` and `T2`

The analysis considered 109 participants, with 105 retained after the predefined data-quality exclusions. The reported EEG analysis contains 4,725 epochs.

**The raw EEG dataset is not included in this repository.** Users must obtain the dataset from PhysioNet and provide its local directory when running the relevant scripts.

The recorded data-integrity procedure checked the 327 requested EDF files against the official PhysioNet S3 mirror using `Content-Length`; SHA-256 values were recorded in the study's dataset manifest. That full dataset manifest and the raw EDF files are not part of this source repository.

## 4. Repository structure

```text
.
├── p6/
│   └── c2_episode/
│       ├── PROTOCOL_C2.md
│       ├── c2_design.yaml
│       ├── config/
│       │   └── p6_c2_mysim.yaml
│       └── scripts/
│           ├── analyze_c2.py
│           ├── c2_analytic_hold.py
│           ├── c2_emulator_pilot.py
│           ├── c2_runner.py
│           ├── p6_execution_utils.py
│           ├── run_optional_c2_arms.py
│           ├── run_preflight.py
│           ├── run_wp5.py
│           └── validate_c2_outputs.py
├── protocol/
│   ├── C2_FREEZE_MANIFEST_HISTORICAL.json
│   ├── ENVIRONMENT_WP5_RECORDED.json
│   ├── FASTTRACK_EXECUTION_AMENDMENT.md
│   ├── ORIGINAL_RUN_WP5_REFERENCE.py
│   ├── WP5_CODE_DELTA.diff
│   ├── WP5_FROZEN_CONFIG.json
│   └── WP5_RUNTIME_COMPATIBILITY_RECORDED.json
├── scripts/
│   ├── analyze_wp5.py
│   ├── audit_dataset.py
│   ├── p6_integrity.py
│   ├── run_pilot.ps1
│   ├── run_pilot.sh
│   ├── seal_run.py
│   └── validate_wp5_outputs.py
├── requirements-dev.txt
└── requirements-wp5-sim.txt
```

### Main code areas

- `p6/c2_episode/scripts/`: C2 episode generation, emulator execution, EEG decoder execution, analysis, and output validation.
- `p6/c2_episode/config/`: MyoSim controller configuration used by the episode-level protocol.
- `protocol/`: recorded environment information, frozen configuration, historical references, and documented execution amendments.
- `scripts/`: WP5 analysis, dataset audit, integrity checks, run sealing, and output validation.

The repository intentionally does not contain raw EEG recordings or the full execution archive.

## 5. Experimental design and reported evidence

### WP5 — EEG decoder evaluation

Five decoder configurations are represented:

- **D1:** Relative band-power features with logistic regression.
- **D2:** Two-band power features with logistic regression.
- **D3:** Common Spatial Patterns (CSP) with shrinkage Linear Discriminant Analysis.
- **D4:** OAS covariance estimation, Riemannian tangent-space features, and logistic regression.
- **D5:** Within-subject CSP + shrinkage LDA reference.

D1–D4 use subject-grouped cross-validation. D5 is a within-subject reference and must not be interpreted as directly comparable to the cross-subject D1–D4 results.

The best reported cross-subject balanced accuracy was **0.597 for D3**.

### Arm E — Controlled emulator experiments

Arm E evaluates the relationship between decoder accuracy, confidence regime, temporal persistence, and simulated task outcomes under controlled emulator conditions.

The reported Arm E episode count is **27,000**.

This arm provides controlled evidence about the behavior of the specified controller under the emulator's assumptions. It does not establish that real EEG decoders have the same error or confidence distributions.

### Arm R1 — EEG-derived paired replay

R1 replays paired predictions derived from EEG decoder outputs through the simulated controller.

The reported R1 episode count is **19,750**.

R1 uses a synthetic paired sample-and-hold interface: one EEG-epoch prediction is repeated over ten 100-ms windows. It is **not continuous EEG decoding**, and it should not be described as online or real-time operation.

The protocol defines a manipulation-check gate (V1) that determines whether confirmatory interpretation of R1 is licensed. Interpret R1 inferential results in accordance with that gate and the manuscript's stated qualifications.

### Arm S — Controller sensitivity

Arm S investigates sensitivity to selected confidence thresholds and confirmation-window settings.

The reported Arm S episode count is **25,600**. This arm is exploratory and should not be presented as evidence that the controller settings are optimal.

### X0 — Sparse-format preflight control

X0 contains **100 preflight episodes**. It is a regression-control component, not part of the main 72,350-episode total.

### Reported control outcomes

The reported results illustrate why task completion alone is not a sufficient measure of control utility:

- Among the cross-subject decoders D1–D4, D4 raw had the highest task-completion rate (66.48%; the within-subject D5 raw reference reached 66.53% and is not part of the D1–D4 comparison).
- D4's reported false-grasp rate was **43.94%**.
- D4's reported cue-correct success rate was **22.54%**.

These outcomes distinguish nominal completion from completion under the protocol's cue-correct success definition.

### Episode accounting

| Component | Reported episodes | Role |
|---|---:|---|
| Arm E | 27,000 | Primary controlled emulator evidence |
| Arm R1 | 19,750 | EEG-derived synthetic paired replay |
| Arm S | 25,600 | Exploratory sensitivity |
| X0 | 100 | Preflight regression control |
| **Total analytical episodes** | **72,350** | **Excludes X0** |

R0 was not executed because the required historical C1 traces were unavailable in the handoff.

## 6. Protocol and execution deviations

The repository preserves both the original C2 protocol and the documented fast-track execution amendment.

The amendment changes execution orchestration, not the protocol-specified decoder definitions or the C2 controller configuration. It specifies that WP5 runs first, followed by Arm E and exploratory Arm S.

Important deviations and limitations:

1. **WP0 was not executed in the final fast-track sequence.** The historical C1 fixture inputs required for the planned bit-identity check were unavailable in the handoff. `protocol/ENVIRONMENT_WP5_RECORDED.json` contains a `c1_reexecution` block from an early environment snapshot (no timestamp, different package versions, inputs not archived). It is not a WP0 execution within the final sequence and is not used for any claim.
2. **R0 was not executed.** Historical C1 traces required for R0 were unavailable. No R0 results are claimed.
3. **R1 is sample-and-hold replay.** Each epoch-level prediction is repeated across ten 100-ms windows. It is not continuous or online EEG decoding.
4. **Arm S is exploratory.** Sensitivity findings do not establish optimal controller settings.
5. **D5 is within-subject.** It is a reference configuration, not a member of the cross-subject D1–D4 comparison.
6. **No full clean end-to-end rerun from raw EDF files was performed for the released package.** The repository should therefore not be interpreted as a complete independent reproduction of every reported experiment.

The detailed execution amendment is documented in [`protocol/FASTTRACK_EXECUTION_AMENDMENT.md`](protocol/FASTTRACK_EXECUTION_AMENDMENT.md). The original design is retained in [`p6/c2_episode/PROTOCOL_C2.md`](p6/c2_episode/PROTOCOL_C2.md) and [`p6/c2_episode/c2_design.yaml`](p6/c2_episode/c2_design.yaml).

## 7. Recorded software environment

The recorded WP5 environment specifies:

- Python 3.12.3
- Linux x86_64
- MyoSim version 0.1.5
- MyoSim commit `67ee74e3230b068b5db760efa15da3669e315eb3`

The runtime compatibility record and `requirements-wp5-sim.txt` select **PyRiemann 0.10** with NumPy 1.26.4. The recorded environment snapshot separately lists PyRiemann 0.12. This discrepancy is retained transparently rather than silently reconciled; consult both environment records when interpreting software provenance.

The pinned dependency file is:

```text
requirements-wp5-sim.txt
```

For development dependencies:

```text
requirements-dev.txt
```

## 8. Setup

Use Python 3.12.3 for the recorded environment.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Install the recorded simulation dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-wp5-sim.txt
```

For development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

### External MyoSim dependency

The simulation scripts require a local MyoSim checkout. The recorded version is:

- Repository: https://github.com/Qussai-BME/MyoSim
- Version: `0.1.5`
- Commit: `67ee74e3230b068b5db760efa15da3669e315eb3`

Use the recorded commit when attempting to reconstruct the documented environment. Do not substitute a different MyoSim revision without recording that change.

### Dataset path

Obtain EEGMMIDB v1.0.0 from PhysioNet and set `EEGMMIDB_DIR` to the local dataset directory.

The scripts also use `MYOSIM_DIR` to locate the local MyoSim checkout.

Example PowerShell configuration:

```powershell
$env:EEGMMIDB_DIR = "D:\path\to\eegmmidb-1.0.0\files"
$env:MYOSIM_DIR = "D:\path\to\MyoSim"
```

These are examples only; replace the paths with the actual local locations.

## 9. Running and inspecting the software

The repository includes separate scripts for dataset auditing, decoder execution, emulator execution, analysis, and output validation.

Before attempting an execution, inspect the available command-line arguments:

```powershell
python scripts/audit_dataset.py --help
python p6/c2_episode/scripts/run_wp5.py --help
python p6/c2_episode/scripts/run_preflight.py --help
python p6/c2_episode/scripts/run_optional_c2_arms.py --help
```

The `--help` output is the authoritative source for the arguments accepted by each script. Use the frozen configuration and the execution amendment when determining the intended protocol.

Do not assume that running an individual script reproduces the complete study. A complete reproduction requires the external dataset, the pinned MyoSim source, compatible dependencies, the required run inputs, and the appropriate execution outputs.

## 10. Reproducibility and evidence scope

### Quickstart: verify the headline statistics

```bash
# 1. Download and unzip the derived-data record (doi:10.5281/zenodo.24761201), then:
unzip 01_P6_SCIENTIFIC_EVIDENCE_v1.1.zip -d evidence
pip install numpy pandas scipy statsmodels
python p6/c2_episode/audit/audit_recompute.py evidence/results       # H-E4, R1 table, H-R1 GEE, pooled floor
python p6/c2_episode/audit/pairing_reconstruction.py evidence        # rebuilds all R1 episode pairs from the epoch manifest
python p6/c2_episode/audit/p3_floor_sensitivity.py evidence/results out_p3.csv
python p6/c2_episode/audit/ba_cluster_bootstrap.py evidence/results out_ba.csv
```

### Verification status

- Smoke-profile preflight re-executed from this repository in a fresh environment built from `requirements-wp5-sim.txt` and MyoSim commit `67ee74e3230b068b5db760efa15da3669e315eb3`: all controller gates passed (oracle ceiling, timing, calibrated-chance floor, truth table, determinism, X0, emulator-interior checks).
- Continuous-integration checks (`.github/workflows/ci.yml`) compile all Python files and run lightweight tests that need no EEG data.
- The full preflight, the decoder run on raw EEGMMIDB recordings and the full campaign have **not** been re-executed independently.


This repository is a source-and-protocol release. It provides code, configuration, protocol documentation, selected environment records, and audit utilities.

It does **not** provide:

- Raw EEG recordings.
- The full 236,988-file execution archive.
- Every historical C1 input or trace.
- A complete clean end-to-end rerun from raw EEG to all reported controller outcomes.
- Evidence that all scripts and all execution paths have been independently validated in a fresh environment.

Some derived statistical and audit outputs were separately checked against archived outputs during manuscript review. Such checks should not be confused with a full end-to-end reproduction.

For this reason, claims about reproducibility should be scoped to the specific scripts, outputs, and evidence artifacts actually available.

## 11. Interpretation and limitations

The findings are specific to the dataset, decoder definitions, replay interface, and simulated controller configuration used in P6.

In particular:

- EEGMMIDB is a healthy-participant motor-imagery dataset with two relevant classes in this analysis.
- The replay interface is synchronous and uses scheduled REST windows.
- Sample-and-hold replay converts epoch-level predictions into sustained command windows.
- MyoSim provides a deterministic simulated environment, not a physical robot or clinical setting.
- Emulator confidence distributions are controlled assumptions and do not necessarily represent real decoder confidence behavior.
- Controller sensitivity analyses are exploratory.
- No clinical, patient-facing, surgical, or real-time control claim is made.

## 12. Citation

If you use the data, please cite the PhysioNet EEGMMIDB dataset and the BCI2000 system paper:

> Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P
>
> Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.

For MyoSim, cite the exact software release and commit used in your analysis (v0.1.5, commit `67ee74e3230b068b5db760efa15da3669e315eb3`).

For this research software and its derived data, cite:

- Software: Adlbi, Q. *P6 — EEGMMIDB Decoder Accuracy, Confidence Gating, and Simulated Control Utility* (Zenodo). https://doi.org/10.5281/zenodo.24759805 (v1.0.0; all versions: https://doi.org/10.5281/zenodo.24759804)
- Derived data: Adlbi, Q. *P6 EEGMMIDB Derived Data and Reproducibility Package* (Zenodo). https://doi.org/10.5281/zenodo.24761201
- The associated manuscript, once published (see `CITATION.cff`).

## 13. Contact

For questions about the research protocol or repository, contact the repository author through the GitHub project page.

---

**Status:** Research software and protocol release.
**Scope:** Offline EEG analysis, synthetic replay, and deterministic simulated control.
**Not a clinical or real-time control system.**
