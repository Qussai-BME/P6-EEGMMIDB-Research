# Recorded P6 software environment

The recorded WP5/C2 environment is Python 3.12.3 on Linux x86_64. The pinned environment file in this repository is `requirements-wp5-sim.txt`; development dependencies are in `requirements-dev.txt`.

Key recorded versions:

- NumPy 1.26.4
- SciPy 1.17.1
- pandas 2.3.3
- scikit-learn 1.9.1
- MNE-Python 1.12.1
- PyRiemann 0.10 (selected compatibility runtime)
- statsmodels 0.15.0
- MuJoCo 3.15.0
- MyoSim 0.1.5, commit `67ee74e3230b068b5db760efa15da3669e315eb3`

## PyRiemann provenance note

The initial recorded environment snapshot separately lists PyRiemann 0.12. The runtime compatibility record documents selection of PyRiemann 0.10 with NumPy 1.26.4 because the OAS covariance path in 0.12 used `ndarray.mT`, which is unavailable in that NumPy runtime. The pinned requirements and compatibility record specify 0.10. This discrepancy is retained transparently; consult `protocol/ENVIRONMENT_WP5_RECORDED.json` and `protocol/WP5_RUNTIME_COMPATIBILITY_RECORDED.json`.

## External inputs

The EEGMMIDB v1.0.0 raw recordings are obtained separately from PhysioNet (DOI: `10.13026/C28G6P`) and are not included here. The simulation scripts require a local MyoSim checkout at the exact commit above.

The recorded environment is provenance information, not a guarantee that every script or the complete end-to-end campaign has been independently reproduced in a clean environment.
