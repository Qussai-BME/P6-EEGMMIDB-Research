"""Lightweight checks that do not need EEG data, MyoSim or MuJoCo."""
import hashlib, pathlib, py_compile, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_CFG = "4f2ad2493d35b2bd8e8d1554fb6660be0f1f69cdd0e4abae8034484316907f36"

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def test_all_python_files_compile():
    files = [p for p in ROOT.rglob("*.py") if ".git" not in p.parts]
    assert files
    for p in files: py_compile.compile(str(p), doraise=True)

def test_c2_config_and_compat_copy_are_byte_identical():
    a = ROOT / "p6/c2_episode/config/p6_c2_mysim.yaml"
    b = ROOT / "p6/c_mi_r04_primary/configs/p6_mi_r04_mysim.yaml"
    assert sha(a) == EXPECTED_CFG and sha(b) == EXPECTED_CFG

def test_audit_scripts_have_usage_docstrings():
    for name in ("audit_recompute", "pairing_reconstruction", "p3_floor_sensitivity", "ba_cluster_bootstrap"):
        text = (ROOT / f"p6/c2_episode/audit/{name}.py").read_text(encoding="utf8")
        assert "Usage" in text, name

def test_pairing_rule_on_synthetic_manifest(tmp_path):
    # k-th T1 paired with k-th T2 ordered by run then cue onset (rule recorded in run_wp5.py)
    import pandas as pd
    m = pd.DataFrame({"subject": ["S001"] * 6, "run": ["R04", "R04", "R08", "R08", "R12", "R12"],
                      "label": ["T1", "T2", "T2", "T1", "T1", "T2"], "cue_onset_s": [1, 2, 1, 2, 1, 2]})
    m["run_n"] = m.run.str[1:].astype(int)
    t1 = m[m.label == "T1"].sort_values(["run_n", "cue_onset_s"]); t2 = m[m.label == "T2"].sort_values(["run_n", "cue_onset_s"])
    assert min(len(t1), len(t2)) == 3 and list(t1.run) == ["R04", "R08", "R12"] and list(t2.run) == ["R04", "R08", "R12"]
