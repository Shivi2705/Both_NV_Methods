"""
test_pipeline.py

Sanity tests for the v4 pipeline: metadata, sensing chain (no ground-truth
sign oracle), short EKF / PF runs, and the /metrics summary.
Run:  python -m pytest tests/ -v     (from backend/)
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from main import (RunEKFRequest, RunPFRequest, SimulateODMRRequest,  # noqa: E402
                  run_ekf, run_pf, simulate_odmr, get_metrics)
from sensing.field_solver import bias_corrected_projection  # noqa: E402
from sensing.odmr_simulator import zeeman_forward  # noqa: E402

N_SHORT = 1500  # 150 s: long enough for the Eq. 9-10 fix (>= 90 s window)


def test_metadata_loads():
    assert config.N_STEPS == 36001
    assert config.NV_AXES.shape == (4, 3)
    assert config.DT > 0
    assert os.path.exists(config.MAP_FILTER_VECTOR_PATH)
    assert os.path.exists(config.ODMR_MEAS_PATH)


def test_sign_resolved_from_bias_field_only():
    # negative bias projection: the physical f_plus sits BELOW f_minus
    B0 = -17.3
    b_sig = 0.42  # G
    f_minus, f_plus = zeeman_forward(B0 + b_sig)
    lo, hi = min(f_minus, f_plus), max(f_minus, f_plus)
    assert abs(bias_corrected_projection(lo, hi, B0) - b_sig) < 1e-9


def test_hamiltonian_axial_limit():
    from sensing.hamiltonian import line_frequencies
    n = config.NV_AXES[0]
    f = line_frequencies((5.0 * n)[None], config.NV_AXES[:1], 2870.0, 1.0, 2.8024)[0, 0]
    expect = np.sqrt((2.8024 * 5.0) ** 2 + 1.0)
    assert abs(f[0] - (2870.0 - expect)) < 1e-6 and abs(f[1] - (2870.0 + expect)) < 1e-6


def test_method1_recovers_field_exactly():
    from sensing.hamiltonian import line_frequencies, method1_invert
    B0 = config.BIAS_FIELD_BODY_G
    b = np.array([[0.2, -0.07, 0.45], [0.18, 0.03, 0.47]])
    fl = line_frequencies(B0[None] + b, config.NV_AXES, 2871.08, 1.0, 2.8024)
    r = method1_invert(fl[..., 0], fl[..., 1], np.full((2, 4), 0.004), config.NV_AXES, B0, 1.0, 2.8024, 2870.5)
    assert np.abs(r["b_G"] - b).max() < 1e-8
    assert np.abs(r["D"] - 2871.08).max() < 1e-6


def test_method2_has_transverse_bias():
    from sensing.pipeline import front_end
    from sensing.hamiltonian import line_frequencies
    B0 = config.BIAS_FIELD_BODY_G
    b = np.array([[0.2, -0.07, 0.45]])
    fl = line_frequencies(B0[None] + b, config.NV_AXES, 2871.08, 1.0, 2.8024)
    z, *_ = front_end("m2", fl[..., 0], fl[..., 1], np.full((1, 4), 0.004), config.NV_AXES, B0, 1.0, 2871.08)
    assert np.linalg.norm(z[0] - b[0] * 1e5) > 300.0   # several hundred nT: the reason Method 1 exists


def test_simulate_odmr_precision():
    out = simulate_odmr(SimulateODMRRequest(n_steps=N_SHORT))
    s = out["summary"]
    assert s["fit_success_rate"] == 1.0
    assert max(s["B_body_rmse_nT_per_comp"]) < 200.0


def test_ekf_short_run():
    result = run_ekf(RunEKFRequest(n_steps=N_SHORT))
    m = result["metrics"]
    assert np.isfinite(m["rmse_position_m"])
    data = np.load(result["output_path"])
    assert data["est_xy"].shape == (N_SHORT, 2)
    assert np.all(np.isfinite(data["est_xy"]))
    assert m["rmse_position_m"] < 100.0


def test_ekf_method2_with_offset_estimation():
    result = run_ekf(RunEKFRequest(n_steps=N_SHORT, method="m2", estimate_sensor_offset=True))
    assert result["metrics"]["rmse_position_m"] < 100.0


def test_pf_short_run():
    result = run_pf(RunPFRequest(axis_count=3, n_particles=300, n_steps=N_SHORT))
    m = result["metrics"]
    assert np.isfinite(m["rmse_position_m"])
    data = np.load(result["output_path"])
    assert data["est_xy"].shape == (N_SHORT, 2)
    assert np.all(np.isfinite(data["est_xy"]))
    assert np.all(data["N_eff"] > 0)
    assert m["rmse_position_m"] < 100.0


def test_metrics_endpoint():
    summary = get_metrics()
    assert "ekf" in summary and "particle_filter" in summary


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("All tests passed.")
