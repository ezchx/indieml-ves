# /home/ezchx/python_apps/ves/engine.py
# 1D VES Occam Inversion Engine and Synthetic Forward Modeling

import numpy as np
import pygimli as pg
from pygimli.physics.ves import VESRhoModelling


def normalize_survey_inputs(
    spacing: list[float],
    rhoa: list[float],
    array_type: str = "schlumberger",
    mn2: list[float] | None = None,
    v_mV: list[float] | None = None,
    i_mA: list[float] | None = None,
    sd_pct: list[float] | None = None,
    error_pct: float = 3.0,
    lam: float = 20.0,
    auto_lam: bool = False,
    include_envelope: bool = False,
    max_iter: int = 20,
) -> dict:
    """Validates raw survey inputs in any consistent unit system (e.g., m & Ohm-m or ft & Ohm-ft)."""
    arr_spacing = np.asarray(spacing, dtype=float)
    arr_rhoa = np.asarray(rhoa, dtype=float)

    if len(arr_spacing) < 4:
        raise ValueError("At least 4 sounding points are required for 1D inversion.")
    if len(arr_spacing) != len(arr_rhoa):
        raise ValueError("Spacing and apparent resistivity arrays must be the same length.")
    if np.any(arr_spacing <= 0) or np.any(arr_rhoa <= 0):
        raise ValueError("All spacing and apparent resistivity values must be positive.")
    if not (np.all(np.isfinite(arr_spacing)) and np.all(np.isfinite(arr_rhoa))):
        raise ValueError("Input arrays contain NaN or infinite values.")

    # Translate array geometry to AB/2 and MN/2
    array_clean = array_type.lower().strip()
    if array_clean == "wenner":
        # Input spacing is 'a'
        ab2_arr = arr_spacing * 1.5
        mn2_arr = arr_spacing * 0.5
    elif array_clean == "schlumberger":
        # Input spacing is 'AB/2'; Schlumberger requires explicit MN/2
        if mn2 is None or len(mn2) == 0:
            raise ValueError("MN/2 array ('mn2') is required for Schlumberger soundings.")
        ab2_arr = arr_spacing
        mn2_arr = np.asarray(mn2, dtype=float)
        if len(mn2_arr) != len(ab2_arr):
            raise ValueError("MN/2 length must match AB/2 length.")
        if np.any(mn2_arr <= 0) or np.any(mn2_arr >= ab2_arr):
            raise ValueError("All MN/2 values must be positive and less than AB/2.")
    else:
        raise ValueError(f"Unsupported array_type '{array_type}'. Use 'schlumberger' or 'wenner'.")

    input_warnings: list[str] = []
    out_of_order = np.where(np.diff(ab2_arr) < 0)[0]
    if len(out_of_order) > 0:
        bad_pts = ", ".join(
            f"Point {idx + 2} ({ab2_arr[idx + 1]:g})" for idx in out_of_order
        )
        input_warnings.append(
            f"Input spacings are not in ascending order ({bad_pts} less than previous spacing) — "
            f"check for out-of-order rows, typos, or merged soundings."
        )

    def _validate_optional(values: list[float] | None, name: str) -> np.ndarray | None:
        if values is None or len(values) == 0:
            return None
        arr = np.asarray(values, dtype=float)
        if len(arr) != len(ab2_arr):
            raise ValueError(f"{name} array must match spacing length.")
        return arr

    return {
        "ab2": ab2_arr,
        "mn2": mn2_arr,
        "rhoa": arr_rhoa,
        "v_mV": _validate_optional(v_mV, "v_mV"),
        "i_mA": _validate_optional(i_mA, "i_mA"),
        "sd_pct": _validate_optional(sd_pct, "sd_pct"),
        "error_pct": error_pct,
        "lam": lam,
        "auto_lam": auto_lam,
        "include_envelope": include_envelope,
        "max_iter": max_iter,
        "input_warnings": input_warnings
    }


def _run_single_occam(
    thk: np.ndarray,
    ab2: np.ndarray,
    mn2: np.ndarray,
    rhoa: np.ndarray,
    relative_error: np.ndarray,
    lam: float,
    max_iter: int,
    n_layers: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Executes a single pyGIMLi Occam solve and returns (layer_res, rhoa_calc, relrms, chi2)."""
    f = VESRhoModelling(thk=thk, ab2=ab2, mn2=mn2)
    inv = pg.Inversion(fop=f, verbose=False)
    inv.setRegularization(cType=2)
    inv.transData = pg.trans.TransLog()
    inv.transModel = pg.trans.TransLog()
    inv.maxIter = max_iter

    modeled_resistivity = inv.run(rhoa, relative_error, lam=lam)
    rhoa_calc = np.asarray(inv.response, dtype=float)
    layer_resistivity = np.asarray(modeled_resistivity, dtype=float)[:n_layers]

    return layer_resistivity, rhoa_calc, float(inv.relrms()), float(inv.chi2())


def _build_staircase(trimmed_depths: np.ndarray, trimmed_res: np.ndarray, doi_depth: float) -> tuple[list[float], list[float]]:
    """Builds step-plot coordinates from 0.0 down to doi_depth."""
    step_depths = [0.0]
    step_res = [float(trimmed_res[0])]
    for d, r in zip(trimmed_depths[:-1], trimmed_res[1:]):
        step_depths.extend([float(d), float(d)])
        step_res.extend([step_res[-1], float(r)])
    step_depths.append(round(doi_depth, 3))
    step_res.append(step_res[-1])
    return np.round(step_depths, 3).tolist(), np.round(step_res, 3).tolist()


def ves_inverter(
    ab2: np.ndarray,
    mn2: np.ndarray,
    rhoa: np.ndarray,
    v_mV: np.ndarray | None = None,
    i_mA: np.ndarray | None = None,
    sd_pct: np.ndarray | None = None,
    error_pct: float = 3.0,
    lam: float = 20.0,
    auto_lam: bool = False,
    include_envelope: bool = False,
    max_iter: int = 20,
    input_warnings: list[str] | None = None,
) -> dict:
    """Runs smooth Occam 1D VES inversion and returns unit-neutral JSON-serializable results."""
    n_pts = len(rhoa)
    default_rel_err = error_pct / 100.0
    relative_error = np.full(n_pts, default_rel_err)
    qc_flags: list[str] = list(input_warnings) if input_warnings else []

    # 1. Error Weighting (Priority 1: SD% > Priority 2: Raw voltage/current heuristics)
    if sd_pct is not None:
        valid_sd = np.where(np.isfinite(sd_pct) & (sd_pct >= 0), sd_pct / 100.0, default_rel_err)
        relative_error = np.maximum(valid_sd, 0.02)  # 2% floor prevents singular weights
    elif v_mV is not None or i_mA is not None:
        for j in range(n_pts):
            if v_mV is not None and np.isfinite(v_mV[j]) and v_mV[j] < 10.0:
                relative_error[j] = max(default_rel_err, 0.15)
            elif i_mA is not None and np.isfinite(i_mA[j]) and i_mA[j] < 300.0:
                relative_error[j] = max(default_rel_err, 0.10)

    # 2. Instrument Health QC Flags (always run whenever arrays are provided)
    for j in range(n_pts):
        if sd_pct is not None and np.isfinite(sd_pct[j]) and sd_pct[j] > 5.0:
            qc_flags.append(f"Point {j + 1} (AB/2={ab2[j]:.1f}): High SD ({sd_pct[j]:.1f}%)")
        if v_mV is not None and np.isfinite(v_mV[j]) and v_mV[j] < 10.0:
            qc_flags.append(f"Point {j + 1} (AB/2={ab2[j]:.1f}): Low signal ({v_mV[j]:.1f} mV)")
        if i_mA is not None and np.isfinite(i_mA[j]) and i_mA[j] < 300.0:
            qc_flags.append(f"Point {j + 1} (AB/2={ab2[j]:.1f}): Low current ({i_mA[j]:.1f} mA)")

    # Dynamic Depth of Investigation (DOI) based on array geometry
    doi_depth = float(np.max(ab2) * 0.4)
    mesh_max_depth = doi_depth * 1.2  # 20% buffer below DOI to prevent bottom boundary artifacts

    # Scale the shallowest layer proportionally to the smallest spacing (unit-invariant)
    min_depth = float(np.min(ab2) * 0.25)

    # Generate 30 cumulative layer depths, then take the difference for pyGIMLi thicknesses
    depths = np.geomspace(min_depth, mesh_max_depth, 30)
    thk = np.diff(np.insert(depths, 0, 0))
    n_layers = len(depths)

    if auto_lam:
        # Morozov discrepancy principle: pick the smoothest model reaching chi2 <= 1.05,
        # halting early if reducing lambda stops improving chi2 (noise floor reached).
        candidates = [500.0, 200.0, 100.0, 50.0, 20.0, 10.0, 5.0]
        candidate_runs = []
        best_run = None
        prev_chi2 = None

        for cand_lam in candidates:
            res_c, calc_c, rms_c, chi2_c = _run_single_occam(
                thk, ab2, mn2, rhoa, relative_error, cand_lam, max_iter, n_layers
            )
            run_tuple = (cand_lam, res_c, calc_c, rms_c, chi2_c)
            candidate_runs.append(run_tuple)
            if chi2_c <= 1.05:
                best_run = run_tuple
                break
            if prev_chi2 is not None and chi2_c >= prev_chi2 * 0.99:
                break
            prev_chi2 = chi2_c

        if best_run is not None:
            chosen_run = best_run
        else:
            min_chi2 = min(r[4] for r in candidate_runs)
            chosen_run = next(r for r in candidate_runs if r[4] <= min_chi2 * 1.10)

        lam_used, layer_resistivity, rhoa_calc, relrms_val, chi2_val = chosen_run
    else:
        lam_used = float(lam)
        layer_resistivity, rhoa_calc, relrms_val, chi2_val = _run_single_occam(
            thk, ab2, mn2, rhoa, relative_error, lam_used, max_iter, n_layers
        )

    # Trim depth profile at DOI for clean frontend rendering
    doi_mask = depths <= doi_depth
    if not np.any(doi_mask):
        doi_mask[0] = True

    trimmed_depths = depths[doi_mask]
    trimmed_res = layer_resistivity[doi_mask]
    step_depths, step_res = _build_staircase(trimmed_depths, trimmed_res, doi_depth)

    # Optional equivalence bounds via regularization bracketing (0.3x and 3.0x lam_used)
    res_min_list = None
    res_max_list = None
    step_res_min_list = None
    step_res_max_list = None

    if include_envelope:
        lam_low = max(2.0, round(lam_used * 0.3, 4))
        lam_high = min(1000.0, round(lam_used * 3.0, 4))

        res_low, _, _, _ = _run_single_occam(
            thk, ab2, mn2, rhoa, relative_error, lam_low, max_iter, n_layers
        )
        res_high, _, _, _ = _run_single_occam(
            thk, ab2, mn2, rhoa, relative_error, lam_high, max_iter, n_layers
        )

        trimmed_low = res_low[doi_mask]
        trimmed_high = res_high[doi_mask]

        env_min = np.minimum(trimmed_res, np.minimum(trimmed_low, trimmed_high))
        env_max = np.maximum(trimmed_res, np.maximum(trimmed_low, trimmed_high))

        res_min_list = np.round(env_min, 3).tolist()
        res_max_list = np.round(env_max, 3).tolist()
        _, step_res_min_list = _build_staircase(trimmed_depths, env_min, doi_depth)
        _, step_res_max_list = _build_staircase(trimmed_depths, env_max, doi_depth)
        
    # Post-inversion residual outlier check (> 3x point error tolerance)
    for j in range(n_pts):
        rel_diff = (rhoa[j] - rhoa_calc[j]) / rhoa_calc[j]
        if abs(np.log(rhoa[j] / rhoa_calc[j])) > 3.0 * relative_error[j]:
            pct_diff = rel_diff * 100.0
            qc_flags.append(
                f"Point {j + 1} (AB/2={ab2[j]:.1f}): Residual outlier — observed {rhoa[j]:.1f} vs calculated {rhoa_calc[j]:.1f} ({pct_diff:+.0f}%)"
            )

    return {
        "ab2": np.round(ab2, 4).tolist(),
        "mn2": np.round(mn2, 4).tolist(),
        "rhoa_obs": np.round(rhoa, 4).tolist(),
        "rhoa_calc": np.round(rhoa_calc, 4).tolist(),
        "depths": np.round(trimmed_depths, 3).tolist(),
        "resistivity": np.round(trimmed_res, 3).tolist(),
        "resistivity_min": res_min_list,
        "resistivity_max": res_max_list,
        "step_depths": step_depths,
        "step_resistivity": step_res,
        "step_resistivity_min": step_res_min_list,
        "step_resistivity_max": step_res_max_list,
        "doi_depth": round(doi_depth, 2),
        "lam_used": round(float(lam_used), 3),
        "rms_error_pct": round(relrms_val, 2),
        "chi2": round(chi2_val, 3),
        "qc_flags": qc_flags,
    }
    


# --- FORWARD VES FUNCTIONS ---
def normalize_forward_inputs(
    spacing: list[float],
    thicknesses: list[float],
    resistivities: list[float],
    array_type: str = "schlumberger",
    mn2: list[float] | None = None,
    noise_pct: float = 0.0,
    seed: int | None = None,
) -> dict:
    """Validates forward-modeling electrode geometry and 1D layered earth parameters."""
    arr_spacing = np.asarray(spacing, dtype=float)
    arr_thk = np.asarray(thicknesses, dtype=float)
    arr_res = np.asarray(resistivities, dtype=float)

    if len(arr_spacing) < 4:
        raise ValueError("At least 4 sounding spacings are required.")
    if np.any(arr_spacing <= 0) or not np.all(np.isfinite(arr_spacing)):
        raise ValueError("All spacing values must be positive and finite.")

    if len(arr_res) < 2:
        raise ValueError("At least 2 layers (1 finite layer + bottom half-space) are required.")
    if len(arr_thk) != len(arr_res) - 1:
        raise ValueError(
            f"thicknesses must have length len(resistivities) - 1 ({len(arr_res) - 1}), "
            "because the bottom layer is a semi-infinite half-space."
        )
    if np.any(arr_thk <= 0) or np.any(arr_res <= 0):
        raise ValueError("All layer thicknesses and resistivities must be positive.")
    if not (np.all(np.isfinite(arr_thk)) and np.all(np.isfinite(arr_res))):
        raise ValueError("Layer thicknesses and resistivities must be finite.")
        
    if not np.isfinite(noise_pct) or noise_pct < 0.0 or noise_pct > 25.0:
        raise ValueError("noise_pct must be between 0.0 and 25.0%.")        

    array_clean = array_type.lower().strip()
    if array_clean == "wenner":
        ab2_arr = arr_spacing * 1.5
        mn2_arr = arr_spacing * 0.5
    elif array_clean == "schlumberger":
        if mn2 is None or len(mn2) == 0:
            raise ValueError("MN/2 array ('mn2') is required for Schlumberger forward modeling.")
        ab2_arr = arr_spacing
        mn2_arr = np.asarray(mn2, dtype=float)
        if len(mn2_arr) != len(ab2_arr):
            raise ValueError("MN/2 array must match AB/2 length.")
        if np.any(mn2_arr <= 0) or np.any(mn2_arr >= ab2_arr):
            raise ValueError("All MN/2 values must be positive and less than AB/2.")
    else:
        raise ValueError(f"Unsupported array_type '{array_type}'. Use 'schlumberger' or 'wenner'.")

    return {
        "ab2": ab2_arr,
        "mn2": mn2_arr,
        "thicknesses": arr_thk,
        "resistivities": arr_res,
        "noise_pct": float(noise_pct),
        "seed": seed,
    }


def ves_forward(
    ab2: np.ndarray,
    mn2: np.ndarray,
    thicknesses: np.ndarray,
    resistivities: np.ndarray,
    noise_pct: float = 0.0,
    seed: int | None = None,
) -> dict:
    """Computes synthetic 1D VES apparent resistivity response for a layered earth."""
    f = VESRhoModelling(thk=thicknesses, ab2=ab2, mn2=mn2)
    rhoa_true = np.asarray(f.response(pg.Vector(resistivities)), dtype=float)

    rhoa_noisy_list = None
    if noise_pct > 0.0:
        rng = np.random.default_rng(seed)
        rel_noise = rng.normal(loc=0.0, scale=noise_pct / 100.0, size=len(rhoa_true))
        rhoa_noisy = np.maximum(rhoa_true * (1.0 + rel_noise), 1e-4)
        rhoa_noisy_list = np.round(rhoa_noisy, 4).tolist()

    layer_depths = np.cumsum(thicknesses)
    doi_depth = float(np.max(ab2) * 0.4)

    return {
        "ab2": np.round(ab2, 4).tolist(),
        "mn2": np.round(mn2, 4).tolist(),
        "rhoa_true": np.round(rhoa_true, 4).tolist(),
        "rhoa_noisy": rhoa_noisy_list,
        "layer_depths": np.round(layer_depths, 3).tolist(),
        "doi_depth": round(doi_depth, 2),
    }
    
