"""
Glutamate event-extraction pipeline.

This module loads SLAP2 summary files and behavior-aligned stimulus logs, then
reconstructs session-wide traces for each DMD. It extracts image-, change-, and
omission-aligned snippets, builds change-locked image sequences, applies optional
synapse QC masks, and writes compact ``.npz`` packages plus JSON QC metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from vip_slap2_analysis.common.session import SessionAssets
from vip_slap2_analysis.common.epoch_alignment import DEFAULT_MIN_EPOCH_DURATION_SEC
from vip_slap2_analysis.common.clock_qc import compare_slap2_harp_clock
from vip_slap2_analysis.common.cycle_registration import (
    require_identified_registration,
    resolve_cycle_registration,
)
from vip_slap2_analysis.glutamate.summary import GlutamateSummary
from vip_slap2_analysis.io.summary_loader import load_glutamate_summary
from vip_slap2_analysis.common.alignment import (
    EventWindows,
    align_traces_to_session_intervals,
    build_change_locked_sequences,
    extract_change_intervals,
    extract_image_intervals,
    extract_omission_intervals,
    extract_ordered_change_targets,
    extract_trace_snippet,
    filter_intervals_to_epochs,
    filter_ordered_images_to_epochs,
    load_corrected_bonsai_csv,
    resolve_corrected_event_log,
    load_imaging_epochs_csv,
    reconstruct_dmd_session_traces,
    summarize_event_tensor,
    tolerant_summary_ragged,
)


def _resolve_im_rate_hz(asset: SessionAssets, metadata: Dict[str, Any]) -> float:
    """
    Resolve the imaging sample rate from explicit metadata or session asset metadata.
    
    Both ``im_rate_hz`` and ``im_rate_Hz`` spellings are accepted to accommodate
    historical metadata conventions.
    """
    if "im_rate_hz" in metadata:
        return float(metadata["im_rate_hz"])
    if "im_rate_Hz" in metadata:
        return float(metadata["im_rate_Hz"])
    if asset.metadata:
        if "im_rate_hz" in asset.metadata:
            return float(asset.metadata["im_rate_hz"])
        if "im_rate_Hz" in asset.metadata:
            return float(asset.metadata["im_rate_Hz"])
    raise ValueError("Could not resolve imaging rate. Provide metadata['im_rate_hz'].")


def _load_synapse_qc_mask(asset: SessionAssets, dmd: int) -> Optional[np.ndarray]:
    """
    Load the optional boolean valid-synapse mask for a DMD.
    
    Returns None when no QC directory or mask file is available.
    """
    if asset.qc_dir is None:
        return None
    p = Path(asset.qc_dir) / f"valid_synapses_dmd{dmd}.npy"
    if p.exists():
        return np.load(p)
    return None


def _apply_synapse_mask_to_array(x: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """
    Apply a one-dimensional synapse mask to event or trace arrays.
    
    Three-dimensional arrays are interpreted as events by synapses by time, and
    two-dimensional arrays are interpreted as synapses by time.
    """
    if mask is None:
        return x
    if x.ndim == 3:
        return x[:, mask, :]
    if x.ndim == 2:
        return x[mask, :]
    raise ValueError(f"Unsupported array shape for synapse masking: {x.shape}")


def _time_vectors(windows: EventWindows, im_rate_hz: float) -> Dict[str, np.ndarray]:
    """
    Build relative time vectors for image, change, and omission event windows.
    
    Each vector spans from negative pre-event time through post-event time at the
    configured imaging sample rate.
    """
    return {
        "image": np.arange(-windows.image[0], windows.image[1], 1.0 / im_rate_hz),
        "change": np.arange(-windows.change[0], windows.change[1], 1.0 / im_rate_hz),
        "omission": np.arange(-windows.omission[0], windows.omission[1], 1.0 / im_rate_hz),
    }


def _empty_event_array(n_syn: int, n_time: int) -> np.ndarray:
    """
    Create an empty event tensor with the expected synapse and time dimensions.
    
    The tensor has zero events and is filled with NaNs for downstream consistency.
    """
    return np.full((0, n_syn, n_time), np.nan, dtype=float)


def _stack_snippets(snippets: List[np.ndarray], n_syn: int, n_time: int) -> np.ndarray:
    """
    Stack event snippets or return a correctly shaped empty event tensor.
    
    This helper keeps event-summary code robust when no events survive filtering.
    """
    if len(snippets) == 0:
        return _empty_event_array(n_syn, n_time)
    return np.stack(snippets, axis=0)


def _build_sequence_output(
    seq_events: Dict[str, Dict[str, Any]],
    ordered_snippets: Dict[int, np.ndarray],
    *,
    n_syn_kept: int,
    n_time: int,
) -> Dict[str, Any]:
    """
    Build prechange, repeated, and terminal sequence summaries for each image.
    
    The function groups ordered image snippets around change targets and summarizes
    ragged sequence-position arrays into mean, standard deviation, and count fields.
    """
    out: Dict[str, Any] = {}

    for image_name, groups in seq_events.items():
        pre_arrays: List[np.ndarray] = []
        rep_arrays: List[np.ndarray] = []
        term_arrays: List[np.ndarray] = []
        seq_lengths: List[int] = []

        for pre_evts, rep_evts, term_evt in zip(groups["prechange"], groups["repeated"], groups["terminal"]):
            pre_snips = [ordered_snippets.get(evt.event_idx) for evt in pre_evts]
            if all(s is not None for s in pre_snips):
                pre_arrays.append(np.stack(pre_snips, axis=0))

            rep_snips = [ordered_snippets.get(evt.event_idx) for evt in rep_evts]
            rep_snips = [s for s in rep_snips if s is not None]
            if len(rep_snips) > 0:
                rep_arr = np.stack(rep_snips, axis=0)
                rep_arrays.append(rep_arr)
                seq_lengths.append(rep_arr.shape[0])

            t = ordered_snippets.get(term_evt.event_idx)
            if t is not None:
                term_arrays.append(t)

        pre_summary = tolerant_summary_ragged(pre_arrays)
        rep_summary = tolerant_summary_ragged(rep_arrays)
        term_stack = _stack_snippets(term_arrays, n_syn_kept, n_time)
        term_summary = summarize_event_tensor(term_stack)

        out[image_name] = {
            "prechange": {
                **pre_summary,
                "n_sequences": np.array(len(pre_arrays), dtype=int),
                "positions": np.array([-2, -1], dtype=int),
            },
            "repeated": {
                **rep_summary,
                "n_sequences": np.array(len(rep_arrays), dtype=int),
                "sequence_lengths": np.asarray(seq_lengths, dtype=int),
                "positions": np.arange(rep_summary["mean"].shape[0], dtype=int),
            },
            "terminal": {
                **term_summary,
                "n_sequences": np.array(len(term_arrays), dtype=int),
                "position": np.array([999], dtype=int),
            },
        }

    return out


def _jsonify_onset_dict(d: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
    """Convert a dictionary of NumPy onset arrays into JSON-serializable lists."""
    return {k: [float(x) for x in v.tolist()] for k, v in d.items()}


def _jsonify_onset_array(x: np.ndarray) -> List[float]:
    """Convert a NumPy onset array into a JSON-serializable list of floats."""
    return [float(v) for v in x.tolist()]


def _trace_suffix(trace_signal: str, trace_mode: Optional[str]) -> str:
    """
    Construct the filename suffix that identifies the extracted trace signal and mode.
    
    The F0 signal is stored without a mode suffix because it is already a baseline
    trace rather than a processed signal variant.
    """
    signal = str(trace_signal)
    if signal == "F0":
        return "F0"
    mode = "none" if trace_mode is None else str(trace_mode)
    return f"{signal}_{mode}"


def process_glutamate_extraction(
    asset: SessionAssets,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    use_synapse_qc: bool = True,
    overwrite: bool = False,
    trace_signal: str = "dF",
    trace_mode: Optional[str] = "ls",
    strict_epoch_match: bool = True,
    epoch_scale_mode: str = "never",
    min_epoch_duration_sec: float = DEFAULT_MIN_EPOCH_DURATION_SEC,
    cycle_registration: Any = "auto",
    require_identified_cycle_alignment: bool = False,
    summary_preference: Optional[str] = None,
    output_subdir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract event-aligned glutamate response packages for one registered session asset.

    The pipeline loads corrected stimulus events and imaging epochs, reconstructs
    continuous traces for each DMD, extracts event-aligned image/change/omission
    snippets, builds change-locked sequence summaries, applies optional synapse QC,
    writes compressed NPZ outputs, and saves extraction QC metadata as JSON.

    The summary is opened through
    :func:`vip_slap2_analysis.io.summary_loader.load_glutamate_summary` (GIAnT
    ``experiment_summary.h5`` first, legacy ``SummaryLoCo*.mat`` fallback) and the
    selection is recorded as ``summary_provenance``. ``cycle_registration`` /
    ``require_identified_cycle_alignment`` behave as in
    :func:`vip_slap2_analysis.voltage.extraction.process_voltage_extraction`.
    """
    metadata = metadata or {}
    pp = metadata.get("prepost_sec", {})
    windows = EventWindows(
        image=tuple(pp.get("image", pp.get("image_identity", (0.25, 0.50)))),
        change=tuple(pp.get("change", (1.00, 0.75))),
        omission=tuple(pp.get("omission", (1.00, 1.50))),
    )
    im_rate_hz = _resolve_im_rate_hz(asset, metadata)

    if asset.summary_mat is None and asset.get_asset("glutamate", "summary_h5") is None:
        raise FileNotFoundError("asset.summary_mat is missing and no GIAnT experiment_summary.h5 was found")
    if asset.bonsai_event_log_csv is None:
        raise FileNotFoundError("asset.bonsai_event_log_csv is missing")
    if asset.qc_dir is None or asset.derived_dir is None:
        raise ValueError("asset.qc_dir and asset.derived_dir must be set")

    glut_dir = Path(asset.derived_dir) / "glutamate"
    glut_qc_dir = Path(asset.qc_dir) / "glutamate"
    if output_subdir:
        # Write into derived/glutamate/<output_subdir> and qc/glutamate/<output_subdir> so existing
        # (e.g. legacy-derived) products are left untouched. Inputs are read from elsewhere.
        glut_dir = glut_dir / str(output_subdir)
        glut_qc_dir = glut_qc_dir / str(output_subdir)
    glut_dir.mkdir(parents=True, exist_ok=True)
    glut_qc_dir.mkdir(parents=True, exist_ok=True)

    trace_suffix = _trace_suffix(trace_signal, trace_mode)
    mean_npz = glut_dir / f"glutamate_mean_{trace_suffix}.npz"
    single_npz = glut_dir / f"glutamate_single_trial_{trace_suffix}.npz"
    seq_npz = glut_dir / f"glutamate_sequence_{trace_suffix}.npz"
    qc_json = glut_qc_dir / "glutamate_extraction_qc.json"

    if all(p.exists() for p in [mean_npz, single_npz, seq_npz, qc_json]) and not overwrite:
        return {
            "status": "exists",
            "mean_npz": str(mean_npz),
            "single_npz": str(single_npz),
            "seq_npz": str(seq_npz),
            "qc_json": str(qc_json),
        }

    stim_df = load_corrected_bonsai_csv(resolve_corrected_event_log(asset))
    epoch_df = load_imaging_epochs_csv(
        Path(asset.qc_dir) / "behavior" / "imaging_epochs.csv",
        min_duration_sec=min_epoch_duration_sec,
    )
    epoch_start_sec = float(epoch_df.iloc[0]["start_time"])
    epoch_end_sec = float(epoch_df.iloc[-1]["end_time"])
    epoch_span_sec = float(epoch_end_sec - epoch_start_sec)
    epoch_acquired_duration_sec = float((epoch_df["end_time"] - epoch_df["start_time"]).sum())
    epoch_gap_duration_sec = float(epoch_span_sec - epoch_acquired_duration_sec)

    image_times, ordered_images = extract_image_intervals(stim_df)
    change_times = extract_change_intervals(stim_df)
    omission_times = extract_omission_intervals(stim_df)
    extract_ordered_change_targets(stim_df, ordered_images)

    image_times_f = filter_intervals_to_epochs(image_times, epoch_df, pre_time=windows.image[0], post_time=windows.image[1])
    change_times_f = filter_intervals_to_epochs(change_times, epoch_df, pre_time=windows.change[0], post_time=windows.change[1])
    omission_times_f = filter_intervals_to_epochs(omission_times, epoch_df, pre_time=windows.omission[0], post_time=windows.omission[1])
    ordered_images_f = filter_ordered_images_to_epochs(ordered_images, epoch_df, pre_time=windows.image[0], post_time=windows.image[1])

    exp, summary_provenance = load_glutamate_summary(asset, prefer=summary_preference)
    registrations: Dict[int, Any] = {}
    registration_info: Dict[str, Any] = {}
    for dmd in (1, 2):
        reg, info = resolve_cycle_registration(asset, dmd, cycle_registration)
        if require_identified_cycle_alignment and dmd <= int(exp.n_dmds):
            require_identified_registration(reg, info, dmd=dmd, session_id=str(asset.session_id))
        registrations[dmd] = reg
        registration_info[f"DMD{dmd}"] = info
    clock_qc = compare_slap2_harp_clock(
        exp,
        behavior_qc_dir=Path(asset.qc_dir) / "behavior",
        harp_df_csv=asset.harp_df_csv,
    )
    tvecs = _time_vectors(windows, im_rate_hz)

    base_meta = {
        "schema_version": "0.4.0",
        "session_id": asset.session_id,
        "subject_id": int(asset.subject_id),
        "summary_mat": str(asset.summary_mat) if asset.summary_mat is not None else None,
        "summary_provenance": summary_provenance,
        "summary_format": summary_provenance.get("selected_format"),
        "summary_path": summary_provenance.get("selected_path"),
        "cycle_registration": registration_info,
        "require_identified_cycle_alignment": bool(require_identified_cycle_alignment),
        "bonsai_event_log_csv": str(resolve_corrected_event_log(asset)),
        "im_rate_hz": float(im_rate_hz),
        "windows_sec": {
            "image": tuple(float(x) for x in windows.image),
            "change": tuple(float(x) for x in windows.change),
            "omission": tuple(float(x) for x in windows.omission),
        },
        "use_synapse_qc": bool(use_synapse_qc),
        "epoch_start_sec": epoch_start_sec,
        "epoch_end_sec": epoch_end_sec,
        "n_imaging_epochs": int(len(epoch_df)),
        "epoch_starts_sec": epoch_df["start_time"].astype(float).tolist(),
        "epoch_ends_sec": epoch_df["end_time"].astype(float).tolist(),
        "trace_signal": str(trace_signal),
        "trace_mode": None if trace_mode is None else str(trace_mode),
        "trace_suffix": trace_suffix,
        "dff_provenance": "SummaryLoCo per-trial dFF: stored when available, otherwise dF/F0 using the per-trial F0 dataset; no baseline operation spans acquisition epochs",
        "strict_epoch_match": bool(strict_epoch_match),
        "epoch_scale_mode_requested": str(epoch_scale_mode),
        "epoch_scale_mode_used": "never",
        "min_epoch_duration_sec": float(min_epoch_duration_sec),
        "epoch_duration_qc_policy": "accept_duration_greater_than_or_equal_to_threshold",
        "source_trial_epoch_available": getattr(exp, "trial_epoch", None) is not None,
        "source_trial_epoch_source": getattr(exp, "trial_epoch_source", "unavailable"),
        "source_acquisition_metadata_available": bool(
            any(exp.get_dmd_epoch_metadata(dmd) for dmd in range(1, exp.n_dmds + 1))
        ),
        "slap2_harp_clock_qc": clock_qc,
        "epoch_acquired_duration_sec": epoch_acquired_duration_sec,
        "epoch_session_span_sec": epoch_span_sec,
        "epoch_gap_duration_sec": epoch_gap_duration_sec,
    }

    mean_pkg: Dict[str, Any] = {"metadata": base_meta, "timebase_sec": tvecs, "DMD1": {}, "DMD2": {}}
    single_pkg: Dict[str, Any] = {"metadata": base_meta, "timebase_sec": tvecs, "DMD1": {}, "DMD2": {}}
    seq_pkg: Dict[str, Any] = {"metadata": base_meta, "timebase_sec": {"image": tvecs["image"]}, "DMD1": {}, "DMD2": {}}

    qc: Dict[str, Any] = {
        "schema_version": "0.4.0",
        "session_id": asset.session_id,
        "summary_mat": str(asset.summary_mat) if asset.summary_mat is not None else None,
        "summary_provenance": summary_provenance,
        "summary_format": summary_provenance.get("selected_format"),
        "cycle_registration": registration_info,
        "require_identified_cycle_alignment": bool(require_identified_cycle_alignment),
        "bonsai_event_log_csv": str(resolve_corrected_event_log(asset)),
        "use_synapse_qc": bool(use_synapse_qc),
        "trace_signal": str(trace_signal),
        "trace_mode": None if trace_mode is None else str(trace_mode),
        "trace_suffix": trace_suffix,
        "dff_provenance": "SummaryLoCo per-trial dFF: stored when available, otherwise dF/F0 using the per-trial F0 dataset; no baseline operation spans acquisition epochs",
        "strict_epoch_match": bool(strict_epoch_match),
        "epoch_scale_mode_requested": str(epoch_scale_mode),
        "epoch_scale_mode_used": "never",
        "min_epoch_duration_sec": float(min_epoch_duration_sec),
        "epoch_duration_qc_policy": "accept_duration_greater_than_or_equal_to_threshold",
        "source_trial_epoch_available": getattr(exp, "trial_epoch", None) is not None,
        "source_trial_epoch_source": getattr(exp, "trial_epoch_source", "unavailable"),
        "source_acquisition_metadata_available": base_meta["source_acquisition_metadata_available"],
        "slap2_harp_clock_qc": clock_qc,
        "windows_sec": base_meta["windows_sec"],
        "event_counts": {
            "image_total": int(sum(len(v) for v in image_times.values())),
            "image_after_epoch_filter": int(sum(len(v) for v in image_times_f.values())),
            "change_total": int(len(change_times)),
            "change_after_epoch_filter": int(len(change_times_f)),
            "omission_total": int(len(omission_times)),
            "omission_after_epoch_filter": int(len(omission_times_f)),
            "n_unique_image_ids_total": int(len(image_times)),
            "n_unique_image_ids_after_epoch_filter": int(len(image_times_f)),
        },
        "epoch_acquired_duration_sec": epoch_acquired_duration_sec,
        "epoch_session_span_sec": epoch_span_sec,
        "epoch_gap_duration_sec": epoch_gap_duration_sec,
        "per_dmd": {},
    }

    seq_events = build_change_locked_sequences(ordered_images_f)

    for dmd in (1, 2):
        if dmd > int(exp.n_dmds) or (len(exp.valid_trials) >= dmd and not exp.valid_trials[dmd - 1]):
            qc["per_dmd"][f"DMD{dmd}"] = {"skipped": True, "reason": "DMD not present in summary or no valid trials"}
            continue
        bundle = reconstruct_dmd_session_traces(
            exp,
            dmd=dmd,
            im_rate_hz=im_rate_hz,
            epoch_start_sec=epoch_start_sec,
            signal=trace_signal,
            mode=trace_mode,
            epoch_df=epoch_df,
            trial_epoch=getattr(exp, "trial_epoch", None),
            scale_epochs=epoch_scale_mode,
            strict_epoch_match=strict_epoch_match,
            min_epoch_duration_sec=min_epoch_duration_sec,
            cycle_registration=registrations.get(dmd),
        )
        if bundle.traces.size == 0:
            qc["per_dmd"][f"DMD{dmd}"] = {"skipped": True, "reason": "no valid traces"}
            continue
        _creg = (bundle.metadata or {}).get("cycle_registration", {})
        if require_identified_cycle_alignment and (
            not _creg.get("applied", False) or _creg.get("epochs_without_measured_times")
        ):
            raise RuntimeError(
                f"{asset.session_id} DMD{dmd}: identified cycle registration could not be applied to every epoch: "
                f"{_creg.get('reason') or _creg.get('epochs_without_measured_times') or 'unknown reason'}"
            )

        syn_mask = _load_synapse_qc_mask(asset, dmd) if use_synapse_qc else None
        n_syn_total = int(bundle.traces.shape[0])
        if syn_mask is None:
            syn_mask = np.ones((n_syn_total,), dtype=bool)
        n_syn_kept = int(np.sum(syn_mask))
        synapse_ids = np.array([f"DMD{dmd}_syn{i:04d}" for i in range(n_syn_total)])[syn_mask]

        aligned_images, image_onsets_used = align_traces_to_session_intervals(
            bundle,
            image_times_f,
            im_rate_hz=im_rate_hz,
            pre_time=windows.image[0],
            post_time=windows.image[1],
            return_used_onsets=True
        )
        aligned_changes, change_onsets_used = align_traces_to_session_intervals(
            bundle,
            change_times_f,
            im_rate_hz=im_rate_hz,
            pre_time=windows.change[0],
            post_time=windows.change[1],
            return_used_onsets=True
        )
        aligned_omissions, omission_onsets_used = align_traces_to_session_intervals(
            bundle,
            omission_times_f,
            im_rate_hz=im_rate_hz,
            pre_time=windows.omission[0],
            post_time=windows.omission[1],
            return_used_onsets=True
        )

        aligned_images = {k: _apply_synapse_mask_to_array(v, syn_mask) for k, v in aligned_images.items()}
        aligned_changes = _apply_synapse_mask_to_array(aligned_changes, syn_mask)
        aligned_omissions = _apply_synapse_mask_to_array(aligned_omissions, syn_mask)

        ordered_snippets: Dict[int, np.ndarray] = {}
        n_img_time = len(tvecs["image"])
        for evt in ordered_images_f:
            snippet = extract_trace_snippet(
                bundle,
                float(evt.onset),
                sample_rate_hz=im_rate_hz,
                pre_time=windows.image[0],
                post_time=windows.image[1],
            )
            if snippet is None or snippet.shape[1] != n_img_time:
                snippet = np.full((bundle.traces.shape[0], n_img_time), np.nan, dtype=float)  # keep the position
            ordered_snippets[evt.event_idx] = _apply_synapse_mask_to_array(snippet, syn_mask)

        mean_pkg[f"DMD{dmd}"]["image_identity"] = {img: summarize_event_tensor(arr) for img, arr in aligned_images.items()}
        mean_pkg[f"DMD{dmd}"]["change"] = summarize_event_tensor(aligned_changes)
        mean_pkg[f"DMD{dmd}"]["omission"] = summarize_event_tensor(aligned_omissions)
        mean_pkg[f"DMD{dmd}"]["synapse_ids"] = synapse_ids
        mean_pkg[f"DMD{dmd}"]["valid_synapses_mask"] = syn_mask

        single_pkg[f"DMD{dmd}"]["image_identity"] = aligned_images
        single_pkg[f"DMD{dmd}"]["change"] = aligned_changes
        single_pkg[f"DMD{dmd}"]["omission"] = aligned_omissions
        single_pkg[f"DMD{dmd}"]["synapse_ids"] = synapse_ids
        single_pkg[f"DMD{dmd}"]["valid_synapses_mask"] = syn_mask

        seq_pkg[f"DMD{dmd}"]["image_identity"] = _build_sequence_output(
            seq_events,
            ordered_snippets,
            n_syn_kept=n_syn_kept,
            n_time=n_img_time,
        )
        seq_pkg[f"DMD{dmd}"]["synapse_ids"] = synapse_ids
        seq_pkg[f"DMD{dmd}"]["valid_synapses_mask"] = syn_mask

        def _n_valid(arr):
            return int(np.isfinite(arr).any(axis=(1, 2)).sum())

        image_presentations_by_id = {img: int(arr.shape[0]) for img, arr in aligned_images.items()}
        image_count_by_id = {img: _n_valid(arr) for img, arr in aligned_images.items()}
        zero_count_ids = [img for img, cnt in image_count_by_id.items() if cnt == 0]
        qc["per_dmd"][f"DMD{dmd}"] = {
            "n_synapses_total": n_syn_total,
            "n_synapses_kept": n_syn_kept,
            "n_trials_total": int(exp.n_trials),
            "n_trials_valid": int(np.sum(bundle.trial_valid_mask)),
            "n_trials_invalid": int(np.sum(~bundle.trial_valid_mask)),
            "signal_excluded_trials": {str(k): v for k, v in getattr(exp, "signal_excluded", {}).get(dmd, {}).items()},
            "trial_lengths_samples": bundle.trial_lengths_samples.tolist(),
            "reconstructed_session_span_sec": float(bundle.reconstructed_duration_sec),
            "acquired_duration_sec": float((bundle.metadata or {}).get("acquired_duration_sec", np.sum(bundle.trial_lengths_samples) / im_rate_hz)),
            "imaging_gap_duration_sec": float((bundle.metadata or {}).get("imaging_gap_duration_sec", epoch_gap_duration_sec)),
            "duration_error_sec_by_epoch": (bundle.metadata or {}).get("duration_error_sec_by_epoch", {}),
            "trial_epoch_assignment_method": (bundle.metadata or {}).get("trial_epoch_assignment_method", "unknown"),
            "analysis_trial_epoch": (bundle.metadata or {}).get("analysis_trial_epoch", (bundle.metadata or {}).get("trial_epoch", [])),
            "source_trial_epoch": (bundle.metadata or {}).get("source_trial_epoch", []),
            "epoch_qc": (bundle.metadata or {}).get("epoch_qc", {}),
            "source_epoch_qc": (bundle.metadata or {}).get("source_epoch_qc", []),
            "source_epoch_durations_sec": (bundle.metadata or {}).get("source_epoch_durations_sec", {}),
            "cycle_registration": (bundle.metadata or {}).get("cycle_registration", {}),
            "timebase_method_by_epoch": (bundle.metadata or {}).get("timebase_method_by_epoch", {}),
            "trial_source_start_samples": (bundle.metadata or {}).get("trial_source_start_samples", []),
            "source_acquisition_epochs": exp.get_dmd_epoch_metadata(dmd),
            "n_image_ids_extracted": int(len(image_count_by_id)),
            "image_count_by_id": image_count_by_id,
            "image_presentations_by_id": image_presentations_by_id,
            "zero_count_image_ids": zero_count_ids,
            "n_change_events_extracted": _n_valid(aligned_changes),
            "n_omission_events_extracted": _n_valid(aligned_omissions),
            "n_change_presentations": int(aligned_changes.shape[0]),
            "n_omission_presentations": int(aligned_omissions.shape[0]),
            "stimulus_onsets_used_for_extraction": {
                "image_identity": _jsonify_onset_dict(image_onsets_used),
                "change": _jsonify_onset_array(change_onsets_used),
                "omission": _jsonify_onset_array(omission_onsets_used),
            },
            "sequence_counts_by_id": {
                img: {
                    "n_prechange_sequences": int(seq_pkg[f"DMD{dmd}"]["image_identity"][img]["prechange"]["n_sequences"]),
                    "n_repeated_sequences": int(seq_pkg[f"DMD{dmd}"]["image_identity"][img]["repeated"]["n_sequences"]),
                    "n_terminal_sequences": int(seq_pkg[f"DMD{dmd}"]["image_identity"][img]["terminal"]["n_sequences"]),
                }
                for img in seq_pkg[f"DMD{dmd}"]["image_identity"].keys()
            },
        }

    np.savez_compressed(mean_npz, data=np.array([mean_pkg], dtype=object))
    np.savez_compressed(single_npz, data=np.array([single_pkg], dtype=object))
    np.savez_compressed(seq_npz, data=np.array([seq_pkg], dtype=object))

    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)

    return {
        "status": "ok",
        "mean_npz": str(mean_npz),
        "single_npz": str(single_npz),
        "seq_npz": str(seq_npz),
        "qc_json": str(qc_json),
    }