"""Public trace utilities, loaded on demand so module CLIs run only once."""

from importlib import import_module

_EXPORTS = {
    "RAW_DATA_DIR": "realdata.config",
    "REPORTS_DIR": "realdata.config",
    "CALIBRATION_DIR": "realdata.config",
    "VIDEO_CALIBRATION_PATH": "realdata.config",
    "LLM_CALIBRATION_PATH": "realdata.config",
    "BURSTGPT_WINDOWS_PATH": "realdata.config",
    "HAZARD_CURVES_PATH": "realdata.config",
    "load_uci_video_data": "realdata.loaders",
    "load_burstgpt_data": "realdata.loaders",
    "VideoCalibration": "realdata.video_mapper",
    "VideoTaskMapper": "realdata.video_mapper",
    "calibrate_and_save_video_data": "realdata.video_mapper",
    "LLMCalibration": "realdata.llm_mapper",
    "LLMTaskMapper": "realdata.llm_mapper",
    "calibrate_and_save_llm_data": "realdata.llm_mapper",
    "WindowMetadata": "realdata.windows",
    "TraceWindowsSummary": "realdata.windows",
    "extract_burstgpt_windows": "realdata.windows",
    "generate_and_save_burstgpt_windows": "realdata.windows",
    "build_real_trace": "realdata.trace_builder",
    "compute_target_load_scale": "realdata.trace_builder",
    "summarize_trace": "realdata.trace_builder",
    "build_canonical_trace_catalog": "realdata.trace_builder",
    "run_benchmark_experiment": "realdata.run_realdata_benchmark",
    "train_learners_on_train_window": "realdata.run_realdata_benchmark",
    "run_single_episode": "realdata.run_realdata_benchmark",
    "HazardBin": "realdata.hazard",
    "HazardCurve": "realdata.hazard",
    "HazardCatalog": "realdata.hazard",
    "wilson_score_interval": "realdata.hazard",
    "estimate_burstgpt_dispersion_hazard": "realdata.hazard",
    "estimate_burstgpt_offered_load_hazard": "realdata.hazard",
    "estimate_alibaba_hazard": "realdata.hazard",
    "build_hazard_catalog": "realdata.hazard",
    "save_hazard_curves": "realdata.hazard",
    "load_hazard_curves": "realdata.hazard",
    "OverlayFaultEvent": "realdata.risk_overlay",
    "RiskHazardOverlay": "realdata.risk_overlay",
    "step_with_hazard_overlay": "realdata.risk_overlay",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
