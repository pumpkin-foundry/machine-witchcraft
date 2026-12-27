"""Machine Witchcraft QA package (Inc 4, spec Section 5)."""

from agent.qa.calibrate import HumanLabel as HumanLabel
from agent.qa.calibrate import append_label as append_label
from agent.qa.calibrate import default_state_dir as default_state_dir
from agent.qa.calibrate import load_labels as load_labels
from agent.qa.calibrate import propose_calibration as propose_calibration
from agent.qa.calibrate import wilson_ci as wilson_ci
from agent.qa.clothing_leak import GARMENT_CLASS_NAMES as GARMENT_CLASS_NAMES
from agent.qa.clothing_leak import class_ids_for as class_ids_for
from agent.qa.clothing_leak import evaluate_clothing_leak as evaluate_clothing_leak
from agent.qa.evaluator import build_qa_report as build_qa_report
from agent.qa.evaluator import run_metric_safely as run_metric_safely
from agent.qa.evaluator import sha256_file as sha256_file
from agent.qa.evaluator import write_versioned_qa_report as write_versioned_qa_report
from agent.qa.identity import IDENTITY_MODEL_NAME as IDENTITY_MODEL_NAME
from agent.qa.identity import DetectedFace as DetectedFace
from agent.qa.identity import NoFaceFoundError as NoFaceFoundError
from agent.qa.identity import cosine_similarity as cosine_similarity
from agent.qa.identity import estimate_yaw_deg as estimate_yaw_deg
from agent.qa.identity import evaluate_identity_from_faces as evaluate_identity_from_faces
from agent.qa.identity import load_bgr_image as load_bgr_image
from agent.qa.identity import select_primary_face as select_primary_face
from agent.qa.identity import should_short_circuit_stage0 as should_short_circuit_stage0
from agent.qa.models import EXPECTED_METRICS_BY_MODE as EXPECTED_METRICS_BY_MODE
from agent.qa.models import CalibrationProvenance as CalibrationProvenance
from agent.qa.models import MetricResult as MetricResult
from agent.qa.models import MetricThresholdConfig as MetricThresholdConfig
from agent.qa.models import MetricVerdict as MetricVerdict
from agent.qa.models import OverallVerdict as OverallVerdict
from agent.qa.models import QAReport as QAReport
from agent.qa.models import QAThresholds as QAThresholds
from agent.qa.models import WardrobeMode as WardrobeMode
from agent.qa.models import aggregate_overall as aggregate_overall
from agent.qa.pose import UNMAPPED_ADHERENCE_JOINTS as UNMAPPED_ADHERENCE_JOINTS
from agent.qa.pose import PoseScreenReport as PoseScreenReport
from agent.qa.pose import PoseScreenRuleResult as PoseScreenRuleResult
from agent.qa.pose import SkeletonSpec as SkeletonSpec
from agent.qa.pose import effective_keypoints as effective_keypoints
from agent.qa.pose import evaluate_pose_adherence as evaluate_pose_adherence
from agent.qa.pose import render_openpose as render_openpose
from agent.qa.pose import screen_skeleton as screen_skeleton
from agent.qa.skin_hf import LOSSY_FORMATS as LOSSY_FORMATS
from agent.qa.skin_hf import compute_skin_hf as compute_skin_hf
from agent.qa.skin_hf import to_luma as to_luma
from agent.qa.skin_hf import write_debug_mask_overlay as write_debug_mask_overlay
from agent.qa.thresholds import DEFAULT_THRESHOLDS_PATH as DEFAULT_THRESHOLDS_PATH
from agent.qa.thresholds import load_thresholds as load_thresholds
from agent.qa.thresholds import thresholds_sha256 as thresholds_sha256
from agent.qa.vision import VISION_CRITIC_PROMPT as VISION_CRITIC_PROMPT
from agent.qa.vision import VISION_PROMPT_SHA256 as VISION_PROMPT_SHA256
from agent.qa.vision import VisionConfig as VisionConfig
from agent.qa.vision import VisionCritique as VisionCritique
from agent.qa.vision import VisionResult as VisionResult
from agent.qa.vision import check_display_reliability as check_display_reliability
from agent.qa.vision import cohens_kappa_with_ci as cohens_kappa_with_ci
from agent.qa.vision import critique_image_ollama as critique_image_ollama

__all__ = [
    "DEFAULT_THRESHOLDS_PATH",
    "EXPECTED_METRICS_BY_MODE",
    "GARMENT_CLASS_NAMES",
    "IDENTITY_MODEL_NAME",
    "LOSSY_FORMATS",
    "UNMAPPED_ADHERENCE_JOINTS",
    "VISION_CRITIC_PROMPT",
    "VISION_PROMPT_SHA256",
    "CalibrationProvenance",
    "DetectedFace",
    "HumanLabel",
    "MetricResult",
    "MetricThresholdConfig",
    "MetricVerdict",
    "NoFaceFoundError",
    "OverallVerdict",
    "PoseScreenReport",
    "PoseScreenRuleResult",
    "QAReport",
    "QAThresholds",
    "SkeletonSpec",
    "VisionConfig",
    "VisionCritique",
    "VisionResult",
    "WardrobeMode",
    "aggregate_overall",
    "append_label",
    "build_qa_report",
    "check_display_reliability",
    "class_ids_for",
    "cohens_kappa_with_ci",
    "compute_skin_hf",
    "cosine_similarity",
    "critique_image_ollama",
    "default_state_dir",
    "effective_keypoints",
    "estimate_yaw_deg",
    "evaluate_clothing_leak",
    "evaluate_identity_from_faces",
    "evaluate_pose_adherence",
    "load_bgr_image",
    "load_labels",
    "load_thresholds",
    "propose_calibration",
    "render_openpose",
    "run_metric_safely",
    "screen_skeleton",
    "select_primary_face",
    "sha256_file",
    "should_short_circuit_stage0",
    "thresholds_sha256",
    "to_luma",
    "wilson_ci",
    "write_debug_mask_overlay",
    "write_versioned_qa_report",
]
