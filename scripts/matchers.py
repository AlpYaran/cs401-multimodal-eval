import gc
import time
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForKeypointMatching

from evaluate import run_sift_baseline

HF_MODEL_IDS = {
    "lightglue_superpoint": "ETH-CVG/lightglue_superpoint",
    "eloftr": "zju-community/efficientloftr",
    "matchanything_eloftr": "zju-community/matchanything_eloftr",
}

VISMATCH_MODEL_IDS = {
    "xoftr": "xoftr",
    "roma": "roma",
    "matchanything_roma": "matchanything-roma",
    "minima_roma": "minima-roma",
    "minima_xoftr": "minima-xoftr",
}

AVAILABLE_MATCHERS = [
    "sift",
    "lightglue_superpoint",
    "eloftr",
    "matchanything_eloftr",
    "xoftr",
    "roma",
    "matchanything_roma",
    "minima_roma",
    "minima_xoftr",
]

_ACTIVE_STATE: dict = {"name": None, "backend": None, "payload": None}


def release_active_model() -> None:
    """Free GPU memory before loading the next model (critical for 8 GB laptop GPUs)."""
    if _ACTIVE_STATE["payload"] is not None:
        _ACTIVE_STATE["payload"] = None
        _ACTIVE_STATE["name"] = None
        _ACTIVE_STATE["backend"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _bgr_to_pil(img: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _bgr_to_chw_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert OpenCV BGR uint8 image to vismatch-compatible [3, H, W] float32 RGB tensor in [0, 1]."""
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255.0)


def _get_hf_model(model_key: str):
    if _ACTIVE_STATE["name"] == model_key and _ACTIVE_STATE["backend"] == "hf":
        return _ACTIVE_STATE["payload"]

    release_active_model()
    repo_id = HF_MODEL_IDS[model_key]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Loading HF model '{model_key}' ({repo_id}) on {device}...")

    processor = AutoImageProcessor.from_pretrained(repo_id)
    model = AutoModelForKeypointMatching.from_pretrained(repo_id).to(device).eval()

    # Warm-up pass
    if device.type == "cuda":
        dummy = Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8))
        dummy_in = processor([dummy, dummy], return_tensors="pt").to(device)
        with torch.inference_mode():
            _ = model(**dummy_in)
        torch.cuda.synchronize(device)

    payload = (processor, model, device)
    _ACTIVE_STATE.update({"name": model_key, "backend": "hf", "payload": payload})
    return payload


def _get_vismatch_model(model_key: str):
    if _ACTIVE_STATE["name"] == model_key and _ACTIVE_STATE["backend"] == "vismatch":
        return _ACTIVE_STATE["payload"]

    release_active_model()
    from vismatch import get_matcher

    vm_name = VISMATCH_MODEL_IDS[model_key]
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading vismatch model '{model_key}' ({vm_name}) on {device_str}...")

    matcher = get_matcher(vm_name, device=device_str)

    # Warm-up pass
    if device_str == "cuda":
        dummy = torch.zeros((3, 512, 512), dtype=torch.float32)
        with torch.inference_mode():
            _ = matcher(dummy, dummy)
        torch.cuda.synchronize()

    payload = (matcher, torch.device(device_str))
    _ACTIVE_STATE.update({"name": model_key, "backend": "vismatch", "payload": payload})
    return payload


def _to_numpy_pts(arr) -> np.ndarray:
    if arr is None:
        return np.empty((0, 2), dtype=np.float32)
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    return arr


def _run_hf(
    img0: np.ndarray,
    img1: np.ndarray,
    model_key: str,
    threshold: float = 0.2,
    top_k: int = 1000,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    processor, model, device = _get_hf_model(model_key)
    pil0 = _bgr_to_pil(img0)
    pil1 = _bgr_to_pil(img1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    inputs = processor([pil0, pil1], return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    image_sizes = [[(pil0.height, pil0.width), (pil1.height, pil1.width)]]
    processed = processor.post_process_keypoint_matching(
        outputs, image_sizes, threshold=threshold
    )[0]

    pts0 = _to_numpy_pts(processed["keypoints0"])
    pts1 = _to_numpy_pts(processed["keypoints1"])

    scores_tensor = processed.get("matching_scores", processed.get("scores", None))
    if scores_tensor is not None and len(pts0) > top_k:
        scores = scores_tensor.detach().cpu().numpy()
        order = np.argsort(scores)[::-1][:top_k]
        pts0, pts1 = pts0[order], pts1[order]

    return pts0, pts1, round(latency_ms, 2), round(peak_vram_mb, 1)


def _run_vismatch(
    img0: np.ndarray,
    img1: np.ndarray,
    model_key: str,
    max_matches: int = 2000,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    matcher, device = _get_vismatch_model(model_key)
    t0_img = _bgr_to_chw_tensor(img0)
    t1_img = _bgr_to_chw_tensor(img1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        res = matcher(t0_img, t1_img)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Prefer raw matched keypoints before vismatch's internal RANSAC so all models share USAC_MAGSAC
    pts0 = _to_numpy_pts(res.get("matched_kpts0"))
    pts1 = _to_numpy_pts(res.get("matched_kpts1"))
    if len(pts0) == 0:
        pts0 = _to_numpy_pts(res.get("inlier_kpts0"))
        pts1 = _to_numpy_pts(res.get("inlier_kpts1"))

    if len(pts0) > max_matches:
        idx = np.linspace(0, len(pts0) - 1, max_matches, dtype=int)
        pts0, pts1 = pts0[idx], pts1[idx]

    return pts0, pts1, round(latency_ms, 2), round(peak_vram_mb, 1)


def run_matcher(
    model_key: str, img0: np.ndarray, img1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    if model_key == "sift":
        pts0, pts1, latency_ms = run_sift_baseline(img0, img1)
        return pts0, pts1, latency_ms, 0.0
    if model_key in HF_MODEL_IDS:
        return _run_hf(img0, img1, model_key=model_key)
    if model_key in VISMATCH_MODEL_IDS:
        return _run_vismatch(img0, img1, model_key=model_key)
    raise ValueError(f"Unknown matcher: {model_key}")