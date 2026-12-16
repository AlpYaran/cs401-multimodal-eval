import time
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForKeypointMatching

MODEL_IDS = {
    "matchanything_eloftr": "zju-community/matchanything_eloftr",
    "eloftr": "zju-community/efficientloftr",
    "lightglue_superpoint": "ETH-CVG/lightglue_superpoint",
}

_MODEL_CACHE: dict[str, tuple[AutoImageProcessor, AutoModelForKeypointMatching, torch.device]] = {}


def _get_model(model_key: str) -> tuple[AutoImageProcessor, AutoModelForKeypointMatching, torch.device]:
    """Load and cache a Hugging Face keypoint matching model with a GPU warm-up pass."""
    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    repo_id = MODEL_IDS[model_key]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Loading {repo_id} on {device}...")

    processor = AutoImageProcessor.from_pretrained(repo_id)
    model = AutoModelForKeypointMatching.from_pretrained(repo_id).to(device).eval()

    if device.type == "cuda":
        dummy = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
        dummy_inputs = processor([dummy, dummy], return_tensors="pt").to(device)
        with torch.inference_mode():
            _ = model(**dummy_inputs)
        torch.cuda.synchronize(device)

    _MODEL_CACHE[model_key] = (processor, model, device)
    return processor, model, device


def _bgr_to_pil(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def run_hf_matcher(
    img0: np.ndarray,
    img1: np.ndarray,
    model_key: str = "matchanything_eloftr",
    threshold: float = 0.35,
    top_k: int = 500,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Run a Hugging Face AutoModelForKeypointMatching model on an image pair
    and measure synchronized latency (ms) and peak GPU VRAM (MB).
    """
    processor, model, device = _get_model(model_key)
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

    pts0 = processed["keypoints0"].detach().cpu().numpy().astype(np.float32)
    pts1 = processed["keypoints1"].detach().cpu().numpy().astype(np.float32)

    scores_tensor = processed.get("matching_scores", processed.get("scores", None))
    if scores_tensor is not None and len(pts0) > top_k:
        scores = scores_tensor.detach().cpu().numpy()
        order = np.argsort(scores)[::-1][:top_k]
        pts0 = pts0[order]
        pts1 = pts1[order]

    return pts0, pts1, round(latency_ms, 2), round(peak_vram_mb, 1)


def run_matchanything_eloftr(
    img0: np.ndarray, img1: np.ndarray, threshold: float = 0.35, top_k: int = 500
) -> tuple[np.ndarray, np.ndarray, float, float]:
    return run_hf_matcher(
        img0, img1, model_key="matchanything_eloftr", threshold=threshold, top_k=top_k
    )


def run_eloftr(
    img0: np.ndarray, img1: np.ndarray, threshold: float = 0.35, top_k: int = 500
) -> tuple[np.ndarray, np.ndarray, float, float]:
    return run_hf_matcher(
        img0, img1, model_key="eloftr", threshold=threshold, top_k=top_k
    )


def run_lightglue_superpoint(
    img0: np.ndarray, img1: np.ndarray, threshold: float = 0.35, top_k: int = 500
) -> tuple[np.ndarray, np.ndarray, float, float]:
    return run_hf_matcher(
        img0, img1, model_key="lightglue_superpoint", threshold=threshold, top_k=top_k
    )