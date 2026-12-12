"""
GlareFree Vision — Core Computer Vision Engine
Individual CVPR 2026 Project built on top of:
  "UnReflectAnything: RGB-Only Highlight Removal by Rendering Synthetic Specular Supervision"
  (Rota et al., CVPR 2026 Oral)
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Presets for real-world use cases
# ---------------------------------------------------------------------------

DOMAIN_PRESETS: Dict[str, Dict] = {
    "Product & Packaging Photo": {
        "threshold": 0.20,
        "dilation": 5,
        "preserve_highres": True,
        "enhance_document": False,
        "description": "Balanced glare removal for glossy bottles, boxes, and e-commerce product shots.",
    },
    "Whiteboard & Laminated Document": {
        "threshold": 0.15,
        "dilation": 5,
        "preserve_highres": True,
        "enhance_document": True,
        "description": "Higher glare sensitivity + local CLAHE contrast boost to keep text crisp and readable.",
    },
    "Eyeglasses & Glass Surfaces": {
        "threshold": 0.18,
        "dilation": 6,
        "preserve_highres": True,
        "enhance_document": False,
        "description": "Slightly wider mask dilation to clean lens reflections and glossy edges cleanly.",
    },
    "Raw Paper Default (448px Output)": {
        "threshold": 0.20,
        "dilation": 5,
        "preserve_highres": False,
        "enhance_document": False,
        "description": "Direct UnReflectAnything v2 output without high-res detail compositing or post-processing.",
    },
}


@dataclass
class GlareAnalysisResult:
    """Container for all visual outputs and quantitative metrics."""

    original_rgb: np.ndarray          # uint8 [H, W, 3]
    diffuse_rgb: np.ndarray           # uint8 [H, W, 3]
    highlight_heatmap: np.ndarray     # uint8 [H, W, 3]
    specular_residual: np.ndarray     # uint8 [H, W, 3]
    comparison_card: np.ndarray       # uint8 [Hc, Wc, 3]
    metrics: Dict[str, float | str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Engine Wrapper
# ---------------------------------------------------------------------------

class GlareFreeEngine:
    """Singleton-friendly wrapper around UnReflectAnything v2 with CV post-processing."""

    def __init__(self, device: Optional[str] = None, auto_download: bool = True):
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.auto_download = auto_download
        self._model = None
        self.image_size: int = 448

    def load_model(self):
        """Lazy-load pretrained UnReflectAnything weights."""
        if self._model is not None:
            return self._model

        import unreflectanything

        try:
            self._model = unreflectanything.model(
                pretrained=True,
                device=self.device_str,
                verbose=True,
            )
        except FileNotFoundError:
            if not self.auto_download:
                raise
            print("[GlareFree] Pretrained weights not cached yet. Downloading from Hugging Face...")
            unreflectanything.download("weights")
            self._model = unreflectanything.model(
                pretrained=True,
                device=self.device_str,
                verbose=True,
            )

        self._model.eval()
        self.image_size = int(getattr(self._model, "image_size", 448))
        return self._model

    @staticmethod
    def _ensure_rgb_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
        if isinstance(image, Image.Image):
            arr = np.array(image.convert("RGB"))
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.shape[-1] == 4:
                arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    @staticmethod
    def _apply_highres_detail_compositing(
        original_rgb: np.ndarray,
        diffuse_up_rgb: np.ndarray,
        soft_mask: np.ndarray,
        dilation: int,
    ) -> np.ndarray:
        """
        Blend high-resolution original pixels outside glare regions with
        UnReflectAnything's diffuse reconstruction inside glare regions.
        Preserves razor-sharp text & textures on high-res photos.
        """
        h, w = original_rgb.shape[:2]
        # Dilate soft mask slightly at original resolution to cover glare halo
        scale = max(1.0, max(h, w) / 448.0)
        k_dil = max(3, int(round(max(1, dilation) * scale)))
        if k_dil % 2 == 0:
            k_dil += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
        expanded = cv2.dilate(soft_mask.astype(np.float32), kernel)

        # Smooth feathering so transitions have zero visible seams
        k_blur = max(7, int(round(11 * scale)))
        if k_blur % 2 == 0:
            k_blur += 1
        alpha = cv2.GaussianBlur(expanded, (k_blur, k_blur), 0)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]

        # Also incorporate residual-guided blending so subtle glare tints removed by model are kept
        orig_f = original_rgb.astype(np.float32)
        diff_f = diffuse_up_rgb.astype(np.float32)
        residual_mag = np.mean(np.clip(orig_f - diff_f, 0.0, 255.0), axis=-1) / 255.0
        residual_gate = np.clip(residual_mag * 3.5, 0.0, 1.0)
        residual_gate = cv2.GaussianBlur(residual_gate.astype(np.float32), (k_blur, k_blur), 0)[..., None]

        blend_alpha = np.maximum(alpha, residual_gate)
        composited = blend_alpha * diff_f + (1.0 - blend_alpha) * orig_f
        return np.clip(composited, 0, 255).astype(np.uint8)

    @staticmethod
    def _enhance_document_readability(rgb: np.ndarray) -> np.ndarray:
        """Gentle CLAHE in LAB luminance channel to make whiteboard/document ink pop."""
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_ch)
        merged = cv2.merge([l_enh, a_ch, b_ch])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    @staticmethod
    def _build_heatmap_overlay(original_rgb: np.ndarray, highlight_map: np.ndarray) -> np.ndarray:
        """Create an Inferno heatmap overlay highlighting detected specular glare."""
        norm_map = np.clip(highlight_map, 0.0, 1.0)
        heat_u8 = (norm_map * 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        # Blend stronger where glare probability is high
        weight = np.clip(norm_map * 0.85 + 0.15, 0.15, 0.90)[..., None]
        overlay = weight * heat_rgb.astype(np.float32) + (1.0 - weight) * original_rgb.astype(np.float32)
        return np.clip(overlay, 0, 255).astype(np.uint8)

    @staticmethod
    def _build_specular_residual(original_rgb: np.ndarray, diffuse_rgb: np.ndarray) -> np.ndarray:
        """Visualize the extracted specular reflection component (Input - Diffuse)."""
        diff = np.clip(original_rgb.astype(np.float32) - diffuse_rgb.astype(np.float32), 0.0, 255.0)
        # Mild contrast gain (2.2x) so subtle specular reflections are easy to inspect
        amplified = np.clip(diff * 2.2, 0.0, 255.0).astype(np.uint8)
        return amplified

    @staticmethod
    def _compute_metrics(
        original_rgb: np.ndarray,
        diffuse_rgb: np.ndarray,
        highlight_map: np.ndarray,
        threshold: float,
        latency_ms: float,
        device_str: str,
    ) -> Dict[str, float | str]:
        orig_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
        diff_gray = cv2.cvtColor(diffuse_rgb, cv2.COLOR_RGB2GRAY)

        # 1. Detected glare area from UnReflectAnything highlight head
        glare_coverage_pct = float(np.mean(highlight_map >= threshold) * 100.0)

        # 2. Clipped / over-saturated pixels (luminance >= 235)
        sat_before_pct = float(np.mean(orig_gray >= 235) * 100.0)
        sat_after_pct = float(np.mean(diff_gray >= 235) * 100.0)
        sat_reduction_rel = (
            ((sat_before_pct - sat_after_pct) / sat_before_pct * 100.0)
            if sat_before_pct > 1e-4
            else 0.0
        )

        # 3. Mean specular energy removed
        residual = np.clip(original_rgb.astype(np.float32) - diffuse_rgb.astype(np.float32), 0.0, 255.0)
        mean_specular_removed = float(np.mean(residual))

        # 4. Sharpness preservation (Laplacian variance ratio)
        lap_before = float(cv2.Laplacian(orig_gray, cv2.CV_64F).var())
        lap_after = float(cv2.Laplacian(diff_gray, cv2.CV_64F).var())
        sharpness_ratio = (lap_after / lap_before) if lap_before > 1e-4 else 1.0

        return {
            "glare_coverage_pct": round(glare_coverage_pct, 2),
            "saturated_before_pct": round(sat_before_pct, 2),
            "saturated_after_pct": round(sat_after_pct, 2),
            "saturation_reduction_pct": round(sat_reduction_rel, 1),
            "mean_specular_removed": round(mean_specular_removed, 2),
            "sharpness_ratio": round(sharpness_ratio, 2),
            "latency_ms": round(latency_ms, 1),
            "device": device_str.upper(),
            "resolution": f"{original_rgb.shape[1]}x{original_rgb.shape[0]}",
        }

    def process_image(
        self,
        image: Image.Image | np.ndarray,
        threshold: float = 0.20,
        dilation: int = 5,
        preserve_highres: bool = True,
        enhance_document: bool = False,
    ) -> GlareAnalysisResult:
        """Run full UnReflectAnything inference + CV analysis on a single RGB image."""
        model = self.load_model()
        original_rgb = self._ensure_rgb_uint8(image)
        orig_h, orig_w = original_rgb.shape[:2]

        # Prepare [1, 3, S, S] float32 tensor in [0, 1]
        resized_rgb = cv2.resize(
            original_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
        )
        tensor = (
            torch.from_numpy(resized_rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255.0)
            .to(model.device)
        )

        # Timed forward pass
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            out = model(
                tensor,
                threshold=float(threshold),
                dilation=int(dilation),
                return_dict=True,
            )

        if model.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Upsample diffuse prediction to original dimensions
        diffuse_t = out["diffuse"].detach().float().clamp(0.0, 1.0)
        diffuse_up = F.interpolate(
            diffuse_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        diffuse_rgb = (
            diffuse_up.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0
        ).round().astype(np.uint8)

        # Extract highlight probability map (fallback to residual if absent)
        hl_t = out.get("highlight")
        if hl_t is not None:
            hl_t = hl_t.detach().float()
            if hl_t.ndim == 3:
                hl_t = hl_t.unsqueeze(1)
            # Normalize logits via sigmoid if outside [0, 1]
            if hl_t.min() < 0.0 or hl_t.max() > 1.0:
                hl_t = torch.sigmoid(hl_t)
            hl_up = F.interpolate(
                hl_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
            highlight_map = hl_up.squeeze().cpu().numpy().astype(np.float32)
        else:
            res = np.mean(
                np.clip(original_rgb.astype(np.float32) - diffuse_rgb.astype(np.float32), 0, 255),
                axis=-1,
            )
            highlight_map = np.clip(res / (res.max() + 1e-5), 0.0, 1.0).astype(np.float32)

        # Optional custom extension 1: High-res detail-preserving compositing
        if preserve_highres and (orig_h > self.image_size or orig_w > self.image_size):
            diffuse_rgb = self._apply_highres_detail_compositing(
                original_rgb, diffuse_rgb, highlight_map, dilation=dilation
            )

        # Optional custom extension 2: Document / whiteboard readability boost
        if enhance_document:
            diffuse_rgb = self._enhance_document_readability(diffuse_rgb)

        heatmap_rgb = self._build_heatmap_overlay(original_rgb, highlight_map)
        residual_rgb = self._build_specular_residual(original_rgb, diffuse_rgb)
        metrics = self._compute_metrics(
            original_rgb, diffuse_rgb, highlight_map, threshold, latency_ms, self.device_str
        )
        card = build_four_panel_card(
            original_rgb, heatmap_rgb, residual_rgb, diffuse_rgb, metrics
        )

        return GlareAnalysisResult(
            original_rgb=original_rgb,
            diffuse_rgb=diffuse_rgb,
            highlight_heatmap=heatmap_rgb,
            specular_residual=residual_rgb,
            comparison_card=card,
            metrics=metrics,
        )


# ---------------------------------------------------------------------------
# Visual Export Helpers (LinkedIn 4-Panel Card & Animated Wipe Demo Video)
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "DejaVuSans-Bold.ttf",
        "arialbd.ttf",
        "Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def build_four_panel_card(
    original_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    residual_rgb: np.ndarray,
    diffuse_rgb: np.ndarray,
    metrics: Dict[str, float | str],
    panel_width: int = 540,
) -> np.ndarray:
    """Create a publication/LinkedIn-ready 2x2 technical breakdown image."""
    orig_h, orig_w = original_rgb.shape[:2]
    panel_h = max(240, int(round(panel_width * orig_h / max(1, orig_w))))
    pad = 16
    header_h = 64
    label_h = 34
    footer_h = 54

    canvas_w = pad * 3 + panel_width * 2
    canvas_h = header_h + pad * 3 + (panel_h + label_h) * 2 + footer_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(22)
    font_sub = _load_font(15)
    font_label = _load_font(16)

    draw.text(
        (pad, 14),
        "GlareFree Vision — UnReflectAnything (CVPR 2026 Oral)",
        fill=(248, 250, 252),
        font=font_title,
    )
    draw.text(
        (pad, 42),
        f"Resolution: {metrics.get('resolution', '-')}  |  Device: {metrics.get('device', '-')}  |  Inference: {metrics.get('latency_ms', '-')} ms",
        fill=(148, 163, 184),
        font=font_sub,
    )

    panels = [
        ("1. Input RGB (With Specular Glare)", original_rgb, (248, 113, 113)),
        ("2. Predicted Highlight Heatmap", heatmap_rgb, (251, 191, 36)),
        ("3. Extracted Specular Component (2.2x)", residual_rgb, (56, 189, 248)),
        ("4. UnReflected Diffuse Output", diffuse_rgb, (74, 222, 128)),
    ]

    for idx, (title, img_arr, accent) in enumerate(panels):
        row = idx // 2
        col = idx % 2
        x0 = pad + col * (panel_width + pad)
        y0 = header_h + pad + row * (panel_h + label_h + pad)

        # Label bar
        draw.rectangle([x0, y0, x0 + panel_width, y0 + label_h], fill=(30, 41, 59))
        draw.rectangle([x0, y0, x0 + 6, y0 + label_h], fill=accent)
        draw.text((x0 + 14, y0 + 8), title, fill=(241, 245, 249), font=font_label)

        # Panel image
        resized = cv2.resize(img_arr, (panel_width, panel_h), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(resized), (x0, y0 + label_h))

    # Metrics footer bar
    fy = canvas_h - footer_h
    draw.rectangle([0, fy, canvas_w, canvas_h], fill=(30, 41, 59))
    footer_text = (
        f"Glare Coverage: {metrics.get('glare_coverage_pct', 0)}%   |   "
        f"Clipped Pixels: {metrics.get('saturated_before_pct', 0)}% -> {metrics.get('saturated_after_pct', 0)}% "
        f"(-{metrics.get('saturation_reduction_pct', 0)}%)   |   "
        f"Sharpness Ratio: {metrics.get('sharpness_ratio', 1.0)}x"
    )
    draw.text((pad, fy + 18), footer_text, fill=(226, 232, 240), font=font_sub)

    return np.array(canvas)


def export_linkedin_wipe_video(
    original_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    diffuse_rgb: np.ndarray,
    output_path: Optional[str | Path] = None,
    fps: int = 30,
    max_width: int = 960,
) -> str:
    """
    Generate a smooth LinkedIn-ready MP4 animation:
      Phase 1: Input RGB -> Highlight Heatmap sweep
      Phase 2: Highlight Heatmap -> Glare-Free Diffuse sweep
      Phase 3: Direct Before / After wipe sweep (left-to-right & back)
    """
    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        output_path = tmp.name
        tmp.close()
    output_path = str(output_path)

    h, w = original_rgb.shape[:2]
    scale = min(1.0, max_width / max(1, w))
    vid_w = max(320, int(round(w * scale)) // 2 * 2)
    vid_h = max(240, int(round(h * scale)) // 2 * 2)

    img_orig = cv2.resize(original_rgb, (vid_w, vid_h), interpolation=cv2.INTER_AREA)
    img_heat = cv2.resize(heatmap_rgb, (vid_w, vid_h), interpolation=cv2.INTER_AREA)
    img_diff = cv2.resize(diffuse_rgb, (vid_w, vid_h), interpolation=cv2.INTER_AREA)

    def draw_banner(frame_rgb: np.ndarray, left_lbl: str, right_lbl: str, split_x: int) -> np.ndarray:
        frame = frame_rgb.copy()
        # Subtle top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (vid_w, 42), (15, 23, 42), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)

        cv2.putText(
            frame,
            left_lbl,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (248, 250, 252),
            2,
            cv2.LINE_AA,
        )
        if right_lbl:
            (tw, _), _ = cv2.getTextSize(right_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.putText(
                frame,
                right_lbl,
                (max(14, vid_w - tw - 14), 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (74, 222, 128),
                2,
                cv2.LINE_AA,
            )

        if 2 < split_x < vid_w - 2:
            cv2.line(frame, (split_x, 0), (split_x, vid_h), (255, 255, 255), 3)

        # Bottom watermark
        cv2.putText(
            frame,
            "GlareFree Vision | UnReflectAnything (CVPR 2026 Oral)",
            (14, vid_h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return frame

    frames: List[np.ndarray] = []

    def add_hold(img: np.ndarray, lbl: str, seconds: float):
        f = draw_banner(img, lbl, "", 0)
        for _ in range(int(fps * seconds)):
            frames.append(f)

    def add_wipe(img_a: np.ndarray, img_b: np.ndarray, lbl_a: str, lbl_b: str, seconds: float):
        n = max(10, int(fps * seconds))
        for i in range(n):
            t = i / (n - 1)
            # Smooth ease-in-out
            ease = 0.5 - 0.5 * np.cos(np.pi * t)
            x = int(round(ease * vid_w))
            comp = img_a.copy()
            if x > 0:
                comp[:, :x] = img_b[:, :x]
            frames.append(draw_banner(comp, lbl_b, lbl_a, x))

    # Build 7.5-second showcase sequence
    add_hold(img_orig, "BEFORE: Original Input (Specular Glare)", 1.0)
    add_wipe(img_orig, img_heat, "Original", "Detected Highlight Map", 1.5)
    add_hold(img_heat, "Predicted Specular Highlight Map", 0.7)
    add_wipe(img_heat, img_diff, "Highlight Map", "AFTER: UnReflected Output", 1.8)
    add_hold(img_diff, "AFTER: Glare-Free Diffuse Reconstruction", 1.2)
    add_wipe(img_orig, img_diff, "BEFORE (Original)", "AFTER (GlareFree)", 1.6)
    add_hold(img_diff, "AFTER: Glare-Free Diffuse Reconstruction", 1.0)

    # Prefer imageio+ffmpeg (H.264 browser/LinkedIn friendly), fallback to OpenCV mp4v
    try:
        import imageio.v2 as imageio

        imageio.mimsave(
            output_path,
            frames,
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=None,
        )
    except Exception:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (vid_w, vid_h))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()

    return output_path


def build_batch_collage(results: List[Tuple[str, GlareAnalysisResult]], max_cols: int = 2) -> np.ndarray:
    """Arrange multiple (Before | After) pairs into a single clean benchmark grid."""
    if not results:
        return np.zeros((200, 400, 3), dtype=np.uint8)

    cell_w = 420
    cell_h = 280
    pad = 14
    label_h = 30
    pair_w = cell_w * 2 + 6

    cols = min(max_cols, len(results))
    rows = int(np.ceil(len(results) / cols))
    canvas_w = pad + cols * (pair_w + pad)
    canvas_h = 56 + pad + rows * (cell_h + label_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(20)
    font_lbl = _load_font(14)

    draw.text(
        (pad, 16),
        "Batch Evaluation — Before vs After (UnReflectAnything, CVPR 2026 Oral)",
        fill=(248, 250, 252),
        font=font_title,
    )

    for idx, (name, res) in enumerate(results):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pair_w + pad)
        y0 = 56 + pad + r * (cell_h + label_h + pad)

        draw.rectangle([x0, y0, x0 + pair_w, y0 + label_h], fill=(30, 41, 59))
        caption = (
            f"{name[:28]}  |  Glare: {res.metrics['glare_coverage_pct']}%  |  "
            f"Clipped: -{res.metrics['saturation_reduction_pct']}%  |  {res.metrics['latency_ms']} ms"
        )
        draw.text((x0 + 10, y0 + 7), caption, fill=(226, 232, 240), font=font_lbl)

        before = cv2.resize(res.original_rgb, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        after = cv2.resize(res.diffuse_rgb, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(before), (x0, y0 + label_h))
        canvas.paste(Image.fromarray(after), (x0 + cell_w + 6, y0 + label_h))

    return np.array(canvas)
