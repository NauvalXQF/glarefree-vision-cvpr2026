"""
GlareFree Vision — Interactive Gradio Web Studio
Individual Computer Vision Project (UAS Replacement)
Built on: UnReflectAnything (CVPR 2026 Oral) — Rota et al.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from core import (
    DOMAIN_PRESETS,
    GlareAnalysisResult,
    GlareFreeEngine,
    build_batch_collage,
    export_linkedin_wipe_video,
)

ENGINE = GlareFreeEngine(auto_download=True)


def _discover_sample_images(limit: int = 6) -> List[List[str]]:
    """Find cached sample images (from `unreflectanything download --images`) or local ./samples."""
    candidates: List[Path] = []

    local_samples = Path(__file__).parent / "samples"
    if local_samples.exists():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            candidates.extend(sorted(local_samples.glob(ext)))

    try:
        import unreflectanything

        cache_dir = Path(unreflectanything.cache("images"))
        if cache_dir.exists():
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                candidates.extend(sorted(cache_dir.glob(ext)))
    except Exception:
        pass

    seen = set()
    examples: List[List[str]] = []
    for p in candidates:
        sp = str(p.resolve())
        if sp not in seen:
            seen.add(sp)
            examples.append([sp])
        if len(examples) >= limit:
            break
    return examples


def apply_preset(preset_name: str):
    cfg = DOMAIN_PRESETS.get(preset_name, DOMAIN_PRESETS["Product & Packaging Photo"])
    return (
        cfg["threshold"],
        cfg["dilation"],
        cfg["preserve_highres"],
        cfg["enhance_document"],
        f"**Preset Info:** {cfg['description']}",
    )


def format_metrics_markdown(metrics: dict) -> str:
    return (
        f"### Quantitative Glare Analysis\n"
        f"| Metric | Value |\n"
        f"| :--- | :---: |\n"
        f"| **Detected Glare Coverage** | `{metrics['glare_coverage_pct']}%` of image area |\n"
        f"| **Over-Saturated Pixels (Before → After)** | `{metrics['saturated_before_pct']}%` → `{metrics['saturated_after_pct']}%` (**-{metrics['saturation_reduction_pct']}%**) |\n"
        f"| **Mean Specular Energy Removed** | `{metrics['mean_specular_removed']}` / 255 |\n"
        f"| **Texture Sharpness Ratio (Laplacian)** | `{metrics['sharpness_ratio']}x` |\n"
        f"| **Inference Time / Device** | `{metrics['latency_ms']} ms` on `{metrics['device']}` |\n"
        f"| **Original Resolution** | `{metrics['resolution']}` |"
    )


def run_single_image(
    input_image: Optional[np.ndarray],
    threshold: float,
    dilation: int,
    preserve_highres: bool,
    enhance_document: bool,
):
    if input_image is None:
        raise gr.Error("Please upload an image with glare/specular reflections first.")

    result = ENGINE.process_image(
        input_image,
        threshold=threshold,
        dilation=int(dilation),
        preserve_highres=preserve_highres,
        enhance_document=enhance_document,
    )

    compare_out = (
        (result.original_rgb, result.diffuse_rgb)
        if hasattr(gr, "ImageSlider")
        else result.diffuse_rgb
    )
    metrics_md = format_metrics_markdown(result.metrics)

    return (
        compare_out,
        result.diffuse_rgb,
        result.highlight_heatmap,
        result.specular_residual,
        result.comparison_card,
        metrics_md,
        result,  # stored in gr.State for instant video export
    )


def generate_wipe_video(last_result: Optional[GlareAnalysisResult]):
    if last_result is None:
        raise gr.Error("Run 'Remove Glare' on an image first before exporting the demo video.")

    video_path = export_linkedin_wipe_video(
        original_rgb=last_result.original_rgb,
        heatmap_rgb=last_result.highlight_heatmap,
        diffuse_rgb=last_result.diffuse_rgb,
    )
    return video_path


def run_batch_benchmark(
    files: Optional[List[str]],
    threshold: float,
    dilation: int,
    preserve_highres: bool,
    enhance_document: bool,
):
    if not files:
        raise gr.Error("Upload 1 or more images to run the batch evaluation.")

    rows = []
    batch_results: List[Tuple[str, GlareAnalysisResult]] = []

    for f in files:
        path = Path(f.name if hasattr(f, "name") else str(f))
        img = Image.open(path).convert("RGB")
        res = ENGINE.process_image(
            img,
            threshold=threshold,
            dilation=int(dilation),
            preserve_highres=preserve_highres,
            enhance_document=enhance_document,
        )
        batch_results.append((path.name, res))
        rows.append(
            {
                "Image": path.name,
                "Resolution": res.metrics["resolution"],
                "Glare Area (%)": res.metrics["glare_coverage_pct"],
                "Clipped Before (%)": res.metrics["saturated_before_pct"],
                "Clipped After (%)": res.metrics["saturated_after_pct"],
                "Clipped Reduction (%)": res.metrics["saturation_reduction_pct"],
                "Sharpness Ratio": res.metrics["sharpness_ratio"],
                "Latency (ms)": res.metrics["latency_ms"],
            }
        )

    df = pd.DataFrame(rows)
    collage = build_batch_collage(batch_results, max_cols=2)
    return df, collage


def build_demo() -> gr.Blocks:
    has_slider = hasattr(gr, "ImageSlider")
    sample_examples = _discover_sample_images()

    css = """
    .header-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f766e 100%);
        padding: 20px 26px;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 14px;
    }
    .header-box h1 { margin: 0 0 6px 0; font-size: 1.75rem; color: #ffffff !important; }
    .header-box p { margin: 0; color: #cbd5e1 !important; font-size: 0.96rem; }
    """

    with gr.Blocks(title="GlareFree Vision — CVPR 2026 UnReflectAnything Studio") as demo:
        gr.HTML(f"<style>{css}</style>")
        gr.HTML(
            """
            <div class="header-box">
                <h1>GlareFree Vision — Smart Specular Highlight Removal Studio</h1>
                <p>
                    Individual Computer Vision Project built on <b>UnReflectAnything (CVPR 2026 Oral)</b>
                    by Rota et al. — with High-Resolution Detail-Preserving Compositing, Document Readability Enhancement,
                    Quantitative Glare Diagnostics &amp; One-Click Demo Video Export.
                </p>
            </div>
            """
        )

        last_result_state = gr.State(value=None)

        with gr.Tabs():
            # ===============================================================
            # TAB 1: SINGLE IMAGE STUDIO
            # ===============================================================
            with gr.Tab("Single Image Studio"):
                with gr.Row():
                    with gr.Column(scale=5):
                        input_img = gr.Image(
                            label="Upload Photo with Glare / Reflection (Product, Whiteboard, Glasses, Document)",
                            type="numpy",
                            height=360,
                        )
                        preset_dd = gr.Dropdown(
                            choices=list(DOMAIN_PRESETS.keys()),
                            value="Product & Packaging Photo",
                            label="Use-Case Preset",
                        )
                        preset_info = gr.Markdown(
                            f"**Preset Info:** {DOMAIN_PRESETS['Product & Packaging Photo']['description']}"
                        )

                        with gr.Accordion("Fine-Tune Model & Post-Processing Parameters", open=False):
                            threshold_sl = gr.Slider(
                                minimum=0.05,
                                maximum=0.60,
                                value=0.20,
                                step=0.01,
                                label="Highlight Detection Threshold (lower = catches softer glare)",
                            )
                            dilation_sl = gr.Slider(
                                minimum=0,
                                maximum=12,
                                value=5,
                                step=1,
                                label="Mask Dilation (px) — expands hole slightly around glare halo",
                            )
                            preserve_cb = gr.Checkbox(
                                value=True,
                                label="High-Res Detail-Preserving Compositing (keeps sharp text outside glare)",
                            )
                            doc_cb = gr.Checkbox(
                                value=False,
                                label="Whiteboard / Document Readability Boost (LAB CLAHE)",
                            )

                        run_btn = gr.Button("Remove Specular Glare", variant="primary", size="lg")

                        if sample_examples:
                            gr.Examples(
                                examples=sample_examples,
                                inputs=[input_img],
                                label="Sample Test Images (Click to Load)",
                            )

                    with gr.Column(scale=7):
                        if has_slider:
                            compare_view = gr.ImageSlider(
                                label="Interactive Before (Left) vs After (Right) — Drag the Handle!",
                                type="numpy",
                                height=420,
                            )
                        else:
                            compare_view = gr.Image(
                                label="Glare-Free Output",
                                type="numpy",
                                height=420,
                            )

                        metrics_out = gr.Markdown(
                            "Upload an image and click **Remove Specular Glare** to inspect real-time metrics."
                        )

                with gr.Row():
                    diffuse_out = gr.Image(label="Clean Diffuse Output (Downloadable)", type="numpy")
                    heatmap_out = gr.Image(label="Predicted Highlight Heatmap Overlay", type="numpy")
                    residual_out = gr.Image(label="Extracted Specular Light (2.2x)", type="numpy")

                with gr.Accordion("LinkedIn Demo Export (4-Panel Technical Card & Animated MP4 Video)", open=True):
                    with gr.Row():
                        card_out = gr.Image(
                            label="4-Panel Technical Breakdown Card (Ready to Download)",
                            type="numpy",
                        )
                        with gr.Column():
                            export_vid_btn = gr.Button(
                                "Generate Animated LinkedIn Wipe Video (MP4)",
                                variant="secondary",
                                size="lg",
                            )
                            video_out = gr.Video(
                                label="Animated Showcase Video (Before → Heatmap → After)"
                            )

                preset_dd.change(
                    fn=apply_preset,
                    inputs=[preset_dd],
                    outputs=[threshold_sl, dilation_sl, preserve_cb, doc_cb, preset_info],
                )

                run_btn.click(
                    fn=run_single_image,
                    inputs=[input_img, threshold_sl, dilation_sl, preserve_cb, doc_cb],
                    outputs=[
                        compare_view,
                        diffuse_out,
                        heatmap_out,
                        residual_out,
                        card_out,
                        metrics_out,
                        last_result_state,
                    ],
                )

                export_vid_btn.click(
                    fn=generate_wipe_video,
                    inputs=[last_result_state],
                    outputs=[video_out],
                )

            # ===============================================================
            # TAB 2: BATCH EXPERIMENT & BENCHMARK
            # ===============================================================
            with gr.Tab("Batch Experiment & Benchmark"):
                gr.Markdown(
                    "Upload multiple real-world photos (e.g., whiteboard, eyeglasses, glossy packaging, laminated ID/card) "
                    "to run a quantitative benchmark and generate a Before/After collage."
                )
                with gr.Row():
                    batch_files = gr.File(
                        label="Upload Multiple Images",
                        file_count="multiple",
                        file_types=["image"],
                    )
                    with gr.Column():
                        b_thr = gr.Slider(0.05, 0.60, value=0.20, step=0.01, label="Highlight Threshold")
                        b_dil = gr.Slider(0, 12, value=5, step=1, label="Mask Dilation (px)")
                        b_hr = gr.Checkbox(value=True, label="High-Res Detail-Preserving Compositing")
                        b_doc = gr.Checkbox(value=False, label="Document Readability Boost (CLAHE)")
                        batch_btn = gr.Button("Run Batch Evaluation", variant="primary")

                batch_table = gr.Dataframe(label="Quantitative Evaluation Table", interactive=False)
                batch_collage = gr.Image(label="Batch Before vs After Collage", type="numpy")

                batch_btn.click(
                    fn=run_batch_benchmark,
                    inputs=[batch_files, b_thr, b_dil, b_hr, b_doc],
                    outputs=[batch_table, batch_collage],
                )

            # ===============================================================
            # TAB 3: ABOUT & CVPR 2026 PAPER REFERENCE
            # ===============================================================
            with gr.Tab("About & CVPR 2026 Paper"):
                gr.Markdown(
                    """
                    ## Reference Paper — CVPR 2026 Oral
                    **Title:** *UnReflectAnything: RGB-Only Highlight Removal by Rendering Synthetic Specular Supervision*  
                    **Authors:** Alberto Rota, Mert Kiray, Mert Asim Karaoglu, Patrick Ruhkamp, Elena De Momi, Nassir Navab, Benjamin Busam  
                    **Venue:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (**CVPR 2026 Oral**)  
                    **Links:** [GitHub](https://github.com/alberto-rota/UnReflectAnything) · [arXiv:2512.09583](https://arxiv.org/abs/2512.09583) · [Project Page](https://alberto-rota.github.io/UnReflectAnything/)

                    ### How the Paper Works
                    1. **Virtual Highlight Synthesis (VHS):** Solves the scarcity of real paired glare/diffuse training data by synthesizing physically plausible specular reflections using monocular geometry, Fresnel-aware shading, and randomized lighting.
                    2. **Frozen ViT (DINOv3) Feature Extraction:** Extracts rich multi-scale semantic & spatial tokens from a single RGB image.
                    3. **Lightweight Highlight Localization Head:** Predicts a soft spatial highlight map marking glare-corrupted tokens.
                    4. **Token-Level Inpainting & Diffuse Decoding:** Repairs specular-corrupted feature tokens directly in latent feature space before decoding a clean, reflection-free diffuse image.

                    ### Custom Project Extensions Built Here (*GlareFree Vision*)
                    - **High-Resolution Detail-Preserving Compositing:** Native model inference runs at `448×448`; our feathered mask + residual-guided compositing restores full original pixel sharpness outside glare zones (crucial for readable whiteboard/document text).
                    - **Domain-Specific Presets & Document CLAHE Mode:** Tailored configurations for e-commerce product shots, classroom whiteboards, laminated cards, and eyeglasses.
                    - **Quantitative Diagnostics:** Automatically measures Glare Coverage (%), Clipped-Pixel Reduction (%), Specular Energy Removed, Texture Sharpness Ratio, and Latency.
                    - **Automated Demo Exporter:** Generates 4-panel technical cards (PNG) and animated Before→Heatmap→After wipe videos (MP4).

                    ```bibtex
                    @InProceedings{Rota_2026_CVPR,
                        author    = {Rota, Alberto and Kiray, Mert and Karaoglu, Mert Asim and Ruhkamp, Patrick and De Momi, Elena and Navab, Nassir and Busam, Benjamin},
                        title     = {UnReflectAnything: RGB-Only Highlight Removal by Rendering Synthetic Specular Supervision},
                        booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
                        month     = {June},
                        year      = {2026},
                        pages     = {241-250}
                    }
                    ```
                    """
                )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch GlareFree Vision Studio")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (ideal for Colab)")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args = parser.parse_args()

    demo = build_demo()
    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
