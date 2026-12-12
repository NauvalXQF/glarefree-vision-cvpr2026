# GlareFree Vision — Smart Specular Highlight Removal Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NauvalXQF/glarefree-vision-cvpr2026/blob/main/GlareFree_Vision_Colab.ipynb)
[![Paper: CVPR 2026 Oral](https://img.shields.io/badge/CVPR%202026-Oral%20Reference-B31B1B)](https://arxiv.org/abs/2512.09583)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)](https://www.gradio.app/)

An individual Computer Vision project (Final Exam / UAS Replacement) built on top of the **CVPR 2026 Oral** paper:

> **UnReflectAnything: RGB-Only Highlight Removal by Rendering Synthetic Specular Supervision**  
> Alberto Rota, Mert Kiray, Mert Asim Karaoglu, Patrick Ruhkamp, Elena De Momi, Nassir Navab, Benjamin Busam  
> *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026, Oral)*  
> [Paper (arXiv:2512.09583)](https://arxiv.org/abs/2512.09583) · [Official GitHub](https://github.com/alberto-rota/UnReflectAnything) · [Project Page](https://alberto-rota.github.io/UnReflectAnything/)

---

## Project Overview

Specular reflections and glare frequently ruin real-world photographs—such as classroom whiteboards, laminated documents, eyeglasses, and glossy product packaging. **GlareFree Vision** wraps the pretrained **UnReflectAnything v2** model into an interactive web studio with practical Computer Vision engineering extensions:

1. **Interactive Before / After Studio (`Gradio`)** — Live comparison slider, highlight probability heatmap overlay, and extracted specular residual visualization.
2. **High-Resolution Detail-Preserving Compositing** — Native ViT inference runs at `448×448`; our feathered highlight-mask + residual-guided compositing restores full original pixel sharpness outside glare regions (preventing text blur on high-res whiteboards/documents).
3. **Domain Presets & Readability Mode** — Tuned presets for *Product & Packaging*, *Whiteboard & Laminated Documents* (with LAB CLAHE local contrast enhancement), and *Eyeglasses / Glass Surfaces*.
4. **Quantitative Glare Diagnostics** — Measures Detected Glare Coverage (%), Over-Saturated/Clipped Pixel Reduction (%), Mean Specular Energy Removed, Texture Sharpness Ratio (Laplacian variance), and Inference Latency (ms).
5. **One-Click Demo Exporter** — Generates a 4-panel technical breakdown card (`PNG`) and an animated `Before → Highlight Heatmap → After` wipe video (`MP4`) ready for LinkedIn showcases.
6. **Batch Evaluation Tab** — Evaluates multiple real-world photos simultaneously and exports a quantitative table + side-by-side comparison collage.

---

## Quick Start (Recommended: Google Colab Free T4 GPU)

No local NVIDIA GPU is required:

1. Open [Google Colab](https://colab.research.google.com/) and upload `GlareFree_Vision_Colab.ipynb`.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**.
4. Open the generated `https://xxxx.gradio.live` link to use the interactive web studio.

## Local Setup (Python 3.11 / 3.12 Recommended)

```bash
pip install -r requirements.txt
unreflectanything download --weights
unreflectanything download --images
python app.py
```

Then open `http://localhost:7860` in your browser.

---

## Project Structure

```text
glarefree-vision-cvpr2026/
├── core.py                       # UnReflectAnything engine, high-res compositing, metrics & MP4/PNG exporters
├── app.py                        # Interactive Gradio Web Studio (Single Image, Batch Benchmark, Paper Reference)
├── GlareFree_Vision_Colab.ipynb  # Self-contained 1-click Google Colab notebook (T4 GPU)
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## Citation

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
