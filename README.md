<h1 align="center">Vibe-CADing</h1>

<p align="center">
  <img src="src/CAD_Harness/sdf/assets/gallery.gif" width="820" alt="Text-to-CAD gallery: gear, rook, mug, spring, gyroid, rocket, vase, chain">
</p>

<p align="center">
  <b>Text to 3D geometry, with geometry as code.</b><br>
  An LLM writes the shape as a program, the program runs, and errors go back to the LLM for repair.
</p>

<p align="center">
  <a href="https://masoudjafaripour.github.io/Vibe_CADing/"><img src="https://img.shields.io/badge/live%20demo-browser-2ea44f?style=flat-square" alt="Live demo"></a>
  <a href="src/CAD_Harness/cadquery/"><img src="https://img.shields.io/badge/CAD-CadQuery%20%7C%20build123d-d97757?style=flat-square" alt="CadQuery | build123d"></a>
  <a href="src/CAD_Harness/sdf/"><img src="https://img.shields.io/badge/SDF-GLSL-5b7cfa?style=flat-square" alt="GLSL SDF"></a>
  <a href="src/live_cad/"><img src="https://img.shields.io/badge/engine-C%2B%2B%20%E2%86%92%20WebAssembly-6f42c1?style=flat-square" alt="C++ to WebAssembly"></a>
  <a href="src/live_cad/"><img src="https://img.shields.io/badge/LLM-WebLLM%20on%20your%20GPU-e3a008?style=flat-square" alt="WebLLM"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-cb4b3f?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#what-it-is">Overview</a> ·
  <a href="#features">Features</a> ·
  <a href="#installation">Install</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#current-implementation-status">Status</a> ·
  <a href="#cad-generation-harness">CAD harness</a> ·
  <a href="#text--3d-character-animation">Animation</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#citation">Citation</a>
</p>

---

## What it is

**Vibe-CADing** turns text prompts into 3D geometry. Core idea: **geometry as code**. An LLM writes the shape as a program, the program runs, and errors go back to the LLM for repair.

* **LLM → code**: CadQuery / build123d (B-rep, STEP) and GLSL SDFs (rendered surfaces)
* **Voxel-based 3D generators**: Diffusion, VAE, VQ-VAE, AR models
* **Autoregressive PixelCNN-style 2D CAD layout generator**
* **Retrieval-Augmented Generation (RAG)** over open-source CAD libraries
* **Geometric feedback and manufacturability scoring**
* **LLM-powered multi-agent orchestration**: Planner / Retriever / Generator / Critic

These modules form an iterative, feedback-driven workflow for creating, refining, and reusing 3D CAD parts.

**What runs today:** the LLM writes geometry as code, the code is executed, and errors are fed back for repair:

* **LLM → CAD code → B-rep / STEP**: [CadQuery](src/CAD_Harness/cadquery/) and [build123d](src/CAD_Harness/build123d/) harnesses with execute-and-retry loops
* **LLM → GLSL signed distance function**: GPU-rendered implicit surfaces with PNG/GIF output and text-based refinement ([SDF](src/CAD_Harness/sdf/))
* **LLM → JSON spec → pythonOCC B-rep** for simple primitives ([B-rep](src/B-rep/))
* **Live text-to-CAD and assembly in the browser**: an open LLM on the visitor's GPU (WebLLM) picks a parametric part and its numbers, then connects parts by named ports; the C++ engine, compiled to WebAssembly, builds, checks and assembles them ([live CAD](src/live_cad/))
* **Text → 3D character animation**: AR and diffusion motion models, continuous and path-steered walking, rendered as a game-style character ([animation](#text--3d-character-animation))
* **Supporting demos**: text → image → SVG, PixelCNN 2D CAD grids, CLIP text/mesh retrieval ([status](#current-implementation-status))

---

## Features

### 🔶 3D Generative Models

* Voxel-based **diffusion models (DDPM)** for coarse-to-fine 3D synthesis
* **VAE / VQ-VAE** latent compression for efficient geometry modeling
* Optional **autoregressive 3D models** for conditional voxel generation
* Simple **3D U-Net** backbone for noise prediction

### 🔷 2D CAD Autoregressive Generator

* PixelCNN-style **masked convolutions** for sequence-free CAD grid modeling
* Generates **2D token grids** (sketch-like layouts)
* Export to **SVG/DXF** or **extrude → voxel → diffusion refinement**
* Future conditioning: **text, sketches, geometry constraints**

### 🧠 Multi-Agent Reasoning (Planner/Retriever/Generator/Critic)

* Planner: extracts specs and decomposes the user's intent
* Retriever: searches open-source CAD libraries via **text, vision, and geometric embeddings**
* Generator: produces candidate geometries using 2D/3D models
* Critic: evaluates manufacturability, symmetry, CoM, balance, structural validity

### 🎯 Feedback-Guided Refinement

* Symmetry scoring
* Center-of-mass / balance metrics
* Manufacturability heuristics (thin walls, overhangs, structure)
* Iterative correction loops driven by LLM agents

### 🗂 Retrieval-Augmented CAD (RAG)

* Retrieve nearest CAD examples (voxel/mesh/layout)
* Use retrieved shapes as priors, constraints, or templates
* Supports both **semantic** (text/vision) and **geometric** embedding search

---

## Roadmap

1. Voxel dataset generation (synthetic primitives + real CAD parts)
2. Train diffusion / VAE / VQ-VAE 3D models
3. Train PixelCNN CAD layout generator
4. Implement geometric + structural feedback scoring
5. Build the multi-agent (Planner/Retriever/Generator/Critic) loop
6. Text & sketch conditioning for all generative models
7. AR CAD grid → extrusion → diffusion refinement
8. Optional mesh branch: marching cubes → mesh diffusion
9. GUI-based interactive design agent

---

## Installation

```bash
pip install torch numpy matplotlib scikit-image open3d
```

Additional dependencies for AR CAD model:

```bash
pip install torchvision
```

> `requirements.txt` is currently empty — install per-module dependencies as listed in [Current Implementation Status](#current-implementation-status) below.

---

## Usage

### Diffusion / Voxel Models

* `train.py` – train diffusion model
* `sample.py` – generate new voxel parts
* `visualize.py` – render voxel grids or meshes

### AR CAD Model

* `ar_cad_train.py` – train PixelCNN CAD generator
* `ar_cad_sample.py` – generate CAD token grids
* Visualization via matplotlib / DXF / STL tools

---

## Folder Structure

```
vibe-cading/
├── data/               # voxel datasets, token grids, retrieved CAD
├── models/             # U-Net, VAE, VQ-VAE, PixelCNN
├── diffusion/          # DDPM scheduler + sampling
├── ar/                 # autoregressive CAD generator
├── feedback/           # symmetry / CoM / manufacturability scoring
├── agents/             # planner / retriever / generator / critic
├── retrieval/          # text/vision/geometry embeddings + search
├── train.py            # diffusion training
├── sample.py           # diffusion sampling
├── visualize.py        
├── ar_cad_train.py     # AR layout training
├── ar_cad_sample.py    # AR layout sampling
└── README.md
```

---

## Current Implementation Status

The sections above describe the target design. Below is the **actual state of the code in this repo** as of 2026-08-23, mapped to real file paths — some pieces are working end-to-end prototypes, others are stubs for future work.

| Module | File(s) | Status | Algorithm / Purpose |
|---|---|---|---|
| Text → Image → SVG | [src/pipeline/generator.py](src/pipeline/generator.py), [src/pipeline/postprocess.py](src/pipeline/postprocess.py) | ✅ Working | Stable Diffusion + ControlNet (Canny) turns a text prompt into an image; OpenCV Canny edge detection + contour tracing then vectorizes the image into an SVG. Entry point: [src/tests/run_pipeline.py](src/tests/run_pipeline.py) |
| AR 2D CAD generator | [src/AR/AR_CAD.py](src/AR/AR_CAD.py) | ✅ Working demo | PixelCNN-style masked convolutions (type A/B masks) model `p(grid) = Π p(cell \| cells above & left)` over a 2D grid of discrete CAD cell tokens, trained here on random dummy data; samples new grids autoregressively cell-by-cell |
| LLM → B-Rep (text-to-CAD) | [src/B-rep/LLM_B_rep.py](src/B-rep/LLM_B_rep.py) | ✅ Working demo | Qwen2.5-3B-Instruct converts a text prompt into a structured JSON CAD spec (e.g. `{"type":"cube","size":5}`); pythonOCC (OpenCascade) builds sketch → wire → face → extruded solid B-rep and displays it |
| B-Rep primitive example | [src/B-rep/example_B_rep.py](src/B-rep/example_B_rep.py) | ✅ Working demo | Hand-written pythonOCC pipeline: rectangle sketch → wire → face → prism extrusion → export to `.step`/`.igs` (sample outputs in [src/B-rep/results/](src/B-rep/results/)) |
| CAD generation harness | [src/CAD_Harness/](src/CAD_Harness/) | ✅ Working demo | LLM writes CadQuery/build123d code → executes in a subprocess → STEP export; failures feed the traceback back into the prompt and retry (CADCodeVerify-style). Verified with Qwen3-8B on a simple cube and a mounting plate with holes + fillets |
| LLM → SDF (GLSL) | [src/CAD_Harness/sdf/](src/CAD_Harness/sdf/) | ✅ Working demo | LLM writes a GLSL signed distance function → headless GPU sphere tracer (moderngl/EGL) renders PNG + turntable GIF; compile/framing errors fed back for repair; text-based refinement. Verified with GPT-4o; small local Qwen models give poor shapes |
| Geometry engine (C++) | [src/geometry_engine/](src/geometry_engine/) | ✅ Working | SDF → watertight STL via marching cubes in C++ (pybind11 module `vibecad_geom`), with volume / watertight / genus checks; `demo.py --stl` turns LLM-written GLSL shapes into 3D-printable meshes, ~100× faster than pure Python |
| Motion engine (C++) | [src/geometry_engine/](src/geometry_engine/), [src/animation/](src/animation/) | ✅ Working | C++ forward kinematics, two-bone IK foot locking and motion metrics (module `vibecad_motion`, equal to the NumPy code to 1e-12, 8–341× faster) and BVH export of procedural / AR / DDPM clips for Blender, Maya and Unity |
| Live CAD v2, fast (beta) | [src/live_cad_fast/](src/live_cad_fast/) | 🧪 Beta, next to v1 | A switch on the website: a C++ keyword selector sends only the matching part types (prompt 2,864 → 828 tokens), a smaller context window (−0.3 GB GPU memory), a model picked for the device, the C++ engine in a Web Worker and viewers paused while the model runs. Same accuracy as v1 within one held-out prompt |
| Text-to-motion inference (C++, browser) | [src/geometry_engine/src/motion_models.cpp](src/geometry_engine/src/motion_models.cpp), [src/animation/test_motion_models.py](src/animation/test_motion_models.py) | ✅ Working | The AR Transformer (KV cache) and the DDPM U-Net + sampler re-implemented in plain C++, matching PyTorch to ~1e-6; AR 3.5× faster than PyTorch on one thread; compiled to WebAssembly so the website turns typed text into motion in the browser |
| Printability analyzer (C++) | [src/geometry_engine/](src/geometry_engine/), [src/pipeline/validator.py](src/pipeline/validator.py) | ✅ Working | Wall thickness (exact distance transform + morphological opening), floating parts, overhangs, bed contact, build volume; `check_print.py` verdicts and `demo.py --print-check`, which feeds problems back to the LLM for repair; validates any STL |
| Mesh processing + glTF (C++) | [src/geometry_engine/](src/geometry_engine/) | ✅ Working | QEM simplification that keeps holes and separate parts (~10× fewer triangles, volume within 1%), Taubin denoising, coloured glTF export (colours sampled from `sdf_color()` on the GPU); the website shows all 8 gallery shapes as rotatable 3D models |
| Planner: one sentence to an assembly (beta) | [src/planner/](src/planner/), [plan.cpp](src/geometry_engine/src/plan.cpp) | 🧪 Beta | Qwen3.5-4B in the browser breaks an object into parts, places the key points where they meet, makes each part and reviews the result; the C++ engine checks sizes, gaps and collisions after every step and sends problems back. Bikes: 8/8 phrasings recognisable, 6/8 without a gap or collision. Other objects often get the layout wrong |
| Live text-to-CAD + assembly (browser) | [src/live_cad/](src/live_cad/), [src/geometry_engine/src/families.cpp](src/geometry_engine/src/families.cpp), [assembly.cpp](src/geometry_engine/src/assembly.cpp) | ✅ Working | Qwen3-4B (4-bit, WebLLM) fills one of 15 parametric part families (bolts with real threads, gears, flanges, …) and writes mates between ports; C++ in WebAssembly expands, meshes, checks printability, places parts (incl. "a bolt in every hole"), detects collisions and feeds problems back. Edits by instruction ("remove the nuts") and a per-browser library of parts. Evaluated: 12/12 parts, 11/12 held-out, 8/8 part edits, 7/8 assemblies, 5/5 assembly edits |
| CLIP text/image retrieval | [src/CLIP/text2cad_clip.py](src/CLIP/text2cad_clip.py) | ✅ Working demo | Encodes a text query and rendered mesh images with CLIP ViT-B/32, ranks meshes by cosine similarity for retrieval-augmented CAD reuse |
| Multi-agent orchestration | [src/Agentic/multi_agent_cad.py](src/Agentic/multi_agent_cad.py) | 🚧 Prototype (not runnable as-is) | LangChain + LangGraph Planner → Retriever → Generator → Critic loop with a conditional edge that loops back to the planner until the critic approves; uses outdated LangChain/LangGraph APIs and needs a pre-built FAISS index (`cad_index`) |
| B-Rep RAG retrieval | [src/B-rep/B_rep_Retrieval.py](src/B-rep/B_rep_Retrieval.py) | 📝 Empty stub | Intended: encode B-rep topology/geometry, store embeddings, retrieve similar CAD models |
| CVAE model | [src/CVAE/model_cvae.py](src/CVAE/model_cvae.py) | 📝 Empty stub | Conditional VAE for latent 3D geometry compression |
| Diffusion backbone | [src/models/diffusion.py](src/models/diffusion.py) | 📝 Empty stub | Planned 3D U-Net / DDPM wrapper for voxel diffusion |
| AR training script | [src/AR/train_text2cad_ar.py](src/AR/train_text2cad_ar.py) | 📝 Empty stub | Planned text-conditioned AR CAD training loop |
| Pipeline validator/retrainer | [src/pipeline/validator.py](src/pipeline/validator.py), [src/pipeline/retrainer.py](src/pipeline/retrainer.py) | 📝 Empty stub | Planned manufacturability validation and feedback-driven retraining |
| Web app | [src/webapp/interface.py](src/webapp/interface.py) (Gradio), [src/webapp/main.py](src/webapp/main.py) (FastAPI) | 📝 Empty stub | Planned web UI / API for the pipeline |
| Streamlit demo | [src/vibe-cading-demo/streamlit_app.py](src/vibe-cading-demo/streamlit_app.py), [visualize.py](src/vibe-cading-demo/visualize.py) | 🚧 Prototype (not runnable as-is) | Streamlit UI that loads canned `.npy` voxel grids (files not included) and renders them with matplotlib `ax.voxels`; `visualize.py` is missing its `streamlit` import |
| Notebooks | [src/notebooks/](src/notebooks/) | 📝 Empty | Placeholders for diffusion testing and SVG conversion experiments |
| Data | [data/prompts.jsonl](data/prompts.jsonl) | 📝 Empty | Placeholder for prompt dataset |
| DVC pipeline | [dvc.yaml](dvc.yaml) | ✅ Present | Single `generate` stage running `python run_pipeline.py` |
| Text → 3D character animation | [src/animation/](src/animation/) | ✅ Working demo (synthetic data) | 18-joint skeleton + FK; text-conditioned AR Transformer and DDPM over joint rotations, trained on procedural motions; a second DDPM conditioned on past frames and a 2D root path for continuous, steerable walking; game-style SDF character renderer. See [Text → 3D Character Animation](#text--3d-character-animation) |

## Commands to Run

```bash
# 1. Text → Image → SVG pipeline (needs: torch, diffusers, pillow, opencv-python, svgwrite; GPU recommended)
python -m src.tests.run_pipeline

# 2. Autoregressive PixelCNN CAD grid generator (needs: torch, matplotlib)
python src/AR/AR_CAD.py

# 3. LLM (Qwen2.5) → CAD spec → B-Rep solid (needs: torch, transformers, pythonocc-core)
python src/B-rep/LLM_B_rep.py

# 4. B-Rep primitive example → STEP/IGES export (needs: pythonocc-core)
python src/B-rep/example_B_rep.py

# 5. CLIP-based text/mesh retrieval (needs: torch, clip, pillow)
python src/CLIP/text2cad_clip.py

# 6. LLM -> CadQuery code -> STEP file, retrying on execution errors (needs: cadquery, transformers, torch)
cd src/CAD_Harness/cadquery && python3 -c "
from harness import run_harness
from qwen_llm import qwen_llm
print(run_harness('a cube of size 5', qwen_llm, output_path='cube.step'))
"

# 7. LLM -> GLSL SDF -> PNG + GIF (needs: moderngl, numpy, pillow; GPU with OpenGL 3.3)
cd src/CAD_Harness/sdf && python demo.py --example snowman --gif   # no LLM
python demo.py --backend openai --model gpt-4o --prompt "a stylized dragon" --gif

# 8. Text -> 3D character animation: AR + DDPM, then controllable DDPM (needs: torch, matplotlib, pillow; moderngl to render)
cd src/animation && python generate_motion.py && python control.py
python render_character.py outputs/*.npz --compare

# DVC-tracked pipeline stage
dvc repro generate
```

Docker: the [Dockerfile](Dockerfile) sets up a `python:3.10` base image with `/app` as the working directory (dependency install and entrypoint are not yet defined — add them if containerizing).

For the B-Rep + LLM sub-pipeline specifically, see [src/B-rep/README.md](src/B-rep/README.md) for its own architecture notes.

---

## CAD Generation Harness

[src/CAD_Harness/](src/CAD_Harness/) is a minimal generate → execute → retry loop for LLM-to-CAD: an LLM (Qwen3-8B, or any `str -> str` callable) writes CadQuery or build123d Python code, the code runs in a subprocess and exports a STEP file, and on failure the traceback is fed back into the prompt for a fix (CADCodeVerify-style, up to `max_retries`). Two kernel variants, [cadquery/](src/CAD_Harness/cadquery/) and [build123d/](src/CAD_Harness/build123d/), kept in separate venvs since they pull in conflicting OCP builds. See [src/CAD_Harness/README.md](src/CAD_Harness/README.md) for the diagram and full commands.

Example — "a 40x20x5mm mounting plate with two 4mm holes and 2mm filleted corners", generated and verified through the harness:

![Mounting plate example](src/CAD_Harness/cadquery/plate_preview.png)

### SDF variant (GLSL implicit surfaces)

[src/CAD_Harness/sdf/](src/CAD_Harness/sdf/) uses the same loop, but the LLM writes the shape as a GLSL **signed distance function** instead of B-rep code. A headless GPU sphere tracer renders it to PNG and a turntable GIF, and you can refine the result with text ("make the wings larger"). This suits organic, blended forms, but it is visual geometry, not dimensioned CAD (no STEP export). See its [README](src/CAD_Harness/sdf/README.md) for setup and commands.

<img src="src/CAD_Harness/sdf/assets/dragon_gpt4o.gif" width="280" alt="GPT-4o dragon">

*GPT-4o: "A stylized dragon made of smooth geometric primitives", then "Make the wings larger". The result is 1.8 KB of GLSL.*

**Text-to-CAD gallery:** eight prompts (gear, chess rook, mug, spring, gyroid lattice, rocket, twisted vase, interlocked chain), each turned into GLSL, validated, rendered and exported as a watertight STL. See the [SDF README](src/CAD_Harness/sdf/README.md#text-to-cad-gallery).

<img src="src/CAD_Harness/sdf/assets/gallery.gif" width="560" alt="Text-to-CAD gallery">

---

## Text → 3D Character Animation

[src/animation/](src/animation/) turns text into 3D character motion with AR and diffusion models over an 18-joint skeleton, rendered as a game-style SDF character.
A second DDPM, conditioned on past frames and a 2D root path, generates continuous walks that follow "walk straight / turn left / turn right" paths to within 2–4 cm (details in [src/animation/README.md](src/animation/README.md)).

![Trajectory-conditioned walking: straight, left, right](src/animation/assets/trajectory_compare.webp)

---

## Citation

If you use **Vibe-CADing** in research or projects, please cite:

**Plain text:**

Masoud Jafaripour. *Vibe-CADing: Conditional CAD Generation and Retrieval for a Text-to-CAD Design Pipeline*. GitHub, 2025.

**BibTeX:**
```
@misc{vibecading2025,
author       = {Jafaripour, Masoud},
title        = {Vibe-CADing: Conditional CAD Generation and Retrieval for a Text-to-CAD Design Pipeline},
year         = {2025},
howpublished = {[https://github.com/Masoudjafaripour/Vibe_CADing}](https://github.com/Masoudjafaripour/Vibe_CADing}),
}
```
## License

MIT License

---

### Maintainer

**Masoud Jafaripour**
