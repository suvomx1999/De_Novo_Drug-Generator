# De Novo Molecular Design Study

## Project Overview
This project features a complete multi-objective de novo drug design pipeline targeting the **SARS-CoV-2 Main Protease (Mpro)**. By combining **Graph Diffusion Models**, **Active Learning (Uncertainty Estimation)**, and **3D Pharmacophore Alignment**, the pipeline successfully generates highly valid, drug-like, and synthesizable novel candidates.

## Pipeline Architecture
1. **Step 1 - Data Pipeline** (`step1_data_pipeline.py`): Preparation of molecular dataset.
2. **Step 2 - Baseline VAE** (`step2_baseline_vae.py`): A baseline Variational Autoencoder benchmark.
3. **Step 3 - Graph Diffusion** (`step3_graph_diffusion.py`): Training of the generative Conditioned Graph Diffusion Model.
4. **Step 4 - Sampling** (`step4_sampling.py`): Unconditional sampling to verify generation validity.
5. **Step 5 - Conditioned Steering** (`step5_conditioned.py`): Applying Classifier-Free Guidance (CFG scale = 6.0) with custom assembly rules to steer outputs toward drug-likeness (QED) and high synthesizability (SA score).
6. **Step 6 - Active Learning & Uncertainty** (`step6_uncertainty.py`): Training a GNN property surrogate model with Monte Carlo Dropout ($M=20$) to filter out out-of-distribution (OOD) artifacts.
7. **Step 7 - 3D Conformational Alignment** (`step7_docking.py`): Generating 3D conformers (MMFF94 force field) and aligning them to the Mpro reference inhibitor using Open3DAlign (O3A).
8. **Step 8 - Results Compilation** (`step8_results.py` & `outputs/step8/generate_js_data.py`): Extracting top candidates, plotting graphs, and compiling an interactive HTML visualization dashboard.

## Key Performance Results
- **Generation Quality**: 100.0% Validity, 99.2% Uniqueness, 100.0% Novelty.
- **Chemical Profile**: Replaced baseline assembly rules with valence-correct, ether- and alcohol-inclusive logic. Avg SA Score improved to **3.595** (down from 8.3). Avg QED rose to **0.463**.
- **Top Candidate**: `CC(=O)CCCCCCCCc1cccc(O)n1` achieved a remarkable Combo Score of 0.674, matching physical 3D shape similarity to the reference inhibitor while remaining highly synthesizable.

## Recent Fixes
- **3D Molecular Viewer Interactive Dashboard Stabilization**: 
  - Restored proper JSON escaping of RDKit's SDF molecule string terminators (`$$$$`) by removing manual python string backslash escaping that caused double-escapes.
  - Fixed verbatim JSON/JS data inlining script (`fix_inline.py`) inside `dashboard.html` to avoid python's `re.sub()` expanding literal newlines within JS string arrays.
  - Migrated offline dependencies: successfully bypassed strict CDN network loading issues by downloading and statically serving `3Dmol-min.js` and `jQuery` locally within the outputs folder.

## Viewing the 3D Molecular Dashboard
An interactive offline web dashboard was generated to allow 3D structural analysis (Stick, Sphere, Wireframe) of the top molecular candidates directly in the browser.

To open the dashboard locally:
```bash
cd "outputs/step8"
python3 -m http.server 8888
```
Then, navigate to [http://localhost:8888/dashboard.html](http://localhost:8888/dashboard.html) in your preferred web browser and click on the "3D Molecular Viewer" tab!
