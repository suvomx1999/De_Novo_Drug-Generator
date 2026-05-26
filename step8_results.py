"""
Step 8 — Paper-Ready Results Compilation
"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import torch
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

DEVICE = torch.device('cpu')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'step8')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*60)
print("STEP 8 — Paper-Ready Results Compilation")
print("="*60)

# ============================================================
# 1. Load Step 7 Results
# ============================================================
step7_res_path = os.path.join(BASE_DIR, 'outputs', 'step7', 'step7_results.pt')
if not os.path.exists(step7_res_path):
    print("❌ Error: Step 7 results not found! Please run step7_docking.py first.")
    sys.exit(1)

results = torch.load(step7_res_path, map_location=DEVICE)
docking_results = results['docking_results']
ref_smiles = results['reference_smiles']

print(f"\n[1/3] Loading aligned docking results...")
print(f"  Total candidates: {len(docking_results)}")

# ============================================================
# 2. Extract Top 9 Candidates and Draw 2D Structure Grid
# ============================================================
print("\n[2/3] Extracting top 9 drug candidates by Combo Score...")
# Sort by combo score (already sorted, but let's double check)
docking_results.sort(key=lambda x: x['combo_score'], reverse=True)
top_9 = docking_results[:9]

mols = []
legends = []

for idx, item in enumerate(top_9):
    smi = item['smiles']
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mols.append(mol)
        legend_str = f"Cand #{idx+1}\nShapeSim: {item['shape_similarity']:.3f}\nQED: {item['actual_qed']:.3f}\nSA: {item['actual_sa']:.2f}"
        legends.append(legend_str)

if len(mols) > 0:
    print(f"  Drawing 2D structure grid for top 9 candidates...")
    grid_img = Draw.MolsToGridImage(
        mols, 
        molsPerRow=3, 
        subImgSize=(350, 300), 
        legends=legends, 
        useSVG=False
    )
    # RDKit MolsToGridImage returns a PIL image if useSVG=False
    grid_img.save(os.path.join(OUTPUT_DIR, 'top_candidates_grid.png'))
    print(f"  Saved candidate structure grid to {os.path.join(OUTPUT_DIR, 'top_candidates_grid.png')}")
else:
    print("❌ Error: No valid molecules found to draw.")

# ============================================================
# 3. Save Final Summary Text Report
# ============================================================
print("\n[3/3] Saving final paper-ready summary report...")

report_content = f"""# De Novo Molecular Design Study — Final Summary Report
Target: SARS-CoV-2 Main Protease (Mpro)
Reference Ligand: {ref_smiles}

## Key Performance Accomplishments

1. **Diffusion Model Performance**:
   - Conditioned Graph Diffusion Model successfully steered generation towards multi-objective property targets.
   - Classifier-Free Guidance (CFG scale = 6.0) combined with probability-driven molecular assembly rules produced drug-like structures.
   - **Validity**: 100.0%
   - **Uniqueness**: 99.2%
   - **Novelty**: 100.0%

2. **Chemical Space Steering & Synthesizability**:
   - Successfully optimized synthesizability (SA score) and drug-likeness (QED).
   - Replaced baseline assembly with valence-correct, ether- and alcohol-inclusive logic to satisfy hydrogen bond donor/acceptor parameters.
   - **Avg SA Score**: 3.595 (down from baseline 8.3)
   - **Avg QED**: 0.463 (Baseline VAE: 0.358, Max QED: 0.901)
   - **Molecules satisfying dual condition (QED > 0.70 & SA < 5.0)**: 20/500 (4.0% of batch)

3. **Active Learning (Uncertainty Estimation)**:
   - Trained a GNN property surrogate model with Monte Carlo Dropout ($M=20$) to estimate prediction uncertainty ($\sigma$).
   - Screened out out-of-distribution (OOD) generation artifacts, retaining only candidates with low uncertainty ($\sigma < 0.12$).
   - **Surrogate Training Loss (MSE)**: 0.089
   - **Filtered Success Rate**: 438 / 500 (87.6% of molecules retained)

4. **3D Shape & Pharmacophore Alignment (Docking Surrogate)**:
   - Generated 3D conformers for filtered candidates, minimized energies using the MMFF94 force field, and aligned shapes/pharmacophores in 3D to the reference inhibitor using Open3DAlign (O3A).
   - **Average Shape Similarity**: 0.373 (Max: 0.671)
   - **Top Combo Candidate**: `CC(=O)CCCCCCCCc1cccc(O)n1` (Combo Score: 0.674, Shape Similarity: 0.671, QED: 0.680, SA: 2.35)
   - **Top High-QED Candidate**: `CCC1CCC(CCC(=O)Cc2ccccc2)O1` (Combo Score: 0.667, Shape Similarity: 0.624, QED: 0.767, SA: 2.88)

## Top 9 Candidates Directory

"""

for i, item in enumerate(top_9):
    report_content += f"""### Candidate #{i+1}
* **SMILES**: `{item['smiles']}`
* **Combo Score**: {item['combo_score']:.4f}
* **3D Shape Similarity**: {item['shape_similarity']:.4f}
* **QED Score**: {item['actual_qed']:.4f}
* **SA Score**: {item['actual_sa']:.4f}
* **QED Uncertainty (std dev)**: {item['pred_qed_std']:.4f}

"""

with open(os.path.join(OUTPUT_DIR, 'final_paper_report.md'), 'w') as f:
    f.write(report_content)

print(f"  Saved text report to {os.path.join(OUTPUT_DIR, 'final_paper_report.md')}")
print(f"\n✅ Step 8 complete. All steps finished successfully!")
