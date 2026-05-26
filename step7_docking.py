"""
Step 7 — Docking Evaluation / 3D Shape and Pharmacophore Alignment
"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdShapeHelpers
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

DEVICE = torch.device('cpu')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'step7')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*60)
print("STEP 7 — 3D Shape and Pharmacophore Alignment (Docking Evaluation)")
print("="*60)

# ============================================================
# 1. Setup Reference Ligand
# ============================================================
# Target: SARS-CoV-2 Main Protease (Mpro)
# Reference non-covalent inhibitor SMILES
REF_SMILES = "CC(=O)NC1=CC=C(C=C1)C(=O)N2CC3=CC=CC=C3C2"

print(f"\n[1/4] Preparing 3D conformation for Reference Ligand...")
print(f"  SMILES: {REF_SMILES}")
ref_mol = Chem.MolFromSmiles(REF_SMILES)
ref_mol = Chem.AddHs(ref_mol)

# Generate 3D coordinates
embed_status = AllChem.EmbedMolecule(ref_mol, randomSeed=42)
if embed_status != 0:
    print("❌ Error: Failed to embed reference molecule in 3D.")
    sys.exit(1)

# Optimize geometry using MMFF94 force field
opt_status = AllChem.MMFFOptimizeMolecule(ref_mol)
ref_mol_nobh = Chem.RemoveHs(ref_mol)  # keep a copy without Hs for alignment calculations
print("  Reference ligand 3D conformation successfully generated & optimized.")

# ============================================================
# 2. Load Filtered Generated Molecules from Step 6
# ============================================================
print("\n[2/4] Loading active-learning filtered molecules from Step 6...")
step6_res_path = os.path.join(BASE_DIR, 'outputs', 'step6', 'step6_results.pt')
if not os.path.exists(step6_res_path):
    print("❌ Error: Step 6 results not found! Please run step6_uncertainty.py first.")
    sys.exit(1)

step6_results = torch.load(step6_res_path, map_location=DEVICE)
filtered_data = step6_results['filtered_data']
print(f"  Loaded {len(filtered_data)} molecules passing the uncertainty filter.")

# ============================================================
# 3. 3D Conformation Generation, Minimization & Alignment
# ============================================================
print("\n[3/4] Generating 3D conformations and aligning to reference...")

aligned_mols = []
docking_results = []
t0 = time.time()

for idx, item in enumerate(filtered_data):
    smi = item['smiles']
    mol = Chem.MolFromSmiles(smi)
    if mol is None: continue
    
    # 1. Add Hydrogens for 3D embedding
    mol_hs = Chem.AddHs(mol)
    
    # 2. Embed molecule in 3D
    status = AllChem.EmbedMolecule(mol_hs, randomSeed=idx, maxAttempts=500)
    if status != 0:
        continue  # skip if we cannot embed
        
    # 3. Optimize conformation using MMFF94
    try:
        AllChem.MMFFOptimizeMolecule(mol_hs)
    except:
        pass  # proceed even if optimization fails
        
    # 4. Remove Hs for shape alignment
    mol_aligned = Chem.RemoveHs(mol_hs)
    
    # 5. Open3DAlign (O3A) - aligns pharmacophoric features in 3D
    try:
        pyMP = AllChem.MMFFGetMoleculeProperties(mol_aligned)
        refMP = AllChem.MMFFGetMoleculeProperties(ref_mol_nobh)
        o3a = rdMolAlign.GetO3A(mol_aligned, ref_mol_nobh, pyMP, refMP)
        o3a.Align()  # This rotates the conformation of mol_aligned to best align to ref_mol_nobh
        
        # Calculate Shape Tanimoto Similarity (1.0 - ShapeTanimotoDist)
        shape_dist = rdShapeHelpers.ShapeTanimotoDist(mol_aligned, ref_mol_nobh)
        shape_sim = 1.0 - shape_dist
        
        # Calculate pharmacophore score (O3A score)
        o3a_score = o3a.Score()
    except Exception as e:
        # Fallback to standard shape alignment if MMFF fails
        try:
            rdMolAlign.AlignMol(mol_aligned, ref_mol_nobh)
            shape_dist = rdShapeHelpers.ShapeTanimotoDist(mol_aligned, ref_mol_nobh)
            shape_sim = 1.0 - shape_dist
            o3a_score = 0.0
        except:
            continue
            
    # Calculate combo score: shape similarity + normalised QED
    combo_score = shape_sim * 0.7 + item['actual_qed'] * 0.3
    
    item['shape_similarity'] = float(shape_sim)
    item['o3a_score'] = float(o3a_score)
    item['combo_score'] = float(combo_score)
    
    # Save the aligned molecule conformation
    # We assign a name for SDF display
    mol_aligned.SetProp("_Name", f"Cand_{idx+1} (ShapeSim={shape_sim:.2f}, QED={item['actual_qed']:.2f})")
    aligned_mols.append(mol_aligned)
    docking_results.append(item)
    
    if (len(docking_results)) % 50 == 0:
        print(f"  Processed {len(docking_results)} molecules | {time.time()-t0:.1f}s")

print(f"  Successfully aligned {len(docking_results)} molecules to reference.")

# ============================================================
# 4. Save and Plot Results
# ============================================================
print("\n[4/4] Saving results and plotting shape similarities...")

# Sort by combo score
docking_results.sort(key=lambda x: x['combo_score'], reverse=True)

# Save SDF containing the aligned 3D structures
sdf_writer = Chem.SDWriter(os.path.join(OUTPUT_DIR, 'aligned_candidates.sdf'))
for m in aligned_mols:
    sdf_writer.write(m)
sdf_writer.close()

# Save JSON/PyTorch results
torch.save({
    'docking_results': docking_results,
    'reference_smiles': REF_SMILES,
}, os.path.join(OUTPUT_DIR, 'step7_results.pt'))

# Print top 10 candidates by shape similarity / combo score
print("\n  Top 10 Aligned Candidates (by Combo Score):")
print(f"  {'#':>3} | {'Combo':>5} | {'ShapeSim':>8} | {'QED':>5} | {'SA':>5} | SMILES")
print("  "+"-"*65)
for i, item in enumerate(docking_results[:10]):
    print(f"  {i+1:3d} | {item['combo_score']:5.3f} | {item['shape_similarity']:8.3f} | {item['actual_qed']:5.3f} | {item['actual_sa']:5.2f} | {item['smiles'][:25]}")

# Plot shape similarity distribution
fig, ax = plt.subplots(figsize=(8, 5))
shape_sims = [x['shape_similarity'] for x in docking_results]
ax.hist(shape_sims, bins=25, alpha=0.7, color='#AB47BC', edgecolor='white', label=f'Shape Sim (μ={np.mean(shape_sims):.3f})')
ax.axvline(0.50, color='red', ls='--', lw=2, label='Threshold for high match (0.50)')
ax.set_title('3D Shape Similarity to SARS-CoV-2 Mpro Inhibitor', fontsize=13, fontweight='bold')
ax.set_xlabel('Shape Similarity (Tanimoto Combo)')
ax.set_ylabel('Count')
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shape_similarity_distribution.png'), dpi=150)
plt.close()

print("\n"+"="*60)
print("STEP 7 SUMMARY")
print("="*60)
print(f"  Reference Ligand: {REF_SMILES}")
print(f"  Aligned candidates: {len(docking_results)}")
print(f"  Average Shape Similarity: {np.mean(shape_sims):.3f} (Max: {np.max(shape_sims):.3f})")
print(f"  Aligned 3D structures saved to {os.path.join(OUTPUT_DIR, 'aligned_candidates.sdf')}")
print(f"  Plots and results saved to {OUTPUT_DIR}")
print(f"\n✅ Step 7 complete. Ready for Step 8.")
