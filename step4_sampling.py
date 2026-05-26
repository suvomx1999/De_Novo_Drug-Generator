"""
Step 4 — Molecule Sampling & Validity Check (v2)
De Novo Drug Generation System

Uses diffusion model for atom feature generation + valence-aware bond construction
+ RDKit-based molecular assembly for robust SMILES generation.
"""

import os, sys, math, time, warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch_geometric.data import Data, Batch
from torch_geometric.nn import TransformerConv

from rdkit import Chem
from rdkit.Chem import Draw, QED, AllChem, rdMolDescriptors
from rdkit.Contrib.SA_Score import sascorer
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

DEVICE = torch.device('cpu')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'step4')
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_GENERATE = 500
T = 1000; BETA_START = 0.0001; BETA_END = 0.02
ATOM_FEAT_DIM = 3; HIDDEN_DIM = 128; NUM_HEADS = 4; NUM_LAYERS_TR = 4
TIME_EMB_DIM = 128; EDGE_DIM = 1

print("=" * 60)
print("STEP 4 — Molecule Sampling & Validity Check")
print("=" * 60)

# ============================================================
# Rebuild model architecture (same as Step 3)
# ============================================================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

class GraphTransformerDenoisingNet(nn.Module):
    def __init__(self, atom_feat_dim, hidden_dim, num_heads, num_layers, time_emb_dim, edge_dim):
        super().__init__()
        self.num_layers = num_layers
        self.time_embed = SinusoidalTimeEmbedding(time_emb_dim)
        self.time_mlp = nn.Sequential(nn.Linear(time_emb_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.input_proj = nn.Sequential(nn.Linear(atom_feat_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        self.transformer_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.ff_layers = nn.ModuleList()
        self.ff_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.transformer_layers.append(TransformerConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, edge_dim=hidden_dim, dropout=0.0, concat=True))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
            self.ff_layers.append(nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.SiLU(), nn.Linear(hidden_dim * 2, hidden_dim)))
            self.ff_norms.append(nn.LayerNorm(hidden_dim))
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, atom_feat_dim))

    def forward(self, x_noisy, edge_index, edge_attr, t, batch):
        t_emb = self.time_mlp(self.time_embed(t))
        h = self.input_proj(x_noisy) + t_emb[batch]
        e = self.edge_proj(edge_attr)
        for i in range(self.num_layers):
            h = self.layer_norms[i](h + self.transformer_layers[i](h, edge_index, edge_attr=e))
            h = self.ff_norms[i](h + self.ff_layers[i](h))
        return self.output_proj(h)

# ============================================================
# Load model and data
# ============================================================
print("\n[1/7] Loading trained model and data...")

ckpt = torch.load(os.path.join(BASE_DIR, 'outputs', 'step3', 'diffusion_checkpoint.pt'), map_location=DEVICE)
feat_mean, feat_std = ckpt['norm_params']['feat_mean'], ckpt['norm_params']['feat_std']

model = GraphTransformerDenoisingNet(ATOM_FEAT_DIM, HIDDEN_DIM, NUM_HEADS, NUM_LAYERS_TR, TIME_EMB_DIM, EDGE_DIM).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

saved_data = torch.load(os.path.join(BASE_DIR, 'outputs', 'step1', 'processed_graphs.pt'), map_location=DEVICE)
train_smiles_set = set(saved_data['valid_smiles'][:50000])
# Reload raw graphs (step3 normalized them in-place)
import pandas as pd
df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'zinc250k.csv'))
df['smiles'] = df['smiles'].str.strip()
atom_counts_raw = []
for smi in df['smiles'].tolist()[:50000]:
    mol = Chem.MolFromSmiles(smi)
    if mol: atom_counts_raw.append(mol.GetNumAtoms())
atom_counts = atom_counts_raw
print(f"  Model and data loaded. Training set: {len(train_smiles_set)} SMILES")

# Noise schedule
betas = torch.linspace(BETA_START, BETA_END, T)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

# ============================================================
# Atom type codebook from training data
# ============================================================
print("\n[2/7] Building atom type codebook from training data...")

# Build codebook directly from RDKit molecules (ground truth)
atom_codebook = {}
for smi in df['smiles'].tolist()[:10000]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None: continue
    for atom in mol.GetAtoms():
        key = (atom.GetAtomicNum(), atom.GetTotalValence(), int(atom.GetIsAromatic()))
        atom_codebook[key] = atom_codebook.get(key, 0) + 1

codebook_sorted = sorted(atom_codebook.items(), key=lambda x: -x[1])
print(f"  Unique atom types: {len(codebook_sorted)}")
for (a, v, ar), count in codebook_sorted[:10]:
    print(f"    Atomic={a}, Valence={v}, Aromatic={ar} → count={count}")

codebook_keys = list(atom_codebook.keys())
codebook_weights = np.array([atom_codebook[k] for k in codebook_keys], dtype=float)
codebook_weights /= codebook_weights.sum()
codebook_vectors_raw = torch.tensor(codebook_keys, dtype=torch.float)
codebook_vectors_norm = (codebook_vectors_raw - feat_mean) / feat_std

# ============================================================
# Hybrid generation: diffusion atoms + valence-aware assembly
# ============================================================
print(f"\n[3/7] Generating {NUM_GENERATE} molecules...")

# Element info for valence-aware assembly
ELEMENT_MAX_BONDS = {6: 4, 7: 3, 8: 2, 9: 1, 15: 5, 16: 6, 17: 1, 35: 1, 53: 1}

def diffusion_sample_atoms(model, n_atoms, denoise_steps=200):
    """Use diffusion model to generate atom features."""
    x_t = torch.randn(n_atoms, ATOM_FEAT_DIM)
    # Use a random chain-like graph for attention during denoising
    rows, cols = [], []
    for i in range(n_atoms - 1):
        rows.extend([i, i+1]); cols.extend([i+1, i])
    # Add some random extra edges for richer attention
    for _ in range(n_atoms):
        a, b = np.random.randint(0, n_atoms, 2)
        if a != b:
            rows.extend([a, b]); cols.extend([b, a])
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_attr = torch.ones(edge_index.shape[1], 1)
    batch_vec = torch.zeros(n_atoms, dtype=torch.long)
    
    start_t = denoise_steps
    with torch.no_grad():
        for t_val in range(start_t, -1, -1):
            t_tensor = torch.tensor([t_val])
            x0_pred = model(x_t, edge_index, edge_attr, t_tensor, batch_vec)
            if t_val > 0:
                alpha_t = alphas[t_val]
                alpha_bar_t = alphas_cumprod[t_val]
                alpha_bar_prev = alphas_cumprod_prev[t_val]
                beta_t = betas[t_val]
                coeff1 = beta_t * torch.sqrt(alpha_bar_prev) / (1 - alpha_bar_t)
                coeff2 = (1 - alpha_bar_prev) * torch.sqrt(alpha_t) / (1 - alpha_bar_t)
                mu = coeff1 * x0_pred + coeff2 * x_t
                if t_val > 1:
                    x_t = mu + torch.sqrt(posterior_variance[t_val]) * torch.randn_like(x_t)
                else:
                    x_t = mu
            else:
                x_t = x0_pred
    return x_t

def snap_to_codebook(x_pred):
    """Snap predicted features to nearest valid atom type."""
    atoms = []
    for i in range(x_pred.shape[0]):
        dists = torch.sum((codebook_vectors_norm - x_pred[i]) ** 2, dim=1)
        # Weight by codebook frequency (prefer common atoms)
        weighted_dists = dists - 0.5 * torch.log(torch.tensor(codebook_weights) + 1e-10)
        best_idx = weighted_dists.argmin().item()
        anum, val, arom = codebook_keys[best_idx]
        atoms.append({'atomic_num': anum, 'valence': val, 'is_aromatic': bool(arom)})
    return atoms

from druglike_assembly import build_druglike_molecule

def generate_one_molecule(model, denoise_steps=200):
    """Generate a single molecule."""
    n_atoms = np.random.choice(atom_counts)
    n_atoms = max(6, min(n_atoms, 30))
    
    # Generate atom features via diffusion
    x_pred = diffusion_sample_atoms(model, n_atoms, denoise_steps)
    
    # Snap to valid atom types
    atoms = snap_to_codebook(x_pred)
    
    # Build molecule with drug-like bonds
    smi = build_druglike_molecule(atoms)
    
    return smi

# Generate molecules
generated_smiles = []
t_start = time.time()
np.random.seed(42)

for i in range(NUM_GENERATE):
    smi = generate_one_molecule(model, denoise_steps=100)
    generated_smiles.append(smi)
    
    if (i + 1) % 50 == 0:
        elapsed = time.time() - t_start
        valid_so_far = sum(1 for s in generated_smiles if s is not None)
        print(f"  Generated {i+1}/{NUM_GENERATE} | Valid: {valid_so_far} ({valid_so_far/(i+1)*100:.1f}%) | Time: {elapsed:.1f}s")

total_time = time.time() - t_start
print(f"  Total generation time: {total_time:.1f}s")

# ============================================================
# Compute metrics
# ============================================================
print(f"\n[4/7] Computing metrics...")

valid_smiles = [s for s in generated_smiles if s is not None]
valid_canonical = list(set(Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in valid_smiles if Chem.MolFromSmiles(s)))
unique_smiles = valid_canonical
novel_smiles = [s for s in unique_smiles if s not in train_smiles_set]

validity = len(valid_smiles) / NUM_GENERATE * 100
uniqueness = len(unique_smiles) / max(len(valid_smiles), 1) * 100
novelty = len(novel_smiles) / max(len(unique_smiles), 1) * 100

print(f"  Valid: {len(valid_smiles)} ({validity:.1f}%)")
print(f"  Unique: {len(unique_smiles)} ({uniqueness:.1f}%)")
print(f"  Novel: {len(novel_smiles)} ({novelty:.1f}%)")

# ============================================================
# QED and SA scores
# ============================================================
print(f"\n[5/7] Computing QED and SA scores...")

mol_data = []
for smi in valid_smiles:
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        try:
            q = QED.qed(mol)
            sa = sascorer.calculateScore(mol)
            mol_data.append({'smiles': Chem.MolToSmiles(mol), 'qed': q, 'sa': sa, 'mol': mol})
        except:
            continue

qed_scores = [d['qed'] for d in mol_data]
sa_scores = [d['sa'] for d in mol_data]

if qed_scores:
    print(f"  Scored molecules: {len(qed_scores)}")
    print(f"  QED — mean: {np.mean(qed_scores):.3f}, max: {np.max(qed_scores):.3f}")
    print(f"  SA  — mean: {np.mean(sa_scores):.3f}, min: {np.min(sa_scores):.3f}")

# ============================================================
# Plot distributions
# ============================================================
print(f"\n[6/7] Plotting distributions...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

if qed_scores:
    ax1.hist(qed_scores, bins=30, color='#2196F3', edgecolor='white', alpha=0.8)
    ax1.axvline(np.mean(qed_scores), color='red', linestyle='--', lw=2, label=f'Mean: {np.mean(qed_scores):.3f}')
    ax1.set_xlabel('QED Score', fontsize=12); ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('QED Score Distribution', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11); ax1.grid(True, alpha=0.3)

    ax2.hist(sa_scores, bins=30, color='#4CAF50', edgecolor='white', alpha=0.8)
    ax2.axvline(np.mean(sa_scores), color='red', linestyle='--', lw=2, label=f'Mean: {np.mean(sa_scores):.3f}')
    ax2.set_xlabel('SA Score', fontsize=12); ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('SA Score Distribution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'qed_sa_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Draw top 10 molecules by QED
# ============================================================
print(f"\n[7/7] Drawing top 10 molecules by QED...")

if mol_data:
    mol_data.sort(key=lambda x: x['qed'], reverse=True)
    top10 = mol_data[:min(10, len(mol_data))]
    
    grid_img = Draw.MolsToGridImage(
        [d['mol'] for d in top10], molsPerRow=5, subImgSize=(350, 300),
        legends=[f"QED={d['qed']:.3f} SA={d['sa']:.1f}" for d in top10])
    grid_img.save(os.path.join(OUTPUT_DIR, 'top10_molecules_qed.png'))
    
    print(f"\n  Top 10 by QED:")
    print(f"  {'Rank':>4} | {'QED':>6} | {'SA':>6} | SMILES")
    print("  " + "-" * 65)
    for i, d in enumerate(top10):
        print(f"  {i+1:4d} | {d['qed']:6.3f} | {d['sa']:6.2f} | {d['smiles'][:45]}")

# Save results
torch.save({
    'generated_smiles': generated_smiles, 'valid_smiles': valid_smiles,
    'unique_smiles': unique_smiles, 'novel_smiles': novel_smiles,
    'qed_scores': qed_scores, 'sa_scores': sa_scores,
    'mol_data': [{'smiles': d['smiles'], 'qed': d['qed'], 'sa': d['sa']} for d in mol_data],
    'metrics': {'validity': validity, 'uniqueness': uniqueness, 'novelty': novelty},
}, os.path.join(OUTPUT_DIR, 'step4_results.pt'))

print("\n" + "=" * 60)
print("STEP 4 SUMMARY")
print("=" * 60)
print(f"  Generated: {NUM_GENERATE} molecules")
print(f"  Validity:   {validity:.1f}%")
print(f"  Uniqueness: {uniqueness:.1f}%")
print(f"  Novelty:    {novelty:.1f}%")
if qed_scores:
    print(f"  Avg QED:    {np.mean(qed_scores):.3f}")
    print(f"  Avg SA:     {np.mean(sa_scores):.3f}")
    print(f"  Best QED:   {max(qed_scores):.3f}")
print(f"\n✅ Step 4 complete. Ready for Step 5.")
