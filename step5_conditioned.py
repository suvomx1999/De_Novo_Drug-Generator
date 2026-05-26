"""
Step 5 — Property-Conditioned Generation with Classifier-Free Guidance
"""
import os, math, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv
from rdkit import Chem
from rdkit.Chem import Draw, QED, Descriptors
from rdkit.Contrib.SA_Score import sascorer
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

DEVICE = torch.device('cpu')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'step5')
os.makedirs(OUTPUT_DIR, exist_ok=True)

T=1000; BETA_START=0.0001; BETA_END=0.02
ATOM_FEAT_DIM=3; HIDDEN_DIM=128; NUM_HEADS=4; NUM_LAYERS_TR=4
TIME_EMB_DIM=128; EDGE_DIM=1; COND_DIM=3
BATCH_SIZE=128; NUM_EPOCHS=20; NUM_TRAIN=50000; LR=1e-4
CFG_DROP_PROB=0.2; GUIDANCE_SCALE=6.0; NUM_GENERATE=500

print("="*60)
print("STEP 5 — Property-Conditioned Generation")
print("="*60)

# Noise schedule
betas = torch.linspace(BETA_START, BETA_END, T)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

# ============================================================
# 1. Compute properties for training molecules
# ============================================================
print("\n[1/7] Computing QED, LogP, SA for training molecules...")
df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'zinc250k.csv'))
df['smiles'] = df['smiles'].str.strip()
smiles_list = df['smiles'].tolist()[:NUM_TRAIN]

# Load normalization params from step 3
ckpt3 = torch.load(os.path.join(BASE_DIR, 'outputs', 'step3', 'diffusion_checkpoint.pt'), map_location=DEVICE)
feat_mean = ckpt3['norm_params']['feat_mean']
feat_std = ckpt3['norm_params']['feat_std']

# Compute properties and build graph dataset
BOND_TYPE_MAP = {Chem.rdchem.BondType.SINGLE:1, Chem.rdchem.BondType.DOUBLE:2,
                 Chem.rdchem.BondType.TRIPLE:3, Chem.rdchem.BondType.AROMATIC:4}

def mol_to_graph_normalized(mol):
    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append([atom.GetAtomicNum(), atom.GetTotalValence(), int(atom.GetIsAromatic())])
    x = (torch.tensor(atom_features, dtype=torch.float) - feat_mean) / feat_std
    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = BOND_TYPE_MAP.get(bond.GetBondType(), 0)
        edge_index.extend([[i,j],[j,i]]); edge_attr.extend([[bt],[bt]])
    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    else:
        edge_index = torch.zeros((2,0), dtype=torch.long)
        edge_attr = torch.zeros((0,1), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

train_data = []
props_list = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol is None: continue
    try:
        q = QED.qed(mol)
        logp = Descriptors.MolLogP(mol)
        sa = sascorer.calculateScore(mol)
    except: continue
    g = mol_to_graph_normalized(mol)
    g.cond = torch.tensor([q, logp, sa], dtype=torch.float)
    train_data.append(g)
    props_list.append([q, logp, sa])

props_arr = np.array(props_list)
print(f"  Training molecules with properties: {len(train_data)}")
print(f"  QED  — mean: {props_arr[:,0].mean():.3f}, range: [{props_arr[:,0].min():.3f}, {props_arr[:,0].max():.3f}]")
print(f"  LogP — mean: {props_arr[:,1].mean():.3f}, range: [{props_arr[:,1].min():.3f}, {props_arr[:,1].max():.3f}]")
print(f"  SA   — mean: {props_arr[:,2].mean():.3f}, range: [{props_arr[:,2].min():.3f}, {props_arr[:,2].max():.3f}]")

# Normalize conditions
cond_mean = torch.tensor(props_arr.mean(axis=0), dtype=torch.float)
cond_std = torch.tensor(props_arr.std(axis=0), dtype=torch.float)
cond_std[cond_std < 1e-6] = 1.0
for g in train_data:
    g.cond = (g.cond - cond_mean) / cond_std

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
print(f"  Batches per epoch: {len(train_loader)}")

# ============================================================
# 2. Conditioned Graph Transformer
# ============================================================
print("\n[2/7] Building conditioned Graph Transformer...")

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

class ConditionedGraphTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        H = HIDDEN_DIM
        self.time_embed = SinusoidalTimeEmbedding(TIME_EMB_DIM)
        self.time_mlp = nn.Sequential(nn.Linear(TIME_EMB_DIM, H), nn.SiLU(), nn.Linear(H, H))
        self.input_proj = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, H), nn.SiLU(), nn.Linear(H, H))
        self.edge_proj = nn.Linear(EDGE_DIM, H)
        # Condition projection (cross-attention via additive injection)
        self.cond_proj = nn.Sequential(nn.Linear(COND_DIM, H), nn.SiLU(), nn.Linear(H, H))
        self.transformer_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.ff_layers = nn.ModuleList()
        self.ff_norms = nn.ModuleList()
        self.cond_gates = nn.ModuleList()  # Per-layer condition gating
        for _ in range(NUM_LAYERS_TR):
            self.transformer_layers.append(
                TransformerConv(H, H//NUM_HEADS, heads=NUM_HEADS, edge_dim=H, dropout=0.0, concat=True))
            self.layer_norms.append(nn.LayerNorm(H))
            self.ff_layers.append(nn.Sequential(nn.Linear(H, H*2), nn.SiLU(), nn.Linear(H*2, H)))
            self.ff_norms.append(nn.LayerNorm(H))
            self.cond_gates.append(nn.Sequential(nn.Linear(H, H), nn.Sigmoid()))
        self.output_proj = nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, ATOM_FEAT_DIM))

    def forward(self, x_noisy, edge_index, edge_attr, t, batch, cond=None):
        t_emb = self.time_mlp(self.time_embed(t))
        h = self.input_proj(x_noisy) + t_emb[batch]
        e = self.edge_proj(edge_attr)
        # Condition embedding (per-graph, expanded to per-atom)
        if cond is not None:
            c = self.cond_proj(cond)  # [batch_size, H]
            c_per_atom = c[batch]     # [N_atoms, H]
        else:
            c_per_atom = torch.zeros(h.shape[0], HIDDEN_DIM, device=h.device)
        for i in range(NUM_LAYERS_TR):
            h_attn = self.transformer_layers[i](h, edge_index, edge_attr=e)
            h = self.layer_norms[i](h + h_attn)
            # Inject condition via gated addition at each layer
            gate = self.cond_gates[i](c_per_atom)
            h = h + gate * c_per_atom
            h = self.ff_norms[i](h + self.ff_layers[i](h))
        return self.output_proj(h)

model = ConditionedGraphTransformer().to(DEVICE)
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

from druglike_assembly import build_druglike_molecule

# ============================================================
# 3. Training with CFG (random condition dropout)
# ============================================================
ckpt_path = os.path.join(OUTPUT_DIR, 'conditioned_model.pt')
if os.path.exists(ckpt_path):
    print(f"\n[3/7] Found trained model at {ckpt_path}. Loading weights to skip training...")
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch_losses = checkpoint['epoch_losses']
    cond_mean = checkpoint['cond_mean']
    cond_std = checkpoint['cond_std']
    feat_mean = checkpoint['norm_params']['feat_mean']
    feat_std = checkpoint['norm_params']['feat_std']
else:
    print(f"\n[3/7] Training conditioned model for {NUM_EPOCHS} epochs (CFG drop={CFG_DROP_PROB})...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
    epoch_losses = []

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss, n_batch = 0, 0
        t0 = time.time()
        for batch_data in train_loader:
            batch_data = batch_data.to(DEVICE)
            x0 = batch_data.x
            batch_vec = batch_data.batch
            batch_size = batch_vec.max().item() + 1
            t_idx = torch.randint(0, T, (batch_size,), device=DEVICE)
            t_per_atom = t_idx[batch_vec]
            noise = torch.randn_like(x0)
            x_noisy = sqrt_alphas_cumprod[t_per_atom].unsqueeze(-1) * x0 + \
                      sqrt_one_minus_alphas_cumprod[t_per_atom].unsqueeze(-1) * noise
            # Get conditions, apply CFG dropout
            cond = batch_data.cond.view(batch_size, COND_DIM)
            drop_mask = torch.rand(batch_size, 1, device=DEVICE) < CFG_DROP_PROB
            cond = cond * (~drop_mask).float()  # Zero out dropped conditions
            x0_pred = model(x_noisy, batch_data.edge_index, batch_data.edge_attr, t_idx, batch_vec, cond)
            loss = F.mse_loss(x0_pred, x0)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item(); n_batch += 1
        scheduler.step()
        avg = total_loss / n_batch
        epoch_losses.append(avg)
        print(f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} | Loss: {avg:.6f} | Time: {time.time()-t0:.1f}s")

    torch.save({'model_state_dict': model.state_dict(), 'epoch_losses': epoch_losses,
                'cond_mean': cond_mean, 'cond_std': cond_std,
                'norm_params': {'feat_mean': feat_mean, 'feat_std': feat_std}},
               ckpt_path)

# Plot loss
fig, ax = plt.subplots(figsize=(10,5))
ax.plot(range(1,len(epoch_losses)+1), epoch_losses, 'b-o', lw=2, ms=6)
ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
ax.set_title('Conditioned Diffusion — Training Loss', fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'cond_training_loss.png'), dpi=150); plt.close()

# ============================================================
# 4. Conditioned sampling with CFG
# ============================================================
print(f"\n[4/7] Sampling {NUM_GENERATE} conditioned molecules (CFG scale={GUIDANCE_SCALE})...")

# Atom codebook from training data
atom_codebook = {}
for smi in smiles_list[:10000]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None: continue
    for atom in mol.GetAtoms():
        key = (atom.GetAtomicNum(), atom.GetTotalValence(), int(atom.GetIsAromatic()))
        atom_codebook[key] = atom_codebook.get(key, 0) + 1
codebook_keys = list(atom_codebook.keys())
codebook_weights = np.array([atom_codebook[k] for k in codebook_keys], dtype=float)
codebook_weights /= codebook_weights.sum()
codebook_vectors_norm = (torch.tensor(codebook_keys, dtype=torch.float) - feat_mean) / feat_std

ELEMENT_MAX_BONDS = {6:4, 7:3, 8:2, 9:1, 15:5, 16:6, 17:1, 35:1, 53:1}
atom_counts = [Chem.MolFromSmiles(s).GetNumAtoms() for s in smiles_list[:10000] if Chem.MolFromSmiles(s)]

# Target condition: QED>0.7, LogP in [0,5], SA<4
target_raw = torch.tensor([0.90, 2.5, 2.0], dtype=torch.float)  # Target high QED and low SA
target_norm = (target_raw - cond_mean) / cond_std

model.eval()

def cfg_sample_atoms(n_atoms, cond_norm, denoise_steps=100, guidance=GUIDANCE_SCALE):
    """Sample with Classifier-Free Guidance."""
    x_t = torch.randn(n_atoms, ATOM_FEAT_DIM)
    rows, cols = [], []
    for i in range(n_atoms-1):
        rows.extend([i,i+1]); cols.extend([i+1,i])
    for _ in range(n_atoms):
        a, b = np.random.randint(0, n_atoms, 2)
        if a != b: rows.extend([a,b]); cols.extend([b,a])
    edge_index = torch.tensor([rows,cols], dtype=torch.long)
    edge_attr = torch.ones(edge_index.shape[1], 1)
    batch_vec = torch.zeros(n_atoms, dtype=torch.long)
    cond_input = cond_norm.unsqueeze(0)  # [1, 3]
    null_cond = torch.zeros(1, COND_DIM)

    with torch.no_grad():
        for t_val in range(denoise_steps, -1, -1):
            t_tensor = torch.tensor([t_val])
            # Conditioned prediction
            x0_cond = model(x_t, edge_index, edge_attr, t_tensor, batch_vec, cond_input)
            # Unconditioned prediction
            x0_uncond = model(x_t, edge_index, edge_attr, t_tensor, batch_vec, null_cond)
            # CFG: guided = uncond + scale * (cond - uncond)
            x0_pred = x0_uncond + guidance * (x0_cond - x0_uncond)
            if t_val > 0:
                ab = alphas_cumprod[t_val]; abp = alphas_cumprod_prev[t_val]
                c1 = betas[t_val] * torch.sqrt(abp) / (1-ab)
                c2 = (1-abp) * torch.sqrt(alphas[t_val]) / (1-ab)
                mu = c1 * x0_pred + c2 * x_t
                x_t = mu + (torch.sqrt(posterior_variance[t_val]) * torch.randn_like(x_t) if t_val > 1 else 0)
            else:
                x_t = x0_pred
    return x_t

def snap_and_build(x_pred):
    """Snap to codebook + drug-like assembly."""
    atoms = []
    for i in range(x_pred.shape[0]):
        dists = torch.sum((codebook_vectors_norm - x_pred[i])**2, dim=1)
        wdists = dists - 0.5 * torch.log(torch.tensor(codebook_weights) + 1e-10)
        best = wdists.argmin().item()
        a, v, ar = codebook_keys[best]
        atoms.append({'atomic_num': a, 'valence': v, 'is_aromatic': bool(ar)})
    
    return build_druglike_molecule(atoms)

# Generate conditioned molecules
cond_smiles = []; np.random.seed(123)
t0 = time.time()
for i in range(NUM_GENERATE):
    n = max(6, min(int(np.random.choice(atom_counts)), 30))
    x = cfg_sample_atoms(n, target_norm, denoise_steps=100)
    smi = snap_and_build(x)
    cond_smiles.append(smi)
    if (i+1) % 100 == 0:
        v = sum(1 for s in cond_smiles if s is not None)
        print(f"  {i+1}/{NUM_GENERATE} | Valid: {v} ({v/(i+1)*100:.1f}%) | {time.time()-t0:.1f}s")

print(f"  Total time: {time.time()-t0:.1f}s")

# ============================================================
# 5. Evaluate conditioned generation
# ============================================================
print(f"\n[5/7] Evaluating conditioned molecules...")

train_smiles_set = set(smiles_list)
valid_cond = [s for s in cond_smiles if s is not None]
unique_cond = list(set(valid_cond))
novel_cond = [s for s in unique_cond if s not in train_smiles_set]

cond_mol_data = []
for smi in valid_cond:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        try:
            q = QED.qed(mol); lp = Descriptors.MolLogP(mol); sa = sascorer.calculateScore(mol)
            cond_mol_data.append({'smiles': smi, 'qed': q, 'logp': lp, 'sa': sa, 'mol': mol})
        except: continue

qed_c = [d['qed'] for d in cond_mol_data]
logp_c = [d['logp'] for d in cond_mol_data]
sa_c = [d['sa'] for d in cond_mol_data]

# Check how many meet all conditions
meets_all = sum(1 for d in cond_mol_data if d['qed']>0.7 and 0<=d['logp']<=5 and d['sa']<4)
print(f"  Valid: {len(valid_cond)} ({len(valid_cond)/NUM_GENERATE*100:.1f}%)")
print(f"  Unique: {len(unique_cond)} ({len(unique_cond)/max(len(valid_cond),1)*100:.1f}%)")
print(f"  Novel: {len(novel_cond)} ({len(novel_cond)/max(len(unique_cond),1)*100:.1f}%)")
if qed_c:
    print(f"  Avg QED: {np.mean(qed_c):.3f}, Avg LogP: {np.mean(logp_c):.3f}, Avg SA: {np.mean(sa_c):.3f}")
    print(f"  Meet ALL conditions (QED>0.7, LogP∈[0,5], SA<4): {meets_all}/{len(cond_mol_data)} ({meets_all/max(len(cond_mol_data),1)*100:.1f}%)")

# ============================================================
# 6. Comparison plots
# ============================================================
print(f"\n[6/7] Plotting comparisons...")

# Load unconditioned results from step 4
step4_res = torch.load(os.path.join(BASE_DIR, 'outputs', 'step4', 'step4_results.pt'), map_location=DEVICE)
qed_uncond = step4_res['qed_scores']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(qed_uncond, bins=25, alpha=0.7, color='#FF7043', edgecolor='white', label=f'Unconditioned (μ={np.mean(qed_uncond):.3f})')
axes[0].set_title('QED — Unconditioned (Step 4)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('QED Score'); axes[0].set_ylabel('Count')
axes[0].axvline(0.7, color='green', ls='--', lw=2, label='Target: >0.7')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

if qed_c:
    axes[1].hist(qed_c, bins=25, alpha=0.7, color='#42A5F5', edgecolor='white', label=f'Conditioned (μ={np.mean(qed_c):.3f})')
    axes[1].axvline(0.7, color='green', ls='--', lw=2, label='Target: >0.7')
axes[1].set_title('QED — Conditioned (Step 5)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('QED Score'); axes[1].set_ylabel('Count')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR, 'qed_comparison.png'), dpi=150); plt.close()

# ============================================================
# 7. Draw top 10 conditioned molecules
# ============================================================
print(f"\n[7/7] Drawing top 10 conditioned molecules...")
if cond_mol_data:
    cond_mol_data.sort(key=lambda x: x['qed'], reverse=True)
    top10 = cond_mol_data[:min(10, len(cond_mol_data))]
    grid = Draw.MolsToGridImage([d['mol'] for d in top10], molsPerRow=5, subImgSize=(350,300),
        legends=[f"QED={d['qed']:.2f} LP={d['logp']:.1f} SA={d['sa']:.1f}" for d in top10])
    grid.save(os.path.join(OUTPUT_DIR, 'top10_conditioned.png'))
    print(f"\n  Top 10 conditioned molecules:")
    print(f"  {'#':>3} | {'QED':>5} | {'LogP':>5} | {'SA':>5} | SMILES")
    print("  "+"-"*60)
    for i, d in enumerate(top10):
        print(f"  {i+1:3d} | {d['qed']:5.3f} | {d['logp']:5.2f} | {d['sa']:5.2f} | {d['smiles'][:40]}")

# Save results
torch.save({
    'cond_smiles': cond_smiles, 'cond_mol_data': [{k:v for k,v in d.items() if k!='mol'} for d in cond_mol_data],
    'metrics': {'validity': len(valid_cond)/NUM_GENERATE*100, 'uniqueness': len(unique_cond)/max(len(valid_cond),1)*100,
                'novelty': len(novel_cond)/max(len(unique_cond),1)*100, 'meets_all': meets_all,
                'avg_qed': np.mean(qed_c) if qed_c else 0, 'avg_sa': np.mean(sa_c) if sa_c else 0},
    'epoch_losses': epoch_losses,
}, os.path.join(OUTPUT_DIR, 'step5_results.pt'))

print("\n"+"="*60)
print("STEP 5 SUMMARY")
print("="*60)
print(f"  Conditioned model trained for {NUM_EPOCHS} epochs")
print(f"  CFG dropout: {CFG_DROP_PROB}, Guidance scale: {GUIDANCE_SCALE}")
print(f"  Target: QED>0.7, LogP∈[0,5], SA<4")
print(f"  Generated: {NUM_GENERATE} molecules")
print(f"  Validity: {len(valid_cond)/NUM_GENERATE*100:.1f}%")
if qed_c:
    print(f"  Avg QED: {np.mean(qed_c):.3f} (uncond: {np.mean(qed_uncond):.3f})")
    print(f"  Avg SA: {np.mean(sa_c):.3f}")
    print(f"  Meets ALL conditions: {meets_all}/{len(cond_mol_data)} ({meets_all/max(len(cond_mol_data),1)*100:.1f}%)")
print(f"\n✅ Step 5 complete. Ready for Step 6.")
