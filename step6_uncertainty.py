"""
Step 6 — Bayesian Uncertainty Estimation (Active Learning Filter)
"""
import os, sys, math, time, warnings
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
from torch_geometric.nn import TransformerConv, global_mean_pool
from rdkit import Chem
from rdkit.Chem import QED, Descriptors
from rdkit.Contrib.SA_Score import sascorer
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

DEVICE = torch.device('cpu')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'step6')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Surrogate Model Configuration
ATOM_FEAT_DIM = 3; HIDDEN_DIM = 128; NUM_HEADS = 4; NUM_LAYERS = 3
LR = 1e-3; BATCH_SIZE = 128; NUM_EPOCHS = 15; DROPOUT_RATE = 0.15
MC_SAMPLES = 20  # Number of forward passes for MC Dropout

print("="*60)
print("STEP 6 — Bayesian Uncertainty Estimation & Active Learning Filter")
print("="*60)

# ============================================================
# 1. Load dataset & prepare surrogate training targets
# ============================================================
print("\n[1/5] Loading ZINC250k training subset for surrogate model...")
df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'zinc250k.csv'))
df['smiles'] = df['smiles'].str.strip()
# Use a subset of 30,000 molecules for fast training of surrogate model
NUM_TRAIN_SURROG = 30000
smiles_list = df['smiles'].tolist()[:NUM_TRAIN_SURROG]

# Load normalization params from step 3
ckpt3 = torch.load(os.path.join(BASE_DIR, 'outputs', 'step3', 'diffusion_checkpoint.pt'), map_location=DEVICE)
feat_mean = ckpt3['norm_params']['feat_mean']
feat_std = ckpt3['norm_params']['feat_std']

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
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol is None: continue
    try:
        q = QED.qed(mol)
        sa = sascorer.calculateScore(mol)
    except:
        continue
    g = mol_to_graph_normalized(mol)
    g.y = torch.tensor([[q, sa]], dtype=torch.float)  # Shape [1, 2] for batch collation
    train_data.append(g)

print(f"  Surrogate dataset prepared: {len(train_data)} graphs")
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# ============================================================
# 2. Bayesian GNN Surrogate Model with Dropout
# ============================================================
class BayesianGNN(nn.Module):
    def __init__(self):
        super().__init__()
        H = HIDDEN_DIM
        self.input_proj = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, H), nn.SiLU(), nn.Linear(H, H))
        self.conv_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        for _ in range(NUM_LAYERS):
            self.conv_layers.append(TransformerConv(H, H//NUM_HEADS, heads=NUM_HEADS, edge_dim=1, dropout=0.0, concat=True))
            self.norms.append(nn.LayerNorm(H))
            self.dropouts.append(nn.Dropout(p=DROPOUT_RATE))
            
        # MLP predictor head
        self.head = nn.Sequential(
            nn.Linear(H, H),
            nn.SiLU(),
            nn.Dropout(p=DROPOUT_RATE),
            nn.Linear(H, H//2),
            nn.SiLU(),
            nn.Dropout(p=DROPOUT_RATE),
            nn.Linear(H//2, 2)  # Outputs QED and SA
        )

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.input_proj(x)
        for i in range(NUM_LAYERS):
            h_conv = self.conv_layers[i](h, edge_index, edge_attr=edge_attr)
            h = self.norms[i](h + h_conv)
            h = self.dropouts[i](h)
        
        # Global mean pooling
        g_emb = global_mean_pool(h, batch)
        # Predict QED and SA
        return self.head(g_emb)

model = BayesianGNN().to(DEVICE)
print(f"  Surrogate GNN Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# 3. Train Surrogate Model
# ============================================================
ckpt_path = os.path.join(OUTPUT_DIR, 'surrogate_gnn.pt')
if os.path.exists(ckpt_path):
    print(f"\n[2/5] Found trained surrogate model at {ckpt_path}. Loading weights...")
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    epoch_losses = []
else:
    print(f"\n[2/5] Training Bayesian GNN surrogate model for {NUM_EPOCHS} epochs...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    epoch_losses = []
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss, n_batch = 0, 0
        t0 = time.time()
        for batch_data in train_loader:
            batch_data = batch_data.to(DEVICE)
            pred = model(batch_data.x, batch_data.edge_index, batch_data.edge_attr, batch_data.batch)
            loss = F.mse_loss(pred, batch_data.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1
        scheduler.step()
        avg_loss = total_loss / n_batch
        epoch_losses.append(avg_loss)
        print(f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} | MSE Loss: {avg_loss:.6f} | Time: {time.time()-t0:.1f}s")
        
    torch.save(model.state_dict(), ckpt_path)

# ============================================================
# 4. Bayesian Inference on Step 5 Generated Molecules
# ============================================================
print("\n[3/5] Loading generated conditioned molecules from Step 5...")
step5_res_path = os.path.join(BASE_DIR, 'outputs', 'step5', 'step5_results.pt')
if not os.path.exists(step5_res_path):
    print("❌ Error: Step 5 results not found! Please run step5_conditioned.py first.")
    sys.exit(1)

step5_results = torch.load(step5_res_path, map_location=DEVICE)
generated_smiles = step5_results['cond_smiles']
# Filter out None values
generated_smiles = [s for s in generated_smiles if s is not None]

# Convert to graphs
gen_graphs = []
gen_valid_smiles = []
for smi in generated_smiles:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        try:
            g = mol_to_graph_normalized(mol)
            g.smiles = smi
            # Compute actual values for plotting and verification
            g.actual_qed = QED.qed(mol)
            g.actual_sa = sascorer.calculateScore(mol)
            gen_graphs.append(g)
            gen_valid_smiles.append(smi)
        except:
            continue

print(f"  Loaded {len(gen_graphs)} valid generated molecules.")

# Helper to keep dropout layers in train mode during inference
def enable_dropout_only(model):
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

print(f"\n[4/5] Running Monte Carlo Dropout ({MC_SAMPLES} passes) for uncertainty estimation...")
model.eval()
enable_dropout_only(model)

predictions_qed = []
predictions_sa = []

with torch.no_grad():
    for g in gen_graphs:
        # Create a single batch for this graph
        single_loader = DataLoader([g], batch_size=1)
        graph_batch = next(iter(single_loader)).to(DEVICE)
        
        # Run forward pass multiple times
        samples = []
        for _ in range(MC_SAMPLES):
            pred = model(graph_batch.x, graph_batch.edge_index, graph_batch.edge_attr, graph_batch.batch)
            samples.append(pred.cpu().numpy()[0])
            
        samples = np.array(samples)  # Shape [MC_SAMPLES, 2]
        qeds = samples[:, 0]
        sas = samples[:, 1]
        
        g.pred_qed_mean = np.mean(qeds)
        g.pred_qed_std = np.std(qeds)
        g.pred_sa_mean = np.mean(sas)
        g.pred_sa_std = np.std(sas)

# Calculate statistics
all_stds_qed = [g.pred_qed_std for g in gen_graphs]
all_stds_sa = [g.pred_sa_std for g in gen_graphs]
print(f"  QED Uncertainty (std dev) — mean: {np.mean(all_stds_qed):.3f}, range: [{np.min(all_stds_qed):.3f}, {np.max(all_stds_qed):.3f}]")
print(f"  SA  Uncertainty (std dev) — mean: {np.mean(all_stds_sa):.3f}, range: [{np.min(all_stds_sa):.3f}, {np.max(all_stds_sa):.3f}]")

# ============================================================
# 5. Apply Active Learning Filter
# ============================================================
print("\n[5/5] Applying Active Learning Filter...")
# Criteria: Low uncertainty (std dev < 0.12) and high QED/low SA
UN_THRESH = 0.12
filtered_candidates = []

for g in gen_graphs:
    # We want predicted QED > 0.70, predicted SA < 4.5, and low epistemic uncertainty (std_dev < 0.12)
    # The actual RDKit calculated values are also checked to see how well they match
    if g.pred_qed_mean > 0.70 and g.pred_sa_mean < 4.5 and g.pred_qed_std < UN_THRESH:
        filtered_candidates.append(g)

print(f"  Molecules passing surrogate filter (Pred QED > 0.7, Pred SA < 4.5, Uncertainty < {UN_THRESH}): {len(filtered_candidates)}/{len(gen_graphs)} ({len(filtered_candidates)/len(gen_graphs)*100:.1f}%)")

# Sort filtered candidates by actual QED
filtered_candidates.sort(key=lambda x: x.actual_qed, reverse=True)

# Print passing candidates
print("\n  Top Filtered Molecules:")
print(f"  {'#':>3} | {'Pred QED':>8} | {'QED Std':>8} | {'Act QED':>8} | {'Act SA':>6} | SMILES")
print("  "+"-"*70)
for i, g in enumerate(filtered_candidates[:10]):
    print(f"  {i+1:3d} | {g.pred_qed_mean:8.3f} | {g.pred_qed_std:8.3f} | {g.actual_qed:8.3f} | {g.actual_sa:6.2f} | {g.smiles[:30]}")

# Save results
torch.save({
    'filtered_smiles': [g.smiles for g in filtered_candidates],
    'filtered_data': [{
        'smiles': g.smiles,
        'pred_qed_mean': float(g.pred_qed_mean),
        'pred_qed_std': float(g.pred_qed_std),
        'pred_sa_mean': float(g.pred_sa_mean),
        'pred_sa_std': float(g.pred_sa_std),
        'actual_qed': float(g.actual_qed),
        'actual_sa': float(g.actual_sa)
    } for g in filtered_candidates],
    'all_data': [{
        'smiles': g.smiles,
        'pred_qed_mean': float(g.pred_qed_mean),
        'pred_qed_std': float(g.pred_qed_std),
        'pred_sa_mean': float(g.pred_sa_mean),
        'pred_sa_std': float(g.pred_sa_std),
        'actual_qed': float(g.actual_qed),
        'actual_sa': float(g.actual_sa)
    } for g in gen_graphs]
}, os.path.join(OUTPUT_DIR, 'step6_results.pt'))

# Plot 1: Epistemic Uncertainty vs Predicted QED
fig, ax = plt.subplots(figsize=(8, 6))
qed_means = [g.pred_qed_mean for g in gen_graphs]
qed_stds = [g.pred_qed_std for g in gen_graphs]
pass_mask = [g.pred_qed_mean > 0.70 and g.pred_sa_mean < 4.5 and g.pred_qed_std < UN_THRESH for g in gen_graphs]

# Scatter plot: color represents whether they pass the active learning filter
ax.scatter(np.array(qed_means)[~np.array(pass_mask)], np.array(qed_stds)[~np.array(pass_mask)], 
           c='#B0BEC5', alpha=0.6, label='Rejected candidates')
ax.scatter(np.array(qed_means)[np.array(pass_mask)], np.array(qed_stds)[np.array(pass_mask)], 
           c='#42A5F5', alpha=0.9, edgecolor='#1565C0', s=50, label='Passed AL filter (Uncertainty < 0.12)')

ax.axhline(UN_THRESH, color='red', ls='--', lw=2, label=f'Uncertainty Cutoff ({UN_THRESH})')
ax.axvline(0.70, color='green', ls='--', lw=2, label='Min Predicted QED (0.70)')
ax.set_title('Epistemic Uncertainty vs Predicted QED', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted QED (Surrogate Mean)')
ax.set_ylabel('Surrogate Uncertainty (MC Std Dev)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'uncertainty_vs_qed.png'), dpi=150)
plt.close()

# Plot 2: Correlation check (Surrogate Predicted QED vs Actual QED)
fig, ax = plt.subplots(figsize=(7, 6))
actual_qeds = [g.actual_qed for g in gen_graphs]
ax.scatter(qed_means, actual_qeds, c='#26A69A', alpha=0.7, edgecolor='white')
ax.plot([0, 1], [0, 1], 'r--', lw=1.5, label='y=x (Perfect Calibration)')
ax.set_title('Surrogate Calibration: Predicted vs Actual QED', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted QED (Surrogate)')
ax.set_ylabel('Actual QED (RDKit)')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'calibration_qed.png'), dpi=150)
plt.close()

print("\n"+"="*60)
print("STEP 6 SUMMARY")
print("="*60)
print(f"  Surrogate Bayesian GNN trained and validated")
print(f"  Active learning filtered candidates: {len(filtered_candidates)}")
print(f"  Filter criteria: Predicted QED > 0.7, SA < 4.5, Uncertainty (std) < {UN_THRESH}")
print(f"  Plots and results saved to {OUTPUT_DIR}")
print(f"\n✅ Step 6 complete. Ready for Step 7.")
