"""
Step 3 — Graph Diffusion Model (DDPM) on Molecular Graphs
De Novo Drug Generation System

Implements a Denoising Diffusion Probabilistic Model that operates on molecular
graphs. Uses Graph Transformer layers (TransformerConv) for the denoising network
with sinusoidal timestep embeddings.
"""

import os
import sys
import math
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv, global_mean_pool

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# ============================================================
# Configuration
# ============================================================
DEVICE = torch.device('cpu')
print(f"Using device: {DEVICE}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'outputs', 'step1', 'processed_graphs.pt')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs', 'step3')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Diffusion hyperparameters
T = 1000                # Number of diffusion timesteps
BETA_START = 0.0001     # Linear noise schedule start
BETA_END = 0.02         # Linear noise schedule end

# Model hyperparameters
ATOM_FEAT_DIM = 3       # atomic_num, valence, is_aromatic
HIDDEN_DIM = 128        # Hidden dimension for transformer layers
NUM_HEADS = 4           # Attention heads
NUM_LAYERS = 4          # Number of Graph Transformer layers
TIME_EMB_DIM = 128      # Timestep embedding dimension
EDGE_DIM = 1            # Bond type feature dimension

# Training hyperparameters
BATCH_SIZE = 128
NUM_EPOCHS = 20
NUM_TRAIN = 50000
LEARNING_RATE = 1e-4

print("=" * 60)
print("STEP 3 — Graph Diffusion Model (DDPM)")
print("=" * 60)

# ============================================================
# 1. Load preprocessed graph data
# ============================================================
print("\n[1/6] Loading preprocessed graph data...")

saved_data = torch.load(DATA_PATH)
all_graphs = saved_data['graph_data_list'][:NUM_TRAIN]
all_smiles = saved_data['valid_smiles'][:NUM_TRAIN]

print(f"  Loaded {len(all_graphs)} molecular graphs")
print(f"  Feature dim: {all_graphs[0].x.shape[1]}")
print(f"  Example graph: {all_graphs[0].x.shape[0]} atoms, {all_graphs[0].edge_index.shape[1]} edges")

# ============================================================
# 2. Normalize atom features for diffusion
# ============================================================
print("\n[2/6] Normalizing atom features for diffusion...")

# Compute global statistics for normalization
all_features = torch.cat([g.x for g in all_graphs], dim=0)
feat_mean = all_features.mean(dim=0)
feat_std = all_features.std(dim=0)
feat_std[feat_std < 1e-6] = 1.0  # Avoid division by zero

print(f"  Feature mean: {feat_mean.tolist()}")
print(f"  Feature std:  {feat_std.tolist()}")

# Normalize all graphs
for g in all_graphs:
    g.x = (g.x - feat_mean) / feat_std

# Save normalization params for later use
torch.save({'feat_mean': feat_mean, 'feat_std': feat_std}, 
           os.path.join(OUTPUT_DIR, 'norm_params.pt'))

# Create DataLoader
train_loader = DataLoader(all_graphs, batch_size=BATCH_SIZE, shuffle=True, 
                          drop_last=True, num_workers=0)
print(f"  Batches per epoch: {len(train_loader)}")

# ============================================================
# 3. Define the forward diffusion process (noise schedule)
# ============================================================
print("\n[3/6] Setting up diffusion process (T={}, beta=[{}, {}])...".format(T, BETA_START, BETA_END))

# Linear noise schedule
betas = torch.linspace(BETA_START, BETA_END, T)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

# For posterior variance in reverse process
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

print(f"  alpha_bar at t=0:   {alphas_cumprod[0]:.6f}")
print(f"  alpha_bar at t=500: {alphas_cumprod[500]:.6f}")
print(f"  alpha_bar at t=999: {alphas_cumprod[999]:.6f}")


def forward_diffusion(x0, t, noise=None):
    """
    Add noise to atom features at timestep t.
    q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
    
    Args:
        x0: clean atom features [N_atoms, feat_dim]
        t: timestep indices [batch_size] (one per graph in batch)
        noise: optional pre-sampled noise
    Returns:
        x_t: noisy features, noise: the noise that was added
    """
    if noise is None:
        noise = torch.randn_like(x0)
    
    sqrt_alpha_bar = sqrt_alphas_cumprod[t]      # [batch_size]
    sqrt_one_minus_alpha_bar = sqrt_one_minus_alphas_cumprod[t]  # [batch_size]
    
    # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
    x_t = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
    
    return x_t, noise

# ============================================================
# 4. Build the denoising network (Graph Transformer + time embedding)
# ============================================================
print("\n[4/6] Building Graph Transformer denoising network...")


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding as in the original DDPM paper."""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class GraphTransformerDenoisingNet(nn.Module):
    """
    Denoising network for graph diffusion.
    
    Architecture:
    - Input projection: atom features + timestep embedding → hidden_dim
    - 4 Graph Transformer layers (TransformerConv with edge features)
    - Output projection: hidden_dim → atom feature dimension
    - Predicts x0 (clean atom features) from noisy input
    """
    
    def __init__(self, atom_feat_dim, hidden_dim, num_heads, num_layers, 
                 time_emb_dim, edge_dim):
        super().__init__()
        
        self.atom_feat_dim = atom_feat_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Sinusoidal time embedding
        self.time_embed = SinusoidalTimeEmbedding(time_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Input projection: atom features → hidden dim
        self.input_proj = nn.Sequential(
            nn.Linear(atom_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Edge feature projection
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        
        # Graph Transformer layers
        self.transformer_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.ff_layers = nn.ModuleList()
        self.ff_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            self.transformer_layers.append(
                TransformerConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // num_heads,
                    heads=num_heads,
                    edge_dim=hidden_dim,
                    dropout=0.0,
                    concat=True,  # concat heads → output = hidden_dim
                )
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
            
            # Feed-forward network after each transformer layer
            self.ff_layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            ))
            self.ff_norms.append(nn.LayerNorm(hidden_dim))
        
        # Output projection: hidden → atom features
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, atom_feat_dim),
        )
    
    def forward(self, x_noisy, edge_index, edge_attr, t, batch):
        """
        Predict clean atom features x0 from noisy input.
        
        Args:
            x_noisy: noisy atom features [N_total_atoms, atom_feat_dim]
            edge_index: bond connectivity [2, N_total_edges]
            edge_attr: bond features [N_total_edges, edge_dim]
            t: timestep indices [batch_size]
            batch: batch assignment vector [N_total_atoms]
        
        Returns:
            x0_pred: predicted clean atom features [N_total_atoms, atom_feat_dim]
        """
        # 1. Compute timestep embedding (per graph, then expand to per atom)
        t_emb = self.time_embed(t)          # [batch_size, time_emb_dim]
        t_emb = self.time_mlp(t_emb)        # [batch_size, hidden_dim]
        t_per_atom = t_emb[batch]           # [N_total_atoms, hidden_dim]
        
        # 2. Project input atom features
        h = self.input_proj(x_noisy)        # [N_total_atoms, hidden_dim]
        
        # 3. Add timestep embedding
        h = h + t_per_atom
        
        # 4. Project edge features
        e = self.edge_proj(edge_attr)       # [N_total_edges, hidden_dim]
        
        # 5. Apply Graph Transformer layers with residual connections
        for i in range(self.num_layers):
            # Transformer attention with edge features
            h_attn = self.transformer_layers[i](h, edge_index, edge_attr=e)
            h = self.layer_norms[i](h + h_attn)  # Residual + LayerNorm
            
            # Feed-forward
            h_ff = self.ff_layers[i](h)
            h = self.ff_norms[i](h + h_ff)       # Residual + LayerNorm
        
        # 6. Output projection to predict clean atom features
        x0_pred = self.output_proj(h)       # [N_total_atoms, atom_feat_dim]
        
        return x0_pred


# Initialize model
model = GraphTransformerDenoisingNet(
    atom_feat_dim=ATOM_FEAT_DIM,
    hidden_dim=HIDDEN_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    time_emb_dim=TIME_EMB_DIM,
    edge_dim=EDGE_DIM,
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print(f"  Architecture: {NUM_LAYERS}-layer Graph Transformer")
print(f"  Hidden dim: {HIDDEN_DIM}, Heads: {NUM_HEADS}")
print(f"  Time embedding: Sinusoidal ({TIME_EMB_DIM}D)")
print(f"  Total parameters: {total_params:,}")

# ============================================================
# 5. Training loop
# ============================================================
print(f"\n[5/6] Training for {NUM_EPOCHS} epochs on {NUM_TRAIN} molecules...")
print(f"  Prediction target: x0 (clean atom features)")
print(f"  Loss: MSE between predicted and actual atom features")
print("-" * 60)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

epoch_losses = []
best_loss = float('inf')

for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss = 0
    num_batches = 0
    epoch_start = time.time()
    
    for batch_data in train_loader:
        batch_data = batch_data.to(DEVICE)
        
        x0 = batch_data.x                    # Clean atom features [N_atoms, 3]
        edge_index = batch_data.edge_index
        edge_attr = batch_data.edge_attr
        batch_vec = batch_data.batch          # Which graph each atom belongs to
        
        # Number of graphs in this batch
        batch_size = batch_vec.max().item() + 1
        
        # Sample random timestep for each graph
        t = torch.randint(0, T, (batch_size,), device=DEVICE)
        
        # Expand t to per-atom level for noise addition
        t_per_atom = t[batch_vec]
        
        # Forward diffusion: add noise
        noise = torch.randn_like(x0)
        sqrt_alpha_bar = sqrt_alphas_cumprod[t_per_atom].unsqueeze(-1)
        sqrt_one_minus = sqrt_one_minus_alphas_cumprod[t_per_atom].unsqueeze(-1)
        x_noisy = sqrt_alpha_bar * x0 + sqrt_one_minus * noise
        
        # Predict clean features (x0 prediction)
        x0_pred = model(x_noisy, edge_index, edge_attr, t, batch_vec)
        
        # Loss: MSE between predicted and actual clean atom features
        loss = F.mse_loss(x0_pred, x0)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    scheduler.step()
    
    avg_loss = total_loss / num_batches
    epoch_losses.append(avg_loss)
    elapsed = time.time() - epoch_start
    lr = optimizer.param_groups[0]['lr']
    
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_diffusion_model.pt'))
    
    print(f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} | Loss: {avg_loss:.6f} | "
          f"LR: {lr:.2e} | Time: {elapsed:.1f}s")

# Save final model
torch.save({
    'model_state_dict': model.state_dict(),
    'epoch_losses': epoch_losses,
    'norm_params': {'feat_mean': feat_mean, 'feat_std': feat_std},
    'config': {
        'T': T, 'BETA_START': BETA_START, 'BETA_END': BETA_END,
        'HIDDEN_DIM': HIDDEN_DIM, 'NUM_HEADS': NUM_HEADS,
        'NUM_LAYERS': NUM_LAYERS, 'TIME_EMB_DIM': TIME_EMB_DIM,
        'ATOM_FEAT_DIM': ATOM_FEAT_DIM, 'EDGE_DIM': EDGE_DIM,
    }
}, os.path.join(OUTPUT_DIR, 'diffusion_checkpoint.pt'))

# ============================================================
# 6. Plot training loss curve
# ============================================================
print(f"\n[6/6] Generating reports...")

# Training loss curve
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(1, NUM_EPOCHS+1), epoch_losses, 'b-o', linewidth=2, markersize=6)
ax.set_xlabel('Epoch', fontsize=13)
ax.set_ylabel('MSE Loss', fontsize=13)
ax.set_title('Graph Diffusion Model — Training Loss', fontsize=15, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_xticks(range(1, NUM_EPOCHS+1))
loss_path = os.path.join(OUTPUT_DIR, 'diffusion_training_loss.png')
plt.tight_layout()
plt.savefig(loss_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Training loss plot saved to: {loss_path}")

# ============================================================
# 7. Verify denoising on a test molecule
# ============================================================
print("\n  Verifying denoising on a test molecule...")

model.eval()
# Load best model
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_diffusion_model.pt')))

# Pick a test molecule
test_graph = all_graphs[0].clone()
x0_test = test_graph.x.unsqueeze(0) if test_graph.x.dim() == 2 else test_graph.x

# Create a single-graph batch
test_batch = Batch.from_data_list([test_graph]).to(DEVICE)
x0_clean = test_batch.x.clone()

# Test at several noise levels
print(f"\n  Test molecule: {all_smiles[0]}")
print(f"  Num atoms: {x0_clean.shape[0]}")
print(f"\n  {'Timestep':>10s} | {'Noise Level':>12s} | {'MSE (noisy)':>12s} | {'MSE (denoised)':>14s} | {'Improvement':>12s}")
print("  " + "-" * 75)

with torch.no_grad():
    for t_val in [10, 100, 250, 500, 750, 999]:
        t_tensor = torch.tensor([t_val], device=DEVICE)
        batch_vec = test_batch.batch
        
        # Add noise
        noise = torch.randn_like(x0_clean)
        t_per_atom = t_tensor.expand(x0_clean.shape[0])
        sqrt_ab = sqrt_alphas_cumprod[t_per_atom].unsqueeze(-1)
        sqrt_1mab = sqrt_one_minus_alphas_cumprod[t_per_atom].unsqueeze(-1)
        x_noisy = sqrt_ab * x0_clean + sqrt_1mab * noise
        
        # Denoise
        x0_pred = model(x_noisy, test_batch.edge_index, test_batch.edge_attr, 
                        t_tensor, batch_vec)
        
        mse_noisy = F.mse_loss(x_noisy, x0_clean).item()
        mse_denoised = F.mse_loss(x0_pred, x0_clean).item()
        improvement = (1.0 - mse_denoised / max(mse_noisy, 1e-8)) * 100
        
        alpha_bar = alphas_cumprod[t_val].item()
        print(f"  {t_val:>10d} | {1-alpha_bar:>12.4f} | {mse_noisy:>12.6f} | {mse_denoised:>14.6f} | {improvement:>11.1f}%")

# Show first 5 atoms: clean vs noisy (t=500) vs denoised
print(f"\n  Atom feature comparison (first 5 atoms, t=500):")
t_tensor = torch.tensor([500], device=DEVICE)
noise = torch.randn_like(x0_clean)
t_per_atom = t_tensor.expand(x0_clean.shape[0])
sqrt_ab = sqrt_alphas_cumprod[t_per_atom].unsqueeze(-1)
sqrt_1mab = sqrt_one_minus_alphas_cumprod[t_per_atom].unsqueeze(-1)
x_noisy = sqrt_ab * x0_clean + sqrt_1mab * noise

with torch.no_grad():
    x0_pred = model(x_noisy, test_batch.edge_index, test_batch.edge_attr, 
                    t_tensor, test_batch.batch)

print(f"  {'Atom':>6s} | {'Clean (normalized)':>25s} | {'Noisy (t=500)':>25s} | {'Denoised':>25s}")
print("  " + "-" * 90)
for i in range(min(5, x0_clean.shape[0])):
    clean_str = f"[{x0_clean[i,0]:.3f}, {x0_clean[i,1]:.3f}, {x0_clean[i,2]:.3f}]"
    noisy_str = f"[{x_noisy[i,0]:.3f}, {x_noisy[i,1]:.3f}, {x_noisy[i,2]:.3f}]"
    pred_str = f"[{x0_pred[i,0]:.3f}, {x0_pred[i,1]:.3f}, {x0_pred[i,2]:.3f}]"
    print(f"  {i:>6d} | {clean_str:>25s} | {noisy_str:>25s} | {pred_str:>25s}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("STEP 3 SUMMARY")
print("=" * 60)
print(f"  Model: {NUM_LAYERS}-layer Graph Transformer DDPM")
print(f"  Diffusion steps: T={T}")
print(f"  Noise schedule: linear β=[{BETA_START}, {BETA_END}]")
print(f"  Hidden dim: {HIDDEN_DIM}, Heads: {NUM_HEADS}")
print(f"  Parameters: {total_params:,}")
print(f"  Training epochs: {NUM_EPOCHS}")
print(f"  Training molecules: {NUM_TRAIN}")
print(f"  Final loss: {epoch_losses[-1]:.6f}")
print(f"  Best loss: {best_loss:.6f}")
print(f"\n  Model saved to: {os.path.join(OUTPUT_DIR, 'diffusion_checkpoint.pt')}")

print("\n✅ Step 3 complete. Ready for Step 4.")
