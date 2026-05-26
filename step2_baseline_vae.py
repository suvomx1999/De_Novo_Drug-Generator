"""
Step 2 — Baseline VAE (Sanity Check Model)
De Novo Drug Generation System

Builds and trains a simple SMILES-based Variational Autoencoder (VAE)
using character-level tokenization. Generates new SMILES and reports
validity, uniqueness, and training loss.
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# ============================================================
# Configuration
# ============================================================
# Use CPU - MPS has numerical instability with GRU operations
DEVICE = torch.device('cpu')
print(f"Using device: {DEVICE}")

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'zinc250k.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'step2')
os.makedirs(OUTPUT_DIR, exist_ok=True)

LATENT_DIM = 128
HIDDEN_DIM = 256
EMBED_DIM = 64
NUM_LAYERS = 2
BATCH_SIZE = 64
NUM_EPOCHS = 10
NUM_TRAIN = 50000
NUM_GENERATE = 100
MAX_SEQ_LEN = 120  # Max SMILES length + padding

print("=" * 60)
print("STEP 2 — Baseline VAE (Sanity Check Model)")
print("=" * 60)

# ============================================================
# 1. Load data and build tokenizer
# ============================================================
print("\n[1/7] Loading data and building character-level tokenizer...")

df = pd.read_csv(DATA_PATH)
df['smiles'] = df['smiles'].str.strip()
all_smiles = df['smiles'].tolist()[:NUM_TRAIN]

# Build character vocabulary
PAD_TOKEN = '<pad>'
SOS_TOKEN = '<sos>'
EOS_TOKEN = '<eos>'

# Collect all unique characters
chars = set()
for smi in all_smiles:
    chars.update(smi)
chars = sorted(list(chars))

# Build vocabulary
vocab = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN] + chars
char_to_idx = {c: i for i, c in enumerate(vocab)}
idx_to_char = {i: c for i, c in enumerate(vocab)}

VOCAB_SIZE = len(vocab)
PAD_IDX = char_to_idx[PAD_TOKEN]
SOS_IDX = char_to_idx[SOS_TOKEN]
EOS_IDX = char_to_idx[EOS_TOKEN]

print(f"  Vocabulary size: {VOCAB_SIZE}")
print(f"  Number of training SMILES: {len(all_smiles)}")
print(f"  Max SMILES length in data: {max(len(s) for s in all_smiles)}")

# ============================================================
# 2. SMILES Dataset
# ============================================================
class SMILESDataset(Dataset):
    def __init__(self, smiles_list, max_len=MAX_SEQ_LEN):
        self.smiles = smiles_list
        self.max_len = max_len
    
    def __len__(self):
        return len(self.smiles)
    
    def __getitem__(self, idx):
        smi = self.smiles[idx]
        # Encode: SOS + SMILES + EOS + PAD
        encoded = [SOS_IDX] + [char_to_idx.get(c, PAD_IDX) for c in smi] + [EOS_IDX]
        
        # Truncate if needed
        if len(encoded) > self.max_len:
            encoded = encoded[:self.max_len]
        
        # Pad
        length = len(encoded)
        encoded = encoded + [PAD_IDX] * (self.max_len - length)
        
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(length, dtype=torch.long)

dataset = SMILESDataset(all_smiles)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
print(f"  Dataset created. Batches per epoch: {len(dataloader)}")

# ============================================================
# 3. VAE Model
# ============================================================
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, latent_dim, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, 
                          batch_first=True, dropout=0.1)
        # Use just last layer hidden state (not bidirectional to simplify)
        self.fc_mu = nn.Linear(hidden_dim * num_layers, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * num_layers, latent_dim)
    
    def forward(self, x):
        embedded = self.embedding(x)
        _, hidden = self.gru(embedded)
        # hidden: (num_layers, batch, hidden_dim)
        hidden = hidden.permute(1, 0, 2).contiguous()
        hidden = hidden.view(hidden.size(0), -1)
        
        mu = self.fc_mu(hidden)
        logvar = torch.clamp(self.fc_logvar(hidden), min=-10, max=10)  # Clamp for stability
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, latent_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.gru = nn.GRU(embed_dim + latent_dim, hidden_dim, num_layers=num_layers, 
                          batch_first=True, dropout=0.1)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x, z):
        # z to initial hidden state
        hidden = self.latent_to_hidden(z)
        hidden = hidden.view(-1, self.num_layers, self.hidden_dim)
        hidden = hidden.permute(1, 0, 2).contiguous()
        
        embedded = self.embedding(x)
        
        # Concatenate z to each time step
        z_expanded = z.unsqueeze(1).expand(-1, embedded.size(1), -1)
        gru_input = torch.cat([embedded, z_expanded], dim=-1)
        
        output, _ = self.gru(gru_input, hidden)
        logits = self.fc_out(output)
        return logits


class SMILES_VAE(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, latent_dim, num_layers):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(vocab_size, embed_dim, hidden_dim, latent_dim, num_layers)
        self.decoder = Decoder(vocab_size, embed_dim, hidden_dim, latent_dim, num_layers)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        
        # Teacher forcing: input is x[:-1], target is x[1:]
        decoder_input = x[:, :-1]
        logits = self.decoder(decoder_input, z)
        
        return logits, mu, logvar
    
    def generate(self, z=None, max_len=MAX_SEQ_LEN, temperature=1.0):
        """Generate SMILES strings from latent vectors z."""
        if z is None:
            z = torch.randn(1, self.latent_dim).to(next(self.parameters()).device)
        
        device = z.device
        batch_size = z.size(0)
        
        # Initialize hidden state
        hidden = self.decoder.latent_to_hidden(z)
        hidden = hidden.view(-1, self.decoder.num_layers, self.decoder.hidden_dim)
        hidden = hidden.permute(1, 0, 2).contiguous()
        
        # Start token
        current_token = torch.full((batch_size, 1), SOS_IDX, dtype=torch.long).to(device)
        
        generated = []
        for _ in range(max_len):
            embedded = self.decoder.embedding(current_token)
            z_step = z.unsqueeze(1)
            gru_input = torch.cat([embedded, z_step], dim=-1)
            output, hidden = self.decoder.gru(gru_input, hidden)
            logits = self.decoder.fc_out(output)
            
            # Sample from distribution
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            current_token = torch.multinomial(probs, 1)
            generated.append(current_token)
            
            # Check if all sequences have produced EOS
            if (current_token == EOS_IDX).all():
                break
        
        generated = torch.cat(generated, dim=1)
        return generated

print("\n[2/7] Building VAE model...")
model = SMILES_VAE(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    latent_dim=LATENT_DIM,
    num_layers=NUM_LAYERS
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print(f"  Model architecture: Encoder(GRU) → Latent({LATENT_DIM}) → Decoder(GRU)")
print(f"  Total parameters: {total_params:,}")

# ============================================================
# 4. Training
# ============================================================
print(f"\n[3/7] Training VAE for {NUM_EPOCHS} epochs on {NUM_TRAIN} molecules...")

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

epoch_losses = []
epoch_recon_losses = []
epoch_kl_losses = []

for epoch in range(NUM_EPOCHS):
    model.train()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    num_batches = 0
    
    # KL annealing: gradually increase KL weight
    kl_weight = min(1.0, (epoch + 1) / 5.0) * 0.1
    
    for batch_idx, (sequences, lengths) in enumerate(dataloader):
        sequences = sequences.to(DEVICE)
        
        logits, mu, logvar = model(sequences)
        
        # Reconstruction loss
        target = sequences[:, 1:]  # shift by 1
        logits_flat = logits.reshape(-1, VOCAB_SIZE)
        target_flat = target.reshape(-1)
        
        recon_loss = F.cross_entropy(logits_flat, target_flat, ignore_index=PAD_IDX)
        
        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        
        loss = recon_loss + kl_weight * kl_loss
        
        # Check for NaN
        if torch.isnan(loss):
            continue
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()
        num_batches += 1
    
    if num_batches == 0:
        print(f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} | WARNING: All batches had NaN loss!")
        continue
        
    avg_loss = total_loss / num_batches
    avg_recon = total_recon / num_batches
    avg_kl = total_kl / num_batches
    
    epoch_losses.append(avg_loss)
    epoch_recon_losses.append(avg_recon)
    epoch_kl_losses.append(avg_kl)
    
    scheduler.step(avg_loss)
    
    print(f"  Epoch {epoch+1:2d}/{NUM_EPOCHS} | Loss: {avg_loss:.4f} | Recon: {avg_recon:.4f} | KL: {avg_kl:.4f} | KL_w: {kl_weight:.3f}")

# ============================================================
# 5. Plot training loss curve
# ============================================================
print(f"\n[4/7] Plotting training loss curve...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

epochs_range = range(1, len(epoch_losses)+1)
ax1.plot(epochs_range, epoch_losses, 'b-o', linewidth=2, markersize=6, label='Total Loss')
ax1.plot(epochs_range, epoch_recon_losses, 'r-s', linewidth=2, markersize=6, label='Recon Loss')
ax1.plot(epochs_range, epoch_kl_losses, 'g-^', linewidth=2, markersize=6, label='KL Loss')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('VAE Training Loss Curve', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

ax2.plot(epochs_range, epoch_recon_losses, 'r-s', linewidth=2, markersize=6)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Reconstruction Loss', fontsize=12)
ax2.set_title('Reconstruction Loss (Detail)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
loss_path = os.path.join(OUTPUT_DIR, 'vae_training_loss.png')
plt.savefig(loss_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved to: {loss_path}")

# ============================================================
# 6. Generate new SMILES
# ============================================================
print(f"\n[5/7] Generating {NUM_GENERATE} new SMILES by sampling from latent space...")

model.eval()
generated_smiles = []

with torch.no_grad():
    for i in range(0, NUM_GENERATE, 32):
        batch_size = min(32, NUM_GENERATE - i)
        z = torch.randn(batch_size, LATENT_DIM).to(DEVICE)
        tokens = model.generate(z, max_len=MAX_SEQ_LEN, temperature=0.8)
        
        for j in range(batch_size):
            smi_chars = []
            for t in tokens[j]:
                t = t.item()
                if t == EOS_IDX:
                    break
                if t not in (PAD_IDX, SOS_IDX):
                    smi_chars.append(idx_to_char.get(t, ''))
            smi = ''.join(smi_chars)
            generated_smiles.append(smi)

print(f"  Generated {len(generated_smiles)} SMILES strings.")

# ============================================================
# 7. Evaluate generated SMILES
# ============================================================
print(f"\n[6/7] Evaluating generated SMILES...")

valid_generated = []
for smi in generated_smiles:
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        valid_generated.append(Chem.MolToSmiles(mol))  # Canonicalize

validity = len(valid_generated) / len(generated_smiles) * 100
unique_smiles = set(valid_generated)
uniqueness = len(unique_smiles) / max(len(valid_generated), 1) * 100

print(f"  Total generated: {len(generated_smiles)}")
print(f"  Valid SMILES: {len(valid_generated)} ({validity:.1f}%)")
print(f"  Unique SMILES: {len(unique_smiles)} ({uniqueness:.1f}%)")

# ============================================================
# 8. Show examples
# ============================================================
print(f"\n[7/7] Example generated SMILES:")
print("-" * 50)

examples = generated_smiles[:5]
for i, smi in enumerate(examples):
    mol = Chem.MolFromSmiles(smi)
    status = "✅ Valid" if mol is not None else "❌ Invalid"
    print(f"  {i+1}. {smi}")
    print(f"     Status: {status}")

# Also show 5 valid examples if available
if valid_generated:
    print(f"\n  5 Valid generated molecules:")
    for i, smi in enumerate(valid_generated[:5]):
        print(f"    {i+1}. {smi}")

# Draw valid generated molecules
from rdkit.Chem import Draw
if len(valid_generated) >= 1:
    mols_to_draw = [Chem.MolFromSmiles(s) for s in valid_generated[:min(9, len(valid_generated))] if Chem.MolFromSmiles(s) is not None]
    if mols_to_draw:
        n_draw = min(9, len(mols_to_draw))
        grid_img = Draw.MolsToGridImage(
            mols_to_draw[:n_draw], 
            molsPerRow=3, 
            subImgSize=(350, 300),
            legends=[valid_generated[i][:30] + '...' if len(valid_generated[i]) > 30 else valid_generated[i] for i in range(n_draw)]
        )
        gen_img_path = os.path.join(OUTPUT_DIR, 'generated_molecules.png')
        grid_img.save(gen_img_path)
        print(f"\n  Generated molecules grid saved to: {gen_img_path}")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("STEP 2 SUMMARY")
print("=" * 60)
print(f"  Model: SMILES VAE (GRU Encoder, GRU Decoder)")
print(f"  Latent dim: {LATENT_DIM}")
print(f"  Training epochs: {NUM_EPOCHS}")
print(f"  Training molecules: {NUM_TRAIN}")
if epoch_losses:
    print(f"  Final training loss: {epoch_losses[-1]:.4f}")
    print(f"  Final recon loss: {epoch_recon_losses[-1]:.4f}")
    print(f"  Final KL loss: {epoch_kl_losses[-1]:.4f}")
print(f"  Generated: {NUM_GENERATE} SMILES")
print(f"  Validity: {validity:.1f}%")
print(f"  Uniqueness: {uniqueness:.1f}%")

# Save model and tokenizer for later steps
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab': vocab,
    'char_to_idx': char_to_idx,
    'idx_to_char': idx_to_char,
    'epoch_losses': epoch_losses,
    'epoch_recon_losses': epoch_recon_losses,
    'epoch_kl_losses': epoch_kl_losses,
    'validity': validity,
    'uniqueness': uniqueness,
    'valid_generated': valid_generated,
    'generated_smiles': generated_smiles,
}, os.path.join(OUTPUT_DIR, 'vae_checkpoint.pt'))
print(f"\n  Model saved to: {os.path.join(OUTPUT_DIR, 'vae_checkpoint.pt')}")

print("\n✅ Step 2 complete. Ready for Step 3.")
