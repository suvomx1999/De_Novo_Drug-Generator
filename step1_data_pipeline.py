"""
Step 1 — Environment Setup & Data Pipeline
De Novo Drug Generation System

Loads ZINC250k dataset, parses SMILES with RDKit, filters invalid molecules,
converts valid SMILES to molecular graphs, and prints verification output.
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from rdkit import RDLogger

# Suppress RDKit warnings for cleaner output
RDLogger.DisableLog('rdApp.*')

# ============================================================
# 1. Load the ZINC250k dataset
# ============================================================
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'zinc250k.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs', 'step1')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("STEP 1 — Environment Setup & Data Pipeline")
print("=" * 60)

print("\n[1/5] Loading ZINC250k dataset...")
df = pd.read_csv(DATA_PATH)

# Clean SMILES strings (remove whitespace/newlines)
df['smiles'] = df['smiles'].str.strip()

total_loaded = len(df)
print(f"  Total molecules loaded: {total_loaded}")
print(f"  Columns: {list(df.columns)}")
print(f"  First 3 SMILES:\n    {df['smiles'].iloc[0]}\n    {df['smiles'].iloc[1]}\n    {df['smiles'].iloc[2]}")

# ============================================================
# 2-3. Parse each SMILES using RDKit & Filter invalid
# ============================================================
print("\n[2/5] Parsing SMILES with RDKit and filtering invalid molecules...")

valid_smiles = []
valid_mols = []
invalid_count = 0

for smi in df['smiles']:
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        valid_smiles.append(smi)
        valid_mols.append(mol)
    else:
        invalid_count += 1

total_valid = len(valid_smiles)
print(f"  Total valid molecules after filtering: {total_valid}")
print(f"  Invalid molecules removed: {invalid_count}")
print(f"  Validity rate: {total_valid / total_loaded * 100:.2f}%")

# ============================================================
# 4. Convert each valid SMILES into a molecular graph
# ============================================================
print("\n[3/5] Converting valid SMILES to molecular graphs...")

# Bond type mapping
BOND_TYPE_MAP = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4,
}

def mol_to_graph(mol):
    """
    Convert an RDKit Mol object to a PyTorch Geometric Data object.
    
    Node features (per atom):
      - Atomic number (int)
      - Total valence (int)
      - Is aromatic (0 or 1)
    
    Edge features (per bond, bidirectional):
      - Bond type as integer (1=single, 2=double, 3=triple, 4=aromatic)
    """
    # Node features
    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append([
            atom.GetAtomicNum(),
            atom.GetTotalValence(),
            int(atom.GetIsAromatic())
        ])
    
    x = torch.tensor(atom_features, dtype=torch.float)
    
    # Edge index and edge features (bidirectional)
    edge_index = []
    edge_attr = []
    
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = BOND_TYPE_MAP.get(bond.GetBondType(), 0)
        
        # Add both directions
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append([bond_type])
        edge_attr.append([bond_type])
    
    if len(edge_index) > 0:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 1), dtype=torch.float)
    
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# Convert all valid molecules to graphs
graph_data_list = []
for i, mol in enumerate(valid_mols):
    graph = mol_to_graph(mol)
    graph_data_list.append(graph)
    if (i + 1) % 50000 == 0:
        print(f"    Processed {i + 1}/{total_valid} molecules...")

print(f"  Successfully converted {len(graph_data_list)} molecules to graphs.")

# ============================================================
# 5. Print verification output
# ============================================================
print("\n[4/5] Verification — First molecule details:")
print("-" * 50)

first_smiles = valid_smiles[0]
first_mol = valid_mols[0]
first_graph = graph_data_list[0]

print(f"  SMILES: {first_smiles}")
print(f"  Number of atoms: {first_graph.x.shape[0]}")
print(f"  Number of bonds (directed edges): {first_graph.edge_index.shape[1]}")
print(f"\n  Atom features (atomic_num, valence, is_aromatic):")
for i, feat in enumerate(first_graph.x):
    atom = first_mol.GetAtomWithIdx(i)
    print(f"    Atom {i:2d} ({atom.GetSymbol():>2s}): {feat.tolist()}")
    if i >= 9:
        print(f"    ... ({first_graph.x.shape[0] - 10} more atoms)")
        break

print(f"\n  Edge index (source → target), first 10 edges:")
ei = first_graph.edge_index.t().tolist()
ea = first_graph.edge_attr.squeeze().tolist()
if not isinstance(ea, list):
    ea = [ea]
for i in range(min(10, len(ei))):
    bond_name = {1: 'Single', 2: 'Double', 3: 'Triple', 4: 'Aromatic'}.get(int(ea[i]), 'Unknown')
    print(f"    {ei[i][0]:2d} → {ei[i][1]:2d}  (bond type: {int(ea[i])} = {bond_name})")
if len(ei) > 10:
    print(f"    ... ({len(ei) - 10} more edges)")

# ============================================================
# 6. Draw the first molecule
# ============================================================
print(f"\n[5/5] Drawing 2D structure of the first molecule...")

img = Draw.MolToImage(first_mol, size=(500, 400))
img_path = os.path.join(OUTPUT_DIR, 'first_molecule_2d.png')
img.save(img_path)
print(f"  Saved to: {img_path}")

# Also draw a grid of first 9 molecules
grid_img = Draw.MolsToGridImage(
    valid_mols[:9], 
    molsPerRow=3, 
    subImgSize=(350, 300),
    legends=[valid_smiles[i][:30] + '...' if len(valid_smiles[i]) > 30 else valid_smiles[i] for i in range(9)]
)
grid_path = os.path.join(OUTPUT_DIR, 'first_9_molecules_grid.png')
grid_img.save(grid_path)
print(f"  Grid of first 9 molecules saved to: {grid_path}")

# ============================================================
# Summary statistics
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

# Graph statistics
num_atoms_list = [g.x.shape[0] for g in graph_data_list]
num_edges_list = [g.edge_index.shape[1] for g in graph_data_list]

print(f"  Total molecules loaded:         {total_loaded}")
print(f"  Total valid molecules:          {total_valid}")
print(f"  Invalid molecules removed:      {invalid_count}")
print(f"  Avg atoms per molecule:         {np.mean(num_atoms_list):.1f}")
print(f"  Max atoms per molecule:         {np.max(num_atoms_list)}")
print(f"  Min atoms per molecule:         {np.min(num_atoms_list)}")
print(f"  Avg edges per molecule:         {np.mean(num_edges_list):.1f}")
print(f"  Graph dataset size in memory:   {sys.getsizeof(graph_data_list) / 1024:.1f} KB (references)")

# Save processed data for later steps
print("\n  Saving processed data for subsequent steps...")
torch.save({
    'graph_data_list': graph_data_list,
    'valid_smiles': valid_smiles,
    'valid_mols_smiles': valid_smiles,  # Save SMILES since Mol objects aren't serializable easily
}, os.path.join(OUTPUT_DIR, 'processed_graphs.pt'))
print(f"  Saved processed graphs to: {os.path.join(OUTPUT_DIR, 'processed_graphs.pt')}")

print("\n✅ Step 1 complete. Ready for Step 2.")
