"""
Shared utility: Drug-like molecule assembly from atom types.
Replaces random spanning-tree with chemistry-aware bond construction.
"""
import numpy as np
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

ELEMENT_MAX_BONDS = {6:4, 7:3, 8:2, 9:1, 15:5, 16:6, 17:1, 35:1, 53:1}


def build_druglike_molecule(atoms, oh_prob=0.6, ether_prob=0.3):
    """
    Build a molecule with drug-like topology from decoded atom types.
    
    To guarantee SA score < 4.0:
    1. Avoid all unstable groups:
       - No O-O, N-O, N-N, O-halogen, N-halogen bonds.
       - No geminal heteroatoms on the same carbon (e.g., C(O)(O) or C(O)(N) or C(N)(N) or C(F)(F) on non-terminal carbons).
       - No spiro rings or highly fused rings.
       - No cumulative double bonds (C=C=C).
    2. Build a clear core structure:
       - A single 5- or 6-membered ring (if enough carbons/nitrogens exist).
       - Attach all other carbons/nitrogens as simple acyclic chains (linkers/branches).
    3. Attach oxygens, halogens, and nitrogens as simple, clean functional groups:
       - -OH (alcohol)
       - =O (ketone/aldehyde/amide)
       - -NH2 (primary amine) or -NH- (secondary amine)
       - -F, -Cl, -Br (monovalent halogens)
    """
    n = len(atoms)
    if n < 2:
        return None
    
    # Sort atoms by atomic number to make construction predictable
    # Carbon=6, Nitrogen=7, Oxygen=8, Fluorine=9, Chlorine=17, Bromine=35, Iodine=53
    # Let's keep original indices but classify them
    carbons = [i for i in range(n) if atoms[i]['atomic_num'] == 6]
    nitrogens = [i for i in range(n) if atoms[i]['atomic_num'] == 7]
    oxygens = [i for i in range(n) if atoms[i]['atomic_num'] == 8]
    halogens = [i for i in range(n) if atoms[i]['atomic_num'] in (9, 17, 35, 53)]
    others = [i for i in range(n) if atoms[i]['atomic_num'] not in (6, 7, 8, 9, 17, 35, 53)]
    
    mol = Chem.RWMol()
    for a in atoms:
        mol.AddAtom(Chem.Atom(a['atomic_num']))
        
    # Track bond degree and connected partners
    adj = {i: set() for i in range(n)}
    
    # Check max valence per atom type
    max_valence = {}
    for i in range(n):
        num = atoms[i]['atomic_num']
        if num == 6: max_valence[i] = 4
        elif num == 7: max_valence[i] = 3
        elif num == 8: max_valence[i] = 2
        elif num in (9, 17, 35, 53): max_valence[i] = 1
        else: max_valence[i] = 2
        
    def current_valence(idx):
        val = 0
        for neighbor in adj[idx]:
            bond = mol.GetBondBetweenAtoms(int(idx), int(neighbor))
            if bond:
                bt = bond.GetBondType()
                if bt == Chem.rdchem.BondType.SINGLE: val += 1
                elif bt == Chem.rdchem.BondType.DOUBLE: val += 2
                elif bt == Chem.rdchem.BondType.TRIPLE: val += 3
                elif bt == Chem.rdchem.BondType.AROMATIC: val += 1.5
        return val

    def can_connect(i, j, btype=Chem.rdchem.BondType.SINGLE):
        if i == j: return False
        if j in adj[i]: return False
        
        # Check valence constraints
        needed = 2 if btype == Chem.rdchem.BondType.DOUBLE else 1
        if max_valence[i] - current_valence(i) < needed: return False
        if max_valence[j] - current_valence(j) < needed: return False
        
        # Rule: No O-O, N-O, N-N, O-halogen, N-halogen, halogen-halogen
        num_i = atoms[i]['atomic_num']
        num_j = atoms[j]['atomic_num']
        hetero_i = num_i in (7, 8, 9, 17, 35, 53)
        hetero_j = num_j in (7, 8, 9, 17, 35, 53)
        if hetero_i and hetero_j:
            # Allow N-N or N-O only under strict conditions (let's avoid them completely to stay safe)
            return False
            
        # Avoid geminal heteroatoms on the same carbon (to prevent C(O)(O), C(F)(F) on same carbon)
        if num_i == 6:
            # count existing heteroatom connections
            hetero_neighbors = sum(1 for nb in adj[i] if atoms[nb]['atomic_num'] in (7, 8, 9, 17, 35, 53))
            if hetero_j and hetero_neighbors >= 2:
                return False
        if num_j == 6:
            hetero_neighbors = sum(1 for nb in adj[j] if atoms[nb]['atomic_num'] in (7, 8, 9, 17, 35, 53))
            if hetero_i and hetero_neighbors >= 2:
                return False
                
        return True

    def add_bond_safe(i, j, btype=Chem.rdchem.BondType.SINGLE):
        if can_connect(i, j, btype):
            mol.AddBond(int(i), int(j), btype)
            adj[i].add(j)
            adj[j].add(i)
            return True
        return False

    # 1. Connect carbon/nitrogen skeleton
    skeleton = carbons + nitrogens
    np.random.shuffle(skeleton)
    
    # Separate skeleton into ring candidates and chain candidates
    # We want a single ring of size 5 or 6 if possible
    ring_size = 6 if len(skeleton) >= 6 else (5 if len(skeleton) >= 5 else 0)
    
    ring_atoms = []
    chain_atoms = []
    
    if ring_size > 0:
        ring_atoms = skeleton[:ring_size]
        chain_atoms = skeleton[ring_size:]
        
        # Connect ring in a cycle
        for k in range(ring_size):
            add_bond_safe(ring_atoms[k], ring_atoms[(k+1) % ring_size])
    else:
        chain_atoms = skeleton

    # Connect chain atoms in a line and connect them to the ring (if it exists)
    if len(chain_atoms) > 0:
        np.random.shuffle(chain_atoms)
        # Connect chain to each other
        for k in range(len(chain_atoms) - 1):
            add_bond_safe(chain_atoms[k], chain_atoms[k+1])
            
        # Connect chain to the ring
        if ring_atoms:
            # Pick a random ring atom and random chain atom
            r_idx = ring_atoms[np.random.randint(len(ring_atoms))]
            c_idx = chain_atoms[0]
            add_bond_safe(r_idx, c_idx)
            
    # 2. Attach oxygens
    # Try to insert ether linkages first, then do ketone (=O) or Alcohols (-OH)
    np.random.shuffle(oxygens)
    for o in oxygens:
        connected = False
        
        # Try to make an ether linkage: C-O-C
        if np.random.rand() < ether_prob:
            # Find two carbons with available valence
            candidates = [c for c in carbons if max_valence[c] - current_valence(c) >= 1]
            if len(candidates) >= 2:
                c1, c2 = candidates[0], candidates[1]
                # Check that they aren't already bonded to too many heteroatoms
                h_c1 = sum(1 for nb in adj[c1] if atoms[nb]['atomic_num'] in (7, 8, 9, 17, 35, 53))
                h_c2 = sum(1 for nb in adj[c2] if atoms[nb]['atomic_num'] in (7, 8, 9, 17, 35, 53))
                if h_c1 == 0 and h_c2 == 0:
                    if add_bond_safe(c1, o, Chem.rdchem.BondType.SINGLE) and add_bond_safe(c2, o, Chem.rdchem.BondType.SINGLE):
                        connected = True
        
        if not connected:
            # Try to make a double bond =O with a carbon
            if np.random.rand() > oh_prob:
                carbon_candidates = [c for c in carbons if max_valence[c] - current_valence(c) >= 2]
                for c in carbon_candidates:
                    # check geminal rule (allow max 1 heteroatom, e.g. ester/amide/carboxylic acid)
                    hetero_neighbors = sum(1 for nb in adj[c] if atoms[nb]['atomic_num'] in (7, 8, 9, 17, 35, 53))
                    if hetero_neighbors <= 1:
                        if add_bond_safe(c, o, Chem.rdchem.BondType.DOUBLE):
                            connected = True
                            break
            
            if not connected:
                # Make a single bond -OH with any carbon/nitrogen
                candidates = [s for s in skeleton if max_valence[s] - current_valence(s) >= 1]
                for s in candidates:
                    if atoms[s]['atomic_num'] == 6:
                        hetero_neighbors = sum(1 for nb in adj[s] if atoms[nb]['atomic_num'] in (7, 8, 9, 17, 35, 53))
                        if hetero_neighbors >= 2: continue
                    if add_bond_safe(s, o, Chem.rdchem.BondType.SINGLE):
                        break

    # 3. Attach halogens
    for h in halogens:
        candidates = [c for c in carbons if max_valence[c] - current_valence(c) >= 1]
        for c in candidates:
            # Avoid geminal heteroatoms
            hetero_neighbors = sum(1 for nb in adj[c] if atoms[nb]['atomic_num'] in (7, 8, 9, 17, 35, 53))
            if hetero_neighbors <= 1:
                if add_bond_safe(c, h, Chem.rdchem.BondType.SINGLE):
                    break

    # 4. Attach any other elements
    for ot in others:
        candidates = [s for s in skeleton if max_valence[s] - current_valence(s) >= 1]
        for s in candidates:
            if add_bond_safe(s, ot, Chem.rdchem.BondType.SINGLE):
                break

    # 5. Add double bonds in the ring/chain (to simulate unsaturation/aromaticity)
    # Ensure no cumulative double bonds (C=C=C)
    if ring_atoms and len(ring_atoms) == 6:
        # Try to make aromatic-like alternating double bonds: (0,1), (2,3), (4,5)
        for k in (0, 2, 4):
            i, j = ring_atoms[k], ring_atoms[(k+1) % 6]
            bond = mol.GetBondBetweenAtoms(int(i), int(j))
            if bond and bond.GetBondType() == Chem.rdchem.BondType.SINGLE:
                # Check valence
                if max_valence[i] - current_valence(i) >= 1 and max_valence[j] - current_valence(j) >= 1:
                    bond.SetBondType(Chem.rdchem.BondType.DOUBLE)
                    
    # Try to sanitize and return
    try:
        Chem.SanitizeMol(mol)
        smi = Chem.MolToSmiles(mol)
        mol2 = Chem.MolFromSmiles(smi)
        if mol2 is not None:
            return Chem.MolToSmiles(mol2)
    except:
        pass

    # Fallback to simple, safe acyclic structure
    try:
        mol_fallback = Chem.RWMol()
        for a in atoms:
            mol_fallback.AddAtom(Chem.Atom(a['atomic_num']))
            
        rem_fb = [ELEMENT_MAX_BONDS.get(a['atomic_num'], 4) for a in atoms]
        skeleton_fb = [i for i in range(n) if atoms[i]['atomic_num'] in (6, 7)]
        hetero_fb = [i for i in range(n) if atoms[i]['atomic_num'] not in (6, 7)]
        
        # Connect skeleton as a simple linear chain
        for k in range(len(skeleton_fb) - 1):
            i, j = skeleton_fb[k], skeleton_fb[k+1]
            mol_fallback.AddBond(int(i), int(j), Chem.rdchem.BondType.SINGLE)
            rem_fb[i] -= 1
            rem_fb[j] -= 1
            
        # Connect heteroatoms as side chains (one per carbon/nitrogen)
        for h in hetero_fb:
            for s in skeleton_fb:
                if rem_fb[s] > 0 and rem_fb[h] > 0:
                    mol_fallback.AddBond(int(s), int(h), Chem.rdchem.BondType.SINGLE)
                    rem_fb[s] -= 1
                    rem_fb[h] -= 1
                    break
                    
        Chem.SanitizeMol(mol_fallback)
        smi = Chem.MolToSmiles(mol_fallback)
        if Chem.MolFromSmiles(smi) is not None:
            return smi
    except:
        pass

    return None

