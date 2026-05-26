# De Novo Molecular Design Study — Final Summary Report
Target: SARS-CoV-2 Main Protease (Mpro)
Reference Ligand: CC(=O)NC1=CC=C(C=C1)C(=O)N2CC3=CC=CC=C3C2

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

### Candidate #1
* **SMILES**: `CC(=O)CCCCCCCCc1cccc(O)n1`
* **Combo Score**: 0.6738
* **3D Shape Similarity**: 0.6714
* **QED Score**: 0.6795
* **SA Score**: 2.3511
* **QED Uncertainty (std dev)**: 0.0531

### Candidate #2
* **SMILES**: `CCC1CCC(CCC(=O)Cc2ccccc2)O1`
* **Combo Score**: 0.6668
* **3D Shape Similarity**: 0.6239
* **QED Score**: 0.7671
* **SA Score**: 2.8794
* **QED Uncertainty (std dev)**: 0.0549

### Candidate #3
* **SMILES**: `CCCCCC1CCc2ccccc2O1`
* **Combo Score**: 0.6035
* **3D Shape Similarity**: 0.5730
* **QED Score**: 0.6744
* **SA Score**: 2.4037
* **QED Uncertainty (std dev)**: 0.0528

### Candidate #4
* **SMILES**: `CCC(=O)CCC1CCCC(CC2=CC=CCC2(O)O)O1`
* **Combo Score**: 0.6008
* **3D Shape Similarity**: 0.5416
* **QED Score**: 0.7391
* **SA Score**: 4.0797
* **QED Uncertainty (std dev)**: 0.0492

### Candidate #5
* **SMILES**: `CC1CCCCCC(CCC2(O)C=CC=CC2O)O1`
* **Combo Score**: 0.5860
* **3D Shape Similarity**: 0.4834
* **QED Score**: 0.8255
* **SA Score**: 4.2419
* **QED Uncertainty (std dev)**: 0.0579

### Candidate #6
* **SMILES**: `CCCCCCCc1ccccc1O`
* **Combo Score**: 0.5806
* **3D Shape Similarity**: 0.5390
* **QED Score**: 0.6775
* **SA Score**: 1.6177
* **QED Uncertainty (std dev)**: 0.0618

### Candidate #7
* **SMILES**: `CCCCc1ccc(O)cc1`
* **Combo Score**: 0.5775
* **3D Shape Similarity**: 0.5241
* **QED Score**: 0.7020
* **SA Score**: 1.4218
* **QED Uncertainty (std dev)**: 0.0523

### Candidate #8
* **SMILES**: `CC(=O)CCCCC(=O)CCCc1ccccc1O`
* **Combo Score**: 0.5752
* **3D Shape Similarity**: 0.5245
* **QED Score**: 0.6935
* **SA Score**: 2.0722
* **QED Uncertainty (std dev)**: 0.0481

### Candidate #9
* **SMILES**: `CCCC(=O)CCC1CCCC(CC(=O)C2(O)C=CC=CC2)O1`
* **Combo Score**: 0.5624
* **3D Shape Similarity**: 0.4841
* **QED Score**: 0.7453
* **SA Score**: 4.1463
* **QED Uncertainty (std dev)**: 0.0488

