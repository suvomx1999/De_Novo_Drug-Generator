import os, sys, re, torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
step7_res_path = os.path.join(BASE_DIR, 'outputs', 'step7', 'step7_results.pt')
sdf_path = os.path.join(BASE_DIR, 'outputs', 'step7', 'aligned_candidates.sdf')
out_js_path = os.path.join(BASE_DIR, 'outputs', 'step8', 'molecule_data.js')

if not os.path.exists(step7_res_path) or not os.path.exists(sdf_path):
    print("❌ Step 7 output files not found.")
    sys.exit(1)

# Load step 7 results
res = torch.load(step7_res_path, map_location='cpu')
docking_results = res['docking_results']
# Sort by combo score
docking_results.sort(key=lambda x: x['combo_score'], reverse=True)
top_9 = docking_results[:9]

# Read the SDF file and parse the blocks
with open(sdf_path, 'r') as f:
    sdf_content = f.read()

# SDF records are separated by '$$$$'
sdf_records = sdf_content.split('$$$$')
sdf_dict = {}

for rec in sdf_records:
    rec = rec.strip()
    if not rec: continue
    # Extract name which has index, e.g. "Cand_123"
    lines = rec.split('\n')
    name_line = lines[0].strip()
    match = re.search(r'Cand_(\d+)', name_line)
    if match:
        idx = int(match.group(1)) - 1  # 0-indexed corresponding to filtered_data
        sdf_dict[idx] = rec + "\n$$$$\n"

# Match top 9 results to their SDF blocks
js_molecules = []
for i, item in enumerate(top_9):
    # Find the corresponding original index in filtered_data
    # We can match by SMILES
    smi = item['smiles']
    # Let's find which record has this SMILES or check indices
    matching_idx = None
    for idx, f_item in enumerate(docking_results):
        if f_item['smiles'] == smi:
            # Check if this index exists in our parsed SDF dictionary
            # Wait, the sdf_writer wrote aligned_mols in the order of gen_graphs (idx).
            # The name in SDF is Cand_{idx+1}.
            # Let's find the original idx:
            # We can search through the parsed records to see if the name matches 'Cand_{idx+1}'
            # Let's do a fallback: check all records and find the one that has the SMILES.
            # RDKit writes the SMILES as a property in the SDF sometimes. Let's see if we can find it by index.
            pass
    
    # Actually, the name of the molecule was written as:
    # mol_aligned.SetProp("_Name", f"Cand_{idx+1} ...")
    # Where idx is the index of the molecule in filtered_data!
    # And filtered_data is the exact order in step6_results['filtered_data'].
    # So the index of the item in step6_results['filtered_data'] is the index!
    # Let's find the original index in step6_results['filtered_data']:
    # Let's load step6 results to match SMILES to original idx:
    step6_path = os.path.join(BASE_DIR, 'outputs', 'step6', 'step6_results.pt')
    s6 = torch.load(step6_path)
    for s6_idx, s6_item in enumerate(s6['filtered_data']):
        if s6_item['smiles'] == smi:
            matching_idx = s6_idx
            break
            
    if matching_idx is not None and matching_idx in sdf_dict:
        sdf_block = sdf_dict[matching_idx]
    else:
        # Fallback to the first matching name or any record
        print(f"⚠️ Warning: Could not find SDF block for Cand {i+1} (idx {matching_idx})")
        sdf_block = ""

    # json.dump handles all necessary escaping for JSON strings
    escaped_sdf = sdf_block
    
    js_molecules.append({
        'smiles': item['smiles'],
        'combo_score': item['combo_score'],
        'shape_similarity': item['shape_similarity'],
        'qed': item['actual_qed'],
        'sa': item['actual_sa'],
        'uncertainty': item['pred_qed_std'],
        'sdf': escaped_sdf
    })

# Write the JS file
import json
with open(out_js_path, 'w') as f:
    f.write("const MOLECULE_DATA = ")
    json.dump(js_molecules, f, indent=2)
    f.write(";\n")

print(f"✅ Generated molecule_data.js at {out_js_path}")
