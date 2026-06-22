import pandas as pd
import numpy as np
import scanpy as sc

# SATURN was originally trained on Tabula Mammalian single-cell atlases: Tabula Sapiens, Tabula Muris, and Tabula Microcebus.
# In this case, we are going to download the updated versions of only Tabula Sapiens and Muris, as Microcebus (lemur) is going to be excluded for now as we only need the first two for cross-species integration and translation.

# --------------------------------------------------------------

# Global settings
cell_type_number_filter = 350
tissue_subset = True
ten_x_subset = True

# Original tissue map from SATURN
human_tissue_map = {
    "Lymph_Node": "lymph_node",
    "Thymus": "thymus",
    "Liver": "liver",
    "Heart": "heart_and_aorta",
    "Lung": "lung",
    "Muscle": "muscle",
    "Spleen": "spleen",
    "Eye": "eye",
    "Bone_Marrow": "bone_marrow",
    "Uterus": "uterus",
    "Fat": "fat",
    "Ovary": "ovary",
    "Vasculature": "muscle",
    "Tongue": "tongue",
    "Mammary": "mammary",
    "Trachea": "trachea",
    "Bladder": "bladder",
    "Prostate": "prostate",
    "Blood": "blood",
    "Salivary_Gland": "salivary_gland",
    "Skin": "skin",
    "Large_Intestine": "intestine",
    "Small_Intestine": "intestine",
    "Stomach": "stomach",
    "Kidney": "kidney",
    "Pancreas": "pancreas",
    "Testis": "testis",
    "Ear": "ear",
}

mouse_tissue_map = {
    "tongue": "tongue",
    "heart": "heart_and_aorta",
    "bone marrow": "bone_marrow",
    "mammary gland": "mammary",
    "adipose tissue": "fat",
    "kidney": "kidney",
    "liver": "liver",
    "lung": "lung",
    "limb muscle": "muscle",
    "pancreas": "pancreas",
    "spleen": "spleen",
    "thymus": "thymus",
    "bladder lumen": "bladder",
    "skin of body": "skin",
    "large intestine": "intestine",
    "trachea": "trachea",
    "diaphragm": "muscle",
    "brain": "brain",
    "brown adipose tissue": "fat",
    "gonadal fat pad": "fat",
    "mesenteric fat pad": "fat",
    "subcutaneous adipose tissue": "fat",
    "aorta": "heart_and_aorta",
}

# Tissues to keep (using standard lower-case naming)
keep_tissues = [
    "bone_marrow",
    "muscle",
    "pancreas",
    "spleen",
    "thymus",
    "trachea",
    "bladder",
    "lung",
    "kidney",
    "skin",
    "heart_and_aorta",
    "liver",
    "intestine",
]

# Ontology setup for coarsening
obo_loc = "../../data/raw/tabula_mammalian/cl.obo.txt"
with open(obo_loc, "r", encoding="utf-8") as f:
    obo = f.readlines()
obo_term_idxs = np.where([o.startswith("[Term]") for o in obo])[0]


# Function to parse OBO term blocks
def parse_group(lines):
    term_id = lines[[o.startswith("id:") for o in lines]][0].strip().split()[1]
    try:
        is_a = lines[[o.startswith("is_a:") for o in lines]][0].strip().split()[1]
    except:
        is_a = None
    name = (
        lines[[o.startswith("name:") for o in lines]][0]
        .strip()
        .split("name:")[1]
        .strip()
    )
    return name, is_a, term_id


# Parse all OBO terms into a DataFrame for easy lookup during coarsening
all_rows = []
for i in range(1, len(obo_term_idxs) - 1):
    ls = np.array(obo[obo_term_idxs[i] : obo_term_idxs[i + 1]])
    all_rows.append(parse_group(ls))

obo_tbl = pd.DataFrame(all_rows, columns=["name", "is_a", "id"]).set_index("id")
obo_tbl.index = obo_tbl.index.astype(str)

# We will exclude certain cell types from coarsening based on their importance or uniqueness, as determined by the original SATURN paper and our domain knowledge.
# This is to ensure that we do not lose critical information during the coarsening process.
EXCLUDED_CTS = [
    1,
    2,
    3,
    4,
    255,
    10,
    548,
    325,
    2371,
    630,
    219,
    11115,
    473,
    145,
    62,
    7010,
]


# Coarsening function that takes a cell type ID and returns the coarsened name and ID based on the OBO hierarchy, while respecting the excluded cell types.
def coarsen(cl_id):
    if cl_id not in obo_tbl.index:
        return "unknown", cl_id

    if not int(cl_id.split(":")[1]) in EXCLUDED_CTS:
        r = obo_tbl.loc[cl_id]
        new_id = r["is_a"]
        if pd.isna(new_id) or new_id not in obo_tbl.index:
            return r["name"], cl_id

        new_name = obo_tbl.loc[new_id]["name"]
        if int(new_id.split(":")[1]) in EXCLUDED_CTS:
            new_id = cl_id
            new_name = obo_tbl.loc[cl_id]["name"]
    else:
        new_id = cl_id
        new_name = obo_tbl.loc[cl_id]["name"]
    return new_name, new_id


# Coarsen all labels in a given Series of cell type IDs, with a maximum coarsening level to prevent over-coarsening.
def coarsen_labels(labs, max_level=2):
    coarsened_ids_dict = {}
    coarsened_names_dict = {}
    for cl in labs.unique():
        if pd.isna(cl):
            continue
        try:
            new_name, new_id = coarsen(cl)
            i = 0
            cl_og = cl
            while new_id != cl:
                cl_store = new_id
                new_name, new_id = coarsen(new_id)
                cl = cl_store
                i += 1
                if i > max_level:
                    break
            coarsened_ids_dict[cl_og] = new_id
            coarsened_names_dict[cl_og] = new_name
        except:
            continue
    return coarsened_ids_dict, coarsened_names_dict


# Main processing function that takes a file path to an AnnData object, processes it according to the specified steps (tissue mapping, assay filtering, coarsening, and cell/gene filtering), and saves the processed metadata and AnnData object to disk.
def process_tabula_dataset(file_path, species_name, max_coarsen_level, tissue_map):
    print(f"\n--- Processing {species_name} ---")

    # Load full AnnData object into memory
    adata = sc.read_h5ad(file_path)

    print(f"Initial cells: {adata.n_obs}, Initial genes: {adata.n_vars}")

    # 1. Map Tissues correctly!
    if "tissue_in_publication" in adata.obs.columns:
        # Sapiens has this column
        adata.obs["tissue_type"] = adata.obs["tissue_in_publication"].map(tissue_map)
    else:
        # Muris: "tissue" column in adata.obs
        adata.obs["tissue_type"] = adata.obs["tissue"].map(tissue_map)

    if tissue_subset:
        adata = adata[adata.obs["tissue_type"].isin(keep_tissues)].copy()
        print(f"Cells remaining after tissue filter: {adata.n_obs}")

    # 2. Map 10x Assay safely
    if ten_x_subset:
        adata = adata[
            adata.obs["assay"].str.contains("10x", case=False, na=False)
        ].copy()
        print(f"Cells remaining after 10x assay filter: {adata.n_obs}")
    # 3. Coarsen Labels
    c_ids, c_names = coarsen_labels(
        adata.obs["cell_type_ontology_term_id"], max_level=max_coarsen_level
    )
    adata.obs["coarse_cell_id"] = (
        adata.obs["cell_type_ontology_term_id"]
        .map(c_ids)
        .fillna(adata.obs["cell_type_ontology_term_id"])
    )
    adata.obs["coarse_cell_type"] = (
        adata.obs["cell_type_ontology_term_id"]
        .map(c_names)
        .fillna(adata.obs["cell_type"])
    )

    # 4. Filter by Cell Type Count (> 350 cells per cell type)
    if cell_type_number_filter > 0:
        vc = adata.obs["cell_type"].value_counts()
        valid_cell_types = vc[vc > cell_type_number_filter].index
        adata = adata[adata.obs["cell_type"].isin(valid_cell_types)].copy()
        print(f"Cells remaining after cell type count filter: {adata.n_obs}")

    # 5. Retain protein-coding genes only
    protein_coding_mask = (
        adata.var["feature_type"] == "protein_coding"
    )  # feature_type in sapiens and muris, check for others
    adata = adata[:, protein_coding_mask].copy()
    print(f"Genes remaining after protein-coding filter: {adata.n_vars}")

    # 6. Filter cells with less than 500 genes expressed
    sc.pp.filter_cells(adata, min_genes=500)
    print(f"Cells remaining after gene count filter: {adata.n_obs}")

    # 7. Filter genes expressed in less than 1000 cells
    sc.pp.filter_genes(adata, min_cells=1000)
    print(f"Genes remaining after cell count filter: {adata.n_vars}")

    print("\n--- Final Dataset Summary ---\n")

    print(f"Final cells: {adata.n_obs}, Final genes: {adata.n_vars}")

    # 8. Save outputs
    cols_to_keep = [
        c
        for c in [
            "cell_type",
            "cell_type_ontology_term_id",
            "coarse_cell_type",
            "coarse_cell_id",
            "tissue",
            "tissue_type",
            "tissue_in_publication",
            "assay",
            "disease",
        ]
        if c in adata.obs.columns
    ]

    csv_filename = f"../../data/processed/tabula_mammalian/{species_name}_metadata.csv"
    adata.obs[cols_to_keep].to_csv(csv_filename)
    print(f"Saved metadata to {csv_filename}")

    h5ad_filename = (
        f"../../data/processed/tabula_mammalian/{species_name}_processed.h5ad"
    )
    adata.write_h5ad(h5ad_filename)
    print(f"Saved processed AnnData to {h5ad_filename}")


# --------------------------------------------------------------

# Main execution: Process both Tabula Sapiens and Tabula Muris datasets with the specified parameters for coarsening and tissue mapping.
# The processed datasets will be saved to local storage for downstream analysis and integration.
process_tabula_dataset(
    "../../data/raw/tabula_mammalian/muris_senis.h5ad",
    "muris",
    max_coarsen_level=1,
    tissue_map=mouse_tissue_map,
)

process_tabula_dataset(
    "../../data/raw/tabula_mammalian/sapiens.h5ad",
    "sapiens",
    max_coarsen_level=2,
    tissue_map=human_tissue_map,
)

print("\nAll datasets processed successfully!")
