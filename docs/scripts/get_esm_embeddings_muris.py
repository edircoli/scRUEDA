import scanpy as sc
import urllib.request
import gzip
from Bio import SeqIO
from transformers import EsmModel, AutoTokenizer
from tqdm.auto import tqdm
import os
import torch
import random

# SATURN originally use embeddings from multiple ESM models for training, one of which was the ESM-1b 650M parameters model.
# This script is used for getting the genes in a .h5ad file and extracting the ESM embeddings from all genes (accounting for isoforms) on it.

# --------------------------------------------------------------
# File paths and general settings
subset = False
batch_size = 8
max_length = 1024
species = "mouse"
in_file = f"../../data/raw/pancreas/adata_{species}_pancreas.h5ad"
emb_folder = "../../data/processed/pancreas/esm_embeddings"

# Load data
adata = sc.read_h5ad(in_file, backed="r")
target_genes = set(adata.var["feature_id"])
print(f"Found {len(target_genes)} target genes in the dataset.")

# Loading Ensembl server (?)
if species == "human":
    ensembl_url = "http://ftp.ensembl.org/pub/release-111/fasta/homo_sapiens/pep/Homo_sapiens.GRCh38.pep.all.fa.gz"
    fasta_path = "../../data/sapiens_ensembl.pep.all.fa.gz"
else:
    ensembl_url = "http://ftp.ensembl.org/pub/release-111/fasta/mus_musculus/pep/Mus_musculus.GRCm39.pep.all.fa.gz"
    fasta_path = "../../data/muris_ensembl.pep.all.fa.gz"

# Loading whole proteome for species
if not os.path.exists(fasta_path):
    print(f"Downloading Ensembl proteome for {species}...")
    urllib.request.urlretrieve(ensembl_url, fasta_path)
else:
    print(f"Ensembl proteome for {species} already exists.")

# Getting sequences from EnsemblIDs
print("Parsing sequences and resolving longest isoforms...")
gene_to_seq = {}

with gzip.open(fasta_path, "rt") as handle:
    for record in SeqIO.parse(handle, "fasta"):
        # Extract description from record
        description = record.description

        if "gene:" in description and "transcript:" in description:
            # Extract gene block
            gene_block = [
                tag for tag in description.split() if tag.startswith("gene:")
            ][0]
            transcript_block = [
                tag for tag in description.split() if tag.startswith("transcript")
            ][0]
            # Extract gene ID (without version)
            gene_id = gene_block.replace("gene:", "").split(".")[0]
            transcript_id = transcript_block.replace("transcript:", "").split(".")[0]

            # Check if Ensembl ID is in our target genes
            if gene_id in target_genes:
                seq_str = str(record.seq)  # sequence!

                # Init gene in dictionary
                if gene_id not in gene_to_seq:
                    gene_to_seq[gene_id] = {}
                # Add sequence ONLY if we don't have an identical protein sequence saved for this gene from a different transcript
                if seq_str not in gene_to_seq[gene_id].values():
                    gene_to_seq[gene_id][transcript_id] = seq_str

print(
    f"Mapped {len(gene_to_seq)} genes out of {len(target_genes)} to at least one protein sequence."
)

# Total unique isoforms
total_isoforms = sum(len(isoforms) for isoforms in gene_to_seq.values())
print(f"Total unique isoforms across all genes: {total_isoforms}")

# Subset if True (for testing)
if subset:
    print(f"Using subset for testing ESM embedding extraction...")
    keys = list(gene_to_seq.keys())
    subset_keys = random.sample(keys, int(0.001 * len(keys)))
    gene_to_seq = {k: gene_to_seq[k] for k in subset_keys}
    total_isoforms = sum(len(isoforms) for isoforms in gene_to_seq.values())
    print(f"Using subset of {len(gene_to_seq)} genes.")
    print(f"Total unique isoforms across all genes in subset: {total_isoforms}")

# Set device and model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "esm2_t33_650M_UR50D"
model_path = f"facebook/{model_name}"  # baseline model, reported to have basically the same performance in SATURN as the 3B model
out_file = f"{emb_folder}/{species}_{model_name}"

# Load model
print(f"Loading {model_name} onto {device}...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = EsmModel.from_pretrained(model_path)
model.to(device)
model.eval()

# --------------------------------------------------------------
# ESM LOOP!

# 1. Flatten internally for GPU efficiency
print("Preparing batches...")
flat_data = []
for gene_id, transcripts in gene_to_seq.items():  # {gene_id : {transcript_id : seq}}
    for transcript_id, seq in transcripts.items():  # {transcript_id : seq}
        flat_data.append(
            {"gene_id": gene_id, "transcript_id": transcript_id, "sequence": seq}
        )

# 2. Initialize the nested output dictionary
nested_embeddings = {gene_id: {} for gene_id in gene_to_seq.keys()}

# 3. Process in fast efficient batches
print(
    f"Computing embeddings for {len(flat_data)} total isoforms in batches of {batch_size}..."
)
for i in tqdm(range(0, len(flat_data), batch_size)):
    # Batching
    batch = flat_data[i : i + batch_size]
    # Extracting sequences from batch
    batch_seqs = [item["sequence"] for item in batch]

    inputs = tokenizer(
        batch_seqs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        # Extract CLS token
        cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu()

    # Reconstruct the nested dictionary on the fly!
    for j, item in enumerate(batch):
        gene = item["gene_id"]
        transcript = item["transcript_id"]
        nested_embeddings[gene][transcript] = cls_embeddings[j]

# --------------------------------------------------------------
# SAVING
torch.save(nested_embeddings, out_file)
