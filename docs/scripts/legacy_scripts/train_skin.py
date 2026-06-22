import scanpy as sc
import urllib.request
import gzip
from Bio import SeqIO
from transformers import EsmModel, AutoTokenizer
from tqdm import tqdm
import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import random
import pandas as pd
from rueda import rueda
import anndata as ad
import itertools
import numpy as np

esm_model = "esm2_t33_650M_UR50D"

adata_sapiens = sc.read_h5ad(
    "../../data/processed/tabula_mammalian/sapiens_processed.h5ad", backed="r"
)
adata_muris = sc.read_h5ad(
    "../../data/processed/tabula_mammalian/muris_processed.h5ad", backed="r"
)

esm_sapiens = torch.load(
    f"../../data/processed/tabula_mammalian/esm_embeddings/gene_sapiens_{esm_model}.pt",
    weights_only=True,
)
esm_muris = torch.load(
    f"../../data/processed/tabula_mammalian/esm_embeddings/gene_muris_{esm_model}.pt",
    weights_only=True,
)

esm_sapiens_aligned = dict()
esm_muris_aligned = dict()
missing_sapiens = []
missing_muris = []

esm_mean_sapiens = torch.stack(list(esm_sapiens.values())).mean(0)
esm_mean_muris = torch.stack(list(esm_muris.values())).mean(0)

for gene in adata_sapiens.var_names:
    if gene in esm_sapiens:
        esm_sapiens_aligned[gene] = esm_sapiens[gene]
    else:
        missing_sapiens.append(gene)
        esm_sapiens_aligned[gene] = esm_mean_sapiens

print(
    f"Missing genes from sapiens: {len(missing_sapiens)} / {len(adata_sapiens.var_names)}"
)

for gene in adata_muris.var_names:
    if gene in esm_muris:
        esm_muris_aligned[gene] = esm_muris[gene]
    else:
        missing_muris.append(gene)
        esm_muris_aligned[gene] = esm_mean_muris

print(f"Missing genes from muris: {len(missing_muris)} / {len(adata_muris.var_names)}")


class scDataset(Dataset):
    def __init__(self, adata):
        """
        Faster dataset for training.
        """

        self.var_names = adata.var_names.tolist()
        self.gene_indices = adata.raw.var_names.get_indexer(adata.var_names)

        assert (self.gene_indices >= 0).all(), "Some genes missing in raw matrix"

        # Keep sparse matrix reference
        self.X_raw = adata.raw.X

        self.n_cells = adata.n_obs
        self.n_genes = adata.n_vars

        # Retrieve library sizes
        if "total_counts" in adata.obs.columns:
            self.library_sizes = adata.obs["total_counts"].values.astype(np.float32)

        elif "n_counts" in adata.obs.columns:
            self.library_sizes = adata.obs["n_counts"].values.astype(np.float32)

        else:
            # Precompute library sizes
            if hasattr(self.X_raw, "sum"):
                # Works for in-memory sparse matrices
                self.library_sizes = (
                    np.asarray(self.X_raw.sum(axis=1)).ravel().astype(np.float32)
                )
            else:
                # backed mode (_CSRDataset)
                self.library_sizes = np.zeros(self.n_cells, dtype=np.float32)

                for i in tqdm(range(self.n_cells), desc="Computing library sizes"):
                    self.library_sizes[i] = self.X_raw[i].sum()

    def __len__(self):
        return self.n_cells

    def __getitem__(self, idx):

        sparse_row = self.X_raw[idx]

        # Faster sparse → dense
        dense_row = sparse_row.toarray().ravel().astype(np.float32)

        aligned_counts = dense_row[self.gene_indices]

        tensor_counts = torch.from_numpy(aligned_counts)

        library_size = torch.tensor([self.library_sizes[idx]], dtype=torch.float32)

        return tensor_counts, library_size


adata_sapiens.obs["species"] = "sapiens"
adata_muris.obs["species"] = "muris"

adata_sapiens.to_memory()
adata_muris.to_memory()

adata_sapiens_skin = adata_sapiens[adata_sapiens.obs["tissue_type"] == "skin"]
adata_muris_skin = adata_muris[adata_muris.obs["tissue_type"] == "skin"]

data_sapiens = scDataset(adata_sapiens_skin)
data_muris = scDataset(adata_muris_skin)

num_workers = min(8, os.cpu_count())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader_sapiens = DataLoader(
    dataset=data_sapiens,
    batch_size=128,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=True,
    prefetch_factor=4,
)
train_loader_muris = DataLoader(
    dataset=data_muris,
    batch_size=128,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=True,
    prefetch_factor=4,
)

macrogene_dim = 2048
projection_dim = 256
latent_dim = 256

sapiens_projector = rueda.LinearProjector(macrogene_dim, projection_dim).to(device)
muris_projector = rueda.LinearProjector(macrogene_dim, projection_dim).to(device)

sapiens_macrogene_mapper = rueda.MacrogeneMapper(
    gene_ids=data_sapiens.var_names,
    esm_embeddings=esm_sapiens_aligned,
    macrogene_dim=macrogene_dim,
    projector=sapiens_projector,
).to(device)

muris_macrogene_mapper = rueda.MacrogeneMapper(
    gene_ids=data_muris.var_names,
    esm_embeddings=esm_muris_aligned,
    macrogene_dim=macrogene_dim,
    projector=muris_projector,
).to(device)

autoencoder = rueda.SATURNAutoencoder(
    data_sapiens.n_genes, data_muris.n_genes, macrogene_dim, latent_dim
).to(device)

optimizer = torch.optim.Adam(
    list(sapiens_macrogene_mapper.parameters())
    + list(muris_macrogene_mapper.parameters())
    + list(autoencoder.parameters()),
    lr=1e-3,
)

lambda_l1 = 1e-5
lambda_esm = 10.0
epochs = 100

# tqdm
total_steps = len(train_loader_sapiens) * epochs
pbar = tqdm(total=total_steps, desc="Training")

for epoch in range(epochs):

    batch_iterator = zip(train_loader_sapiens, itertools.cycle(train_loader_muris))

    for batch_idx, (batch_sapiens, batch_muris) in enumerate(batch_iterator):

        optimizer.zero_grad()
        # Sapiens
        sapiens_counts = batch_sapiens[0].to(device)
        sapiens_lib_size = batch_sapiens[1].to(device)
        # Muris
        muris_counts = batch_muris[0].to(device)
        muris_lib_size = batch_muris[1].to(device)

        # Forward pass to macrogene mapper
        x_sap = sapiens_macrogene_mapper(sapiens_counts)
        x_mur = muris_macrogene_mapper(muris_counts)

        # Compute loss: MSE(cosine_similarity(macrogene_weights, macrogene_weights_shuffled), cosine_similarity(esm_embeddings, esm_embeddings_shuffled))
        loss_sapiens_esm = sapiens_macrogene_mapper.gene_weight_ranking_loss(
            esm_sapiens_aligned
        )
        loss_muris_esm = muris_macrogene_mapper.gene_weight_ranking_loss(
            esm_muris_aligned
        )

        # Loss macrogene mapper
        loss_esm = lambda_esm * (loss_sapiens_esm + loss_muris_esm)

        # Forward pass to autoencoder (two forward passes, same autoencoder)
        sapiens_weights = sapiens_macrogene_mapper.get_weights().t()
        dist_sapiens = autoencoder(x_sap, sapiens_lib_size, sapiens_weights, "sapiens")

        muris_weights = muris_macrogene_mapper.get_weights().t()
        dist_muris = autoencoder(x_mur, muris_lib_size, muris_weights, "muris")

        # Loss autoencoder
        loss_sapiens_ae = -dist_sapiens.log_prob(sapiens_counts).sum(dim=-1).mean()
        loss_muris_ae = -dist_muris.log_prob(muris_counts).sum(dim=-1).mean()
        loss_ae = loss_sapiens_ae + loss_muris_ae

        # Loss l1 macrogene weights
        loss_l1 = lambda_l1 * (
            sapiens_macrogene_mapper.l1_loss() + muris_macrogene_mapper.l1_loss()
        )

        # Total loss
        loss = loss_ae + loss_esm + loss_l1
        loss.backward()

        # Avoids exploding gradients!
        torch.nn.utils.clip_grad_norm_(
            list(sapiens_macrogene_mapper.parameters())
            + list(muris_macrogene_mapper.parameters()),
            max_norm=1.0,
        )

        optimizer.step()

        # Update tqdm description (added the current epoch so you can track it)
        pbar.set_postfix(
            {
                "epoch": f"{epoch+1}/{epochs}",
                "total_loss": f"{loss.item():.4f}",
                "recon_loss": f"{loss_ae.item():.4f}",
                "mapper_loss": f"{loss_esm.item():.4f}",
            }
        )

        # Manually advance the global progress bar by 1 step
        pbar.update(1)

pbar.close()

save_dir = "../../data/processed/tabula_mammalian/checkpoints"
os.makedirs(save_dir, exist_ok=True)

ckpt = {
    "sapiens_macrogene_mapper": sapiens_macrogene_mapper.state_dict(),
    "muris_macrogene_mapper": muris_macrogene_mapper.state_dict(),
    "autoencoder": autoencoder.state_dict(),
    "optimizer": optimizer.state_dict(),
    "epoch": epochs,
    "lambda_l1": lambda_l1,
    "lambda_esm": lambda_esm,
    "macrogene_dim": macrogene_dim,
    "projection_dim": projection_dim,
    "latent_dim": latent_dim,
    "esm_model": esm_model,
}

torch.save(ckpt, os.path.join(save_dir, "skin_saturn_checkpoint.pt"))
print("Checkpoint saved.")
