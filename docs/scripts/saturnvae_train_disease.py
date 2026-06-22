import scanpy as sc
from tqdm import tqdm
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from rueda import rueda
import itertools
import numpy as np
from pytorch_metric_learning import losses, miners, distances, reducers

# -----------
# Random seed
# -----------
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -----------
# Dataloading
# -----------
cohort_path = "../../data/processed/pancreas/hvg"
top_k = 2000

adata_human = sc.read_h5ad(
    os.path.join(cohort_path, f"adata_human_pancreas_{top_k}_hvg.h5ad")
)
adata_mouse = sc.read_h5ad(
    os.path.join(cohort_path, f"adata_mouse_pancreas_{top_k}_hvg.h5ad")
)

# All disease states included — normal + diabetic cells are both used for training.
# Disease is incorporated into the metric learning labels (cell_type × disease).

# ESM embeddings: pre-computed ESM embeddings for all proteins in the human and mouse datasets
esm_embeddings_path = "../../data/processed/pancreas/esm_embeddings"
model = "esm2_t33_650M_UR50D"
esm_human = torch.load(
    os.path.join(esm_embeddings_path, f"consensus_human_{model}.pt"), weights_only=True
)
esm_mouse = torch.load(
    os.path.join(esm_embeddings_path, f"consensus_mouse_{model}.pt"), weights_only=True
)

# Sanity check: set var_names as the feature_id aka gene_id, which is the same as the keys in the ESM embedding dictionaries
adata_human.var_names = adata_human.var["feature_id"].astype(object)
adata_mouse.var_names = adata_mouse.var["feature_id"].astype(object)

# Calculate ESM mean vector to use in case there are missing genes
esm_human_mean = torch.stack(list(esm_human.values())).mean(dim=0)
esm_mouse_mean = torch.stack(list(esm_mouse.values())).mean(dim=0)

esm_human_aligned = dict()
esm_mouse_aligned = dict()

missing_human = []
missing_mouse = []

for gene in adata_human.var_names:
    if gene in esm_human:
        esm_human_aligned[gene] = esm_human[gene]
    else:
        missing_human.append(gene)
        esm_human_aligned[gene] = esm_human_mean

print(f"Missing genes from human: {len(missing_human)} / {len(adata_human.var_names)}")

for gene in adata_mouse.var_names:
    if gene in esm_mouse:
        esm_mouse_aligned[gene] = esm_mouse[gene]
    else:
        missing_mouse.append(gene)
        esm_mouse_aligned[gene] = esm_mouse_mean

print(f"Missing genes from mouse: {len(missing_mouse)} / {len(adata_mouse.var_names)}")


# ----------------
# Dataloader class
# ----------------
adata_human.obs["species_cell_type"] = "human_" + adata_human.obs["cell_type"].astype(
    str
)
adata_mouse.obs["species_cell_type"] = "mouse_" + adata_mouse.obs["cell_type"].astype(
    str
)

# Labels are cell_type × disease composites so the triplet loss treats healthy
# and disease-state cells as distinct biological entities and pulls cross-species
# same-(cell type, disease) pairs together.
all_cell_type_disease = sorted(
    set(
        adata_human.obs["cell_type"].astype(str)
        + "_"
        + adata_human.obs["disease"].astype(str)
    )
    | set(
        adata_mouse.obs["cell_type"].astype(str)
        + "_"
        + adata_mouse.obs["disease"].astype(str)
    )
)
cell_type_id_map = {ctd: i for i, ctd in enumerate(all_cell_type_disease)}

adata_human.obs["species_cell_type_id"] = pd.Categorical(
    [
        cell_type_id_map[ct + "_" + d]
        for ct, d in zip(
            adata_human.obs["cell_type"].astype(str),
            adata_human.obs["disease"].astype(str),
        )
    ]
)
adata_mouse.obs["species_cell_type_id"] = pd.Categorical(
    [
        cell_type_id_map[ct + "_" + d]
        for ct, d in zip(
            adata_mouse.obs["cell_type"].astype(str),
            adata_mouse.obs["disease"].astype(str),
        )
    ]
)


class scDataset(Dataset):
    def __init__(self, adata, species):
        self.var_names = adata.var_names.tolist()
        self.n_genes = adata.n_vars
        self.n_cells = adata.n_obs
        self.X = adata.X.toarray()
        self.library_size = adata.X.sum(axis=1).A1
        self.species = species
        self.cell_types = adata.obs["species_cell_type"].tolist()
        self.cell_types_id = adata.obs["species_cell_type_id"].tolist()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        label = torch.tensor(self.cell_types_id[idx], dtype=torch.long)
        return self.X[idx], self.library_size[idx], label


# --------------
# Training model
# --------------
# Set up
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

human_dataset = scDataset(adata_human, "human")
mouse_dataset = scDataset(adata_mouse, "mouse")

_g = torch.Generator()
_g.manual_seed(SEED)
human_loader = DataLoader(human_dataset, batch_size=128, shuffle=True, generator=_g)
_g = torch.Generator()
_g.manual_seed(SEED)
mouse_loader = DataLoader(mouse_dataset, batch_size=128, shuffle=True, generator=_g)

macrogene_dim = 512
projection_dim = 256
latent_dim = 256
decoder_dist = "ZINB"
beta = 1.0

human_projector = rueda.LinearProjector(macrogene_dim, projection_dim).to(device)
mouse_projector = rueda.LinearProjector(macrogene_dim, projection_dim).to(device)

# Shared KMeans across both species so macrogene k has the same meaning for both.
# Independent per-species clustering is the primary cause of species separation.
print("Initializing shared macrogene centroids (KMeans on pooled ESM embeddings)...")
human_init, mouse_init = rueda.init_centroid_weights_shared(
    gene_ids_list=[human_dataset.var_names, mouse_dataset.var_names],
    esm_embeddings_list=[esm_human_aligned, esm_mouse_aligned],
    macrogene_dim=macrogene_dim,
    seed=SEED,
)

human_macrogene_mapper = rueda.MacrogeneMapper(
    gene_ids=human_dataset.var_names,
    esm_embeddings=esm_human_aligned,
    macrogene_dim=macrogene_dim,
    projector=human_projector,
    init_log_weights=human_init,
).to(device)

mouse_macrogene_mapper = rueda.MacrogeneMapper(
    gene_ids=mouse_dataset.var_names,
    esm_embeddings=esm_mouse_aligned,
    macrogene_dim=macrogene_dim,
    projector=mouse_projector,
    init_log_weights=mouse_init,
).to(device)

autoencoder = rueda.SATURNVAE(
    gene_dim_sapiens=human_dataset.n_genes,
    gene_dim_muris=mouse_dataset.n_genes,
    macrogene_dim=macrogene_dim,
    latent_dim=latent_dim,
    dist=decoder_dist,
    beta=beta,
).to(device)

# Set to True to skip pre-training and load directly from a saved pretrain checkpoint.
# Useful when pre-training is already done and you only want to redo metric learning.
SKIP_PRETRAIN = False
pretrain_checkpoint_path = os.path.join(
    "../../data/processed/pancreas/checkpoints",
    f"pancreas_disease_{top_k}_hvg_saturnvae_pretrain_checkpoint.pt",
)

if SKIP_PRETRAIN and os.path.exists(pretrain_checkpoint_path):
    print(f"Loading pre-training checkpoint from {pretrain_checkpoint_path}...")
    ckpt = torch.load(pretrain_checkpoint_path, map_location=device, weights_only=False)
    human_macrogene_mapper.load_state_dict(ckpt["human_macrogene_mapper"])
    mouse_macrogene_mapper.load_state_dict(ckpt["mouse_macrogene_mapper"])
    autoencoder.load_state_dict(ckpt["autoencoder"])
    print("Loaded. Skipping pre-training.")
else:
    optimizer = torch.optim.Adam(
        list(human_macrogene_mapper.parameters())
        + list(mouse_macrogene_mapper.parameters())
        + list(autoencoder.parameters()),
        lr=1e-3,
    )

    lambda_l1 = 1e-5
    lambda_esm = 1e3

    epochs = 1000

    # tqdm
    total_steps = epochs * max(len(human_loader), len(mouse_loader))
    pbar = tqdm(total=total_steps, desc="Pre-training SATURN VAE model (disease)")

    # Training loop
    for epoch in range(epochs):

        if len(human_loader) > len(mouse_loader):
            batch_iterator = zip(human_loader, itertools.cycle(mouse_loader))
        else:
            batch_iterator = zip(itertools.cycle(human_loader), mouse_loader)

        for batch_idx, (batch_human, batch_mouse) in enumerate(batch_iterator):

            optimizer.zero_grad()

            # Human
            human_counts = batch_human[0].to(device)
            human_library_size = batch_human[1].to(device)
            # Mouse
            mouse_counts = batch_mouse[0].to(device)
            mouse_library_size = batch_mouse[1].to(device)

            # Forward pass to macrogene mapper
            x_hum = human_macrogene_mapper(human_counts)
            x_mou = mouse_macrogene_mapper(mouse_counts)

            # Compute loss: MSE(cosine_similarity(macrogene_weights, macrogene_weights_shuffled), cosine_similarity(esm_embeddings, esm_embeddings_shuffled))
            loss_human_esm = human_macrogene_mapper.gene_weight_ranking_loss(
                esm_human_aligned
            )
            loss_mouse_esm = mouse_macrogene_mapper.gene_weight_ranking_loss(
                esm_mouse_aligned
            )

            loss_esm = lambda_esm * (loss_human_esm + loss_mouse_esm)

            # Forward pass to autoencoder
            human_w = human_macrogene_mapper.get_weights().t()
            dist_hum = autoencoder(x_hum, human_library_size, human_w, "sapiens")
            mouse_w = mouse_macrogene_mapper.get_weights().t()
            dist_mou = autoencoder(x_mou, mouse_library_size, mouse_w, "muris")

            # Compute loss: ELBO = NLL + beta * KL
            loss_human_ae = (
                -dist_hum.log_prob(human_counts).sum(dim=-1).mean()
                + beta * autoencoder.kl_div_loss(x_hum).mean()
            )
            loss_mouse_ae = (
                -dist_mou.log_prob(mouse_counts).sum(dim=-1).mean()
                + beta * autoencoder.kl_div_loss(x_mou).mean()
            )

            loss_ae = loss_human_ae + loss_mouse_ae

            # Compute loss: L1(macrogene_weights)
            loss_l1 = lambda_l1 * (
                human_macrogene_mapper.l1_loss() + mouse_macrogene_mapper.l1_loss()
            )

            # Total loss
            loss = loss_ae + loss_esm + loss_l1

            # Backpropagation
            loss.backward()

            # Avoid exploding gradients
            torch.nn.utils.clip_grad_norm_(
                list(human_macrogene_mapper.parameters())
                + list(mouse_macrogene_mapper.parameters()),
                max_norm=1.0,
            )

            # Step
            optimizer.step()

            # Update tqdm
            pbar.set_postfix(
                {
                    "epoch": f"{epoch+1}/{epochs}",
                    "total_loss": f"{loss.item():.4f}",
                    "recon_loss": f"{loss_ae.item():.4f}",
                    "mapper_loss": f"{loss_esm.item():.4f}",
                    "l1_loss": f"{loss_l1.item():.4f}",
                }
            )

            pbar.update(1)

    pbar.close()

    # Save checkpoint
    checkpoint = {
        "human_macrogene_mapper": human_macrogene_mapper.state_dict(),
        "mouse_macrogene_mapper": mouse_macrogene_mapper.state_dict(),
        "autoencoder": autoencoder.state_dict(),
        "decoder_dist": decoder_dist,
        "optimizer": optimizer.state_dict(),
        "epoch": epochs,
        "lambda_esm": lambda_esm,
        "lambda_l1": lambda_l1,
        "beta": beta,
        "macrogene_dim": macrogene_dim,
        "projection_dim": projection_dim,
        "latent_dim": latent_dim,
        "esm_model": model,
        "seed": SEED,
    }

    checkpoint_dir = "../../data/processed/pancreas/checkpoints"
    checkpoint_base = f"pancreas_disease_{top_k}_hvg_saturnvae_pretrain_checkpoint"
    checkpoint_ext = ".pt"
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_base + checkpoint_ext)

    if os.path.exists(checkpoint_path):
        idx = 1
        while True:
            numbered_path = os.path.join(
                checkpoint_dir,
                f"{checkpoint_base}_{idx:02d}{checkpoint_ext}",
            )
            if not os.path.exists(numbered_path):
                checkpoint_path = numbered_path
                break
            idx += 1

    torch.save(checkpoint, checkpoint_path)
    print(f"Pre-training complete and checkpoint saved to {checkpoint_path}.")

# --------------------------------
# Fine-tuning with metric learning
# --------------------------------


# Class definition
class MetricWrapper(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        return self.encoder(x)


metric_model = MetricWrapper(autoencoder.encoder).to(device)

# Freeze macrogene mappers only; encoder and decoder are both fine-tuned
for p in human_macrogene_mapper.parameters():
    p.requires_grad = False

for p in mouse_macrogene_mapper.parameters():
    p.requires_grad = False

for p in autoencoder.encoder.parameters():
    p.requires_grad = True

for p in autoencoder.decoder.parameters():
    p.requires_grad = True

optimizer = torch.optim.Adam(
    list(metric_model.parameters()) + list(autoencoder.decoder.parameters()),
    lr=1e-3,
)

distance = distances.CosineSimilarity()
reducer = reducers.ThresholdReducer(low=0)

loss_fn = losses.TripletMarginLoss(margin=0.2, distance=distance, reducer=reducer)

miner_fn = miners.TripletMarginMiner(
    margin=0.2, distance=distance, type_of_triplets="semihard"
)

n_genes = human_dataset.n_genes + mouse_dataset.n_genes
# Normalise recon by total genes so it's on the same order as the triplet loss (~0.1-1).
# Without this, recon (~140k) outweighs metric (~0.1) by ~1.4M×, making the
# triplet signal completely invisible to the optimiser.
lambda_recon = 1.0 / n_genes

# Training loop
epochs = 200
total_steps = epochs * max(len(human_loader), len(mouse_loader))
pbar = tqdm(
    total=total_steps, desc="Metric learning of pre-trained SATURN VAE model (disease)"
)

for epoch in range(epochs):

    if len(human_loader) > len(mouse_loader):
        batch_iterator = zip(human_loader, itertools.cycle(mouse_loader))
    else:
        batch_iterator = zip(itertools.cycle(human_loader), mouse_loader)

    for batch_idx, (batch_human, batch_mouse) in enumerate(batch_iterator):

        optimizer.zero_grad()

        # Human
        human_counts = batch_human[0].to(device)
        human_library_size = batch_human[1].to(device)
        human_labels = batch_human[2].to(device)

        # Mouse
        mouse_counts = batch_mouse[0].to(device)
        mouse_library_size = batch_mouse[1].to(device)
        mouse_labels = batch_mouse[2].to(device)

        # Macrogene mapper forward pass (frozen)
        with torch.no_grad():
            x_hum = human_macrogene_mapper(human_counts)
            x_mou = mouse_macrogene_mapper(mouse_counts)
            human_w = human_macrogene_mapper.get_weights().t()
            mouse_w = mouse_macrogene_mapper.get_weights().t()

        # --- Metric loss (encoder only) ---
        z_hum = metric_model(x_hum)
        z_mou = metric_model(x_mou)

        emb_hum = F.normalize(z_hum, dim=-1)
        emb_mou = F.normalize(z_mou, dim=-1)

        embeddings = torch.cat([emb_hum, emb_mou], dim=0)
        labels = torch.cat([human_labels, mouse_labels], dim=0)

        indices = miner_fn(embeddings, labels)
        loss_metric = loss_fn(embeddings, labels, indices)

        # --- Reconstruction loss (encoder + decoder) ---
        dist_hum = autoencoder(x_hum, human_library_size, human_w, "sapiens")
        dist_mou = autoencoder(x_mou, mouse_library_size, mouse_w, "muris")

        loss_recon = (
            -dist_hum.log_prob(human_counts).sum(dim=-1).mean()
            + -dist_mou.log_prob(mouse_counts).sum(dim=-1).mean()
        )

        loss = loss_metric + lambda_recon * loss_recon

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(metric_model.parameters()) + list(autoencoder.decoder.parameters()),
            max_norm=1.0,
        )
        optimizer.step()

        pbar.set_postfix(
            {
                "epoch": f"{epoch+1}/{epochs}",
                "total_loss": f"{loss.item():.4f}",
                "metric_loss": f"{loss_metric.item():.4f}",
                "recon_loss": f"{loss_recon.item():.4f}",
            }
        )
        pbar.update(1)

pbar.close()

checkpoint = {
    "human_macrogene_mapper": human_macrogene_mapper.state_dict(),
    "mouse_macrogene_mapper": mouse_macrogene_mapper.state_dict(),
    "autoencoder": autoencoder.state_dict(),
    "decoder_dist": decoder_dist,
    "optimizer": optimizer.state_dict(),
    "epoch": epochs,
    "lambda_recon": lambda_recon,
    "beta": beta,
    "macrogene_dim": macrogene_dim,
    "projection_dim": projection_dim,
    "latent_dim": latent_dim,
    "esm_model": model,
    "seed": SEED,
}

checkpoint_dir = "../../data/processed/pancreas/checkpoints"
checkpoint_base = f"pancreas_disease_{top_k}_hvg_saturnvae_metric_checkpoint"
checkpoint_ext = ".pt"
checkpoint_path = os.path.join(checkpoint_dir, checkpoint_base + checkpoint_ext)

if os.path.exists(checkpoint_path):
    idx = 1
    while True:
        numbered_path = os.path.join(
            checkpoint_dir,
            f"{checkpoint_base}_{idx:02d}{checkpoint_ext}",
        )
        if not os.path.exists(numbered_path):
            checkpoint_path = numbered_path
            break
        idx += 1

torch.save(checkpoint, checkpoint_path)
print(f"Metric learning complete and checkpoint saved to {checkpoint_path}.")
