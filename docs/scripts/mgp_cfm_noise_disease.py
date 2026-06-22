"""
MGP-CFM noise-based disease masking — overnight sweep over all cell types.

Source distribution: z₀ ~ N(μ_mouse_ct_cond, Σ_mouse_ct_cond) — a per-(cell_type, condition)
diagonal Gaussian fitted from mouse cells only. This gives 2×n_cell_types priors (healthy +
disease for each type), placing the starting point in the SATURN neighbourhood where that
(cell type, disease state) combination lives in mouse.

Velocity network conditioned on (species_id, cell_type_id, condition_id).

Masking strategy: (human, disease, <cell_type>) is held out from training.
  - All mouse cells (healthy and disease) of the held-out type remain in training.
  - All human healthy cells of the held-out type remain in training.
At inference the model composes:
  N(μ_mouse_ct_disease, Σ_mouse_ct_disease) + species_emb(human)
  + cell_type_emb(held_out) + condition_emb(disease)

Embeddings and mouse Gaussians are computed once and reused across all cell types.

Usage:
    python mgp_cfm_noise_disease.py [--epochs 200] [--skip-existing]
"""

import argparse
import logging
import math
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import pairwise_distances
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import scanpy as sc
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher

from rueda import rueda

# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--epochs",        type=int,  default=200)
parser.add_argument("--batch-size",    type=int,  default=1024)
parser.add_argument("--lr",           type=float, default=1e-3)
parser.add_argument("--n-steps",       type=int,  default=100,  help="Euler steps for generation")
parser.add_argument("--n-generate",    type=int,  default=500,  help="Cells generated per (type, cond) at eval")
parser.add_argument("--skip-existing", action="store_true",     help="Skip cell types that already have a checkpoint")
parser.add_argument("--cell-types",    nargs="*", default=None, help="Restrict to these cell types (default: all)")
args = parser.parse_args()

# ── Paths ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
PANCREAS_PATH = os.path.join(SCRIPT_DIR, "../../data/processed/pancreas")
TOP_HVG       = 2000
MODEL         = "saturn"
HEALTHY_LABEL      = "normal"
HELD_OUT_CONDITION = 1          # 1 = disease
N_CONDITIONS       = 2
RESULTS_DIR   = os.path.join(PANCREAS_PATH, f"cfm_{MODEL}")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────

log_path = os.path.join(
    RESULTS_DIR,
    f"mgp_cfm_noise_disease_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path),
    ],
)
log = logging.getLogger(__name__)
log.info(f"Log: {log_path}")
log.info(f"Args: {vars(args)}")

# ── Device ────────────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Device: {device}")

# ═════════════════════════════════════════════════════════════════════════════
# 1. Load data — healthy AND disease
# ═════════════════════════════════════════════════════════════════════════════

log.info("Loading AnnData ...")
hvg_dir = os.path.join(PANCREAS_PATH, "hvg")
adata_human = sc.read_h5ad(os.path.join(hvg_dir, f"adata_human_pancreas_{TOP_HVG}_hvg.h5ad"))
adata_mouse = sc.read_h5ad(os.path.join(hvg_dir, f"adata_mouse_pancreas_{TOP_HVG}_hvg.h5ad"))

adata_human.var_names = adata_human.var["feature_id"].astype(object)
adata_mouse.var_names = adata_mouse.var["feature_id"].astype(object)

log.info(f"Human: {adata_human.n_obs:,}  Mouse: {adata_mouse.n_obs:,}")
log.info(f"Human disease labels: {adata_human.obs['disease'].unique().tolist()}")
log.info(f"Mouse disease labels: {adata_mouse.obs['disease'].unique().tolist()}")

all_cell_types = sorted(
    set(adata_human.obs["cell_type"].astype(str)) |
    set(adata_mouse.obs["cell_type"].astype(str))
)
cell_type_id_map = {ct: i for i, ct in enumerate(all_cell_types)}
id_to_cell_type  = {v: k for k, v in cell_type_id_map.items()}
n_cell_types     = len(cell_type_id_map)
n_species        = 2
id_to_cond       = {0: "healthy", 1: "disease"}
to_cond_id       = lambda d: 0 if d == HEALTHY_LABEL else 1

log.info(f"Cell types ({n_cell_types}): {all_cell_types}")

adata_human.obs["species_cell_type_id"] = pd.Categorical(
    [cell_type_id_map[ct] for ct in adata_human.obs["cell_type"].astype(str)]
)
adata_mouse.obs["species_cell_type_id"] = pd.Categorical(
    [cell_type_id_map[ct] for ct in adata_mouse.obs["cell_type"].astype(str)]
)


class scDataset(Dataset):
    def __init__(self, adata):
        self.X            = adata.X.toarray()
        self.library_size = adata.X.sum(axis=1).A1
        self.ct_ids       = adata.obs["species_cell_type_id"].tolist()
        self.cond_ids     = [to_cond_id(d) for d in adata.obs["disease"].astype(str)]
        self.var_names    = adata.var_names.tolist()
        self.n_genes      = adata.n_vars

    def __len__(self): return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.library_size[idx],
            torch.tensor(self.ct_ids[idx],   dtype=torch.long),
            torch.tensor(self.cond_ids[idx], dtype=torch.long),
        )


human_ds = scDataset(adata_human)
mouse_ds = scDataset(adata_mouse)

# ═════════════════════════════════════════════════════════════════════════════
# 2. Load SATURN model (disease checkpoint)
# ═════════════════════════════════════════════════════════════════════════════

log.info("Loading SATURN model ...")

LATENT_DIM    = 256
MACROGENE_DIM = 512
PROJ_DIM      = 256

esm_dir       = os.path.join(PANCREAS_PATH, "esm_embeddings")
esm_name      = "esm2_t33_650M_UR50D"
esm_human_raw = torch.load(os.path.join(esm_dir, f"consensus_human_{esm_name}.pt"), weights_only=True)
esm_mouse_raw = torch.load(os.path.join(esm_dir, f"consensus_mouse_{esm_name}.pt"), weights_only=True)
esm_human_mean = torch.stack(list(esm_human_raw.values())).mean(0)
esm_mouse_mean = torch.stack(list(esm_mouse_raw.values())).mean(0)
esm_human = {g: esm_human_raw.get(g, esm_human_mean) for g in human_ds.var_names}
esm_mouse = {g: esm_mouse_raw.get(g, esm_mouse_mean) for g in mouse_ds.var_names}

human_projector = rueda.LinearProjector(MACROGENE_DIM, PROJ_DIM).to(device)
mouse_projector = rueda.LinearProjector(MACROGENE_DIM, PROJ_DIM).to(device)

human_mapper = rueda.MacrogeneMapper(
    gene_ids=human_ds.var_names, esm_embeddings=esm_human,
    macrogene_dim=MACROGENE_DIM, projector=human_projector, learnable=False,
).to(device)
mouse_mapper = rueda.MacrogeneMapper(
    gene_ids=mouse_ds.var_names, esm_embeddings=esm_mouse,
    macrogene_dim=MACROGENE_DIM, projector=mouse_projector, learnable=False,
).to(device)

autoencoder = rueda.SATURNAutoencoder(
    human_ds.n_genes, mouse_ds.n_genes, MACROGENE_DIM, LATENT_DIM,
).to(device)

saturn_ckpt = torch.load(
    os.path.join(PANCREAS_PATH, f"checkpoints/pancreas_disease_{TOP_HVG}_hvg_{MODEL}_metric_checkpoint.pt"),
    map_location=device, weights_only=False,
)
human_mapper.load_state_dict(saturn_ckpt["human_macrogene_mapper"])
mouse_mapper.load_state_dict(saturn_ckpt["mouse_macrogene_mapper"])
autoencoder.load_state_dict(saturn_ckpt["autoencoder"])
human_mapper.eval(); mouse_mapper.eval(); autoencoder.eval()
log.info("SATURN loaded.")

# ═════════════════════════════════════════════════════════════════════════════
# 3. Extract embeddings (once — reused for all cell-type sweeps)
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_embeddings(dataset, mapper, label, batch_size=512):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    zs, ct_ids, cond_ids = [], [], []
    for counts, _, ct_b, cond_b in tqdm(loader, desc=f"Extracting {label}", leave=False):
        counts = counts.float().to(device)
        z = autoencoder.encoder(mapper(counts))
        zs.append(z.cpu()); ct_ids.append(ct_b); cond_ids.append(cond_b)
    return torch.cat(zs), torch.cat(ct_ids), torch.cat(cond_ids)


log.info("Extracting SATURN embeddings ...")
z_human, ct_human, cond_human = extract_embeddings(human_ds, human_mapper, "human")
z_mouse, ct_mouse, cond_mouse = extract_embeddings(mouse_ds, mouse_mapper, "mouse")

sp_human = torch.zeros(len(z_human), dtype=torch.long)
sp_mouse = torch.ones(len(z_mouse),  dtype=torch.long)

z_all_full    = torch.cat([z_human, z_mouse])
ct_all_full   = torch.cat([ct_human, ct_mouse])
sp_all_full   = torch.cat([sp_human, sp_mouse])
cond_all_full = torch.cat([cond_human, cond_mouse])

log.info(
    f"Human: {z_human.shape}  healthy={int((cond_human==0).sum()):,}  disease={int((cond_human==1).sum()):,}\n"
    f"Mouse: {z_mouse.shape}  healthy={int((cond_mouse==0).sum()):,}  disease={int((cond_mouse==1).sum()):,}"
)

# ═════════════════════════════════════════════════════════════════════════════
# 4. Mouse Gaussian priors — per (cell_type, condition)
#    Fitted from mouse cells only → no human information leakage.
#    Mouse cells exist for all (ct, cond) combinations including the held-out.
# ═════════════════════════════════════════════════════════════════════════════

log.info("Fitting mouse Gaussians ...")
ct_cond_mouse_gaussians = {}   # (ct_id, cond_id) -> (μ, σ)  both on CPU

for ct_id in range(n_cell_types):
    for cond_id in range(N_CONDITIONS):
        z_ct = z_mouse[(ct_mouse == ct_id) & (cond_mouse == cond_id)]
        if len(z_ct) < 2:
            continue
        μ = z_ct.mean(0)
        σ = z_ct.std(0).clamp(min=1e-4)
        ct_cond_mouse_gaussians[(ct_id, cond_id)] = (μ, σ)
        log.info(
            f"  [{id_to_cell_type[ct_id]}, {id_to_cond[cond_id]}]: "
            f"n={len(z_ct):,}  μ_norm={μ.norm():.2f}  σ_mean={σ.mean():.3f}"
        )

log.info(f"Total mouse Gaussians: {len(ct_cond_mouse_gaussians)} (max {n_cell_types * N_CONDITIONS})")

# ═════════════════════════════════════════════════════════════════════════════
# 5. Architecture
# ═════════════════════════════════════════════════════════════════════════════

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half  = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
        args  = t[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ConditionalVelocityNet(nn.Module):
    """
    MGP → cell velocity network conditioned on (species_id, cell_type_id, condition_id).
    Input: [z_t(256) ‖ time_emb(64) ‖ species_emb(32) ‖ cell_type_emb(64) ‖ condition_emb(32)] = 448
    """
    def __init__(self, latent_dim=256, time_emb_dim=64,
                 n_species=2, species_emb_dim=32,
                 n_cell_types=7, cell_type_emb_dim=64,
                 n_conditions=2, condition_emb_dim=32,
                 hidden_dim=512, n_layers=4):
        super().__init__()
        self.time_emb      = SinusoidalTimeEmbedding(time_emb_dim)
        self.species_emb   = nn.Embedding(n_species,    species_emb_dim)
        self.cell_type_emb = nn.Embedding(n_cell_types, cell_type_emb_dim)
        self.condition_emb = nn.Embedding(n_conditions, condition_emb_dim)
        in_dim = latent_dim + time_emb_dim + species_emb_dim + cell_type_emb_dim + condition_emb_dim
        layers = []
        for _ in range(n_layers - 1):
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, t, sp_ids, ct_ids, cond_ids):
        h = torch.cat([
            z_t, self.time_emb(t),
            self.species_emb(sp_ids), self.cell_type_emb(ct_ids), self.condition_emb(cond_ids),
        ], dim=-1)
        return self.net(h)


# ═════════════════════════════════════════════════════════════════════════════
# 6. Helpers shared across runs
# ═════════════════════════════════════════════════════════════════════════════

class BalancedConditionSampler:
    """Samples batches balanced over all (species, cell_type, condition) combinations."""
    def __init__(self, z, sp_ids, ct_ids, cond_ids, batch_size):
        unique_conds         = sorted(set(zip(sp_ids.tolist(), ct_ids.tolist(), cond_ids.tolist())))
        self.n_conds         = len(unique_conds)
        self.per_cond        = max(2, batch_size // self.n_conds)
        self.effective_batch = self.per_cond * self.n_conds
        self.z = z; self.sp_ids = sp_ids; self.ct_ids = ct_ids; self.cond_ids = cond_ids
        self.indices_per_cond = {
            (sp, ct, cond): ((sp_ids == sp) & (ct_ids == ct) & (cond_ids == cond)).nonzero(as_tuple=True)[0]
            for (sp, ct, cond) in unique_conds
        }

    def sample(self, device=None):
        idx_list = []
        for indices in self.indices_per_cond.values():
            perm = torch.randperm(len(indices))[:self.per_cond]
            idx_list.append(indices[perm])
        idx = torch.cat(idx_list)
        z_b, sp_b, ct_b, cond_b = (
            self.z[idx], self.sp_ids[idx], self.ct_ids[idx], self.cond_ids[idx]
        )
        if device is not None:
            z_b, sp_b, ct_b, cond_b = (
                z_b.to(device), sp_b.to(device), ct_b.to(device), cond_b.to(device)
            )
        return z_b, sp_b, ct_b, cond_b


def rbf_mmd(x, y):
    n_sub = min(500, len(x), len(y))
    sub   = np.concatenate([x[:n_sub], y[:n_sub]])
    dists = pairwise_distances(sub, metric="euclidean")
    bw    = np.median(dists[dists > 0])
    xx = x @ x.T; yy = y @ y.T; xy = x @ y.T
    nx, ny = len(x), len(y)
    Kxx = np.exp(-(np.sum(x**2,1,keepdims=True) + np.sum(x**2,1) - 2*xx) / (2*bw**2))
    Kyy = np.exp(-(np.sum(y**2,1,keepdims=True) + np.sum(y**2,1) - 2*yy) / (2*bw**2))
    Kxy = np.exp(-(np.sum(x**2,1,keepdims=True) + np.sum(y**2,1) - 2*xy) / (2*bw**2))
    np.fill_diagonal(Kxx, 0); np.fill_diagonal(Kyy, 0)
    return float(Kxx.sum()/(nx*(nx-1)) + Kyy.sum()/(ny*(ny-1)) - 2*Kxy.mean())


@torch.no_grad()
def generate_cells(net, ct_cond_gauss_dev, n_cells, species_id, cell_type_id, condition_id,
                   n_steps=100, batch_size=512):
    """Euler-integrate from N(μ_mouse_ct_cond, Σ_mouse_ct_cond)."""
    net.eval()
    μ, σ = ct_cond_gauss_dev[(cell_type_id, condition_id)]
    generated, dt = [], 1.0 / n_steps
    for start in range(0, n_cells, batch_size):
        bs   = min(batch_size, n_cells - start)
        z    = μ.unsqueeze(0) + σ.unsqueeze(0) * torch.randn(bs, LATENT_DIM, device=device)
        sp   = torch.full((bs,), species_id,   dtype=torch.long, device=device)
        ct   = torch.full((bs,), cell_type_id, dtype=torch.long, device=device)
        cond = torch.full((bs,), condition_id, dtype=torch.long, device=device)
        for i in range(n_steps):
            t_val = torch.full((bs,), i * dt, device=device)
            z = z + dt * net(z, t_val, sp, ct, cond)
        generated.append(z.cpu())
    return torch.cat(generated)


@torch.no_grad()
def decode_to_human(z, mean_lib, batch_size=256):
    autoencoder.eval()
    W_s = human_mapper.get_weights().t()
    means = []
    for start in range(0, len(z), batch_size):
        z_b  = z[start:start+batch_size].to(device)
        lib  = torch.full((len(z_b),), mean_lib, dtype=torch.float32, device=device)
        dist = autoencoder.decoder(z_b, lib, W_s, "sapiens")
        means.append(dist.base_dist.mean.cpu().numpy())
    return np.concatenate(means)


# ═════════════════════════════════════════════════════════════════════════════
# 7. Cell-type sweep
# ═════════════════════════════════════════════════════════════════════════════

cell_types_to_run = args.cell_types if args.cell_types else all_cell_types
log.info(f"Cell types to run: {cell_types_to_run}")

all_results = []

for held_out_ct in cell_types_to_run:
    held_out_id = cell_type_id_map[held_out_ct]
    ckpt_tag    = held_out_ct.replace(" ", "_")
    ckpt_path   = os.path.join(
        RESULTS_DIR,
        f"pancreas_disease_{TOP_HVG}_hvg_noise_mgp_icfm_masked_{ckpt_tag}_checkpoint.pt",
    )

    log.info("=" * 70)
    log.info(f'Held-out: "{held_out_ct}"  (id={held_out_id})')

    # ── Skip ──────────────────────────────────────────────────────────────
    if args.skip_existing and os.path.exists(ckpt_path):
        log.info(f"  Checkpoint exists — skipping training: {ckpt_path}")
        ckpt_n = torch.load(ckpt_path, map_location=device, weights_only=False)
        net = ConditionalVelocityNet(
            latent_dim=LATENT_DIM, n_species=n_species,
            n_cell_types=n_cell_types, n_conditions=N_CONDITIONS,
        ).to(device)
        net.load_state_dict(ckpt_n["velocity_net"])
        net.eval()
        ct_cond_gauss_dev = {
            k: (μ.to(device), σ.to(device))
            for k, (μ, σ) in ckpt_n["ct_cond_mouse_gaussians"].items()
        }
        log.info(f"  Loaded existing checkpoint (epoch {ckpt_n['epoch']})")
    else:
        # ── Masking: remove (human, disease, held_out_ct) from training ──
        mask_keep = ~(
            (sp_all_full == 0) &
            (ct_all_full == held_out_id) &
            (cond_all_full == HELD_OUT_CONDITION)
        )
        z_train    = z_all_full[mask_keep]
        sp_train   = sp_all_full[mask_keep]
        ct_train   = ct_all_full[mask_keep]
        cond_train = cond_all_full[mask_keep]

        n_removed            = int((~mask_keep).sum())
        n_mouse_kept         = int(((ct_all_full == held_out_id) & (sp_all_full == 1)).sum())
        n_human_healthy_kept = int(
            ((ct_all_full == held_out_id) & (sp_all_full == 0) & (cond_all_full == 0)).sum()
        )
        log.info(
            f"  Removed: {n_removed:,} (human, disease, {held_out_ct})  |  "
            f"Training set: {len(z_train):,}  |  "
            f"Mouse held-out kept: {n_mouse_kept:,}  "
            f"Human healthy held-out kept: {n_human_healthy_kept:,}"
        )

        # ── Move Gaussians to device ──────────────────────────────────────
        ct_cond_gauss_dev = {
            k: (μ.to(device), σ.to(device))
            for k, (μ, σ) in ct_cond_mouse_gaussians.items()
        }

        # ── Training setup ────────────────────────────────────────────────
        cfm     = ConditionalFlowMatcher(sigma=0.0)
        sampler = BalancedConditionSampler(z_train, sp_train, ct_train, cond_train, args.batch_size)
        steps_per_epoch = len(z_train) // sampler.effective_batch

        net = ConditionalVelocityNet(
            latent_dim=LATENT_DIM, n_species=n_species,
            n_cell_types=n_cell_types, n_conditions=N_CONDITIONS,
        ).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        log.info(
            f"  Params: {sum(p.numel() for p in net.parameters()):,}  "
            f"conditions: {sampler.n_conds}  "
            f"steps/epoch: {steps_per_epoch}  total: {args.epochs * steps_per_epoch:,}"
        )

        # ── Training loop ─────────────────────────────────────────────────
        t_start = time.time()
        net.train()
        pbar = tqdm(
            total=args.epochs * steps_per_epoch,
            desc=f"  [{held_out_ct}]",
            leave=True,
            file=sys.stdout,
        )
        for epoch in range(args.epochs):
            for _ in range(steps_per_epoch):
                z1_b, sp_b, ct_b, cond_b = sampler.sample(device)

                # z₀ ~ N(μ_mouse_ct_cond, Σ_mouse_ct_cond) per sample
                μ_b = torch.stack([ct_cond_gauss_dev[(int(ct), int(cond))][0]
                                   for ct, cond in zip(ct_b, cond_b)])
                σ_b = torch.stack([ct_cond_gauss_dev[(int(ct), int(cond))][1]
                                   for ct, cond in zip(ct_b, cond_b)])
                z0_b = μ_b + σ_b * torch.randn_like(z1_b)

                t_val, z_t, u_t = cfm.sample_location_and_conditional_flow(z0_b, z1_b)
                loss = F.mse_loss(net(z_t, t_val, sp_b, ct_b, cond_b), u_t)
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                pbar.set_postfix({"ep": f"{epoch+1}/{args.epochs}", "loss": f"{loss.item():.4f}"})
                pbar.update(1)
            scheduler.step()
        pbar.close()

        log.info(f"  Training done in {(time.time()-t_start)/60:.1f} min")

        # ── Save checkpoint (Gaussians saved alongside weights) ───────────
        torch.save({
            "velocity_net":            net.state_dict(),
            "optimizer":               optimizer.state_dict(),
            "epoch":                   args.epochs,
            "latent_dim":              LATENT_DIM,
            "n_species":               n_species,
            "n_cell_types":            n_cell_types,
            "n_conditions":            N_CONDITIONS,
            "cell_type_id_map":        cell_type_id_map,
            "held_out_cell_type":      held_out_ct,
            "held_out_condition":      HELD_OUT_CONDITION,
            "healthy_label":           HEALTHY_LABEL,
            "ct_cond_mouse_gaussians": {
                k: (μ.cpu(), σ.cpu()) for k, (μ, σ) in ct_cond_mouse_gaussians.items()
            },
        }, ckpt_path)
        log.info(f"  Saved: {ckpt_path}")
        net.eval()

    # ── Generate human cells for all (cell_type, condition) combinations ───
    log.info("  Generating human cells ...")
    z_generated = {}
    for ct_id in range(n_cell_types):
        for cond_id in range(N_CONDITIONS):
            if (ct_id, cond_id) not in ct_cond_gauss_dev:
                continue
            z_generated[(ct_id, cond_id)] = generate_cells(
                net, ct_cond_gauss_dev, args.n_generate,
                species_id=0, cell_type_id=ct_id, condition_id=cond_id,
                n_steps=args.n_steps,
            )

    # ── MMD evaluation ─────────────────────────────────────────────────────
    log.info("  Computing MMD ...")
    for ct_id in range(n_cell_types):
        for cond_id in range(N_CONDITIONS):
            if (ct_id, cond_id) not in z_generated:
                continue
            ct_name = id_to_cell_type[ct_id]
            mask_h  = (ct_human == ct_id) & (cond_human == cond_id)
            mask_m  = (ct_mouse == ct_id) & (cond_mouse == cond_id)
            gen     = z_generated[(ct_id, cond_id)]
            if mask_h.sum() < 5 or mask_m.sum() < 5:
                continue
            is_held   = (ct_id == held_out_id) and (cond_id == HELD_OUT_CONDITION)
            mmd_base  = rbf_mmd(z_mouse[mask_m].numpy(), z_human[mask_h].numpy())
            mmd_gen   = rbf_mmd(gen.numpy(),              z_human[mask_h].numpy())
            log.info(
                f"    [{ct_name}, {id_to_cond[cond_id]}]{'  <-- HELD OUT' if is_held else ''}"
                f"  baseline(mouse)={mmd_base:.4f}  generated={mmd_gen:.4f}"
            )
            all_results.append({
                "held_out_cell_type": held_out_ct,
                "eval_cell_type":     ct_name,
                "eval_condition":     id_to_cond[cond_id],
                "is_held_out":        is_held,
                "mmd_baseline":       mmd_base,
                "mmd_generated":      mmd_gen,
                "mmd_delta":          mmd_gen - mmd_base,
                "n_real_human":       int(mask_h.sum()),
                "n_generated":        len(gen),
                "pearson":            None,
                "spearman":           None,
            })

    # ── Reconstruction evaluation ──────────────────────────────────────────
    log.info("  Decoding generated embeddings ...")
    for ct_id in tqdm(range(n_cell_types), desc="  Decoding", leave=False):
        for cond_id in range(N_CONDITIONS):
            if (ct_id, cond_id) not in z_generated:
                continue
            ct_name = id_to_cell_type[ct_id]
            is_held = (ct_id == held_out_id) and (cond_id == HELD_OUT_CONDITION)

            mask_h_adata = adata_human.obs["cell_type"].astype(str) == ct_name
            if cond_id == 1:
                mask_h_adata = mask_h_adata & (adata_human.obs["disease"].astype(str) != HEALTHY_LABEL)
            else:
                mask_h_adata = mask_h_adata & (adata_human.obs["disease"].astype(str) == HEALTHY_LABEL)
            if not mask_h_adata.any():
                continue

            counts_h  = adata_human.X[mask_h_adata.values].toarray().astype(float)
            mean_lib  = float(counts_h.sum(1).mean())
            real_mean = np.log1p(counts_h.mean(0))

            gen       = z_generated[(ct_id, cond_id)]
            decoded   = decode_to_human(gen, mean_lib)
            gen_mean  = np.log1p(decoded.mean(0))
            expressed = (real_mean > 0) | (gen_mean > 0)
            r_p, _ = pearsonr(real_mean[expressed],  gen_mean[expressed])
            r_s, _ = spearmanr(real_mean[expressed], gen_mean[expressed])

            for row in all_results:
                if (row["held_out_cell_type"] == held_out_ct
                        and row["eval_cell_type"] == ct_name
                        and row["eval_condition"] == id_to_cond[cond_id]):
                    row["pearson"]  = r_p
                    row["spearman"] = r_s
                    break

            log.info(
                f"    [{ct_name}, {id_to_cond[cond_id]}]{'  <-- HELD OUT' if is_held else ''}"
                f"  Pearson={r_p:.4f}  Spearman={r_s:.4f}"
            )

    # ── Save intermediate results CSV ──────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, "mgp_cfm_noise_disease_sweep_results.csv")
    pd.DataFrame(all_results).to_csv(csv_path, index=False)
    log.info(f"  Results saved: {csv_path}")

# ═════════════════════════════════════════════════════════════════════════════
# 8. Summary
# ═════════════════════════════════════════════════════════════════════════════

df = pd.DataFrame(all_results)
csv_path = os.path.join(RESULTS_DIR, "mgp_cfm_noise_disease_sweep_results.csv")
df.to_csv(csv_path, index=False)
log.info("\n" + "=" * 70)
log.info("SWEEP COMPLETE")
log.info(f"Results: {csv_path}")

ho = df[df["is_held_out"]].copy()
log.info("\nHeld-out evaluation summary:")
log.info(
    ho[["held_out_cell_type", "mmd_baseline", "mmd_generated", "mmd_delta", "pearson", "spearman"]]
    .to_string(index=False)
)
log.info(f"\nMean held-out MMD (generated) : {ho['mmd_generated'].mean():.4f}")
log.info(f"Mean held-out MMD (baseline)  : {ho['mmd_baseline'].mean():.4f}")
log.info(f"Mean held-out Pearson         : {ho['pearson'].mean():.4f}")
log.info(f"Mean held-out Spearman        : {ho['spearman'].mean():.4f}")
