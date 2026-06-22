"""
CFM disease — all-disease masked training sweep (PROFILING variant).

Instrumented copy of cfm_disease_all_masked.py. The training and evaluation
logic is identical; this version additionally measures, PER MODEL:
  * CPU time + wall-clock time of the training loop
  * Single-GPU utilization (sampled in a background thread via pynvml)
  * Peak GPU memory (torch.cuda.max_memory_allocated)
  * Per-epoch mean loss written to a per-model CSV (loss vs epochs)

Because each model in the sweep is trained independently inside the main loop,
profiling is reset and finalised once per model, producing one loss-curve file
per model plus a combined resource-summary table.

NO checkpoints are saved (evaluation uses the in-memory network).

Usage:
    python cfm_disease_all_masked_profile.py [--epochs 200]
    python cfm_disease_all_masked_profile.py --models otcfm_cond icfm_noise --epochs 300
"""

import argparse
import csv
import logging
import math
import os
import sys
import threading
import time
from datetime import datetime
from functools import partial as _partial

# Restrict this process to GPU 1 only. Must be set BEFORE torch initialises CUDA.
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import ot as ot_lib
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
from torchcfm.optimal_transport import OTPlanSampler

from rueda import rueda

# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

ALL_MODELS = ["otcfm_cond", "icfm_cond", "otcfm_uncond", "icfm_uncond",
              "icfm_noise", "mgp_noise"]

parser = argparse.ArgumentParser()
parser.add_argument("--epochs",        type=int,   default=200)
parser.add_argument("--batch-size",    type=int,   default=512)
parser.add_argument("--lr",            type=float, default=1e-3)
parser.add_argument("--n-steps",       type=int,   default=100,
                    help="Euler steps for translation / generation at eval")
parser.add_argument("--n-generate",    type=int,   default=500,
                    help="Cells generated per (type, cond) for noise models")
parser.add_argument("--skip-existing", action="store_true",
                    help="Skip training if checkpoint already exists "
                         "(no-op here: profiling variant saves no checkpoints)")
parser.add_argument("--models",        nargs="*",  default=None,
                    help=f"Models to train (default: all). Choices: {ALL_MODELS}")
args = parser.parse_args()

models_to_run = args.models if args.models else ALL_MODELS
for m in models_to_run:
    if m not in ALL_MODELS:
        raise ValueError(f"Unknown model '{m}'. Choose from {ALL_MODELS}")

# ══════════════════════════════════════════════════════════════════════════════
# Paths & constants
# ══════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
PANCREAS_PATH = os.path.join(SCRIPT_DIR, "../../data/processed/pancreas")
TOP_HVG       = 2000
MODEL         = "saturn"
HEALTHY_LABEL       = "normal"
HELD_OUT_CONDITION  = 1          # 1 = disease
N_CONDITIONS        = 2
N_SPECIES           = 2
LATENT_DIM          = 256
MACROGENE_DIM       = 512
PROJ_DIM            = 256
RESULTS_DIR   = os.path.join(PANCREAS_PATH, f"cfm_{MODEL}")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Per-model profiling artifacts (loss curves + resource summary) live here.
PROFILING_DIR = os.path.join(RESULTS_DIR, "profiling")
os.makedirs(PROFILING_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# Logging
# ══════════════════════════════════════════════════════════════════════════════

log_path = os.path.join(
    RESULTS_DIR,
    f"cfm_disease_all_masked_profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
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
log.info(f"Models: {models_to_run}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Device: {device}")

# ══════════════════════════════════════════════════════════════════════════════
# Profiling utilities
# ══════════════════════════════════════════════════════════════════════════════
# Resolve the GPU index this process is bound to so the sampler watches the
# single GPU actually being used.
#   GPU_INDEX  — torch-visible index (used for torch.cuda.* calls). With
#                CUDA_VISIBLE_DEVICES set, the masked GPU is always index 0.
#   NVML_INDEX — physical index for pynvml, which IGNORES CUDA_VISIBLE_DEVICES.
#                Mapped back through CUDA_VISIBLE_DEVICES so utilization is read
#                from the correct physical card (GPU 1).
if device.type == "cuda":
    GPU_INDEX = torch.cuda.current_device()
    _visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if _visible.strip():
        NVML_INDEX = int(_visible.split(",")[GPU_INDEX])
    else:
        NVML_INDEX = GPU_INDEX
    log.info(
        f"Profiling torch GPU index {GPU_INDEX} (physical/NVML {NVML_INDEX}): "
        f"{torch.cuda.get_device_name(GPU_INDEX)}"
    )
else:
    GPU_INDEX = None
    NVML_INDEX = None
    log.info("Running on CPU; GPU memory/utilization will be unavailable.")


class GPUUtilSampler:
    """Polls a single GPU's utilization (%) in a background thread (pynvml).

    Falls back to a no-op if pynvml is unavailable, so training still runs and
    timing/memory are still reported.
    """

    def __init__(self, device_index, interval=0.5):
        self.device_index = device_index
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self._handle = None
        self._pynvml = None
        if device_index is None:
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception as e:
            log.info(f"  [profiling] GPU utilization sampling unavailable: {e}")

    def _run(self):
        while not self._stop.is_set():
            try:
                util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                self.samples.append(util.gpu)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        if self._pynvml is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None

    def summary(self):
        if not self.samples:
            return {"gpu_util_mean": None, "gpu_util_max": None, "gpu_util_n": 0}
        return {
            "gpu_util_mean": float(np.mean(self.samples)),
            "gpu_util_max": float(np.max(self.samples)),
            "gpu_util_n": len(self.samples),
        }

    def shutdown(self):
        self.stop()
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass


# Collected resource summaries (one row per trained model), written incrementally.
resource_rows = []
RESOURCE_SUMMARY_PATH = os.path.join(PROFILING_DIR, "resource_summary.csv")
RESOURCE_FIELDS = [
    "model", "label", "epochs", "steps_per_epoch",
    "cpu_time_s", "wall_time_s", "peak_gpu_mem_mb",
    "gpu_util_mean", "gpu_util_max", "gpu_util_n",
]


def write_resource_summary():
    with open(RESOURCE_SUMMARY_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESOURCE_FIELDS)
        writer.writeheader()
        writer.writerows(resource_rows)


def write_loss_curve(model_tag, epoch_losses):
    path = os.path.join(PROFILING_DIR, f"{model_tag}_loss_curve.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "mean_loss"])
        writer.writeheader()
        for i, l in enumerate(epoch_losses):
            writer.writerow({"epoch": i + 1, "mean_loss": l})
    log.info(f"  [profiling] Loss curve written: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# 1. Load data
# ══════════════════════════════════════════════════════════════════════════════

log.info("Loading AnnData ...")
hvg_dir = os.path.join(PANCREAS_PATH, "hvg")
adata_human = sc.read_h5ad(os.path.join(hvg_dir, f"adata_human_pancreas_{TOP_HVG}_hvg.h5ad"))
adata_mouse = sc.read_h5ad(os.path.join(hvg_dir, f"adata_mouse_pancreas_{TOP_HVG}_hvg.h5ad"))

adata_human.var_names = adata_human.var["feature_id"].astype(object)
adata_mouse.var_names = adata_mouse.var["feature_id"].astype(object)

log.info(f"Human: {adata_human.n_obs:,}  Mouse: {adata_mouse.n_obs:,}")

all_cell_types   = sorted(set(adata_human.obs["cell_type"].astype(str)) |
                          set(adata_mouse.obs["cell_type"].astype(str)))
cell_type_id_map = {ct: i for i, ct in enumerate(all_cell_types)}
id_to_cell_type  = {v: k for k, v in cell_type_id_map.items()}
n_cell_types     = len(cell_type_id_map)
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
        return (self.X[idx], self.library_size[idx],
                torch.tensor(self.ct_ids[idx],   dtype=torch.long),
                torch.tensor(self.cond_ids[idx], dtype=torch.long))


human_ds = scDataset(adata_human)
mouse_ds = scDataset(adata_mouse)

# ══════════════════════════════════════════════════════════════════════════════
# 2. Load SATURN
# ══════════════════════════════════════════════════════════════════════════════

log.info("Loading SATURN ...")
esm_dir        = os.path.join(PANCREAS_PATH, "esm_embeddings")
esm_name       = "esm2_t33_650M_UR50D"
esm_human_raw  = torch.load(os.path.join(esm_dir, f"consensus_human_{esm_name}.pt"), weights_only=True)
esm_mouse_raw  = torch.load(os.path.join(esm_dir, f"consensus_mouse_{esm_name}.pt"), weights_only=True)
esm_human_mean = torch.stack(list(esm_human_raw.values())).mean(0)
esm_mouse_mean = torch.stack(list(esm_mouse_raw.values())).mean(0)
esm_human      = {g: esm_human_raw.get(g, esm_human_mean) for g in human_ds.var_names}
esm_mouse      = {g: esm_mouse_raw.get(g, esm_mouse_mean) for g in mouse_ds.var_names}

human_mapper = rueda.MacrogeneMapper(
    gene_ids=human_ds.var_names, esm_embeddings=esm_human,
    macrogene_dim=MACROGENE_DIM,
    projector=rueda.LinearProjector(MACROGENE_DIM, PROJ_DIM).to(device), learnable=False,
).to(device)
mouse_mapper = rueda.MacrogeneMapper(
    gene_ids=mouse_ds.var_names, esm_embeddings=esm_mouse,
    macrogene_dim=MACROGENE_DIM,
    projector=rueda.LinearProjector(MACROGENE_DIM, PROJ_DIM).to(device), learnable=False,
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

# ══════════════════════════════════════════════════════════════════════════════
# 3. Extract embeddings
# ══════════════════════════════════════════════════════════════════════════════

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
    f"Human: {z_human.shape}  healthy={int((cond_human==0).sum()):,}"
    f"  disease={int((cond_human==1).sum()):,}\n"
    f"Mouse: {z_mouse.shape}  healthy={int((cond_mouse==0).sum()):,}"
    f"  disease={int((cond_mouse==1).sum()):,}"
)

# ══════════════════════════════════════════════════════════════════════════════
# 4. Masking — remove ALL human disease cells (once, shared by all models)
# ══════════════════════════════════════════════════════════════════════════════

mask_keep = ~((sp_all_full == 0) & (cond_all_full == HELD_OUT_CONDITION))
z_train    = z_all_full[mask_keep]
sp_train   = sp_all_full[mask_keep]
ct_train   = ct_all_full[mask_keep]
cond_train = cond_all_full[mask_keep]

# Human-only healthy split (used by translation models)
mask_keep_h  = cond_human == 0          # healthy human only
z_h_train    = z_human[mask_keep_h]
ct_h_train   = ct_human[mask_keep_h]
cond_h_train = cond_human[mask_keep_h]

n_removed       = int((~mask_keep).sum())
n_human_disease = int(((sp_all_full == 0) & (cond_all_full == 1)).sum())
log.info(
    f"Masking complete — removed ALL {n_removed:,} human disease cells.\n"
    f"Training set: {len(z_train):,} cells "
    f"(mouse all + human healthy)\n"
    f"Held-out reference: {n_human_disease:,} human disease cells"
)

# ══════════════════════════════════════════════════════════════════════════════
# 5. Network architectures
# ══════════════════════════════════════════════════════════════════════════════

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half  = self.dim // 2
        freqs = torch.exp(-math.log(10000) *
                          torch.arange(half, device=t.device, dtype=t.dtype) / half)
        args  = t[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ConditionalTranslationVelocityNet(nn.Module):
    """Mouse→human conditioned on (ct, cond). Input: 256+64+64+32=416."""
    def __init__(self, latent_dim=256, time_emb_dim=64,
                 n_cell_types=7, cell_type_emb_dim=64,
                 n_conditions=2, condition_emb_dim=32,
                 hidden_dim=512, n_layers=4):
        super().__init__()
        self.time_emb      = SinusoidalTimeEmbedding(time_emb_dim)
        self.cell_type_emb = nn.Embedding(n_cell_types, cell_type_emb_dim)
        self.condition_emb = nn.Embedding(n_conditions, condition_emb_dim)
        in_dim = latent_dim + time_emb_dim + cell_type_emb_dim + condition_emb_dim
        layers = []
        for _ in range(n_layers - 1):
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU()]; in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, t, ct_ids, cond_ids):
        return self.net(torch.cat([z_t, self.time_emb(t),
                                   self.cell_type_emb(ct_ids),
                                   self.condition_emb(cond_ids)], dim=-1))


class UnconditionalTranslationVelocityNet(nn.Module):
    """Mouse→human, no labels. Input: 256+64=320."""
    def __init__(self, latent_dim=256, time_emb_dim=64, hidden_dim=512, n_layers=4):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)
        in_dim = latent_dim + time_emb_dim
        layers = []
        for _ in range(n_layers - 1):
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU()]; in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, t):
        return self.net(torch.cat([z_t, self.time_emb(t)], dim=-1))


class ConditionalVelocityNet(nn.Module):
    """Noise→cell conditioned on (sp, ct, cond). Input: 256+64+32+64+32=448."""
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
        in_dim = (latent_dim + time_emb_dim + species_emb_dim +
                  cell_type_emb_dim + condition_emb_dim)
        layers = []
        for _ in range(n_layers - 1):
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU()]; in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, t, sp_ids, ct_ids, cond_ids):
        return self.net(torch.cat([z_t, self.time_emb(t), self.species_emb(sp_ids),
                                   self.cell_type_emb(ct_ids),
                                   self.condition_emb(cond_ids)], dim=-1))

# ══════════════════════════════════════════════════════════════════════════════
# 6. Shared helpers
# ══════════════════════════════════════════════════════════════════════════════

# ── Samplers ─────────────────────────────────────────────────────────────────

class BalancedGroupSampler:
    """Balanced sampler over (ct, cond) groups — for translation model source/target."""
    def __init__(self, z, ct_ids, cond_ids, batch_size):
        unique = sorted(set(zip(ct_ids.tolist(), cond_ids.tolist())))
        self.n_groups        = len(unique)
        self.per_group       = max(2, batch_size // self.n_groups)
        self.effective_batch = self.per_group * self.n_groups
        self.z = z; self.ct_ids = ct_ids; self.cond_ids = cond_ids
        self.indices = {
            (ct, cond): ((ct_ids == ct) & (cond_ids == cond)).nonzero(as_tuple=True)[0]
            for (ct, cond) in unique
        }

    def sample(self, device=None):
        idx_list = []
        for idxs in self.indices.values():
            perm = torch.randperm(len(idxs))[:self.per_group]
            idx_list.append(idxs[perm])
        idx = torch.cat(idx_list)
        z_b, ct_b, cond_b = self.z[idx], self.ct_ids[idx], self.cond_ids[idx]
        if device is not None:
            z_b, ct_b, cond_b = z_b.to(device), ct_b.to(device), cond_b.to(device)
        return z_b, ct_b, cond_b


class BalancedConditionSampler:
    """Balanced sampler over (sp, ct, cond) triplets — for noise models."""
    def __init__(self, z, sp_ids, ct_ids, cond_ids, batch_size):
        unique = sorted(set(zip(sp_ids.tolist(), ct_ids.tolist(), cond_ids.tolist())))
        self.n_conds         = len(unique)
        self.per_cond        = max(2, batch_size // self.n_conds)
        self.effective_batch = self.per_cond * self.n_conds
        self.z = z; self.sp_ids = sp_ids; self.ct_ids = ct_ids; self.cond_ids = cond_ids
        self.indices = {
            (sp, ct, cond): (
                (sp_ids == sp) & (ct_ids == ct) & (cond_ids == cond)
            ).nonzero(as_tuple=True)[0]
            for (sp, ct, cond) in unique
        }

    def sample(self, device=None):
        idx_list = []
        for idxs in self.indices.values():
            perm = torch.randperm(len(idxs))[:self.per_cond]
            idx_list.append(idxs[perm])
        idx = torch.cat(idx_list)
        z_b, sp_b, ct_b, cond_b = (self.z[idx], self.sp_ids[idx],
                                    self.ct_ids[idx], self.cond_ids[idx])
        if device is not None:
            z_b, sp_b, ct_b, cond_b = (z_b.to(device), sp_b.to(device),
                                        ct_b.to(device), cond_b.to(device))
        return z_b, sp_b, ct_b, cond_b


# ── Pairing functions ────────────────────────────────────────────────────────

def ot_pairing(z_m, ct_m, cond_m, z_h, ct_h, cond_h, ot_sampler):
    """OT pairing within shared (ct, cond) groups. Returns (z0, z1, ct, cond)."""
    z0_list, z1_list, ct_list, cond_list = [], [], [], []
    shared = (set(zip(ct_m.tolist(), cond_m.tolist())) &
              set(zip(ct_h.tolist(), cond_h.tolist())))
    for (ct_id, cond_id) in shared:
        mask_m = (ct_m == ct_id) & (cond_m == cond_id)
        mask_h = (ct_h == ct_id) & (cond_h == cond_id)
        if mask_m.sum() < 2 or mask_h.sum() < 2:
            continue
        z0_p, z1_p = ot_sampler.sample_plan(z_m[mask_m], z_h[mask_h])
        n = len(z0_p)
        z0_list.append(z0_p); z1_list.append(z1_p)
        ct_list.append(torch.full((n,), ct_id,   dtype=torch.long, device=z_m.device))
        cond_list.append(torch.full((n,), cond_id, dtype=torch.long, device=z_m.device))
    if not z0_list:
        return None, None, None, None
    return torch.cat(z0_list), torch.cat(z1_list), torch.cat(ct_list), torch.cat(cond_list)


def random_pairing(z_m, ct_m, cond_m, z_h, ct_h, cond_h):
    """Random pairing within shared (ct, cond) groups. Returns (z0, z1, ct, cond)."""
    z0_list, z1_list, ct_list, cond_list = [], [], [], []
    shared = (set(zip(ct_m.tolist(), cond_m.tolist())) &
              set(zip(ct_h.tolist(), cond_h.tolist())))
    for (ct_id, cond_id) in shared:
        mask_m = (ct_m == ct_id) & (cond_m == cond_id)
        mask_h = (ct_h == ct_id) & (cond_h == cond_id)
        if mask_m.sum() < 1 or mask_h.sum() < 1:
            continue
        z_m_g = z_m[mask_m]; z_h_g = z_h[mask_h]
        n = min(len(z_m_g), len(z_h_g))
        z0 = z_m_g[torch.randperm(len(z_m_g))[:n]]
        z1 = z_h_g[torch.randperm(len(z_h_g))[:n]]
        z0_list.append(z0); z1_list.append(z1)
        ct_list.append(torch.full((n,), ct_id,   dtype=torch.long, device=z_m.device))
        cond_list.append(torch.full((n,), cond_id, dtype=torch.long, device=z_m.device))
    if not z0_list:
        return None, None, None, None
    return torch.cat(z0_list), torch.cat(z1_list), torch.cat(ct_list), torch.cat(cond_list)


# ── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def translate_cond(net, z_src, ct_ids, cond_ids, n_steps=100, batch_size=512):
    net.eval()
    out, dt = [], 1.0 / n_steps
    for start in range(0, len(z_src), batch_size):
        z      = z_src[start:start+batch_size].to(device)
        ct_b   = ct_ids[start:start+batch_size].to(device)
        cond_b = cond_ids[start:start+batch_size].to(device)
        for i in range(n_steps):
            t_val = torch.full((len(z),), i * dt, device=device)
            z = z + dt * net(z, t_val, ct_b, cond_b)
        out.append(z.cpu())
    return torch.cat(out)


@torch.no_grad()
def translate_uncond(net, z_src, n_steps=100, batch_size=512):
    net.eval()
    out, dt = [], 1.0 / n_steps
    for start in range(0, len(z_src), batch_size):
        z = z_src[start:start+batch_size].to(device)
        for i in range(n_steps):
            t_val = torch.full((len(z),), i * dt, device=device)
            z = z + dt * net(z, t_val)
        out.append(z.cpu())
    return torch.cat(out)


@torch.no_grad()
def generate_cells(net, n_cells, species_id, cell_type_id, condition_id,
                   n_steps=100, batch_size=512):
    net.eval()
    out, dt = [], 1.0 / n_steps
    for start in range(0, n_cells, batch_size):
        bs   = min(batch_size, n_cells - start)
        z    = torch.randn(bs, LATENT_DIM, device=device)
        sp   = torch.full((bs,), species_id,   dtype=torch.long, device=device)
        ct   = torch.full((bs,), cell_type_id, dtype=torch.long, device=device)
        cond = torch.full((bs,), condition_id, dtype=torch.long, device=device)
        for i in range(n_steps):
            t_val = torch.full((bs,), i * dt, device=device)
            z = z + dt * net(z, t_val, sp, ct, cond)
        out.append(z.cpu())
    return torch.cat(out)


@torch.no_grad()
def generate_cells_mgp(net, gauss_dev, n_cells, species_id, cell_type_id, condition_id,
                       n_steps=100, batch_size=512):
    net.eval()
    key = (cell_type_id, condition_id)
    if key not in gauss_dev:
        return None
    mu, sig = gauss_dev[key]
    out, dt = [], 1.0 / n_steps
    for start in range(0, n_cells, batch_size):
        bs   = min(batch_size, n_cells - start)
        z    = mu.unsqueeze(0) + sig.unsqueeze(0) * torch.randn(bs, LATENT_DIM, device=device)
        sp   = torch.full((bs,), species_id,   dtype=torch.long, device=device)
        ct   = torch.full((bs,), cell_type_id, dtype=torch.long, device=device)
        cond = torch.full((bs,), condition_id, dtype=torch.long, device=device)
        for i in range(n_steps):
            t_val = torch.full((bs,), i * dt, device=device)
            z = z + dt * net(z, t_val, sp, ct, cond)
        out.append(z.cpu())
    return torch.cat(out)


# ── Evaluation ───────────────────────────────────────────────────────────────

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


def evaluate_outputs(model_tag, z_output_dict, results_list):
    """
    Compute MMD and Pearson for each (ct, cond) group and append to results_list.

    z_output_dict: {(ct_id, cond_id): tensor} — model predictions for human cells.
    For translation models: z_output_dict[(ct_id, cond_id)] = translated mouse cells.
    For noise models:       z_output_dict[(ct_id, cond_id)] = generated human cells.
    """
    log.info(f"  [{model_tag}] MMD evaluation ...")
    for ct_id in range(n_cell_types):
        for cond_id in range(N_CONDITIONS):
            ct_name   = id_to_cell_type[ct_id]
            is_held   = cond_id == HELD_OUT_CONDITION     # ALL disease groups are held out
            mask_h    = (ct_human == ct_id) & (cond_human == cond_id)
            mask_m    = (ct_mouse == ct_id) & (cond_mouse == cond_id)
            if mask_h.sum() < 5 or mask_m.sum() < 5:
                continue
            if (ct_id, cond_id) not in z_output_dict:
                continue

            z_out     = z_output_dict[(ct_id, cond_id)].numpy()
            real_h    = z_human[mask_h].numpy()
            real_m    = z_mouse[mask_m].numpy()
            mmd_base  = rbf_mmd(real_m, real_h)
            mmd_out   = rbf_mmd(z_out,  real_h)

            log.info(
                f"    [{ct_name}, {id_to_cond[cond_id]}]"
                f"{'  <-- HELD OUT' if is_held else ''}"
                f"  baseline={mmd_base:.4f}  model={mmd_out:.4f}"
            )

            # Reconstruction quality
            mask_h_adata = adata_human.obs["cell_type"].astype(str) == ct_name
            if cond_id == 1:
                mask_h_adata &= adata_human.obs["disease"].astype(str) != HEALTHY_LABEL
            else:
                mask_h_adata &= adata_human.obs["disease"].astype(str) == HEALTHY_LABEL
            r_p = r_s = None
            if mask_h_adata.any():
                counts_h  = adata_human.X[mask_h_adata.values].toarray().astype(float)
                mean_lib  = float(counts_h.sum(1).mean())
                real_mean = np.log1p(counts_h.mean(0))
                decoded   = decode_to_human(z_output_dict[(ct_id, cond_id)], mean_lib)
                gen_mean  = np.log1p(decoded.mean(0))
                expressed = (real_mean > 0) | (gen_mean > 0)
                r_p, _  = pearsonr(real_mean[expressed],  gen_mean[expressed])
                r_s, _  = spearmanr(real_mean[expressed], gen_mean[expressed])
                log.info(
                    f"    [{ct_name}, {id_to_cond[cond_id]}]"
                    f"{'  <-- HELD OUT' if is_held else ''}"
                    f"  Pearson={r_p:.4f}  Spearman={r_s:.4f}"
                )

            results_list.append({
                "model":          model_tag,
                "eval_cell_type": ct_name,
                "eval_condition": id_to_cond[cond_id],
                "is_held_out":    is_held,
                "mmd_baseline":   mmd_base,
                "mmd_output":     mmd_out,
                "mmd_delta":      mmd_out - mmd_base,
                "n_real_human":   int(mask_h.sum()),
                "n_output":       len(z_out),
                "pearson":        r_p,
                "spearman":       r_s,
            })

# ══════════════════════════════════════════════════════════════════════════════
# 7. MGP: fit per-(ct, cond) Gaussians from all mouse cells (once)
# ══════════════════════════════════════════════════════════════════════════════

log.info("Fitting mouse per-(ct, cond) Gaussians for MGP ...")
ct_cond_mouse_gaussians = {}
for ct_id in range(n_cell_types):
    for cond_id in range(N_CONDITIONS):
        mask = (ct_mouse == ct_id) & (cond_mouse == cond_id)
        if mask.sum() < 2:
            continue
        z_ct = z_mouse[mask]
        mu   = z_ct.mean(0)
        sig  = z_ct.std(0).clamp(min=1e-4)
        ct_cond_mouse_gaussians[(ct_id, cond_id)] = (mu, sig)

log.info(f"  Fitted {len(ct_cond_mouse_gaussians)} Gaussians for"
         f" {n_cell_types} cell types × {N_CONDITIONS} conditions.")

# ══════════════════════════════════════════════════════════════════════════════
# 8. Sinkhorn regularisation (shared by OT models, computed once)
# ══════════════════════════════════════════════════════════════════════════════

log.info("Computing Sinkhorn regularisation ...")
SUB, medians = 200, []
for ct_id in range(n_cell_types):
    for cond_id in range(N_CONDITIONS):
        z_m_ = z_mouse[(ct_mouse == ct_id) & (cond_mouse == cond_id)]
        z_h_ = z_h_train[(ct_h_train == ct_id) & (cond_h_train == cond_id)]
        if len(z_m_) < 2 or len(z_h_) < 2:
            continue
        idx_m_ = torch.randperm(len(z_m_))[:SUB]
        idx_h_ = torch.randperm(len(z_h_))[:SUB]
        medians.append(torch.cdist(z_m_[idx_m_], z_h_[idx_h_]).pow(2).median().item())
sinkhorn_reg = 0.05 * float(np.median(medians))
log.info(f"  Sinkhorn reg: {sinkhorn_reg:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 9. Train all 6 models
# ══════════════════════════════════════════════════════════════════════════════

all_results   = []
model_configs = {
    "otcfm_cond": {
        "label":       "OT-CFM (cond)",
        "ckpt_name":   f"pancreas_disease_{TOP_HVG}_hvg_otcfm_deepset_all_disease_masked_checkpoint.pt",
        "ckpt_key":    "translation_net",
        "net_type":    "translate_cond",
        "pairing":     "ot",
    },
    "icfm_cond": {
        "label":       "I-CFM (cond)",
        "ckpt_name":   f"pancreas_disease_{TOP_HVG}_hvg_icfm_deepset_all_disease_masked_checkpoint.pt",
        "ckpt_key":    "translation_net",
        "net_type":    "translate_cond",
        "pairing":     "random",
    },
    "otcfm_uncond": {
        "label":       "OT-CFM (uncond)",
        "ckpt_name":   f"pancreas_disease_{TOP_HVG}_hvg_otcfm_uncond_all_disease_masked_checkpoint.pt",
        "ckpt_key":    "translation_net",
        "net_type":    "translate_uncond",
        "pairing":     "ot",
    },
    "icfm_uncond": {
        "label":       "I-CFM (uncond)",
        "ckpt_name":   f"pancreas_disease_{TOP_HVG}_hvg_icfm_uncond_all_disease_masked_checkpoint.pt",
        "ckpt_key":    "translation_net",
        "net_type":    "translate_uncond",
        "pairing":     "random",
    },
    "icfm_noise": {
        "label":       "I-CFM noise",
        "ckpt_name":   f"pancreas_disease_{TOP_HVG}_hvg_noise_icfm_all_disease_masked_checkpoint.pt",
        "ckpt_key":    "velocity_net",
        "net_type":    "generate_cond",
        "pairing":     None,
    },
}

for model_tag in models_to_run:
    cfg      = model_configs[model_tag]
    ckpt_path = os.path.join(RESULTS_DIR, cfg["ckpt_name"])
    net_type  = cfg["net_type"]

    log.info("=" * 70)
    log.info(f'Model: "{cfg["label"]}"  ({model_tag})')

    # ── Build network ─────────────────────────────────────────────────────────
    def build_net():
        if net_type == "translate_cond":
            return ConditionalTranslationVelocityNet(
                latent_dim=LATENT_DIM, n_cell_types=n_cell_types, n_conditions=N_CONDITIONS,
            ).to(device)
        elif net_type == "translate_uncond":
            return UnconditionalTranslationVelocityNet(latent_dim=LATENT_DIM).to(device)
        else:  # generate_cond / generate_mgp
            return ConditionalVelocityNet(
                latent_dim=LATENT_DIM, n_species=N_SPECIES,
                n_cell_types=n_cell_types, n_conditions=N_CONDITIONS,
            ).to(device)

    # ── Train (this profiling variant always trains; no checkpoints saved) ─────
    net = build_net()
    log.info(f"  Params: {sum(p.numel() for p in net.parameters()):,}")

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    base_cfm  = ConditionalFlowMatcher(sigma=0.0)

    # ── Profiling: reset peak-mem, start GPU sampler, start clocks ─────────────
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(GPU_INDEX)
    gpu_sampler = GPUUtilSampler(NVML_INDEX, interval=0.5)
    gpu_sampler.start()
    cpu_start  = time.process_time()
    wall_start = time.perf_counter()

    # Per-epoch mean loss accumulator (loss vs epochs)
    epoch_losses = []
    steps_per_epoch = None

    # ── Translation models ────────────────────────────────────────────────────
    if net_type in ("translate_cond", "translate_uncond"):
        if cfg["pairing"] == "ot":
            ot_sampler = OTPlanSampler(method="sinkhorn", reg=sinkhorn_reg)
            ot_sampler.ot_fn = _partial(ot_lib.sinkhorn, reg=sinkhorn_reg,
                                        numItermax=200, warn=False)
        mouse_sampler = BalancedGroupSampler(z_mouse, ct_mouse, cond_mouse, args.batch_size)
        human_sampler = BalancedGroupSampler(z_h_train, ct_h_train, cond_h_train, args.batch_size)
        steps_per_epoch = max(len(z_mouse), len(z_h_train)) // mouse_sampler.effective_batch

        shared_groups = (set(zip(ct_h_train.tolist(), cond_h_train.tolist())) &
                         set(zip(ct_mouse.tolist(), cond_mouse.tolist())))
        log.info(
            f"  Pairable groups: {len(shared_groups)}  "
            f"(only healthy — mouse disease cells have no human disease counterpart)\n"
            f"  Mouse groups: {mouse_sampler.n_groups}  "
            f"Human groups: {human_sampler.n_groups}  "
            f"steps/epoch: {steps_per_epoch}"
        )

        t_start = time.time()
        net.train()
        pbar = tqdm(total=args.epochs * steps_per_epoch,
                    desc=f"  [{cfg['label']}]", leave=True, file=sys.stdout)

        for epoch in range(args.epochs):
            ep_loss = 0.0
            ep_n = 0
            for _ in range(steps_per_epoch):
                z_m, ct_m, cond_m = mouse_sampler.sample(device)
                z_h, ct_h, cond_h = human_sampler.sample(device)

                if cfg["pairing"] == "ot":
                    z0, z1, ct_b, cond_b = ot_pairing(
                        z_m, ct_m, cond_m, z_h, ct_h, cond_h, ot_sampler)
                else:
                    z0, z1, ct_b, cond_b = random_pairing(
                        z_m, ct_m, cond_m, z_h, ct_h, cond_h)

                if z0 is None:
                    continue

                t_val, z_t, u_t = base_cfm.sample_location_and_conditional_flow(z0, z1)

                if net_type == "translate_cond":
                    loss = F.mse_loss(net(z_t, t_val, ct_b, cond_b), u_t)
                else:
                    loss = F.mse_loss(net(z_t, t_val), u_t)

                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item(); ep_n += 1
                pbar.set_postfix({"ep": f"{epoch+1}/{args.epochs}",
                                  "loss": f"{loss.item():.4f}"})
                pbar.update(1)
            scheduler.step()
            epoch_losses.append(ep_loss / ep_n if ep_n else float("nan"))
        pbar.close()
        log.info(f"  Training done in {(time.time()-t_start)/60:.1f} min")
        # NOTE: profiling variant — no checkpoint saved.

    # ── Noise models ────────────────────────────────────────────────────────
    else:
        if model_tag == "mgp_noise":
            gauss_dev = {k: (mu.to(device), sig.to(device))
                         for k, (mu, sig) in ct_cond_mouse_gaussians.items()}

        sampler = BalancedConditionSampler(z_train, sp_train, ct_train, cond_train,
                                           args.batch_size)
        steps_per_epoch = len(z_train) // sampler.effective_batch

        log.info(
            f"  Conditions: {sampler.n_conds}  "
            f"steps/epoch: {steps_per_epoch}  "
            f"total: {args.epochs * steps_per_epoch:,}"
        )

        t_start = time.time()
        net.train()
        pbar = tqdm(total=args.epochs * steps_per_epoch,
                    desc=f"  [{cfg['label']}]", leave=True, file=sys.stdout)

        for epoch in range(args.epochs):
            ep_loss = 0.0
            ep_n = 0
            for _ in range(steps_per_epoch):
                z1_b, sp_b, ct_b, cond_b = sampler.sample(device)

                if model_tag == "mgp_noise":
                    mu_b  = torch.stack([gauss_dev[(int(ct), int(cond))][0]
                                         for ct, cond in zip(ct_b, cond_b)])
                    sig_b = torch.stack([gauss_dev[(int(ct), int(cond))][1]
                                         for ct, cond in zip(ct_b, cond_b)])
                    z0_b  = mu_b + sig_b * torch.randn_like(z1_b)
                else:
                    z0_b = torch.randn_like(z1_b)

                t_val, z_t, u_t = base_cfm.sample_location_and_conditional_flow(z0_b, z1_b)
                loss = F.mse_loss(net(z_t, t_val, sp_b, ct_b, cond_b), u_t)
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item(); ep_n += 1
                pbar.set_postfix({"ep": f"{epoch+1}/{args.epochs}",
                                  "loss": f"{loss.item():.4f}"})
                pbar.update(1)
            scheduler.step()
            epoch_losses.append(ep_loss / ep_n if ep_n else float("nan"))
        pbar.close()
        log.info(f"  Training done in {(time.time()-t_start)/60:.1f} min")
        # NOTE: profiling variant — no checkpoint saved.

    # ── Profiling: stop clocks, sampler, capture peak memory ───────────────────
    if device.type == "cuda":
        torch.cuda.synchronize(GPU_INDEX)
    cpu_time  = time.process_time() - cpu_start
    wall_time = time.perf_counter() - wall_start
    gpu_sampler.stop()
    util = gpu_sampler.summary()
    gpu_sampler.shutdown()
    peak_mem = (
        torch.cuda.max_memory_allocated(GPU_INDEX) / (1024 ** 2)
        if device.type == "cuda" else None
    )

    write_loss_curve(model_tag, epoch_losses)
    resource_rows.append({
        "model":           model_tag,
        "label":           cfg["label"],
        "epochs":          args.epochs,
        "steps_per_epoch": steps_per_epoch,
        "cpu_time_s":      cpu_time,
        "wall_time_s":     wall_time,
        "peak_gpu_mem_mb": peak_mem,
        **util,
    })
    write_resource_summary()
    log.info(
        f"  [profiling] {model_tag} | CPU {cpu_time:.1f}s | wall {wall_time:.1f}s | "
        f"peak GPU mem {peak_mem if peak_mem is None else f'{peak_mem:.1f}MB'} | "
        f"GPU util mean {util['gpu_util_mean']}"
    )

    net.eval()

    # ── Get model outputs for all (ct, cond) groups ───────────────────────────
    log.info(f"  [{cfg['label']}] Inferring all (ct, cond) groups ...")

    z_output = {}

    if net_type in ("translate_cond", "translate_uncond"):
        # Translate ALL mouse cells; split by group for eval
        if net_type == "translate_cond":
            z_trans_all = translate_cond(net, z_mouse, ct_mouse, cond_mouse,
                                         n_steps=args.n_steps)
        else:
            z_trans_all = translate_uncond(net, z_mouse, n_steps=args.n_steps)
        for ct_id in range(n_cell_types):
            for cond_id in range(N_CONDITIONS):
                mask = (ct_mouse == ct_id) & (cond_mouse == cond_id)
                if mask.sum() > 0:
                    z_output[(ct_id, cond_id)] = z_trans_all[mask]

    else:  # noise models — generate per (ct, cond)
        for ct_id in range(n_cell_types):
            for cond_id in range(N_CONDITIONS):
                if model_tag == "mgp_noise":
                    z_gen = generate_cells_mgp(
                        net, gauss_dev, args.n_generate,
                        species_id=0, cell_type_id=ct_id, condition_id=cond_id,
                        n_steps=args.n_steps,
                    )
                else:
                    z_gen = generate_cells(
                        net, args.n_generate,
                        species_id=0, cell_type_id=ct_id, condition_id=cond_id,
                        n_steps=args.n_steps,
                    )
                if z_gen is not None:
                    z_output[(ct_id, cond_id)] = z_gen

    # ── Evaluate ──────────────────────────────────────────────────────────────
    evaluate_outputs(model_tag, z_output, all_results)

    # ── Save intermediate CSV ─────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, "cfm_disease_all_masked_profile_results.csv")
    pd.DataFrame(all_results).to_csv(csv_path, index=False)
    log.info(f"  Partial results saved: {csv_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 10. Summary
# ══════════════════════════════════════════════════════════════════════════════

df = pd.DataFrame(all_results)
csv_path = os.path.join(RESULTS_DIR, "cfm_disease_all_masked_profile_results.csv")
df.to_csv(csv_path, index=False)

log.info("\n" + "=" * 70)
log.info("ALL MODELS DONE")
log.info(f"Results: {csv_path}")
log.info(f"Per-model loss curves + resource summary: {PROFILING_DIR}\n")

log.info("Held-out (disease) evaluation summary:")
ho = df[df["is_held_out"]].copy()
summary = (
    ho.groupby(["model", "eval_cell_type"])[["mmd_baseline", "mmd_output", "mmd_delta",
                                              "pearson", "spearman"]]
    .mean()
    .reset_index()
)
log.info("\n" + summary.to_string(index=False))

log.info("\nPer-model held-out mean metrics:")
per_model = ho.groupby("model")[["mmd_output", "pearson", "spearman"]].mean()
log.info("\n" + per_model.to_string())

log.info("\nResource summary (per model):")
log.info("\n" + pd.DataFrame(resource_rows).to_string(index=False))