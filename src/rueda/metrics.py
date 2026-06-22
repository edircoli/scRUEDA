import torch
import numpy as np
from scipy.stats import pearsonr, spearmanr


@torch.no_grad()
def reconstruction_nll(model, macrogene_mapper, counts, library_size, species, device):
    """
    Mean per-cell negative log-likelihood under the ZINB reconstruction.

    Lower is better; directly comparable to the training loss.
    """
    x = macrogene_mapper(counts.to(device))
    W_s = macrogene_mapper.get_weights().t()
    dist = model(x, library_size.to(device), W_s, species)
    nll = -dist.log_prob(counts.to(device)).sum(dim=-1).mean()
    return nll.item()


@torch.no_grad()
def reconstruction_metrics(model, macrogene_mapper, counts, library_size, species, device, batch_size=512):
    """
    Compute reconstruction quality metrics over the full dataset.

    Parameters
    ----------
    model : SATURNAutoencoder
    macrogene_mapper : MacrogeneMapper
    counts : torch.Tensor  (n_cells, n_genes)  raw integer counts
    library_size : torch.Tensor  (n_cells,)
    species : str  "sapiens" or "muris"
    device : torch.device

    Returns
    -------
    dict with keys:
        nll              — mean per-cell NLL (training objective)
        pearson_gene     — mean per-gene Pearson r in log1p space
        spearman_gene    — mean per-gene Spearman r in log1p space
        pearson_cell     — mean per-cell Pearson r in log1p space
        zero_frac_obs    — fraction of observed zeros
        zero_frac_exp    — fraction of expected zeros under ZINB
        log1p_mae        — mean absolute error in log1p space
    """
    obs_chunks, rec_chunks = [], []
    nll_total = 0.0
    n_cells = counts.shape[0]

    for start in range(0, n_cells, batch_size):
        x_batch = counts[start: start + batch_size].float().to(device)
        ls_batch = library_size[start: start + batch_size].to(device)

        mg = macrogene_mapper(x_batch)
        W_s = macrogene_mapper.get_weights().t()

        dist = model(mg, ls_batch, W_s, species)
        nll_total += -dist.log_prob(x_batch).sum(dim=-1).sum().item()

        mu = dist.base_dist.mean  # (batch, n_genes)
        obs_chunks.append(x_batch.cpu())
        rec_chunks.append(mu.cpu())

    obs = torch.cat(obs_chunks, dim=0).numpy()   # (n_cells, n_genes)
    rec = torch.cat(rec_chunks, dim=0).numpy()

    obs_log = np.log1p(obs)
    rec_log = np.log1p(rec)

    # Per-gene Pearson and Spearman (filter constant genes)
    pg_pearson, pg_spearman = [], []
    for g in range(obs.shape[1]):
        if obs_log[:, g].std() > 0 and rec_log[:, g].std() > 0:
            pg_pearson.append(pearsonr(obs_log[:, g], rec_log[:, g])[0])
            pg_spearman.append(spearmanr(obs_log[:, g], rec_log[:, g])[0])

    # Per-cell Pearson (skip degenerate cells)
    pc_pearson = []
    for c in range(obs.shape[0]):
        if obs_log[c].std() > 0 and rec_log[c].std() > 0:
            pc_pearson.append(pearsonr(obs_log[c], rec_log[c])[0])

    return {
        "nll": nll_total / n_cells,
        "pearson_gene": float(np.nanmean(pg_pearson)),
        "spearman_gene": float(np.nanmean(pg_spearman)),
        "pearson_cell": float(np.nanmean(pc_pearson)),
        "zero_frac_obs": float((obs == 0).mean()),
        "zero_frac_exp": float((rec < 0.5).mean()),
        "log1p_mae": float(np.abs(obs_log - rec_log).mean()),
    }
