# This is were my thesis starts! Let's code!

# Libraries
from math import log1p
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributions as td
import numpy as np
from sklearn.cluster import KMeans
from scipy.stats import rankdata


# SATURN MACROGENE INITIALIZATION FUNCTIONS
# -----------------------------------------
def centroid_scores(dd: np.array) -> np.array:
    """
    SATURN default centroid scoring, returns normalized ranked Euclidean distance
    """
    ranked = rankdata(dd, axis=1)
    return 2.0 * (np.log1p(1.0 / ranked) ** 2)


def init_centroid_weights(
    gene_ids, esm_embeddings, macrogene_dim, seed=0, normalize_embeddings=False
) -> torch.Tensor:
    """
    SATURN implementation to initialize weight matrix using ESM embeddings.

    Parameters
    ----------
    gene_ids: list[str]
        List of the gene IDs used in the weight matrix (in order).
    esm_embeddings: dict[str, torch.tensor]
        Mapping gene_id -> 1D embedding tensor.
    macrogene_dim: int
        Number of macrogenes.
    seed: int
        KMeans random seed.
    normalize_embeddings: bool
        Row-wise normalization before KMeans, set up on 'False' as SATURN's implementation.

    Returns
    -------
    torch.Tensor
        Log-space weight tensor of shape (macrogene_dim, gene_dim).
    """
    X = torch.stack([esm_embeddings[g].float() for g in gene_ids]).cpu().numpy()

    if normalize_embeddings:
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        X = X / row_sums

    km = KMeans(n_clusters=macrogene_dim, random_state=seed, n_init="auto")
    km.fit(X)
    dd = km.transform(X)  # (n_genes, n_macrogenes)

    scores = centroid_scores(dd)
    init = torch.tensor(scores, dtype=torch.float32).t().clamp_min(1e-8).log()

    return init


def init_centroid_weights_shared(
    gene_ids_list,
    esm_embeddings_list,
    macrogene_dim,
    seed=0,
    normalize_embeddings=False,
) -> list[torch.Tensor]:
    """
    Shared-centroid initialization across multiple species. Pools ESM embeddings from all species, fits a single KMeans, then returns per-species weight matrices all anchored to the same macrogene centroids.

    Parameters
    ----------
    gene_ids_list : list[list[str]]
        One list of gene IDs per species, in the same order as esm_embeddings_list.
    esm_embeddings_list : list[dict[str, torch.Tensor]]
        One embedding dict per species.
    macrogene_dim : int
        Number of shared macrogene centroids.
    seed : int
        KMeans random seed.
    normalize_embeddings : bool
        Row-wise L1 normalization before KMeans (False matches SATURN default).

    Returns
    -------
    list[torch.Tensor]
        One log-space weight tensor of shape (macrogene_dim, gene_dim_i) per species.
    """
    species_arrays = []
    for gene_ids, esm_embeddings in zip(gene_ids_list, esm_embeddings_list):
        X = torch.stack([esm_embeddings[g].float() for g in gene_ids]).cpu().numpy()
        if normalize_embeddings:
            row_sums = X.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            X = X / row_sums
        species_arrays.append(X)

    X_all = np.concatenate(species_arrays, axis=0)

    km = KMeans(n_clusters=macrogene_dim, random_state=seed, n_init="auto")
    km.fit(X_all)

    inits = []
    for X in species_arrays:
        dd = km.transform(X)
        scores = centroid_scores(dd)
        init = torch.tensor(scores, dtype=torch.float32).t().clamp_min(1e-8).log()
        inits.append(init)

    return inits


# MACROGENE MAPPER CLASS
# ----------------------
class MacrogeneMapper(nn.Module):
    def __init__(
        self,
        gene_ids,
        esm_embeddings,
        macrogene_dim,
        projector: nn.Module | None = None,
        seed: int = 0,
        normalize_embeddings: bool = False,
        learnable: bool = True,
        init_log_weights: torch.Tensor | None = None,
    ):
        """
        Define a macrogene mapper to map gene expression data to macrogene space, same implementation from SATURN.

        Parameters
        ----------
        gene_ids : list[str]
            List of the gene IDs used in the weight matrix (in order).
        esm_embeddings : dict[str, torch.Tensor]
            Mapping gene_id -> 1D embedding tensor, used for centroid initialization if init_log_weights is not provided.
        macrogene_dim : int
            Number of macrogenes.
        projector : nn.Module, optional
            Optional projection module to project the macrogene mapper weights into another space to compute similarity with PLM embeddings, by default None.
        seed : int, optional
            KMeans random seed for centroid initialization, by default 0.
        normalize_embeddings : bool, optional
            Row-wise normalization before KMeans for centroid initialization, by default False to match SATURN's implementation.
        learnable : bool, optional
            Whether the macrogene mapper weights should be learnable, by default True.
        init_log_weights : torch.Tensor, optional
            Optional log-space weight tensor of shape (macrogene_dim, gene_dim) to initialize the macrogene mapper weights, by default None.
        """
        super().__init__()
        self.gene_ids = list(gene_ids)
        self.gene_dim = len(self.gene_ids)
        self.macrogene_dim = macrogene_dim
        self.projector = projector

        if init_log_weights is not None:
            computed_init = init_log_weights
        elif learnable:
            computed_init = init_centroid_weights(
                gene_ids=self.gene_ids,
                esm_embeddings=esm_embeddings,
                macrogene_dim=macrogene_dim,
                seed=seed,
                normalize_embeddings=normalize_embeddings,
            )
        else:
            computed_init = torch.zeros(
                self.macrogene_dim, self.gene_dim, dtype=torch.float32
            )

        self.p_weights = nn.Parameter(computed_init, requires_grad=learnable)
        self.layer_norm = nn.LayerNorm(macrogene_dim)

    def weights(self):
        """
        Returns positive weights in linear space.
        """
        return self.p_weights.exp()

    def map(self, x):
        """
        Map gene expression data to macrogene space.

        Parameters
        ----------
        x : torch.Tensor
            Input data of dimension (batch, features).

        Returns
        -------
        torch.Tensor
            Mapped data in macrogene space of dimension (batch, macrogene_dim).
        """
        x = torch.log1p(x)
        x = F.linear(x, self.weights())
        x = self.layer_norm(x)
        return F.relu(x)

    def get_weights(self):
        """
        Get the macrogene mapper weights.

        Returns
        -------
        torch.Tensor
            Macrogene mapper weights of dimension (gene_dim, macrogene_dim).
        """
        return self.weights()

    def project(self):
        """
        Project the macrogene mapper weights into another space to compute similarity with PLM embeddings. Mapper must have the .get_weights() method implemented.

        Returns
        -------
        torch.Tensor
            Projected macrogene mapper weights of dimension (macrogene_dim, projection_dim).
        """
        if self.projector is None:
            raise ValueError("No projector was provided.")

        return self.projector(self.weights().t())

    def l1_loss(self):
        """
        Returns the L1 loss on the macrogene mapper weights to encourage sparsity.
        """
        return self.weights().abs().sum()

    def gene_weight_ranking_loss(self, embeddings):
        """
        Define a ranking-style alignment loss, same as SATURN.

        Parameters
        ----------
        embeddings : dict[str, torch.Tensor]
            Mapping gene_id -> 1D embedding tensor, used to compute cosine similarity with projected macrogene mapper weights.

        Returns
        -------
        torch.Tensor
            MSE loss between the cosine similarity of projected macrogene mapper weights and the cosine similarity of the provided embeddings.
        """
        if self.projector is None:
            raise ValueError("No projector was provided.")

        # Projection
        projected = self.project()

        stacked_embeddings = torch.stack(
            [embeddings[g].float() for g in self.gene_ids]
        ).to(projected.device)

        # Permutation
        idx = torch.randperm(projected.shape[0], device=projected.device)

        # Projected and embeddings permutation
        projected_perm = projected[idx]
        embeddings_perm = stacked_embeddings[idx]

        # Cosine similarity
        pred_sim = F.cosine_similarity(projected, projected_perm, dim=-1)
        true_sim = F.cosine_similarity(
            stacked_embeddings.to(projected.device), embeddings_perm, dim=-1
        )

        return F.mse_loss(pred_sim, true_sim, reduction="sum")

    def forward(self, x, project_weights=False):
        """
        Forward pass through the macrogene mapper.

        Parameters
        ----------
        x : torch.Tensor
            Input data of dimension (batch, features).
        project_weights : bool, optional
            Whether to project the macrogene mapper weights into another space to compute similarity with PLM embeddings, by default False.

        Returns
        -------
        torch.Tensor
            Mapped data in macrogene space of dimension (batch, macrogene_dim) if project_weights is False, otherwise projected macrogene mapper weights of dimension (macrogene_dim, projection_dim).
        """
        e = self.map(x)
        if project_weights:
            return e, self.project()
        else:
            return e


class LinearProjector(nn.Module):
    def __init__(self, macrogene_dim, projection_dim, dropout=0.2):
        """
        Define macrogene weights projector used in SATURN.

        Parameters
        ----------
        macrogene_dim : int
            Dimension of the macrogene space.
        projection_dim : int
            Dimension of the projected space.
        dropout : float, optional
            Dropout rate for the projector, by default 0.2.
        """
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(macrogene_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, weights):
        """
        Forward pass through the linear projector.

        Parameters
        ----------
        weights : torch.Tensor
            Macrogene mapper weights of dimension (gene_dim, macrogene_dim).
        Returns
        -------
        torch.Tensor
            Projected macrogene mapper weights of dimension (macrogene_dim, projection_dim).
        """
        return self.projector(weights)


# AUTOENCODER CLASS
# ----------------------------------------------
class Encoder(nn.Module):
    def __init__(self, encoder_net):
        """
        Define an encoder to obtain the latent representation of input data.

        Parameters
        ----------
        encoder_net : torch.nn.Module
            The encoder network, takes a tensor of dimension (batch, features) and outputs a tensor of dimension (batch, latent_dim).
        """
        super().__init__()
        self.encoder_net = encoder_net

    def encode(self, x):
        """
        Obtain the latent representation of input data.

        Parameters
        ----------
        x : torch.Tensor
            Input data of dimension (batch, features).

        Returns
        -------
        torch.Tensor
            Latent representation of dimension (batch, latent_dim).
        """
        return self.encoder_net(x)

    def forward(self, x):
        """
        Forward pass through the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Input data of dimension (batch, features).

        Returns
        -------
        torch.Tensor
            Latent representation of dimension (batch, latent_dim).
        """
        return self.encode(x)


class Decoder(nn.Module):
    def __init__(self, decoder_net):
        """
        Define a decoder to reconstruct the input data from the latent representation.

        Parameters
        ----------
        decoder_net : torch.nn.Module
            The decoder network, takes a tensor of dimension (batch, latent_dim) and outputs a tensor of dimension (batch, features).
        """
        super().__init__()
        self.decoder_net = decoder_net

    def decode(self, z):
        """
        Reconstruct the input data from the latent representation.

        Parameters
        ----------
        z : torch.Tensor
            Latent representation of dimension (batch, latent_dim).

        Returns
        -------
        torch.Tensor
            Reconstructed input data of dimension (batch, features).
        """
        return self.decoder_net(z)

    def forward(self, z):
        """
        Forward pass through the decoder.

        Parameters
        ----------
        z : torch.Tensor
            Latent representation of dimension (batch, latent_dim).

        Returns
        -------
        torch.Tensor
            Reconstructed input data of dimension (batch, features).
        """
        return self.decode(z)


class ZINBDecoder(nn.Module):
    def __init__(
        self, D_s, D_mu, D_pi_sapiens, D_pi_muris, gene_dim_sapiens, gene_dim_muris
    ):
        """
        Define a Zero-inflated Negative Binomial decoder to obtain the parameters of the distribution. This decoder takes into account human and mouse species outputs.

        Parameters
        ----------
        decoder_net: torch.nn.Module
            The decoder network, takes a tensor of dimension (batch, d_z) and outputs a tensor of dimension (batch, 3*features), where d_z is the dimension of the latent space.
        """
        super().__init__()
        self.D_s = D_s
        self.D_mu = D_mu
        # Species-specific heads, needs to be modified to include more species!
        self.D_pi_sapiens = D_pi_sapiens
        self.D_pi_muris = D_pi_muris
        # Species specific dispersion parameter, needs to be modified to include more species!
        self.theta_sapiens = nn.Parameter(torch.zeros(gene_dim_sapiens))
        self.theta_muris = nn.Parameter(torch.zeros(gene_dim_muris))

    def forward(self, z, library_size, W_s, species):
        """
        Computes the Zero-inflated Negative Binomial distribution over the data space. What we are getting is the zero probability, mean and the dispersion parameters, so it is needed a parameterization in order to get the NB distribution parameters: total_count (dispersion) and probs (dispersion/(dispersion + mean)).

        Parameters
        ----------
        z: torch.Tensor
            Latent space embeddings
        library_size: torch.Tensor
            Library size per cell, shape (batch, 1) or (batch,)
        W_s: torch.Tensor
            Species-specific macrogene mapper weights. Shape (gene_dim, macrogene_dim)

        Returns
        -------
        torch.distribution
            Zero-inflated Negative Binomial distribution use to calculate the likelihood using log_prob() method
        """
        # Get shared representation across species from latent space
        s = self.D_s(z)

        # mu
        s_mu = self.D_mu(s)
        # Mean is the results of decoder output (for mean) multiples by macrogene mapper weights normalized with library size
        mu = F.linear(s_mu, W_s)
        mu = F.softmax(mu, dim=-1)
        # Library size
        if library_size.dim() == 1:
            library_size = library_size.unsqueeze(-1)
        mu = mu * library_size

        # pi and theta
        if species == "sapiens":
            pi = torch.sigmoid(self.D_pi_sapiens(s))
            theta = F.softplus(self.theta_sapiens) + 1e-4

        elif species == "muris":
            pi = torch.sigmoid(self.D_pi_muris(s))
            theta = F.softplus(self.theta_muris) + 1e-4

        else:
            raise ValueError(
                f"Unknown species '{species}'. Expected 'sapiens' or 'muris'."
            )

        # Parameterization into NB parameters
        p = theta / (theta + mu)

        r = theta

        # Clamp values to avoid huge / small probabilities
        p = torch.clamp(p, min=1e-5, max=1 - 1e-5)

        # Create Negative Binomial component
        nb = td.NegativeBinomial(total_count=r, probs=p)
        # nb = td.Independent(nb, 1)

        return td.Independent(ZINB(nb, pi), 1)


class ZINB(td.Distribution):
    """
    Zero-inflated Negative Binomial (ZINB) distribution definition. The ZINB distribution is defined by the following:
        For x = 0:
            ZINB.log_prob(0) = log(pi + (1 - pi) * NegativeBinomial(0 | r, p))

        For x > 0:
            ZINB.log_prob(x) = log(1 - pi) + NegativeBinomial(x |r, p).log_prob(x)
    """

    arg_constraints = {}
    support = td.constraints.nonnegative_integer
    has_rsample = False

    def __init__(self, nb, pi, validate_args=None):
        """
        Parameters
        ----------
        nb: torch.distributions.Independent(torch.distributions.NegativeBinomial)
            Negative Binomial distribution component
        pi: torch.Tensor
            Zero-inflation probability from decoder output
        """
        self.nb = nb
        self.pi = pi
        batch_shape = nb.batch_shape
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    @property
    def mean(self):
        """E[ZINB] = (1 - pi) * E[NB]."""
        return (1.0 - self.pi) * self.nb.mean

    def log_prob(self, x):
        """
        Defines the log_prob() function inherent from torch.distributions.Distribution.

        Parameters
        ----------
        x: torch.Tensor
            Observation used to calculate the log probability of the distribution fitting it.

        Returns
        -------
        log_p: torch.Tensor
            Log probability of the model fitting the observation.
        """
        nb_log_prob = self.nb.log_prob(x)  # log probability of NB where x > 0
        nb_prob_zero = torch.exp(
            self.nb.log_prob(torch.zeros_like(x))
        )  # probability of NB where x = 0
        log_prob_zero = torch.log(self.pi + (1 - self.pi) * nb_prob_zero + 1e-8)
        log_prob_nonzero = torch.log(1 - self.pi + 1e-8) + nb_log_prob

        log_p = torch.where(x == 0, log_prob_zero, log_prob_nonzero)

        return log_p

    def sample(self, sample_shape=torch.Size()):
        """
        Defines the sample() function, which is used to sample data points using the distribution parameters.
            For x = 0:
                Binary mask for zero-inflated values
            For x > 0:
                Sample from Negative Binomial distribution

        Parameters
        ----------
        sample_shape:
            Amount of samples. If not given sample() method would sampled an observation from the distribution.

        Returns
        -------
        zinb_sample:
            Sample(s) from the Zero-inflated Negative Binomial distribution.
        """
        shape = self._extended_shape(sample_shape)
        zero_inflated = torch.bernoulli(self.pi.expand(shape))

        nb_sample = self.nb.sample(sample_shape)

        zinb_sample = torch.where(
            zero_inflated.bool(), torch.zeros_like(nb_sample), nb_sample
        )

        return zinb_sample


@td.kl.register_kl(ZINB, ZINB)
def kl_zinb_zinb(p, q):
    """
    Approximation of the KL-divergence among two different Zero-inflated Negative Binomial distributions.

    Parameters
    ----------
    p: ZINB
        Zero-inflated negative binomial distribution 1
    q: ZINB
        Zero-inflated negative binomial distribution 2

    Returns
    -------
    kl: torch.Tensor
        KL-divergence between p and q
    """
    # Monte Carlo sampling from p
    num_samples = 5000
    samples = p.sample((num_samples,))
    log_p = p.log_prob(samples)
    log_q = q.log_prob(samples)

    kl = (log_p - log_q).mean(dim=0)
    return kl


class SATURNAutoencoder(nn.Module):
    def __init__(
        self,
        gene_dim_sapiens,
        gene_dim_muris,
        macrogene_dim=2048,
        latent_dim=256,
        hidden_dim=256,
        dropout=0.2,
        dist="ZINB",
    ):
        """
        Define the SATURN autoencoder architecture, with a shared encoder and a ZINB decoder with species-specific heads for mean and zero-inflation parameters, as well as species-specific dispersion parameters.

        Parameters
        ----------
        gene_dim_sapiens: int
            Number of genes for human species.
        gene_dim_muris: int
            Number of genes for mouse species.
        macrogene_dim: int, optional
            Number of macrogenes, by default 2048.
        latent_dim: int, optional
            Dimension of the latent space, by default 256.
        hidden_dim: int, optional
            Dimension of the hidden layer in the encoder and decoder, by default 256.
        dropout: float, optional
            Dropout rate for the encoder and decoder, by default 0.2.
        dist: str, optional
            Distribution to use in the decoder, by default "ZINB".
        """
        super().__init__()
        # Encoder
        encoder_net = nn.Sequential(
            nn.Linear(macrogene_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.encoder = Encoder(encoder_net)

        # Decoder
        D_s = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        D_mu = nn.Sequential(
            nn.Linear(hidden_dim, macrogene_dim),
            nn.LayerNorm(macrogene_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        D_pi_sapiens = nn.Linear(hidden_dim, gene_dim_sapiens)
        D_pi_muris = nn.Linear(hidden_dim, gene_dim_muris)

        if dist == "ZINB":
            self.decoder = ZINBDecoder(
                D_s, D_mu, D_pi_sapiens, D_pi_muris, gene_dim_sapiens, gene_dim_muris
            )

        else:
            raise NotImplementedError(f"{dist} distribution not implemented.")

    def forward(self, x, library_size, W_s, species):
        """
        Forward pass through the autoencoder, returns the ZINB distribution over the data space to calculate the likelihood using log_prob() method.

        Parameters
        ----------
        x: torch.Tensor
            Input data of dimension (batch, gene_dim).
        library_size: torch.Tensor
            Library size per cell, shape (batch, 1) or (batch,)
        W_s: torch.Tensor
            Species-specific macrogene mapper weights. Shape (gene_dim, macrogene_dim)
        species: str
            Species of the input data, used to select the corresponding species-specific heads in the decoder, expected values are "sapiens" or "muris".

        Returns
        -------
        torch.distribution
            Zero-inflated Negative Binomial distribution use to calculate the likelihood using log_prob() method.
        """
        z = self.encoder(x)
        recon_dist = self.decoder(z, library_size, W_s, species)

        return recon_dist

    def encode(self, x):
        return self.encoder(x)

    @torch.no_grad()
    def reconstruct_mean(self, x, library_size, W_s, species):
        """
        Returns the ZINB expected value E[X] = (1-pi)*mu for each gene.

        Parameters
        ----------
        x: torch.Tensor
            Input data of dimension (batch, gene_dim).
        library_size: torch.Tensor
            Library size per cell, shape (batch, 1) or (batch,)
        W_s: torch.Tensor
            Species-specific macrogene mapper weights. Shape (gene_dim, macrogene_dim)
        species: str
            Species of the input data, used to select the corresponding species-specific heads in the decoder, expected values are "sapiens" or "muris".

        Returns
        -------
        torch.Tensor
            Shape (batch, gene_dim).
        """
        dist = self.forward(x, library_size, W_s, species)
        return dist.base_dist.mean


# SATURN FUNCTIONS TO IMPLEMENT VARIATIONAL INFERENCE
# ---------------
class NormalEncoder(nn.Module):
    def __init__(self, encoder_net):
        """
        Define a Gaussian Normal encoder to obtain the parameters of the Normal distribution.

        Parameters
        ----------
            encoder_net: torch.nn.Module
                The encoder network, takes a tensor of dimension (batch, features) and outputs a tensor of dimension (batch, 2*d_z), where d_z is the dimension of the latent space.
        """
        super().__init__()
        self.encoder_net = encoder_net

    def encode(self, x):
        """
        Encode the input data and return the Normal distribution over the latent space.

        Parameters
        ----------
        x: torch.Tensor
            Input data of dimension (batch, features).

        Returns
        -------
        torch.distribution
            Normal distribution with mean and variance obtained from the encoder output, use to calculate the KL divergence with the prior distribution.
        """
        mu, var = torch.chunk(
            self.encoder_net(x), 2, dim=-1
        )  # chunk is used for separating the encoder output (batch, 2*d_z) into two separate vectors (batch, d_z)

        std = torch.sqrt(torch.nn.functional.softplus(var) + 1e-8)

        return td.Independent(td.Normal(loc=mu, scale=std), 1)

    def det_encode(self, x):
        """
        Encode the input data deterministically and return the parameters of the Normal distribution.

        Parameters
        ----------
        x: torch.Tensor
            Input data of dimension (batch, features).

        Returns
        -------
        mu: torch.Tensor
            Mean of the Normal distribution.
        """
        mu, _ = torch.chunk(
            self.encoder_net(x), 2, dim=-1
        )  # chunk is used for separating the encoder output (batch, 2*d_z) into two separate vectors (batch, d_z)

        return mu

    def forward(self, x):
        """
        Forward pass through the encoder.

        Parameters
        ----------
        x : torch.Tensor
            Input data of dimension (batch, features).

        Returns
        -------
        torch.distribution
            Normal distribution with mean and variance obtained from the encoder output, use to calculate the KL divergence with the prior distribution.
        """
        q_zx = self.encode(x)
        z = q_zx.rsample()

        return z


class SATURNVAE(nn.Module):
    def __init__(
        self,
        gene_dim_sapiens,
        gene_dim_muris,
        macrogene_dim=2048,
        latent_dim=256,
        hidden_dim=256,
        dropout=0.2,
        dist="ZINB",
        beta=1.0,
    ):
        """
        Define the SATURN autoencoder architecture, with a shared encoder and a ZINB decoder with species-specific heads for mean and zero-inflation parameters, as well as species-specific dispersion parameters.

        Parameters
        ----------
        gene_dim_sapiens: int
            Number of genes for human species.
        gene_dim_muris: int
            Number of genes for mouse species.
        macrogene_dim: int, optional
            Number of macrogenes, by default 2048.
        latent_dim: int, optional
            Dimension of the latent space, by default 256.
        hidden_dim: int, optional
            Dimension of the hidden layer in the encoder and decoder, by default 256.
        dropout: float, optional
            Dropout rate for the encoder and decoder, by default 0.2.
        dist: str, optional
            Distribution to use in the decoder, by default "ZINB".
        """
        super().__init__()
        # Encoder
        encoder_net = nn.Sequential(
            nn.Linear(macrogene_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.encoder = NormalEncoder(encoder_net)

        # Decoder
        D_s = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        D_mu = nn.Sequential(
            nn.Linear(hidden_dim, macrogene_dim),
            nn.LayerNorm(macrogene_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        D_pi_sapiens = nn.Linear(hidden_dim, gene_dim_sapiens)
        D_pi_muris = nn.Linear(hidden_dim, gene_dim_muris)

        if dist == "ZINB":
            self.decoder = ZINBDecoder(
                D_s, D_mu, D_pi_sapiens, D_pi_muris, gene_dim_sapiens, gene_dim_muris
            )

        else:
            raise NotImplementedError(f"{dist} distribution not implemented.")

        self.register_buffer("prior_loc", torch.zeros(latent_dim))
        self.register_buffer("prior_scale", torch.ones(latent_dim))
        self.beta = beta

    def forward(self, x, library_size, W_s, species):
        """
        Forward pass through the autoencoder, returns the ZINB distribution over the data space to calculate the likelihood using log_prob() method.

        Parameters
        ----------
        x: torch.Tensor
            Input data of dimension (batch, gene_dim).
        library_size: torch.Tensor
            Library size per cell, shape (batch, 1) or (batch,)
        W_s: torch.Tensor
            Species-specific macrogene mapper weights. Shape (gene_dim, macrogene_dim)
        species: str
            Species of the input data, used to select the corresponding species-specific heads in the decoder, expected values are "sapiens" or "muris".

        Returns
        -------
        torch.distribution
            Zero-inflated Negative Binomial distribution use to calculate the likelihood using log_prob() method.
        """
        z = self.encoder(x)
        recon_dist = self.decoder(z, library_size, W_s, species)

        return recon_dist

    def encode(self, x):
        return self.encoder(x)

    def det_encode(self, x):
        return self.encoder.det_encode(x)

    def kl_div_loss(self, x):
        q_zx = self.encoder.encode(x)
        prior = td.Independent(td.Normal(self.prior_loc, self.prior_scale), 1)
        kl_div = td.kl_divergence(q_zx, prior)
        return kl_div

    @torch.no_grad()
    def reconstruct_mean(self, x, library_size, W_s, species):
        """
        Returns the ZINB expected value E[X] = (1-pi)*mu for each gene.

        Parameters
        ----------
        x: torch.Tensor
            Input data of dimension (batch, gene_dim).
        library_size: torch.Tensor
            Library size per cell, shape (batch, 1) or (batch,)
        W_s: torch.Tensor
            Species-specific macrogene mapper weights. Shape (gene_dim, macrogene_dim)
        species: str
            Species of the input data, used to select the corresponding species-specific heads in the decoder, expected values are "sapiens" or "muris".

        Returns
        -------
        torch.Tensor
            Shape (batch, gene_dim).
        """
        dist = self.forward(x, library_size, W_s, species)
        return dist.base_dist.mean


# CLUSTERING ENCODER AND PRIORS FOR ABACO-STYLE INTEGRATION
# ---------------------------------------------------------


class MoCPEncoder(nn.Module):
    """
    Mixture-of-Categorical-Posteriors encoder.

    The network outputs K Gaussian components. Each forward call samples one
    component per cell via Categorical(softmax(pis)). Gradients flow through
    the selected mu_k / std_k via reparameterization; the bio_penalty term
    provides a direct gradient signal to the component logits.
    """

    def __init__(self, encoder_net, n_comp):
        """
        Parameters
        ----------
        encoder_net : nn.Module
            Maps (batch, macrogene_dim) → (batch, n_comp * (2 * latent_dim + 1)).
        n_comp : int
            Number of Gaussian components (= number of shared cell types).
        """
        super().__init__()
        self.n_comp = n_comp
        self.encoder_net = encoder_net

    def encode(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, macrogene_dim)

        Returns
        -------
        pis : torch.Tensor, shape (batch, n_comp) — raw component logits.
        means : torch.Tensor, shape (batch, n_comp, latent_dim)
        stds : torch.Tensor, shape (batch, n_comp, latent_dim)
        """
        comps = torch.chunk(self.encoder_net(x), self.n_comp, dim=-1)
        mu_list, var_list, pi_list = [], [], []
        for comp in comps:
            pi_list.append(comp[:, -1])
            mu, var = torch.chunk(comp[:, :-1], 2, dim=-1)
            mu_list.append(mu)
            var_list.append(var)
        means = torch.stack(mu_list, dim=1)
        stds = torch.sqrt(F.softplus(torch.stack(var_list, dim=1)) + 1e-8).clamp(
            1e-5, 1e5
        )
        pis = torch.stack(pi_list, dim=1)
        return pis, means, stds

    def forward(self, x):
        """
        Samples a component from Categorical(softmax(pis)) and returns
        Independent(Normal(mu_k, std_k), 1) for the selected component.
        """
        pis, means, stds = self.encode(x)
        k = td.Categorical(probs=F.softmax(pis, dim=-1)).sample()  # (batch,)
        k_exp = k.view(-1, 1, 1).expand(-1, 1, means.size(-1))
        mu_k = means.gather(1, k_exp).squeeze(1)
        std_k = stds.gather(1, k_exp).squeeze(1)
        return td.Independent(td.Normal(mu_k, std_k), 1)

    def det_encode(self, x):
        """Deterministic encoding: softmax-weighted mean of all component means."""
        pis, means, _ = self.encode(x)
        weights = F.softmax(pis, dim=-1)  # (batch, n_comp)
        return torch.einsum("bn,bnd->bd", weights, means)


def _min_pairwise_kl(mus, stds, latent_dim):
    """
    Minimum off-diagonal KL(N_i || N_j) across all component pairs.
    Used by clustering priors to measure component separation.
    """
    var = stds**2
    n = mus.shape[0]
    var1 = var.unsqueeze(1)
    var2 = var.unsqueeze(0)
    mu1 = mus.unsqueeze(1)
    mu2 = mus.unsqueeze(0)
    kl = 0.5 * (
        (var1 / var2).sum(-1)
        + ((mu2 - mu1) ** 2 / var2).sum(-1)
        - latent_dim
        + torch.log(var2).sum(-1)
        - torch.log(var1).sum(-1)
    )  # (n, n)
    off_diag = kl[~torch.eye(n, dtype=torch.bool, device=mus.device)]
    pos = off_diag[off_diag > 0]
    return pos.min() if pos.numel() > 0 else torch.tensor(0.0, device=mus.device)


class MoCPPrior(nn.Module):
    """
    Mixture-of-Categorical-Posteriors prior.

    K components with learnable means and variances; the component for each
    cell is selected by its one-hot cell-type label k_ohe. cluster_loss()
    pushes components apart by maximising their minimum pairwise KL.
    """

    def __init__(self, latent_dim, n_comp, multiplier=1.0):
        """
        Parameters
        ----------
        latent_dim : int
        n_comp : int
            Number of components (= shared cell types).
        multiplier : float
            Scale for random initialisation of component means.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.n_comp = n_comp
        self.mu = nn.Parameter(torch.randn(n_comp, latent_dim) * multiplier)
        self.var = nn.Parameter(torch.randn(n_comp, latent_dim))

    def forward(self, k_ohe):
        """
        Parameters
        ----------
        k_ohe : torch.Tensor, shape (batch, n_comp) — one-hot cell-type labels.

        Returns
        -------
        td.Independent(td.Normal, 1)
        """
        mu_k = k_ohe @ self.mu
        std_k = k_ohe @ torch.sqrt(F.softplus(self.var) + 1e-8)
        return td.Independent(td.Normal(mu_k, std_k), 1)

    def cluster_loss(self, n_cell_types=None):
        """
        1 / min_pairwise_KL — minimised to push components apart.

        Parameters
        ----------
        n_cell_types : int or None
            When the prior is species-split (n_comp = 2 * n_cell_types), pass
            n_cell_types to exclude same-cell-type cross-species pairs from the
            minimum — those pairs are handled by species_alignment_loss and should
            not be penalised here.  Pass None (default) to include all pairs.
        """
        stds = torch.sqrt(F.softplus(self.var) + 1e-8)
        var = stds ** 2
        n = self.n_comp
        var1 = var.unsqueeze(1)
        var2 = var.unsqueeze(0)
        mu1 = self.mu.unsqueeze(1)
        mu2 = self.mu.unsqueeze(0)
        kl = 0.5 * (
            (var1 / var2).sum(-1)
            + ((mu2 - mu1) ** 2 / var2).sum(-1)
            - self.latent_dim
            + torch.log(var2).sum(-1)
            - torch.log(var1).sum(-1)
        )  # (n, n)
        mask = ~torch.eye(n, dtype=torch.bool, device=self.mu.device)
        if n_cell_types is not None:
            # Exclude human-k ↔ mouse-k pairs (they are aligned, not separated)
            for k in range(n_cell_types):
                mask[k, n_cell_types + k] = False
                mask[n_cell_types + k, k] = False
        off_diag = kl[mask]
        pos = off_diag[off_diag > 0]
        min_kl = pos.min() if pos.numel() > 0 else torch.tensor(0.0, device=self.mu.device)
        return 1.0 / (min_kl + 1e-8)

    def species_alignment_loss(self, n_cell_types):
        """
        MSE between human and mouse prior component means for the same cell type.
        Soft alignment: drives human-k and mouse-k together without forcing
        complete overlap.  Only valid when n_comp == 2 * n_cell_types.

        Parameters
        ----------
        n_cell_types : int
            Number of shared cell types; human components are rows 0..K-1,
            mouse components are rows K..2K-1.

        Returns
        -------
        torch.Tensor — scalar
        """
        return F.mse_loss(self.mu[:n_cell_types], self.mu[n_cell_types:])


class VMMPrior(nn.Module):
    """
    VampPrior Mixture Model prior for SATURN.

    Pseudo-inputs live in macrogene space; the shared MoCPEncoder parameterises
    per-cluster prior distributions by encoding those pseudo-inputs.
    The encoder reference is NOT registered as a sub-module so its parameters
    are not double-counted when calling model.parameters().
    """

    def __init__(
        self,
        latent_dim,
        macrogene_dim,
        n_comp,
        encoder,
        init_pseudo_inputs=None,
        multiplier=1.0,
    ):
        """
        Parameters
        ----------
        latent_dim : int
        macrogene_dim : int
        n_comp : int
            Number of components (= shared cell types).
        encoder : MoCPEncoder
            Reference to the model's encoder (shared weights, not a copy).
        init_pseudo_inputs : torch.Tensor or None
            (n_comp, macrogene_dim) initialisation. Random uniform if None.
        multiplier : float
            Scale for random initialisation when init_pseudo_inputs is None.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.n_comp = n_comp
        self.encoder = encoder  # plain reference — not registered as sub-module

        if init_pseudo_inputs is not None:
            self.u = nn.Parameter(init_pseudo_inputs.clone().float())
        else:
            self.u = nn.Parameter(torch.rand(n_comp, macrogene_dim) * multiplier)

        self.var = nn.Parameter(torch.randn(n_comp, latent_dim))

    def forward(self, k_ohe):
        """
        Parameters
        ----------
        k_ohe : torch.Tensor, shape (batch, n_comp) — one-hot cell-type labels.

        Returns
        -------
        td.Independent(td.Normal, 1)
        """
        u_k = k_ohe @ self.u  # (batch, macrogene_dim): select pseudo-input per cell
        _, means, _ = self.encoder.encode(u_k)  # (batch, n_comp, latent_dim)
        k_idx = k_ohe.argmax(dim=1)
        k_exp = k_idx.view(-1, 1, 1).expand(-1, 1, means.size(-1))
        mu_k = means.gather(1, k_exp).squeeze(1)  # (batch, latent_dim)
        std_k = k_ohe @ torch.sqrt(F.softplus(self.var) + 1e-8)
        return td.Independent(td.Normal(mu_k, std_k), 1)

    def cluster_loss(self):
        """1 / min_pairwise_KL using encoded pseudo-input means as component centres."""
        stds = torch.sqrt(F.softplus(self.var) + 1e-8)
        _, mus_all, _ = self.encoder.encode(self.u)  # (n_comp, n_comp, latent_dim)
        n = self.n_comp
        # Diagonal: k-th component mean from k-th pseudo-input encoding
        mus = mus_all[torch.arange(n), torch.arange(n), :]  # (n_comp, latent_dim)
        return 1.0 / (_min_pairwise_kl(mus, stds, self.latent_dim) + 1e-8)


class ABaCoSATURN(nn.Module):
    """
    SATURN VAE with a clustering prior (MoCPPrior or VMMPrior).

    Metric learning is replaced with three complementary loss terms:

    ELBO           -log p(x|z) + beta * KL(q(z|x) || p(z|k))
    bio_penalty    CE(component_logits, true_cell_type)  — routes cell type k to component k
    cluster_penalty prior.cluster_loss()                 — pushes components apart

    Parameters
    ----------
    gene_dim_sapiens : int
    gene_dim_muris : int
    n_comp : int
        Number of Gaussian components; must equal the number of shared cell types.
    macrogene_dim : int
    latent_dim : int
    hidden_dim : int
    dropout : float
    dist : str
        Decoder distribution. Only "ZINB" is implemented.
    prior_type : str
        "MoCP" for MoCPPrior, "VMM" for VMMPrior.
    beta : float
        KL weight in the ELBO.
    init_pseudo_inputs : torch.Tensor or None
        (n_comp, macrogene_dim) initialisation for VMMPrior pseudo-inputs.
        Ignored when prior_type is "MoCP".
    """

    def __init__(
        self,
        gene_dim_sapiens,
        gene_dim_muris,
        n_comp,
        macrogene_dim=2048,
        latent_dim=256,
        hidden_dim=256,
        dropout=0.2,
        dist="ZINB",
        prior_type="MoCP",
        beta=1.0,
        init_pseudo_inputs=None,
    ):
        super().__init__()
        self.n_comp = n_comp
        self.beta = beta

        # Encoder: n_comp * (2 * latent_dim + 1) outputs — mu, var, pi per component
        encoder_net = nn.Sequential(
            nn.Linear(macrogene_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_comp * (2 * latent_dim + 1)),
        )
        self.encoder = MoCPEncoder(encoder_net, n_comp)

        # Decoder (same ZINBDecoder as SATURNVAE)
        D_s = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        D_mu = nn.Sequential(
            nn.Linear(hidden_dim, macrogene_dim),
            nn.LayerNorm(macrogene_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        D_pi_sapiens = nn.Linear(hidden_dim, gene_dim_sapiens)
        D_pi_muris = nn.Linear(hidden_dim, gene_dim_muris)

        if dist == "ZINB":
            self.decoder = ZINBDecoder(
                D_s, D_mu, D_pi_sapiens, D_pi_muris, gene_dim_sapiens, gene_dim_muris
            )
        else:
            raise NotImplementedError(f"{dist} distribution not implemented.")

        # Prior
        if prior_type == "MoCP":
            self.prior = MoCPPrior(latent_dim, n_comp)
        elif prior_type == "VMM":
            self.prior = VMMPrior(
                latent_dim, macrogene_dim, n_comp, self.encoder, init_pseudo_inputs
            )
        else:
            raise ValueError(
                f"Unknown prior_type '{prior_type}'. Choose 'MoCP' or 'VMM'."
            )

    def forward(self, x, library_size, W_s, species):
        """
        Encode → sample → decode. Returns the reconstruction distribution.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, macrogene_dim)
        library_size : torch.Tensor, shape (batch,) or (batch, 1)
        W_s : torch.Tensor, shape (gene_dim, macrogene_dim)
        species : str, "sapiens" or "muris"

        Returns
        -------
        td.Independent(ZINB, 1)
        """
        q_zx = self.encoder(x)
        z = q_zx.rsample()
        return self.decoder(z, library_size, W_s, species)

    def kl_div_loss(self, x, k_ohe):
        """
        KL(q(z|x) || p(z|k)). Analytic since both distributions are Gaussian.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, macrogene_dim)
        k_ohe : torch.Tensor, shape (batch, n_comp) — one-hot cell-type labels.

        Returns
        -------
        torch.Tensor, shape (batch,)
        """
        q_zx = self.encoder(x)
        p_z = self.prior(k_ohe)
        return td.kl_divergence(q_zx, p_z)

    def bio_penalty(self, x, k_ohe):
        """
        Cross-entropy between predicted component logits and true cell-type label.
        Encourages component k to fire exclusively for cells of type k.

        Parameters
        ----------
        x : torch.Tensor, shape (batch, macrogene_dim)
        k_ohe : torch.Tensor, shape (batch, n_comp) — one-hot cell-type labels.

        Returns
        -------
        torch.Tensor, scalar
        """
        pis, _, _ = self.encoder.encode(x)
        return F.cross_entropy(pis, k_ohe.argmax(dim=1))

    def cluster_penalty(self):
        """Clustering separation loss from the prior. Scalar."""
        return self.prior.cluster_loss()

    def encode(self, x):
        """Stochastic encode: samples one Gaussian component per cell."""
        return self.encoder(x)

    def det_encode(self, x):
        """Deterministic encode: softmax-weighted mean of all component means."""
        return self.encoder.det_encode(x)

    @torch.no_grad()
    def reconstruct_mean(self, x, library_size, W_s, species):
        """ZINB expected value E[X] = (1-pi)*mu per gene."""
        dist = self.forward(x, library_size, W_s, species)
        return dist.base_dist.mean
