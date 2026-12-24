"""GP layers.

ESGPLayer  - Efficient Sampling-based GP layer of the paper (decoupled weight-space prior +
             function-space update, learnable kernel via Deep Kernel Learning).
DGPLayer   - Dense GP layer of DGPNet (Johnander et al., ECCV 2022), kept as baseline.

Notation follows the paper (Sec. 4):
    X_s, y_s : support image features / mask encodings, (B, S, D) / (B, S, C)
    X_m, y_m : inducing points sampled from the support set by nearest-neighbour downsampling
    X_q      : query image features, (B, Q, D)
    Phi(x)   : Random Fourier Features, sqrt(2/l) * sin(theta^T x + tau)     (Eq. 9)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fss.models.kernels import RBF, Laplace, LinearKernel
from fss.models.modules import psd_safe_cholesky, tri_solve, get_covar_neighbours


def _split_levels(x, E=1):
    """(B, N, D, H, W) -> (B*E, N, D//E, H, W). E=1 in all experiments."""
    B, N, D, H, W = x.shape
    return x.reshape(B, N, E, D // E, H, W).permute(0, 2, 1, 3, 4, 5).reshape(B * E, N, D // E, H, W)


def _nn_downsample(enc_images, enc_segmentations, stride):
    """Selects the inducing set X_m subset of X_s by nearest-neighbour downsampling with the given stride
    and flattens it to (B, N*Hs*Ws, D) / (B, N*Hs*Ws, C)."""
    B, N, C, H, W = enc_segmentations.size()
    D = enc_images.size(2)
    Hs, Ws = int(H // stride), int(W // stride)
    seg = F.interpolate(enc_segmentations.reshape(B * N, C, H, W), size=(Hs, Ws), mode="nearest")
    img = F.interpolate(enc_images.reshape(B * N, D, H, W), size=(Hs, Ws), mode="nearest")
    x = img.reshape(B, N, D, Hs, Ws).permute(0, 1, 3, 4, 2).reshape(B, N * Hs * Ws, D)
    y = seg.reshape(B, N, C, Hs, Ws).permute(0, 1, 3, 4, 2).reshape(B, N * Hs * Ws, C)
    return x, y


def _format_output(f_q, v_q, B, M, H, W, covariance_output_mode, covar_size):
    """Concatenates the posterior mean with the local posterior covariance and reshapes to (B, M, C', H, W)."""
    BEM, Q, C = f_q.shape
    E = BEM // (B * M)
    if covariance_output_mode == 'concatenate variance':
        v_q = get_covar_neighbours(v_q.reshape(BEM, H, W, H, W), covar_size)
        out = torch.cat([f_q, v_q.view(BEM, Q, covar_size ** 2)], dim=2)
        C = C + covar_size ** 2
    else:
        out = f_q
    return out.reshape(B, E, M, H, W, C).permute(0, 2, 1, 5, 3, 4).reshape(B, M, E * C, H, W)


class ESGPLayer(nn.Module):
    """Efficient Sampling-based GP layer (Algorithm 1 of the paper).

    Posterior sample / mean for the query (Eq. 11, Matheron's rule):
        y_q = Phi(X_q) w  +  K_qm (K_mm + sigma^2 I)^-1 (y_m - Phi(X_m) w)
              \\_weight_/     \\______________ function-space update ______________/

    Args:
        feature_dim:  dimension D of the image features.
        output_dim:   dimension C of the mask encodings.
        num_bases:    number of RFF bases l (l = 128 in the paper, Fig. 6).
        stride:       stride of the nearest-neighbour downsampling that selects the inducing points.
        kernel:       'rbf' (default), 'laplace' or 'linear' (Table 9).
        learn_weight_space:   learn theta, tau, w (DKL-W in Table 6).
        learn_function_space: learn the kernel parameters and noise (DKL-F in Table 6).
        dkl_weight:   beta in Eq. (15). Set to 0 to disable L_DKL.
        use_weight_space / use_function_space: ablation of Table 7.
        covariance_output_mode: 'concatenate variance' feeds the local posterior covariance to the decoder.
        covar_size:   size of the local covariance neighbourhood.
    """

    def __init__(self, feature_dim=512, output_dim=64, num_bases=128, stride=2, kernel='rbf',
                 learn_weight_space=True, learn_function_space=True, dkl_weight=1e-3,
                 use_weight_space=True, use_function_space=True,
                 covariance_output_mode='concatenate variance', covar_size=5,
                 init_length=None, init_scale=1., init_noise=1e-2,
                 init_omega_std=0.25, init_omega_sample_std=0.005, omega_sample_std_range=(0.01, 0.05)):
        super().__init__()
        assert covariance_output_mode in ['none', 'concatenate variance']
        assert use_weight_space or use_function_space
        if covariance_output_mode == 'concatenate variance':
            assert covar_size > 0, 'Covar neighbourhood size must be larger than 0 if using concatenate variance'
        if init_length is None:
            init_length = 1 / (feature_dim ** .25)

        self.num_bases = num_bases
        self.stride = stride
        self.dkl_weight = dkl_weight
        self.use_weight_space = use_weight_space
        self.use_function_space = use_function_space
        self.covariance_output_mode = covariance_output_mode
        self.covar_size = covar_size
        self.omega_sample_std_range = omega_sample_std_range

        # Function space: kernel parameters rho (length, scale) and noise sigma^2.
        self.length = nn.Parameter(torch.tensor(float(init_length)), requires_grad=learn_function_space)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)), requires_grad=learn_function_space)
        self.eps2 = nn.Parameter(torch.tensor(float(init_noise)), requires_grad=learn_function_space)
        if kernel == 'rbf':
            self.kernel = RBF(length=self.length, scale=self.scale)
        elif kernel == 'laplace':
            self.kernel = Laplace(length=self.length, scale=self.scale)
        elif kernel == 'linear':
            self.kernel = LinearKernel(scale=self.scale)
        else:
            raise ValueError(f"Unknown kernel {kernel}")

        # Weight space: RFF projection (theta, tau = bias) and Bayesian linear weights w ~ N(omega, s^2 I).
        self.theta = nn.Linear(feature_dim, num_bases)
        self.omega = nn.Parameter(init_omega_std * torch.randn(num_bases, output_dim))
        self.omega_var = nn.Parameter(torch.tensor(float(init_omega_sample_std)))
        for p in [*self.theta.parameters(), self.omega, self.omega_var]:
            p.requires_grad_(learn_weight_space)

    def features(self, x):
        """Random Fourier Features Phi(x) = sqrt(2/l) sin(theta^T x + tau), (B, N, D) -> (B, N, l)."""
        return math.sqrt(2 / self.num_bases) * torch.sin(self.theta(x))

    def sample_weights(self, C, device):
        """Draws w during training; uses its mean at test time."""
        if self.training:
            lo, hi = self.omega_sample_std_range
            return self.omega + self.omega_var.clamp(min=lo, max=hi) * torch.randn(self.num_bases, C, device=device)
        return self.omega

    def learn(self, enc_images, enc_segmentations):
        """Conditions the layer on the support set (Algorithm 1, lines 1-6)."""
        enc_images, enc_segmentations = _split_levels(enc_images), _split_levels(enc_segmentations)
        x_m, y_m = _nn_downsample(enc_images, enc_segmentations, self.stride)
        B, S, _ = x_m.size()
        C = y_m.size(-1)

        K_mm = self.kernel(x_m, x_m) + self.eps2 * torch.eye(S, device=x_m.device)[None]
        L = psd_safe_cholesky(K_mm)

        omega = self.sample_weights(C, x_m.device)
        residual = y_m
        if self.use_weight_space:
            residual = y_m - torch.einsum('bnl,lc->bnc', self.features(x_m), omega)
        # alpha = (K_mm + sigma^2 I)^-1 (y_m - Phi(X_m) w)
        alpha = tri_solve(L.transpose(1, 2), tri_solve(L, residual), lower=False)

        dkl_loss = torch.zeros(1, device=x_m.device)
        if self.training and self.dkl_weight > 0:
            dkl_loss = -self.log_marginal_likelihood(y_m, L)
        return L, alpha, x_m, omega, dkl_loss

    @staticmethod
    def log_marginal_likelihood(y, L):
        """log p(y_m | X_m) / n up to a constant, given the Cholesky factor L of K_mm + sigma^2 I (Eq. 14)."""
        n = L.shape[1]
        logdet = torch.sum(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)), 1)
        beta = tri_solve(L.transpose(1, 2), tri_solve(L, y), lower=False)
        quad = torch.sum(y.transpose(1, 2) @ beta, dim=(1, 2))
        return -logdet / n - 0.5 / n * quad

    def forward(self, encoded_images, online_model):
        """Predicts the query mask encodings (Algorithm 1, line 7) and the posterior covariance (Eq. 12)."""
        B, M, D, H, W = encoded_images.size()
        x_q = _split_levels(encoded_images).permute(0, 1, 3, 4, 2).reshape(-1, H * W, D)
        L, alpha, x_m, omega, dkl_loss = online_model

        K_qm = self.kernel(x_q, x_m)
        f_q = 0
        if self.use_function_space:
            f_q = f_q + K_qm @ alpha                                               # y_func
        if self.use_weight_space:
            f_q = f_q + torch.einsum('bnl,lc->bnc', self.features(x_q), omega)     # y_weight

        v_q = None
        if self.covariance_output_mode == 'concatenate variance':
            v = tri_solve(L, K_qm.transpose(1, 2))
            v_q = self.kernel(x_q, x_q) - torch.einsum('bsq,bsk->bqk', v, v)
        out = _format_output(f_q, v_q, B, M, H, W, self.covariance_output_mode, self.covar_size)
        return out, self.dkl_weight * dkl_loss

    def __str__(self):
        return f"ESGP({self.kernel}, l={self.num_bases})"


class DGPLayer(nn.Module):
    """Exact dense GP layer of DGPNet with fixed kernel parameters (baseline)."""

    def __init__(self, kernel=None, stride=2, sigma_noise=1e-2,
                 covariance_output_mode='concatenate variance', covar_size=5, feature_dim=512):
        super().__init__()
        assert covariance_output_mode in ['none', 'concatenate variance']
        self.kernel = kernel if kernel is not None else RBF(length=1 / (feature_dim ** .25))
        self.sigma_noise = sigma_noise
        self.stride = stride
        self.covariance_output_mode = covariance_output_mode
        self.covar_size = covar_size

    def learn(self, enc_images, enc_segmentations):
        enc_images, enc_segmentations = _split_levels(enc_images), _split_levels(enc_segmentations)
        x_s, y_s = _nn_downsample(enc_images, enc_segmentations, self.stride)
        S = x_s.size(1)
        K_ss = self.kernel(x_s, x_s) + self.sigma_noise * torch.eye(S, device=x_s.device)[None]
        L = psd_safe_cholesky(K_ss)
        alpha = tri_solve(L.transpose(1, 2), tri_solve(L, y_s), lower=False)
        return L, alpha, x_s

    def forward(self, encoded_images, online_model):
        B, M, D, H, W = encoded_images.size()
        x_q = _split_levels(encoded_images).permute(0, 1, 3, 4, 2).reshape(-1, H * W, D)
        L, alpha, x_s = online_model
        K_qs = self.kernel(x_q, x_s)
        f_q = K_qs @ alpha
        v_q = None
        if self.covariance_output_mode == 'concatenate variance':
            v = tri_solve(L, K_qs.transpose(1, 2))
            v_q = self.kernel(x_q, x_q) - torch.einsum('bsq,bsk->bqk', v, v)
        out = _format_output(f_q, v_q, B, M, H, W, self.covariance_output_mode, self.covar_size)
        return out, torch.zeros(1, device=out.device)

    def __str__(self):
        return f"DGP({self.kernel})"
