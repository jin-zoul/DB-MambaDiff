# Purpose: Run the DB-MambaDiff hyperspectral generation workflow.
import math
import random
import os
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

                                                                               
           
                                                                               

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
                                                                           
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def shuffle_xy(X: torch.Tensor, y: torch.Tensor, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synchronously shuffle X and y with a fixed seed.

    This is critical when downstream training uses DataLoader(shuffle=False),
    to avoid class-block ordering that can cause 1/K collapse.
    """
    if X is None or y is None:
        return X, y
    n = y.shape[0]
    if n <= 1:
        return X, y
    g = torch.Generator(device='cpu')
    g.manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    return X[perm], y[perm]

def sinusoidal_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings.

    Args:
        t: (B,) integer or float timesteps.
        dim: embedding dimension.
        max_period: controls minimum frequency of the embeddings.

    Returns:
        (B, dim) embeddings on the same device as t.
    """
    if t.dim() != 1:
        t = t.view(-1)
                                         
    t_float = t.float()
    half = dim // 2
    device = t.device
                                      
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)
    )
    args = t_float[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((emb.size(0), 1), device=device, dtype=emb.dtype)], dim=-1)
    return emb

def _best_gn_groups(num_channels: int, max_groups: int = 8) -> int:
    """Pick the largest GroupNorm group count <= max_groups that divides num_channels."""
    max_groups = min(max_groups, num_channels)
    for g in range(max_groups, 0, -1):
        if num_channels % g == 0:
            return g
    return 1

def make_group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    return nn.GroupNorm(_best_gn_groups(num_channels, max_groups), num_channels)

def safe_torch_load(path: str, map_location=None):
    """torch.load wrapper compatible across torch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
                                                  
        return torch.load(path, map_location=map_location)

from torch.utils.data import DataLoader, TensorDataset

                                                  
                                                                                 

from vmamba_model import MambaBlock
from pathlib import Path



PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "data").exists() and (parent / "result").exists())
                                                                               
                              
                                                                               

class CosineBetaSchedule:
    def __init__(self, T: int = 150, s: float = 0.008):
        self.T = T
        self.s = s
        self.betas, self.alphas, self.alpha_bars = self._build()

    def _build(self):
        T, s = self.T, self.s
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bars = f / f[0]
        betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
        betas = betas.clamp(1e-6, 0.999)
        alphas = 1.0 - betas
        return betas.float(), alphas.float(), alpha_bars[1:].float()

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        return self


                                                                               
              
                                                                               

class TVLoss(nn.Module):
    """
    Total Variation across spatial (H,W) and spectral (C) dimensions.
    Encourages smoothness without oversmoothing class boundaries.
    """
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
                         
        diff_h = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
        diff_w = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        loss_spatial = diff_h + diff_w
                                       
        loss_spectral = (x[:, 1:, :, :] - x[:, :-1, :, :]).abs().mean()
        return self.weight * (loss_spatial + loss_spectral)


                                                                               
                                                   
                                                                               

class SmallClassifier(nn.Module):
    def __init__(self, in_channels: int, num_classes: int = 16, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            make_group_norm(width, 8),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            make_group_norm(width, 8),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            make_group_norm(width, 8),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        z = self.net(x)
        z = self.pool(z).squeeze(-1).squeeze(-1)
        logits = self.fc(z)
        return logits


                                                                               
                                   
                                                                               

def mask_spectral(x: torch.Tensor, drop_ratio: float) -> torch.Tensor:
    """
    Spectral masking: drop bands (channels) with probability drop_ratio.
    x: (B, C, H, W)
    """
    if drop_ratio <= 0.0:
        return x
    B, C, H, W = x.shape
    keep = (torch.rand(B, C, 1, 1, device=x.device) > drop_ratio).float()
    return x * keep


def mask_spatial(x: torch.Tensor, drop_ratio: float) -> torch.Tensor:
    """
    Spatial masking: drop pixels with probability drop_ratio (shared across channels).
    x: (B, C, H, W)
    """
    if drop_ratio <= 0.0:
        return x
    B, C, H, W = x.shape
    keep = (torch.rand(B, 1, H, W, device=x.device) > drop_ratio).float()
    return x * keep


def make_bias_views(
    x: torch.Tensor,
    spec_strong: float = 0.60,
    spec_weak: float = 0.15,
    spat_strong: float = 0.50,
    spat_weak: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    x^A = MaskSpatial_weak(MaskSpectral_strong(x))
    x^B = MaskSpectral_weak(MaskSpatial_strong(x))
    """
    xA = mask_spatial(mask_spectral(x, spec_strong), spat_weak)
    xB = mask_spectral(mask_spatial(x, spat_strong), spec_weak)
    return xA, xB


                                                                               
                                                   
                                                                               

class CrossBranchInfoNCE(nn.Module):
    """
    Symmetric cross-branch InfoNCE:
      positives: same-sample (z_s[i], z_p[i])
      negatives: other samples in batch
    Also supports optional sample weights (e.g., class-balanced weights).
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def _sym_ce(self, a: torch.Tensor, b: torch.Tensor, sample_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        a, b: (B, D)
        """
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        logits = (a @ b.t()) / self.temperature          
        labels = torch.arange(a.size(0), device=a.device)
        loss1 = F.cross_entropy(logits, labels, reduction='none')
        loss2 = F.cross_entropy(logits.t(), labels, reduction='none')
        loss = 0.5 * (loss1 + loss2)        
        if sample_weights is not None:
            w = sample_weights.detach()
            w = w / (w.mean() + 1e-12)
            loss = (loss * w).mean()
        else:
            loss = loss.mean()
        return loss

    def forward(
        self,
        zsA: torch.Tensor, zpA: torch.Tensor,
        zsB: torch.Tensor, zpB: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
                               
        l_A = self._sym_ce(zsA, zpA, sample_weights=sample_weights)
        l_B = self._sym_ce(zsB, zpB, sample_weights=sample_weights)
                              
        l_AB = self._sym_ce(zsA, zpB, sample_weights=sample_weights)
        l_BA = self._sym_ce(zsB, zpA, sample_weights=sample_weights)
        return 0.25 * (l_A + l_B + l_AB + l_BA)


                                                                               
                              
                                                                               

class FiLMedConvBlock(nn.Module):
    """
    Residual FiLM(AdaGN) Conv block.

    Structure:
        Conv -> GroupNorm -> FiLM(scale+shift from cond) -> SiLU -> (optional Dropout) -> Residual add

    FiLM:
        (gamma, beta) = f(cond)
        h = (1 + gamma) * GN(Conv(x)) + beta
    """
    def __init__(
        self,
        channels: int,
        cond_dim: int,
        groups: int = 8,
        kernel_size: int = 3,
        padding: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size, padding=padding)
        self.gn = make_group_norm(channels, groups)
        self.cond_to_film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * channels),
        )
        self.act = nn.SiLU()
        self.drop = nn.Dropout2d(p=dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
                                              
        residual = x
        h = self.conv(x)
        h = self.gn(h)
        gamma, beta = self.cond_to_film(cond).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        h = (1.0 + gamma) * h + beta
        h = self.act(h)
        h = self.drop(h)
        return residual + h


                                                                               
                                                             
                                                                               



class CondScaleShift2D(nn.Module):
    """Lightweight conditional modulation (AdaGN + residual) for 2D feature maps.

    This injects conditioning information (time+class) throughout the network without adding
    extra convolutions.

    Forward:
      x:    (B, C, H, W)
      cond: (B, cond_dim)
      returns: (B, C, H, W)

    Design for stability:
      - last Linear is zero-initialized, so the block starts as (almost) identity.
    """

    def __init__(self, channels: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.gn = make_group_norm(channels, groups)
        self.cond_to_film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * channels),
        )
                                                               
        nn.init.zeros_(self.cond_to_film[-1].weight)
        nn.init.zeros_(self.cond_to_film[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.gn(x)
        gamma, beta = self.cond_to_film(cond).chunk(2, dim=-1)
        h = (1.0 + gamma[..., None, None]) * h + beta[..., None, None]
        h = F.silu(h)
        return x + h

class ConditionalGate2D(nn.Module):
    """Conditional gate generator for 2D feature maps.

    Produces a gate map with the *output* channel size. The gate is conditioned on
    (time embedding + class embedding) via FiLM-style (gamma, beta) modulation.

    Forward:
      x:    (B, in_channels,  H, W)
      cond: (B, cond_dim)
      -> gate: (B, out_channels, H, W) in [-1, 1] (tanh) or other ranges
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        groups: int = 8,
        gate_act: str = "tanh",                                           
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.cond_dim = cond_dim
        self.gate_act = gate_act

        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.norm = make_group_norm(out_channels, groups)

                                                                  
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * out_channels),
        )

                                                            
        self.out = nn.Conv2d(out_channels, out_channels, kernel_size=1)

                                                    
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.norm(h)

        gamma, beta = self.cond_mlp(cond).chunk(2, dim=-1)
        h = (1.0 + gamma[..., None, None]) * h + beta[..., None, None]
        h = F.silu(h)
        h = self.out(h)

        if self.gate_act == "tanh":
            return torch.tanh(h)           
        if self.gate_act == "sigmoid_centered":
            return 2.0 * torch.sigmoid(h) - 1.0           
                          
        return torch.sigmoid(h)




class BranchFusionGate2D(nn.Module):
    """
    Adaptive branch-weight gate for fusing spatial (hs) and spectral (hp) features.

    Produces a weight map w in [0, 1] with shape (B, 1, H, W):
        hs_weighted = hs * w
        hp_weighted = hp * (1 - w)

    The gate is conditioned on (t, y) via FiLM so it can adapt across diffusion steps and classes.
    """
    def __init__(
        self,
        spatial_channels: int,
        spectral_channels: int,
        cond_dim: int,
        hidden: int = 64,
        groups: int = 8,
    ):
        super().__init__()
        in_ch = spatial_channels + spectral_channels
        self.proj = nn.Conv2d(in_ch, hidden, kernel_size=1)
        self.gn = make_group_norm(hidden, groups)
        self.cond_to_film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * hidden),
        )
        self.act = nn.SiLU()
        self.out = nn.Conv2d(hidden, 1, kernel_size=1)

                                                                                                   
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hs: torch.Tensor, hp: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
                                                                   
        x = torch.cat([hs, hp], dim=1)
        h = self.proj(x)
        h = self.gn(h)
        gamma, beta = self.cond_to_film(cond).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        h = (1.0 + gamma) * h + beta
        h = self.act(h)
        w = torch.sigmoid(self.out(h))
        return w



class VMambaDenoiser(nn.Module):
    def __init__(
        self,
        in_channels: int = 30,
        base_channels: int = 64,
        spec_dim: int = 32,
        time_dim: int = 64,
        class_dim: int = 64,
        num_classes: int = 16,
        embed_dim: int = 64,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.time_dim = time_dim
        self.class_dim = class_dim
        self.cond_dim = time_dim + class_dim
        self.embed_dim = embed_dim

                            
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
                         
        self.class_emb = nn.Embedding(num_classes, class_dim)

                                       
        self.in_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

                                                                               
                                                                        
                                                                               
        self.spec_in = nn.Linear(1, spec_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, spec_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.spectral_mamba = nn.Sequential(
            MambaBlock(d_model=spec_dim, scan_mode='1d', d_conv=3, d_state=16, expand=2, dropout=0.0, pre_norm=True),
            MambaBlock(d_model=spec_dim, scan_mode='1d', d_conv=3, d_state=16, expand=2, dropout=0.0, pre_norm=True),
            MambaBlock(d_model=spec_dim, scan_mode='1d', d_conv=3, d_state=16, expand=2, dropout=0.0, pre_norm=True),
        )
        self.spec_out = nn.Conv2d(spec_dim, spec_dim, 1)

                                                                   
        self.spec_cond_mod = CondScaleShift2D(spec_dim, self.cond_dim, groups=8)

                                                                                            
                                                                       
                                                                                   
                                                                                                        
                                                                                                      
        self.interaction_alpha_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, 2),
        )
        nn.init.zeros_(self.interaction_alpha_mlp[-1].weight)
        nn.init.zeros_(self.interaction_alpha_mlp[-1].bias)
        self.spec_to_spatial_gate = ConditionalGate2D(
            in_channels=spec_dim,
            out_channels=base_channels,
            cond_dim=self.cond_dim,
            groups=8,
            gate_act="tanh",
        )
        self.spatial_to_spec_gate = ConditionalGate2D(
            in_channels=base_channels,
            out_channels=spec_dim,
            cond_dim=self.cond_dim,
            groups=8,
            gate_act="tanh",
        )

                                                                               
                                                                           
                                                                               
        self.spatial_enc = MambaBlock(
            d_model=base_channels, scan_mode='2d', d_conv=3, d_state=16, expand=2, dropout=0.0, pre_norm=True
        )

                                                                                         
        self.spatial_cond_enc = CondScaleShift2D(base_channels, self.cond_dim, groups=8)
        self.spatial_cond_mid = CondScaleShift2D(base_channels, self.cond_dim, groups=8)
        self.spatial_cond_dec = CondScaleShift2D(base_channels, self.cond_dim, groups=8)
        self.down = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, stride=2, padding=1),
            make_group_norm(base_channels, 8),
            nn.SiLU(),
        )
        self.spatial_mid = MambaBlock(
            d_model=base_channels, scan_mode='2d', d_conv=3, d_state=16, expand=2, dropout=0.0, pre_norm=True
        )
        self.up = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            make_group_norm(base_channels, 8),
            nn.SiLU(),
        )
        self.spatial_dec = MambaBlock(
            d_model=base_channels, scan_mode='2d', d_conv=3, d_state=16, expand=2, dropout=0.0, pre_norm=True
        )
        self.spatial_out = nn.Conv2d(base_channels, base_channels, 3, padding=1)

                                                                               
                                                                                
                                                                               
        self.fuse_in = nn.Conv2d(base_channels + spec_dim, 128, 3, padding=1)
        self.fusion_gate = BranchFusionGate2D(
            spatial_channels=base_channels,
            spectral_channels=spec_dim,
            cond_dim=self.cond_dim,
            hidden=64,
            groups=8,
        )
        self.fuse_block1 = FiLMedConvBlock(channels=128, cond_dim=self.cond_dim, groups=8, dropout=0.0)
        self.fuse_block2 = FiLMedConvBlock(channels=128, cond_dim=self.cond_dim, groups=8, dropout=0.0)
        self.out_conv = nn.Conv2d(128, in_channels, 3, padding=1)

                                                     
        self.g_s = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels, 128),
            nn.SiLU(),
            nn.Linear(128, embed_dim),
        )
        self.g_p = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(spec_dim, 128),
            nn.SiLU(),
            nn.Linear(128, embed_dim),
        )

    def _cond(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Build conditioning vector cond = [time_embed(t), class_embed(y)] in (B, cond_dim)
        """
        t_emb = sinusoidal_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)                 
        c_emb = self.class_emb(y)                     
        cond = torch.cat([t_emb, c_emb], dim=-1)
        return cond

    def _spectral_branch(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Returns spectral feature map hp: (B, spec_dim, H, W)
        Using CLS token aggregation for each pixel sequence.
        """
        B, C, H, W = x.shape
                                       
        seq = x.permute(0, 2, 3, 1).contiguous().view(B * H * W, C, 1)
        seq = self.spec_in(seq)                      
        cls = self.cls_token.expand(B * H * W, -1, -1)                      
        seq = torch.cat([cls, seq], dim=1)                        
        seq = self.spectral_mamba(seq)                        
        cls_out = seq[:, 0]                   
        hp = cls_out.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        hp = self.spec_out(hp)
        if cond is not None:
            hp = self.spec_cond_mod(hp, cond)
        return hp

    def _spatial_branch(self, x: torch.Tensor, hp_for_gate: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns spatial feature map hs: (B, base_channels, H, W)
        with bidirectional conditional interaction (spectral<->spatial gating) and lightweight U-Net.
        """
        B, _, H, W = x.shape
        h0 = self.in_conv(x)                                        
        h1 = self.spatial_enc(h0)                                           
        h1 = self.spatial_cond_enc(h1, cond)
        alphas = torch.sigmoid(self.interaction_alpha_mlp(cond))                   
        alpha_s2p = alphas[:, 0].view(B, 1, 1, 1)
        alpha_p2s = alphas[:, 1].view(B, 1, 1, 1)
                                                       
                                     
        gate_s2p = self.spatial_to_spec_gate(h1, cond)                       
        hp = hp_for_gate * (1.0 + alpha_s2p * gate_s2p)
        hp = self.spec_cond_mod(hp, cond)

                                                      
        gate_p2s = self.spec_to_spatial_gate(hp, cond)                   
        h1 = h1 * (1.0 + alpha_p2s * gate_p2s)
        h1 = self.spatial_cond_enc(h1, cond)

        h_down = self.down(h1)                                                   
        h_mid = self.spatial_mid(h_down)                       
        h_mid = self.spatial_cond_mid(h_mid, cond)

                                 
        h_up = F.interpolate(h_mid, size=(H, W), mode='nearest')
        h_up = self.up(h_up)

                          
        h_dec_in = h_up + h1
        h2 = self.spatial_dec(h_dec_in)
        h2 = self.spatial_cond_dec(h2, cond)
        hs = self.spatial_out(h2)
        return hs, hp

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        return_branch_features: bool = False,
    ):
        """
        x: (B, C, H, W)
        t: (B,) long
        y: (B,) long

        If return_branch_features:
          returns (eps_pred, hs, hp, zs, zp, w)
        else:
          returns eps_pred
        """
        cond = self._cond(t, y)                     

                                     
        hp = self._spectral_branch(x, cond=cond)                                   
        hs, hp = self._spatial_branch(x, hp_for_gate=hp, cond=cond)                                              

                                                                                     
        w = self.fusion_gate(hs, hp, cond)                
        hs_w = hs * w
        hp_w = hp * (1.0 - w)
        h = torch.cat([hs_w, hp_w], dim=1)
        h = self.fuse_in(h)
        h = self.fuse_block1(h, cond)
        h = self.fuse_block2(h, cond)
        eps_pred = self.out_conv(h)

        if return_branch_features:
            zs = self.g_s(hs)                  
            zp = self.g_p(hp)                  
            return eps_pred, hs, hp, zs, zp, w
        return eps_pred


                                                                               
                             
                                                                               

class Diffusion:
    def __init__(self, T: int = 150, s: float = 0.008, device: Optional[torch.device] = None):
        self.schedule = CosineBetaSchedule(T=T, s=s)
        self.device = device or torch.device('cpu')
        self.to(self.device)

    def to(self, device: torch.device):
        self.device = device
        self.schedule.to(device)
        self.sqrt_alphas = torch.sqrt(self.schedule.alphas).to(device)
        self.sqrt_one_minus_alphas = torch.sqrt(1.0 - self.schedule.alphas).to(device)
        self.sqrt_alpha_bars = torch.sqrt(self.schedule.alpha_bars).to(device)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.schedule.alpha_bars).to(device)
        return self

    @property
    def T(self):
        return self.schedule.T

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_omb = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        return sqrt_ab * x0 + sqrt_omb * noise

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        sqrt_ab = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        sqrt_omb = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        x0 = (x_t - sqrt_omb * eps) / (sqrt_ab + 1e-12)
        return x0.clamp(0.0, 1.0)

    @torch.no_grad()
    def p_sample(self, model: VMambaDenoiser, x_t: torch.Tensor, t_index: int, y: torch.Tensor, eta: float = 0.0) -> torch.Tensor:
        """
        Reverse diffusion step using standard DDPM posterior.
        """
        B = x_t.shape[0]
        t = torch.full((B,), t_index, device=x_t.device, dtype=torch.long)
        eps_theta = model(x_t, t, y)

        beta_t = self.schedule.betas[t_index]
        alpha_t = self.schedule.alphas[t_index]
        alpha_bar_t = self.schedule.alpha_bars[t_index]

                    
        x0_pred = self.predict_x0_from_eps(x_t, t, eps_theta)

                                            
        if t_index > 0:
            alpha_bar_prev = self.schedule.alpha_bars[t_index - 1]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=x_t.device)

                                                             
        coef1 = torch.sqrt(alpha_bar_prev) * beta_t / (1.0 - alpha_bar_t)
        coef2 = torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        mean = coef1 * x0_pred + coef2 * x_t

        if t_index > 0:
            noise = torch.randn_like(x_t)
            var = beta_t if eta == 0.0 else eta * beta_t
            x_prev = mean + torch.sqrt(var) * noise
        else:
            x_prev = mean

        return x_prev.clamp(0.0, 1.0)

    @torch.no_grad()
    def sample(self, model: VMambaDenoiser, y: torch.Tensor, shape: Tuple[int, int, int, int], eta: float = 0.0) -> torch.Tensor:
        B, C, H, W = shape
        x = torch.randn((B, C, H, W), device=self.device)
        for t in reversed(range(self.T)):
            x = self.p_sample(model, x, t, y, eta=eta)
        return x.clamp(0.0, 1.0)


                                                                               
                
                                                                               

class EarlyStopping:
    """
    早停机制：当损失在指定轮数内没有改善时停止训练。
    """
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_state = None

    def __call__(self, loss: float, model: nn.Module) -> bool:
        if self.best_loss is None:
            self.best_loss = loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False

        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.verbose:
                print(f"    EarlyStopping: {self.counter}/{self.patience} (best loss: {self.best_loss:.4f})")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("    Early stopping triggered! Restoring best model.")
                return True
            return False

    def restore_best_model(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


                                                                               
               
                                                                               

def compute_class_weights(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(y, minlength=num_classes).float()
                                                                                
    nonzero = counts[counts > 0]
    base = nonzero.median() if nonzero.numel() > 0 else torch.tensor(1.0, device=counts.device)
    weights = base / (counts + 1e-6)
    weights = weights / (weights.mean() + 1e-12)
    return weights



def train_model(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    num_classes: int = 16,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 2e-4,
    T: int = 150,
    device: Optional[torch.device] = None,
    loss_weights: Tuple[float, float, float, float] = (1.0, 0.5, 0.2, 0.05),
    early_stopping: bool = True,
    patience: int = 10,
    min_delta: float = 1e-4,
                                   
    spec_strong: float = 0.60,
    spec_weak: float = 0.15,
    spat_strong: float = 0.50,
    spat_weak: float = 0.10,
                             
    contrast_temp: float = 0.1,
                                                                               
    w_fusion_reg: float = 1e-3,
):
    """
    Train diffusion model with classification and bias-masked cross-branch contrastive objectives.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    diffusion = Diffusion(T=T, device=device)

    denoiser = VMambaDenoiser(in_channels=X_train.shape[1], num_classes=num_classes).to(device)
    classifier = SmallClassifier(in_channels=X_train.shape[1], num_classes=num_classes).to(device)

    params = list(denoiser.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    tvloss = TVLoss(weight=1.0)
    xbnce = CrossBranchInfoNCE(temperature=contrast_temp)

                               
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    class_weights = compute_class_weights(y_train, num_classes).to(device)

    w_noise, w_cls, w_contrast, w_tv = loss_weights

    stopper = None
    if early_stopping:
        stopper = EarlyStopping(patience=patience, min_delta=min_delta, verbose=True)
        print(f"Early stopping enabled: patience={patience}, min_delta={min_delta}")

    for epoch in range(1, epochs + 1):
        denoiser.train()
        classifier.train()

        total_loss = 0.0
        total_noise = 0.0
        total_cls = 0.0
        total_con = 0.0
        total_tv = 0.0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            B = xb.size(0)

                                               
            xA, xB = make_bias_views(
                xb,
                spec_strong=spec_strong, spec_weak=spec_weak,
                spat_strong=spat_strong, spat_weak=spat_weak,
            )

                                                            
            t = torch.randint(0, diffusion.T, (B,), device=device)
            dt = torch.randint(-1, 2, (B,), device=device)            
            tB = (t + dt).clamp(0, diffusion.T - 1)

            noiseA = torch.randn_like(xA)
            noiseB = torch.randn_like(xB)
            x_tA = diffusion.q_sample(xA, t, noiseA)
            x_tB = diffusion.q_sample(xB, tB, noiseB)

                                                 
            epsA, hsA, hpA, zsA, zpA, wA = denoiser(x_tA, t, yb, return_branch_features=True)
            epsB, hsB, hpB, zsB, zpB, wB = denoiser(x_tB, tB, yb, return_branch_features=True)

                                                        
            noise_lossA = F.mse_loss(epsA, noiseA, reduction='none').mean(dim=(1, 2, 3))
            noise_lossB = F.mse_loss(epsB, noiseB, reduction='none').mean(dim=(1, 2, 3))
            noise_loss = 0.5 * (noise_lossA + noise_lossB)
            noise_loss = (noise_loss * class_weights[yb]).mean()

                                                                                  
            x0_hatA = diffusion.predict_x0_from_eps(x_tA, t, epsA)
            x0_hatB = diffusion.predict_x0_from_eps(x_tB, tB, epsB)
            logitsA = classifier(x0_hatA)
            logitsB = classifier(x0_hatB)
            cls_loss = 0.5 * (
                F.cross_entropy(logitsA, yb, weight=class_weights) +
                F.cross_entropy(logitsB, yb, weight=class_weights)
            )

                                                                                   
            sample_w = class_weights[yb]
            con_loss = xbnce(zsA, zpA, zsB, zpB, sample_weights=sample_w)

                                 
            tv_loss = 0.5 * (tvloss(x0_hatA) + tvloss(x0_hatB))

                                                                                            
                                                                                                    
            def _neg_entropy(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
                w = w.clamp(eps, 1.0 - eps)
                return (w * torch.log(w) + (1.0 - w) * torch.log(1.0 - w)).mean()

            fusion_reg = 0.5 * (_neg_entropy(wA) + _neg_entropy(wB))

            loss = (
                w_noise * noise_loss
                + w_cls * cls_loss
                + w_contrast * con_loss
                + w_tv * tv_loss
                + w_fusion_reg * fusion_reg
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            total_loss += loss.item() * B
            total_noise += noise_loss.item() * B
            total_cls += cls_loss.item() * B
            total_con += con_loss.item() * B
            total_tv += tv_loss.item() * B

        n = len(dataset) - (len(dataset) % batch_size)
        avg_loss = total_loss / n
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Loss {avg_loss:.4f} | "
            f"noise {total_noise / n:.4f} | "
            f"cls {total_cls / n:.4f} | "
            f"xb_con {total_con / n:.4f} | "
            f"tv {total_tv / n:.4f}"
        )

        if stopper is not None:
            if stopper(avg_loss, denoiser):
                print(f"Training stopped at epoch {epoch}")
                stopper.restore_best_model(denoiser)
                break

    if stopper is not None and not stopper.early_stop:
        print("Training completed. Restoring best model.")
        stopper.restore_best_model(denoiser)

    return denoiser.eval(), diffusion


                                                                               
                      
                                                                               

@torch.no_grad()
def generate_balanced_dataset(
    denoiser: VMambaDenoiser,
    diffusion: Diffusion,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    target: str = 'max',
    num_classes: int = 16,
    eta: float = 0.0,
    device: Optional[torch.device] = None
):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_train = X_train.to(device)
    y_train = y_train.to(device)

    counts = torch.bincount(y_train, minlength=num_classes)
    if target == 'max':
        target_n = int(counts.max().item())
    elif target.isdigit():
        target_n = int(target)
    else:
        raise ValueError("target must be 'max' or integer string")

    X_out = [X_train.cpu()]
    y_out = [y_train.cpu()]

                                                                            
    X_gen_out = []
    y_gen_out = []


    H, W = X_train.shape[-2:]
    C = X_train.shape[1]

    for c in range(num_classes):
        need = max(0, target_n - int(counts[c].item()))
        if need == 0:
            print(f"Class {c}: already {counts[c].item()} samples; no synthesis needed.")
            continue
        print(f"Class {c}: synthesizing {need} samples to reach {target_n}.")
        per_batch = min(256, need)
        generated = []
        left = need
        while left > 0:
            b = min(per_batch, left)
            yb = torch.full((b,), c, dtype=torch.long, device=device)
            x_syn = diffusion.sample(denoiser, yb, (b, C, H, W), eta=eta)
            generated.append(x_syn.cpu())
            left -= b
        Xc = torch.cat(generated, dim=0)
        yc = torch.full((Xc.size(0),), c, dtype=torch.long)
        X_out.append(Xc)
        y_out.append(yc)
        X_gen_out.append(Xc)
        y_gen_out.append(yc)


    X_bal = torch.cat(X_out, dim=0)
    y_bal = torch.cat(y_out, dim=0)
                                                                             


    if len(X_gen_out) == 0:
        X_gen = torch.empty((0, C, H, W), dtype=X_train.dtype)
        y_gen = torch.empty((0,), dtype=torch.long)
    else:
        X_gen = torch.cat(X_gen_out, dim=0)
        y_gen = torch.cat(y_gen_out, dim=0)

    return X_bal, y_bal, X_gen, y_gen


                                                                               
      
                                                                               

def main():
                                  
               
                                  

            
    input_path = str(PROJECT_ROOT / "data" / "pre_process" / "pavia_size301111_div1_ori.pth")
    output_path = str(PROJECT_ROOT / "data" / "balanced" / "pavia_DBVMambaDiff_balanced.pth")
    pseudo_output_path = str(PROJECT_ROOT / "data" / "generated" / "pavia_DBVMambaDiff_generated.pth")


          
    epochs = 500
    batch_size = 32
    lr = 2e-4
    T = 150
    seed = 42

          
    early_stopping = True
    patience = 40
    min_delta = 1e-4

          
    target = 'max'
    eta = 0.0

        
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'

                                  

                                  

    set_seed(seed)
    device = torch.device(device_str)
    print(f"Using device: {device}")

    data = safe_torch_load(input_path, map_location=device)
    if 'X_train' in data and 'y_train' in data:
        X_train = data['X_train']
        y_train = data['y_train']
        print('Loaded X_train, y_train from input file.')
    elif 'X' in data and 'y' in data:
        X_train = data['X']
        y_train = data['y']
        print('Loaded X, y (aliased to X_train, y_train).')
    else:
        raise KeyError('Input file must contain X_train and y_train (or X and y).')

    assert X_train.dim() == 4 and X_train.shape[1] == 30, 'Expected X_train shape (N,30,11,11).'
    assert (X_train.min() >= 0.0) and (X_train.max() <= 1.0), 'Expected inputs normalized to [0,1].'
    num_classes = int(y_train.max().item()) + 1

    print(f"Input shape: {X_train.shape}, Classes: {num_classes}")
    print(f"Class distribution: {torch.bincount(y_train.long(), minlength=num_classes).tolist()}")

    denoiser, diffusion = train_model(
        X_train=X_train,
        y_train=y_train.long(),
        num_classes=num_classes,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        T=T,
        device=device,
        loss_weights=(1.0, 0.7, 0.3, 0.05),
        early_stopping=early_stopping,
        patience=patience,
        min_delta=min_delta,
                                             
        spec_strong=0.60,
        spec_weak=0.15,
        spat_strong=0.50,
        spat_weak=0.10,
        contrast_temp=0.1,
    )

    X_bal, y_bal, X_pseudo, y_pseudo = generate_balanced_dataset(
        denoiser,
        diffusion,
        X_train,
        y_train.long(),
        target=target,
        num_classes=num_classes,
        eta=eta,
        device=device
    )

                                                                                   
                                                       
    X_bal, y_bal = shuffle_xy(X_bal, y_bal, seed=seed)
    X_pseudo, y_pseudo = shuffle_xy(X_pseudo, y_pseudo, seed=seed + 1)

    out = {
        'X_balanced': X_bal,
        'y_balanced': y_bal,
    }
    torch.save(out, output_path)
    print(f"Saved balanced dataset to {output_path}.")

                                                                  
    os.makedirs(os.path.dirname(pseudo_output_path), exist_ok=True)
    pseudo_out = {
        'X_generated': X_pseudo,
        'y_generated': y_pseudo,
    }
    torch.save(pseudo_out, pseudo_output_path)
    print(f"Saved pseudo-only dataset to {pseudo_output_path}.")
    if y_pseudo.numel() > 0:
        print(f"Pseudo-only class distribution: {torch.bincount(y_pseudo.long(), minlength=num_classes).tolist()}")
    else:
        print("Pseudo-only dataset is empty (no synthesis needed).")

    print(f"Final shape: {X_bal.shape}, labels: {y_bal.shape}")
    print(f"Balanced class distribution: {torch.bincount(y_bal.long(), minlength=num_classes).tolist()}")


if __name__ == '__main__':
    main()
