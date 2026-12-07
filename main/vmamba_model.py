"""
MambaBlock - 基于 mamba_ssm 库的统一 Mamba 实现

使用 mamba_ssm.ops.selective_scan_interface 进行高效计算

支持两种扫描模式:
1. 1D模式 (scan_mode='1d'): 正反向扫描 (Bi-directional), 输入格式 (B, L, D)
2. 2D模式 (scan_mode='2d'): 四方向扫描 (Quad-directional), 输入格式 (B, C, H, W)

依赖:
pip install mamba_ssm
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    print("请安装 mamba_ssm: pip install mamba_ssm")
    raise



class MambaInit:
    """Mamba参数初始化工具类"""
    
    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f"Unknown dt_init: {dt_init}")
        
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        
        dt_proj.bias._no_weight_decay = True
        return dt_proj
    
    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device).view(1, -1).repeat(d_inner, 1)
        A_log = torch.log(A)
        
        if copies > 0:
            A_log = A_log.unsqueeze(0).repeat(copies, 1, 1)
            if merge:
                A_log = A_log.flatten(0, 1)
        
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log
    
    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        
        if copies > 0:
            D = D.unsqueeze(0).repeat(copies, 1)
            if merge:
                D = D.flatten(0, 1)
        
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D
    
    @classmethod
    def init_dt_A_D(cls, d_state, dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, k_group=4):
        dt_projs = [
            cls.dt_init(dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor)
            for _ in range(k_group)
        ]
        dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in dt_projs], dim=0))
        dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in dt_projs], dim=0))
        del dt_projs
        
        A_logs = cls.A_log_init(d_state, d_inner, copies=k_group, merge=True)
        Ds = cls.D_init(d_inner, copies=k_group, merge=True)
        
        return A_logs, Ds, dt_projs_weight, dt_projs_bias


# ==============================================================================
# 扫描辅助函数 (数据重排)
# ==============================================================================
def scan_1d(x: torch.Tensor) -> torch.Tensor:
    """1D正反向扫描准备: (B, D, L) -> (B, 2, D, L)"""
    x_forward = x
    x_backward = torch.flip(x, dims=[-1])
    return torch.stack([x_forward, x_backward], dim=1)


def merge_1d(out_y: torch.Tensor) -> torch.Tensor:
    """合并1D扫描结果: (B, 2, D, L) -> (B, D, L)"""
    y_forward = out_y[:, 0]
    y_backward = torch.flip(out_y[:, 1], dims=[-1])
    return y_forward + y_backward


def scan_2d(x: torch.Tensor) -> torch.Tensor:
    """2D四方向扫描准备: (B, D, H, W) -> (B, 4, D, L)"""
    B, D, H, W = x.shape
    L = H * W
    
    xs0 = x.view(B, D, L)
    xs1 = x.transpose(2, 3).contiguous().view(B, D, L)
    xs2 = torch.flip(xs0, dims=[-1])
    xs3 = torch.flip(xs1, dims=[-1])
    
    return torch.stack([xs0, xs1, xs2, xs3], dim=1)


def merge_2d(out_y: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """合并2D扫描结果: (B, 4, D, L) -> (B, D, H, W)"""
    B, K, D, L = out_y.shape
    
    y0 = out_y[:, 0]
    y1 = out_y[:, 1].view(B, D, W, H).transpose(2, 3).contiguous().view(B, D, L)
    y2 = torch.flip(out_y[:, 2], dims=[-1])
    y3 = torch.flip(out_y[:, 3], dims=[-1]).view(B, D, W, H).transpose(2, 3).contiguous().view(B, D, L)
    
    y = y0 + y1 + y2 + y3
    return y.view(B, D, H, W)


# ==============================================================================
# DropPath模块
# ==============================================================================
class DropPath(nn.Module):
    """随机深度"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


# ==============================================================================
# MambaBlock
# ==============================================================================
class MambaBlock(nn.Module):
    """
    统一的Mamba SSM块，使用 mamba_ssm 库实现
    
    逻辑:
    1. 将输入投影并进行卷积。
    2. 将数据重排为 K 个方向 (1D: K=2, 2D: K=4)。
    3. 将 (B, K, D, L) 展平为 (B, K*D, L) 传入 selective_scan_fn。
    4. 利用 Group 机制让 B, C 矩阵对每个方向共享或独立。
    5. 恢复形状并合并方向。
    """
    
    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        dropout: float = 0.0,
        conv_bias: bool = True,
        bias: bool = False,
        drop_path: float = 0.0,
        scan_mode: str = '1d',
        pre_norm: bool = True,
    ):
        super().__init__()
        
        assert scan_mode in ['1d', '2d'], f"scan_mode must be '1d' or '2d', got {scan_mode}"
        
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.scan_mode = scan_mode
        self.pre_norm = pre_norm
        self.k_group = 2 if scan_mode == '1d' else 4
        
        # 预归一化
        if pre_norm:
            self.norm = nn.LayerNorm(d_model)
        
        # 输入投影
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        
        # 卷积层
        if scan_mode == '1d':
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=self.d_inner,
                bias=conv_bias
            )
        else:
            self.conv2d = nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=self.d_inner,
                bias=conv_bias
            )
        
        # SSM 参数投影
        # x_proj 需要为每个方向生成 B, C, dt
        # 输入维度 d_inner，输出维度 (dt_rank + 2*d_state)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        
        # 我们需要复制 x_proj 的权重来处理不同的扫描方向 (模仿 VMamba 实现)
        # 形状: (K, Output_Dim, Input_Dim)
        self.x_proj_weight = nn.Parameter(
            self.x_proj.weight.detach().clone()[None].repeat(self.k_group, 1, 1)
        )
        del self.x_proj
        
        # 初始化 dt, A, D
        A_logs, Ds, dt_projs_weight, dt_projs_bias = MambaInit.init_dt_A_D(
            d_state=self.d_state,
            dt_rank=self.dt_rank,
            d_inner=self.d_inner,
            dt_scale=dt_scale,
            dt_init=dt_init,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
            k_group=self.k_group
        )
        
        self.A_logs = A_logs
        self.Ds = Ds
        self.dt_projs_weight = dt_projs_weight
        self.dt_projs_bias = dt_projs_bias
        
        # 输出层
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        
        # 正则化
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        
        # 激活函数
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scan_mode == '1d':
            return self._forward_1d(x)
        else:
            return self._forward_2d(x)
    
    def _forward_core(self, xs, L, H=None, W=None):
        """
        核心 SSM 计算逻辑，适配 mamba_ssm
        xs: (B, K, D, L)
        """
        B_sz, K, D, L = xs.shape
        N = self.d_state
        R = self.dt_rank
        
        # 1. 计算 SSM 参数 (delta, B, C)
        # x_dbl: (B, K, N*2 + R, L)
        # 使用 einsum 针对每个方向 K 应用不同的权重
        x_dbl = torch.einsum("bkdl,knd->bknl", xs, self.x_proj_weight)
        
        # 分割参数
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
        
        # 投影 dt: (B, K, R, L) -> (B, K, D, L)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)
        
        # 2. 准备传入 selective_scan_fn 的数据
        # 将 K (方向) 维度展平到 Channel 维度 (相当于 Grouped SSM)
        # u: (B, K*D, L)
        xs_flat = xs.view(B_sz, -1, L).contiguous()
        # delta: (B, K*D, L)
        dts_flat = dts.contiguous().view(B_sz, -1, L)
        
        # A: (K*D, N)
        As = -self.A_logs.float().exp() # (K*D, N)
        
        # B, C: (B, K, N, L) -> mamba_ssm 支持 groups，这里 K 就是 group 数
        Bs = Bs.contiguous()
        Cs = Cs.contiguous()
        
        # D: (K*D)
        Ds = self.Ds.float()
        
        # dt_bias: (K*D)
        dt_bias = self.dt_projs_bias.float().view(-1)
        
        # 3. 调用 mamba_ssm 的 selective_scan_fn
        # 注意：我们不在这里传入 z (Gate)，因为 Vision Mamba 通常是合并方向后再 Gate
        # mamba_ssm 签名: u, delta, A, B, C, D=None, z=None, delta_bias=None, ...
        out_y = selective_scan_fn(
            xs_flat,                # u
            dts_flat,               # delta
            As,                     # A
            Bs,                     # B (支持 Group: B, G, N, L)
            Cs,                     # C (支持 Group)
            Ds,                     # D
            z=None,                 # z (我们稍后在合并后做 gating)
            delta_bias=dt_bias,     # delta_bias
            delta_softplus=True,
            return_last_state=False
        )
        
        # 4. 恢复形状 (B, K, D, L)
        return out_y.view(B_sz, K, D, L)

    def _forward_1d(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        
        residual = x
        if self.pre_norm:
            x = self.norm(x)
        
        # 1. 投影
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        
        # 2. 卷积
        x = x.transpose(1, 2).contiguous()
        x = self.conv1d(x)[:, :, :L]
        x = self.act(x)
        
        # 3. 扫描准备 (生成正反向)
        xs = scan_1d(x) # (B, 2, D, L)
        
        # 4. 核心 SSM
        out_y = self._forward_core(xs, L)
        
        # 5. 合并方向
        y = merge_1d(out_y) # (B, D, L)
        
        # 6. 后处理 (Gate -> Proj -> Dropout)
        y = y.transpose(1, 2).contiguous()
        y = self.out_norm(y)
        y = y * self.act(z) # Post-merge gating
        y = self.out_proj(y)
        y = self.dropout(y)
        
        return residual + self.drop_path(y)
    
    def _forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        L = H * W
        
        residual = x
        x = x.permute(0, 2, 3, 1).contiguous()
        
        if self.pre_norm:
            x = self.norm(x)
        
        # 1. 投影
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        
        # 2. 卷积
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.conv2d(x)
        # 裁剪
        _, _, H_out, W_out = x.shape
        h_start = (H_out - H) // 2
        w_start = (W_out - W) // 2
        x = x[:, :, h_start:h_start+H, w_start:w_start+W]
        x = self.act(x)
        
        # 3. 扫描准备 (生成四方向)
        xs = scan_2d(x) # (B, 4, D, L)
        
        # 4. 核心 SSM
        out_y = self._forward_core(xs, L)
        
        # 5. 合并方向
        y = merge_2d(out_y, H, W) # (B, D, H, W)
        
        # 6. 后处理
        y = y.permute(0, 2, 3, 1).contiguous()
        y = self.out_norm(y)
        y = y * self.act(z)
        y = self.out_proj(y)
        y = self.dropout(y)
        y = y.permute(0, 3, 1, 2).contiguous()
        
        return residual + self.drop_path(y)


# ==============================================================================
# 测试代码
# ==============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("MambaBlock (mamba_ssm Backend) 测试")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n设备: {device}")
    
    if not torch.cuda.is_available():
        print("错误: mamba_ssm 需要 CUDA 支持!")
        # 这里的 exit 是因为 mamba_ssm 只有 CUDA 实现
        exit(1)
    
    # 测试1D模式
    print("\n" + "=" * 70)
    print("测试1: 1D模式")
    d_conv = 4
    model_1d = MambaBlock(d_model=64, d_state=16, d_conv=d_conv, scan_mode='1d').to(device)
    x_1d = torch.randn(2, 100, 64, device=device)
    out_1d = model_1d(x_1d)
    print(f"输入: {x_1d.shape} -> 输出: {out_1d.shape}")
    assert out_1d.shape == x_1d.shape
    
    # 反向传播测试
    out_1d.sum().backward()
    print("✓ 1D 前向+反向传播成功")
    
    # 测试2D模式
    print("\n" + "=" * 70)
    print("测试2: 2D模式 (四方向扫描)")
    H, W = 16, 16
    model_2d = MambaBlock(d_model=64, d_state=16, d_conv=d_conv, scan_mode='2d').to(device)
    x_2d = torch.randn(2, 64, H, W, device=device)
    out_2d = model_2d(x_2d)
    print(f"输入: {x_2d.shape} -> 输出: {out_2d.shape}")
    assert out_2d.shape == x_2d.shape
    
    # 反向传播测试
    out_2d.sum().backward()
    print("✓ 2D 前向+反向传播成功")
    
    print("\n" + "=" * 70)
    print("所有测试通过!")
    print("=" * 70)