import torch
import torch.nn as nn
import torch.nn.functional as F

class MixerBlock(nn.Module):
    def __init__(self, n_tokens, d_model, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        
        # Token-mixing MLP: acționează pe axa secvenței (N)
        self.token_mlp = nn.Sequential(
            nn.Linear(n_tokens, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, n_tokens)
        )
        
        # Channel-mixing MLP: acționează pe axa caracteristicilor (D)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        # x: [B, N, D]
        # 1. Token mixing
        res = x
        x = self.ln1(x).transpose(1, 2) # [B, D, N]
        x = self.token_mlp(x).transpose(1, 2) # [B, N, D]
        x = x + res
        
        # 2. Channel mixing
        res = x
        x = self.ln2(x)
        x = self.channel_mlp(x)
        return x + res

class SpatialGatingUnit(nn.Module):
    def __init__(self, n_tokens, d_ff_half):
        super().__init__()
        self.ln = nn.LayerNorm(d_ff_half)
        self.spatial_proj = nn.Linear(n_tokens, n_tokens)
        
        nn.init.constant_(self.spatial_proj.weight, 0)
        nn.init.constant_(self.spatial_proj.bias, 1.0)

    def forward(self, x):
        # x: [B, N, D_ff] split into u and v
        u, v = x.chunk(2, dim=-1)
        v = self.ln(v)
        v = v.transpose(1, 2)
        
        # Masca cauzală (pagina 17 curs)
        mask = torch.tril(torch.ones_like(self.spatial_proj.weight))
        weights = self.spatial_proj.weight * mask
        v = torch.matmul(v, weights.t()) + self.spatial_proj.bias
        
        v = v.transpose(1, 2)
        return u * v

class gMLPBlock(nn.Module):
    def __init__(self, n_tokens, d_model, d_ff):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.up_proj = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.sgu = SpatialGatingUnit(n_tokens, d_ff // 2)
        self.down_proj = nn.Linear(d_ff // 2, d_model)

    def forward(self, x):
        res = x
        x = self.ln(x)
        x = self.up_proj(x)
        x = self.gelu(x)
        x = self.sgu(x)
        x = self.down_proj(x)
        return x + res
    
class MambaLiteBlock(nn.Module):
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        
        self.x_proj = nn.Linear(d_model, d_state * 2 + d_model) # B, C, Delta
        self.A = nn.Parameter(torch.randn(d_model, d_state))
        
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x shape: [B, T, D]
        B, T, D = x.shape
        
        proj = self.x_proj(x) # [B, T, 2*d_state + D]
        B_t, C_t, delta_t = torch.split(proj, [self.d_state, self.d_state, D], dim=-1)
        
        # Activări pentru stabilitate (conform cursului)
        delta_t = F.softplus(delta_t) 
        A_bar = torch.exp(delta_t.unsqueeze(-1) * self.A) # [B, T, D, d_state]
        
        # 2. Bucla de scanare (Recurența)
        # h_t = A_bar * h_{t-1} + B_bar * x_t
        h = torch.zeros(B, D, self.d_state, device=x.device)
        ys = []
        
        for t in range(T):
            # Simplificare MambaLite: h = A*h + B*x
            # x_t: [B, D], B_t: [B, d_state] -> outer product
            b_x = torch.einsum('bd,bs->bds', x[:, t, :], B_t[:, t, :])
            h = A_bar[:, t, :, :] * h + b_x
            
            # y = C * h
            y = torch.einsum('bds,bs->bd', h, C_t[:, t, :])
            ys.append(y)
            
        y_out = torch.stack(ys, dim=1) # [B, T, D]
        return self.out_proj(y_out) + x # Residual    
    
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Proiecții Query, Key, Value într-un singur strat pentru eficiență
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        # 1. Proiecție și split în Q, K, V
        qkv = self.qkv_proj(x) # [B, T, 3*D]
        q, k, v = qkv.chunk(3, dim=-1)

        # 2. Reshape pentru Multi-head: [B, n_heads, T, d_k]
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # 3. Calcul Scors: (Q @ K^T) / sqrt(d_k)
        attn_scores = (q @ k.transpose(-2, -1)) * (self.d_k ** -0.5)

        # 4. Masca Cauzală: punem -inf acolo unde nu vrem să "vedem"
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        # 5. Softmax + pondere valori
        attn_weights = torch.softmax(attn_scores, dim=-1)
        y = attn_weights @ v # [B, n_heads, T, d_k]

        # 6. Re-unire capete (Concatenate heads)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(y)    