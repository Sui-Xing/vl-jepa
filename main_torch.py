# Copyright 2025 J Joe

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# 修改点

import os
import glob
import json
import time
import math
from types import SimpleNamespace
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file  # 替代 mx.load

import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoProcessor
from PIL import Image

CFG_L = dict(rms_norm_eps = 1e-6, rope_base = 10000.0, attn_bias = False)
CFG_V = dict(image_size = 224, num_channels = 3, layer_norm_eps = 1e-6, attn_bias = True)
URL = "https://s3.bmp.ovh/2026/01/29/BJG8MxRD.jpg"

class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, seq_len=None):
        # 修改点：增加 seq_len 参数，并优先使用它
        if seq_len is None:
            seq_len = x.shape[2]
            
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)




def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    # 修改点：正确利用 position_ids 来索引 cos/sin
    
    # 1. 如果提供了 position_ids，根据 id 选取对应的 cos/sin
    if position_ids is not None:
        # cos: [Total_Seq_Len, Dim]
        # position_ids: [Batch, Seq_Len]
        # result: [Batch, Seq_Len, Dim]
        cos = cos[position_ids].unsqueeze(unsqueeze_dim) # -> [Batch, 1, Seq_Len, Dim]
        sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    else:
        # 2. 如果没有提供，回退到原来的简单的维度扩展
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class DoRALinear(nn.Module):
    """PyTorch-style LoRA adapter for a linear layer.

    This is a drop-in adapter that wraps an existing `torch.nn.Linear`.
    It keeps a reference to the original `linear` in `self.linear`.
    """
    @staticmethod
    def from_linear(linear, r, alpha, scale, dropout):
        output_dims, input_dims = linear.weight.shape
        lora_lin = DoRALinear(input_dims=input_dims, output_dims=output_dims, r=r, alpha=alpha, scale=scale, dropout=dropout, bias=(linear.bias is not None))
        lora_lin.linear = linear
        return lora_lin

    def __init__(self, input_dims, output_dims, r, alpha, scale, dropout, bias=False):
        super().__init__()
        self.linear = nn.Linear(input_dims, output_dims, bias=bias)
        self.dropout = nn.Dropout(p=dropout)
        self.scale = scale * (alpha / r)
        init_scale = 1.0 / math.sqrt(max(1, input_dims))
        # LoRA parameters (PyTorch tensors)
        self.lora_a = nn.Parameter(torch.empty(input_dims, r).uniform_(-init_scale, init_scale))
        self.lora_b = nn.Parameter(torch.zeros(r, output_dims))
        # store a reference norm of the (dequantized) base weight for rescaling
        with torch.no_grad():
            w = self._dequantized_weight()
            self.register_buffer('m', w.norm(dim=1))

    def _dequantized_weight(self):
        # In PyTorch setting we expect a normal Linear layer with weight tensor
        return self.linear.weight

    def forward(self, x):
        bias = self.linear.bias if self.linear.bias is not None else 0
        y = self.linear(x)
        if isinstance(bias, torch.Tensor):
            y = y - bias
        # LoRA update (compute low-rank update from inputs)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        z = y + (self.scale * z)
        w = self._dequantized_weight()
        adapted = w + (self.scale * self.lora_b.T) @ self.lora_a.T
        denom = adapted.norm(dim=1) + 1e-6
        # `m` is a buffer
        z = (self.m / denom) * z
        if isinstance(bias, torch.Tensor):
            z = z + bias
        return z

def to_dora(module_list, targets=None, rank=8, scale=0.1):
    _targets = ['o_proj', 'down_proj'] if targets is None else targets
    
    # 递归查找并替换函数
    def replace_linear(model):
        for name, module in model.named_children():
            if len(list(module.children())) > 0:
                replace_linear(module)
            
            if isinstance(module, nn.Linear) and any(name.endswith(t) for t in _targets):
                # 创建 DoRA
                dora = DoRALinear.from_linear(module, r=rank, alpha=rank, scale=scale, dropout=0.0)
                setattr(model, name, dora)

    # 针对 ModuleList 进行遍历
    for layer in module_list:
        replace_linear(layer)

class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        dims = config.hidden_size
        bias = config.attn_bias
        self.n_heads = n_heads = config.num_attention_heads
        self.head_dim = head_dim = dims // n_heads
        self.n_kv_heads = n_kv_heads = getattr(config, 'num_key_value_heads', n_heads)
        self.scale = head_dim ** -0.5
        
        self.q_proj = nn.Linear(dims, n_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(dims, n_kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(dims, n_kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * head_dim, dims, bias=bias)
        
        # 修正 RoPE 初始化
        if getattr(config, 'rope_base', False):
            self.rotary_emb = LlamaRotaryEmbedding(head_dim, base=config.rope_base)
        else:
            self.rotary_emb = None

    def forward(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2) # (B, H, L, D)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)

        
        # 1. 动态计算当前的位置
        if cache is not None:
            start_pos = cache[0].shape[2] # 假设 cache 是 [B, H, Cache_Len, D]
        else:
            start_pos = 0
            
        
        # 2. 生成 position_ids
        # 形状: [1, L] -> 广播到 batch
        position_ids = torch.arange(start_pos, start_pos + L, device=x.device).unsqueeze(0)
        
        
        # 应用 RoPE
        if self.rotary_emb is not None:
            # 3. 传入 RoPE
            # 假设你用的标准 LlamaRotaryEmbedding，它通常接受 position_ids
            cos, sin = self.rotary_emb(v, seq_len=start_pos + L) 
            q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

        if cache is not None:
            key_cache, value_cache = cache
            k = torch.cat([key_cache, k], dim=2)
            v = torch.cat([value_cache, v], dim=2)
        
        # (KV Cache 更新后的 KV 应该被返回)
        current_cache = (k, v)

        # GQA / MQA 扩展
        if self.n_kv_heads != self.n_heads:
             k = torch.repeat_interleave(k, self.n_heads // self.n_kv_heads, dim=1)
             v = torch.repeat_interleave(v, self.n_heads // self.n_kv_heads, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn, v)

        output = output.transpose(1, 2).contiguous().reshape(B, L, -1)
        return self.o_proj(output), current_cache

class Projector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear = nn.Linear(config.hidden_size, config.projection_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

class VisionEmbeddings(nn.Module):
    """PyTorch-style vision patch embeddings.

    Accepts either channels-last `(B, H, W, C)` or channels-first `(B, C, H, W)` torch tensors.
    Returns `(B, num_patches, hidden_size)`.
    """
    def __init__(self, config):
        super().__init__()
        self.in_channels = config.num_channels
        self.patch_size = config.patch_size
        self.patch_embedding = nn.Conv2d(in_channels=config.num_channels, out_channels=config.hidden_size, kernel_size=config.patch_size, stride=config.patch_size)
        self.num_patches = (config.image_size // config.patch_size) ** 2
        self.position_embedding = nn.Embedding(self.num_patches, config.hidden_size)

    def forward(self, x):
        # accept both torch or fallback to torch tensor if numpy/other
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)

        # support channels-last input (B, H, W, C)
        if x.dim() == 4 and x.shape[-1] == self.in_channels:
            x = x.permute(0, 3, 1, 2).contiguous()

        # expected now (B, C, H, W)
        conv = self.patch_embedding(x)  # (B, hidden, Hp, Wp)
        B, C, Hp, Wp = conv.shape
        patches = conv.flatten(2).transpose(1, 2)  # (B, num_patches, hidden)
        pos = self.position_embedding(torch.arange(self.num_patches, device=patches.device)[None, :])
        return patches + pos

class GELU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))

class EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Attention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = GELU(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r, _ = self.self_attn(self.layer_norm1(x))
        h = x + r
        r = self.mlp(self.layer_norm2(h))
        return h + r


class VisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = VisionEmbeddings(config)
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm(config.hidden_size)

    def forward(self, x: torch.Tensor):
        x = self.embeddings(x)
        for l in self.layers:
            x = l(x)
        x = self.post_layernorm(x)
        return x


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (PyTorch).

    Implements: x * (1.0 + weight) / sqrt(mean(x**2, dim=-1, keepdim=True) + eps)
    """
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = getattr(config, 'rms_norm_eps', 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x * ((1.0 + self.weight) / rms)


class GeGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.gelu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = GeGLU(config)
        self.input_layernorm = RMSNorm(config)
        self.post_attention_layernorm = RMSNorm(config)

    def forward(self, x: torch.Tensor, mask=None, cache=None):
        r, cache = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        out = h + r
        return out, cache


class LanguageModel(nn.Module):
    def __init__(self, config, num_layers_override=None):
        super().__init__()
        self.scale = config.hidden_size ** 0.5
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        n_layers = config.num_hidden_layers if num_layers_override is None else num_layers_override
        self.layers = nn.ModuleList([TransformerBlock(config=config) for _ in range(n_layers)])
        self.norm = RMSNorm(config)

    def forward(self, input_ids, inputs_embeds=None, attention_mask_4d=None, cache=None, output_hidden_states=False):
        cache = [None] * len(self.layers) if cache is None else cache
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        h = h * self.scale
        for e, layer in enumerate(self.layers):
            h, cache[e] = layer(h, attention_mask_4d, cache[e])
        if output_hidden_states:
            return self.norm(h)
        # tie embedding weights to output projection
        logits = torch.nn.functional.linear(self.norm(h), self.embed_tokens.weight)
        return logits, cache

class PG(nn.Module):
    def __init__(self, model_id):
        super().__init__()
        model_path = snapshot_download(repo_id=model_id, allow_patterns=["*.safetensors", "*.json"], token=os.getenv('HF_TOKEN'))
        config = _get_cfg(f"{model_path}/config.json")
        config.vision_config = SimpleNamespace(**(CFG_V | config.vision_config))
        config.text_config = SimpleNamespace(**(CFG_L | config.text_config))
        self.config = config
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config)
        self.multi_modal_projector = Projector(config.vision_config)
        # weight loading currently uses mx utilities; keep call but note it may require adaptation
        _get_wt(model_path, config, model=self)

class X_Encoder(nn.Module):
    def __init__(self, config, num_layers):
        super().__init__()
        self.vision_tower = VisionModel(config)
        self.multi_modal_projector = Projector(config)

    def forward(self, x_v: torch.Tensor) -> torch.Tensor:
        x_v = self.vision_tower(x_v)
        x_v = self.multi_modal_projector(x_v)
        return x_v

class Y_Encoder(nn.Module):
    def __init__(self, config, num_layers):
        super().__init__()
        self.language_model = LanguageModel(config, num_layers_override=num_layers)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        h = self.language_model(y, output_hidden_states=True)
        return torch.mean(h, dim=1)

class Predictor(nn.Module):
    def __init__(self, config, num_layers):
        super().__init__()
        self.language_model = LanguageModel(config, num_layers_override=num_layers)

    def forward(self, s_v: torch.Tensor, query_ids: torch.Tensor) -> torch.Tensor:
        s_v = s_v / self.language_model.scale
        x_q = self.language_model.embed_tokens(query_ids)
        x = torch.cat([s_v, x_q], dim=1)
        h = self.language_model(input_ids=None, inputs_embeds=x, output_hidden_states=True)
        return torch.mean(h, dim=1)

class Y_Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.language_model = LanguageModel(config)

    def forward(self, s_y: torch.Tensor):
        logits, cache = self.language_model(input_ids=None, inputs_embeds=s_y)
        token = torch.argmax(logits[:, -1, :], dim=-1)
        list_tokens = token.tolist()
        for _ in range(100):
            logits, cache = self.language_model(token[None], None, None, cache)
            token = torch.argmax(logits[:, -1, :], dim=-1)
            list_tokens += token.tolist()
        return list_tokens

class VLJEPA(nn.Module):
    def __init__(self, model_path='',model_id=''):
        super().__init__()
        model_path = model_path if model_path else snapshot_download(repo_id=model_id, allow_patterns=["*.safetensors", "*.json"], token=os.getenv('HF_TOKEN'))
        config = _get_cfg(f"{model_path}/config.json")
        config.vision_config = SimpleNamespace(**(CFG_V | config.vision_config))
        config.text_config = SimpleNamespace(**(CFG_L | config.text_config))
        self.config = config
        self.x_encoder = X_Encoder(config.vision_config, num_layers=4)
        self.y_encoder = Y_Encoder(config.text_config, num_layers=4)
        self.predictor = Predictor(config.text_config, num_layers=4)
        self.y_decoder = Y_Decoder(config.text_config)
        # load weights into the submodules (attempt PyTorch-compatible assignment)
        _get_wt(model_path, config, model=self.x_encoder)
        _get_wt(model_path, config, model=self.y_encoder)
        _get_wt(model_path, config, model=self.predictor)
        _get_wt(model_path, config, model=self.y_decoder)

    def forward(self, pixel_values: torch.Tensor, query_ids: torch.Tensor):
        s_v = self.x_encoder(pixel_values)
        return self.predictor(s_v, query_ids)

def _get_cfg(json_path, **kwargs):
    try:
        with open(json_path, "r") as f:
            cfg = SimpleNamespace(**(json.load(f) | kwargs))
        return cfg
    except Exception:
        return False

def _get_wt(model_path, model_cfg, model=None):
    files = glob.glob(f"{model_path}/*.safetensors")
    
    if model is not None:
        param_dict = dict(model.named_parameters())
        all_param_names = set(param_dict.keys())
        total_params = len(all_param_names)
        loaded_params = set() 
        print(f"\n[DEBUG] 模型总参数数量: {total_params}")
    else:
        total_params = 0
        loaded_params = set()
        
    assigned = 0
    
    for wf in files:
        print(f"\n[FILE] 处理文件: {wf}")
        try:
            state_dict = load_file(wf)
        except Exception as e:
            print(f"Error loading {wf}: {e}")
            continue
            
        for k, v in state_dict.items():
            key = k.replace('vision_tower.vision_model.', 'vision_tower.') \
                   .replace('language_model.model.', 'language_model.') \
                   .replace('encoder.layers.', 'layers.') \
                   .replace('self_attn.out_proj.', 'self_attn.o_proj.')
            
            if model is None: continue

            target_param = None
            matched_key = None
            
            if key in param_dict:
                target_param = param_dict[key]
                matched_key = key
            else:
                matches = [p_name for p_name in param_dict if p_name.endswith(key)]
                if len(matches) > 0:
                     target_param = param_dict[matches[0]]
                     matched_key = matches[0]
            
            if target_param is None: continue

            with torch.no_grad():
                # --- 修改开始：强制转换为 bfloat16 ---
                if v.dtype == torch.float32:
                    v = v.to(torch.bfloat16)
                # --- 修改结束 ---

                if v.shape != target_param.shape:
                    if v.ndim == 2 and v.t().shape == target_param.shape:
                        v = v.t()
                    elif 'patch_embedding' in key and v.ndim == 4:
                        if v.permute(3, 2, 0, 1).shape == target_param.shape:
                            v = v.permute(3, 2, 0, 1)
                
                if v.shape == target_param.shape:
                    # 确保目标参数也是 bfloat16
                    if target_param.dtype != v.dtype:
                        target_param.data = target_param.data.to(v.dtype)
                        
                    target_param.copy_(v)
                    assigned += 1
                    loaded_params.add(matched_key) 
    
    if model is not None:
        print(f"\n[SUMMARY] 已加载参数: {assigned}/{total_params} (BFloat16 Mode)")
    return assigned


# def _get_wt(model_path, model_cfg, model=None):
#     files = glob.glob(f"{model_path}/*.safetensors")
    
#     # 建立模型参数映射
#     if model is not None:
#         param_dict = dict(model.named_parameters())
    
#     # 初始化参数统计
#     if model is not None:
#         param_dict = dict(model.named_parameters())
#         total_params = len(param_dict)
#         loaded_params = set()  # 记录已成功加载的参数名
#         print(f"\n[DEBUG] 模型总参数数量: {total_params}")
#     else:
#         total_params = 0
#         loaded_params = set()
#         print("[DEBUG] 未提供模型对象，仅执行参数加载测试")
        
#     assigned = 0
    
#     for wf in files:
#         # 使用 safetensors.torch 加载，直接得到 Tensor (在 CPU 上)
#         print(f"\n[FILE] 处理文件: {wf}")
#         try:
#             state_dict = load_file(wf)
#         except Exception as e:
#             print(f"Error loading {wf}: {e}")
#             continue
#         for k, v in state_dict.items():
#             # 键名映射逻辑 (保留你的逻辑)
#             key = k.replace('vision_tower.vision_model.', 'vision_tower.') \
#                    .replace('language_model.model.', 'language_model.') \
#                    .replace('encoder.layers.', 'layers.') \
#                    .replace('self_attn.out_proj.', 'self_attn.o_proj.')
#             print(f"  [KEY] 原始键: {k} → 映射后键: {key}")
            
#             if model is None:
#                 continue

#             # 查找对应的模型参数
#             # 你的代码使用了后缀匹配，这里稍微优化一下
#             target_param = None
#             if key in param_dict:
#                 print(f"    [MATCH] 精确匹配: {key}")
#                 target_param = param_dict[key]
#             else:
#                 # 尝试后缀匹配，但这有风险（比如 layer1 和 layer10）
#                 # 建议更严格的匹配，但这里保留你的意图
#                 matches = [p_name for p_name in param_dict if p_name.endswith(key)]
#                 if matches:
#                     print(f"    [MATCH] 后缀匹配到 {len(matches)} 个候选: {matches}")
#                 if len(matches) > 0:
                    
#                      # 优先取最短匹配或精确匹配
#                      target_param = param_dict[matches[0]]
            
#             if target_param is None:
#                 continue

#             with torch.no_grad():
#                 # 处理形状不匹配
#                 if v.shape != target_param.shape:
#                     # 1. 尝试转置 (Linear weights: PyTorch is (out, in), Safetensors might be (in, out) if from JAX)
#                     if v.ndim == 2 and v.t().shape == target_param.shape:
#                         v = v.t()
#                     # 2. 处理 Conv2d (patch embedding)
#                     # PyTorch: (Out, In, H, W) vs JAX: (H, W, In, Out)
#                     elif 'patch_embedding' in key and v.ndim == 4:
#                         # 假设 v 是 (H, W, In, Out), 目标是 (Out, In, H, W)
#                         # permute (3, 2, 0, 1)
#                         if v.permute(3, 2, 0, 1).shape == target_param.shape:
#                             v = v.permute(3, 2, 0, 1)
                
#                 if v.shape == target_param.shape:
                    
#                     target_param.copy_(v)
#                     assigned += 1
#                     print(f"    [SUCCESS] 成功加载 {key} | 新形状: {v.shape}")
#                 else:
#                     # print(f"Skipping {key}: shape mismatch {v.shape} vs {target_param.shape}")
#                     print(f"    [ERROR] 形状转换后仍不匹配: {v.shape} vs {target_param.shape}，跳过")

#                     pass
#     # 统计未加载参数
#     if model is not None:
#         unloaded_params = [p_name for p_name in param_dict if p_name not in loaded_params]
#         print(f"\n[SUMMARY] 总加载参数: {assigned}/{total_params}")
#         print(f"  未加载参数数量: {len(unloaded_params)}")
#         if unloaded_params:
#             print(f"  前10个未加载参数示例: {unloaded_params[:10]}")
#         else:
#             print("  所有参数均成功加载！")

#     print(f"Loaded {assigned} parameters into model.")
#     return assigned

def infonce_loss(predicted_embeddings: torch.Tensor, target_embeddings: torch.Tensor, temperature=0.07):
    # --- 修改开始：强制转换为 float32 ---
    # 解决 float32 (pred) 和 bfloat16 (target) 的类型不匹配问题
    # 同时保证 Loss 计算的数值稳定性
    predicted_embeddings = predicted_embeddings.to(torch.float32)
    target_embeddings = target_embeddings.to(torch.float32)
    # --- 修改结束 ---

    pred_norm = predicted_embeddings / (predicted_embeddings.norm(dim=-1, keepdim=True) + 1e-6)
    target_norm = target_embeddings / (target_embeddings.norm(dim=-1, keepdim=True) + 1e-6)
    logits = (pred_norm @ target_norm.transpose(0, 1)) / temperature
    B = logits.shape[0]
    labels = torch.arange(B, device=logits.device)
    return torch.nn.functional.cross_entropy(logits, labels)

from accelerate import Accelerator # 新增引用

def train_vljepa(model, dataset_iterator, n_epoch=2, lr=1e-4):
    # 1. 初始化 Accelerator
    accelerator = Accelerator(mixed_precision="bf16") 
    device = accelerator.device
    
    model.train()
    
    # 2. 注入 DoRA 适配器
    try:
        to_dora(model.predictor.language_model.layers)
        if accelerator.is_main_process:
            print("[INFO] DoRA adapters injected.")
    except Exception as e:
        if accelerator.is_main_process:
            print(f"[WARN] DoRA injection failed: {e}")

    # 3. 冻结非 DoRA 参数
    trainable_params = []
    for name, param in model.named_parameters():
        if "lora" in name or "bias" in name: 
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False
    
    if accelerator.is_main_process:
        print(f"[INFO] Trainable parameters: {len(trainable_params)}")

    # 4. 优化器与 Prepare
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)
    model, optimizer = accelerator.prepare(model, optimizer)

    for epoch in range(n_epoch):
        total_loss = 0.0
        steps = 0
        tic = time.perf_counter()
        
        for batch in dataset_iterator():
            images, queries, answers = batch
            
            # 数据处理与移动
            if not isinstance(images, torch.Tensor): images = torch.tensor(images)
            if not isinstance(queries, torch.Tensor): queries = torch.tensor(queries).long()
            if not isinstance(answers, torch.Tensor): answers = torch.tensor(answers).long()
            
            images = images.to(device=device, dtype=torch.bfloat16)
            queries = queries.to(device)
            answers = answers.to(device)

            optimizer.zero_grad()
            
            # --- 修复点开始 ---
            # DDP 包装后，访问子模块需要通过 .module
            # 如果是单卡未包装，直接用 model；如果是多卡 DDP，用 model.module
            raw_model = model.module if hasattr(model, "module") else model
            
            # 使用 unwrapped model 调用子模块 y_encoder (不需要梯度同步，因为它是冻结的)
            target_emb = raw_model.y_encoder(answers)
            
            # 使用 wrapped model 调用 forward (保留 DDP 的梯度同步机制用于 predictor)
            pred_emb = model(images, queries) 
            # --- 修复点结束 ---
            
            loss = infonce_loss(pred_emb, target_emb)
            
            accelerator.backward(loss)
            
            optimizer.step()
            total_loss += loss.item()
            steps += 1
            if steps >= 10:
                break
        
        if accelerator.is_main_process:
            print(f"Epoch {epoch+1}: Loss {total_loss/steps:.4f} ({time.perf_counter() - tic:.2f}s)")


def get_overfit_batch(processor, batch_size=2):
    car_image = Image.open(requests.get(URL, stream=True).raw).convert('RGB')
    # car_image = Image.open(URL).convert('RGB')
    car_text = "A car"
    noise_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)).convert('RGB')
    noise_text = "Noise"
    query_text = "Caption: What is this?"
    while True:
        imgs = [car_image, noise_image]
        
        # 修改点 1: return_tensors="np" -> "pt"
        pixel_values = processor.image_processor(imgs, return_tensors="pt").pixel_values
        
        # 修改点 2: 同样将 tokenizer 改为 "pt" 以保持一致且更高效
        q_tokens = processor.tokenizer([query_text, query_text], return_tensors="pt", padding=True).input_ids
        a_tokens = processor.tokenizer([car_text, noise_text], return_tensors="pt", padding=True).input_ids
        
        # 修改点 3: 已经是 Tensor 了，移除 torch.from_numpy，直接转换类型
        img_batch = pixel_values.float()
        
        # if channel-first, keep; else ensure (B, C, H, W)
        if img_batch.ndim == 4 and img_batch.shape[1] not in (1, 3):
            img_batch = img_batch.permute(0, 3, 1, 2).contiguous()
            
        q_batch = q_tokens.long()
        a_batch = a_tokens.long()
        yield img_batch, q_batch, a_batch
        
def test_sanity(model_id="google/paligemma-3b-mix-224"):
    model = PG(model_id)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    
    # 这里的 URL 可能需要改为本地路径或保持原样，取决于你的环境
    raw_image = Image.open(requests.get(URL, stream=True).raw).convert('RGB') 
    # raw_image = Image.open(URL).convert('RGB') # 假设使用本地图片

    # 修改点: "np" -> "pt"
    pixel_values = processor.image_processor(raw_image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.float() # 移除 from_numpy
    
    if pixel_values.ndim == 4 and pixel_values.shape[1] not in (1, 3):
        pixel_values = pixel_values.permute(0, 3, 1, 2).contiguous()
        
    with torch.no_grad():
        vis_features = model.vision_tower(pixel_values)
        vis_features = model.multi_modal_projector(vis_features)
        vis_features = vis_features / model.language_model.scale
        prompt = "What is this?"
        
        # 修改点: "np" -> "pt"
        input_ids = processor.tokenizer(prompt, return_tensors="pt").input_ids
        input_ids = input_ids.long() # 移除 from_numpy
        
        text_embeds = model.language_model.embed_tokens(input_ids)
        curr_input = torch.cat([vis_features, text_embeds], dim=1)
        print(f"Prompt: {prompt}")
        print("Output: ", end="", flush=True)
        logits, cache = model.language_model(input_ids=None, inputs_embeds=curr_input, cache=None)
        next_token = torch.argmax(logits[:, -1, :], dim=-1)
        print(processor.decode([int(next_token.item())]), end="", flush=True)
        for i in range(20):
            curr_input = model.language_model.embed_tokens(next_token).unsqueeze(1)
            logits, cache = model.language_model(input_ids=None, inputs_embeds=curr_input, cache=cache)
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            token_id = int(next_token.item())
            if token_id == processor.tokenizer.eos_token_id:
                break
            print(processor.decode([token_id]), end="", flush=True)
            
            


def test_retrieval(model, processor):
    model.eval()
    image = Image.open(requests.get(URL, stream=True).raw).convert('RGB')

    
    # 假设 URL 是本地路径
    # image = Image.open(URL).convert('RGB')
    
    # 修改点: "np" -> "pt"
    pixel_values = processor.image_processor(image, return_tensors="pt").pixel_values
    img = pixel_values.float() # 移除 from_numpy
    
    if img.ndim == 4 and img.shape[1] not in (1, 3):
        img = img.permute(0, 3, 1, 2).contiguous()
    
    # 修改点: "np" -> "pt" 并移除 from_numpy
    q_ids = processor.tokenizer("Caption: What is this?", return_tensors="pt").input_ids.long()
    a_car_ids = processor.tokenizer("A car", return_tensors="pt").input_ids.long()
    a_noise_ids = processor.tokenizer("Noise", return_tensors="pt").input_ids.long()
    
    # 注意：这里需要把数据移动到模型所在的设备 (Accelerator 环境下通常需要这一步，或者依赖 model forward 里的自动转换)
    # 这里的 img, q_ids 等目前在 CPU，如果报错设备不匹配，需要 .to(model.device)
    # 但由于 train_vljepa 里处理了 .to(device)，这里作为一个独立的测试函数，
    # 建议加上设备移动:
    device = next(model.parameters()).device
    img = img.to(device)
    q_ids = q_ids.to(device)
    a_car_ids = a_car_ids.to(device)
    a_noise_ids = a_noise_ids.to(device)

    with torch.no_grad():
        pred_emb = model(img, q_ids)
        target_car = model.y_encoder(a_car_ids)
        target_noise = model.y_encoder(a_noise_ids)
        pred_emb = pred_emb.to(torch.float32)
        target_car = target_car.to(torch.float32)
        target_noise = target_noise.to(torch.float32)
        pred_norm = pred_emb / (pred_emb.norm(dim=-1, keepdim=True) + 1e-6)
        car_norm = target_car / (target_car.norm(dim=-1, keepdim=True) + 1e-6)
        noise_norm = target_noise / (target_noise.norm(dim=-1, keepdim=True) + 1e-6)
        score_car = (pred_norm @ car_norm.T).item()
        score_noise = (pred_norm @ noise_norm.T).item()
    print(f"Similarity to 'A car': {score_car:.4f}")
    print(f"Similarity to 'Noise': {score_noise:.4f}")

def main():
    model_id = r"/hy-tmp/models"
    
    # 移除手动的 .to(device)，交给 train_vljepa 里的 accelerate 处理
    # 如果显存极其紧张，可以在这里先用 cpu 加载，accelerate prepare 时再移动
    print("Loading model...")
    model = VLJEPA(model_id) 
    
    # 手动将模型转换为 bfloat16 (除了 LoRA 层稍后会被初始化)
    model = model.to(dtype=torch.bfloat16)
    
    processor = AutoProcessor.from_pretrained(model_id)
    
    # 启动训练
    train_vljepa(model, lambda: get_overfit_batch(processor), n_epoch=1, lr=1e-4)
    
    # 测试 (需要在测试前 unwap 或者直接用 model，但注意分布式的兼容性)
    # 简单测试建议只在主进程跑
    from accelerate import Accelerator
    if Accelerator().is_main_process:
        # 简单的取回原生模型进行推理
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.eval()
        test_retrieval(raw_model, processor)
def cli():
    test_sanity()

if __name__ == '__main__':
    main()
