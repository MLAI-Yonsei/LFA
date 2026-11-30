"""LFA encoder classes for feature extraction without a Dassl dependency."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LFA_ABL = ""
TEXT_FIXED_W = False

class TextEncoder(nn.Module):
    def __init__(self, clip_model, width, output_dim):
        super().__init__()
        scale = width ** -0.5
        self.transformer = clip_model.transformer.float()   # NOTE: half asserts on softmax function
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.dtype = clip_model.dtype
        # self.textual_projection = clip_model.text_projection

        self.Q_self = nn.Linear(width, output_dim, bias=False)
        self.K_self = nn.Linear(width, output_dim, bias=False)
        self.V_self = nn.Linear(width, output_dim, bias=False)

        self.K_cross = nn.Linear(width, output_dim, bias=False)
        self.V_cross = nn.Linear(width, output_dim, bias=False)

        self.V_self.weight = nn.Parameter(clip_model.text_projection.t())
        self.V_cross.weight = nn.Parameter(clip_model.text_projection.t())

        self.softmax_cross = nn.Softmax(dim=2)
        self.softmax_self = nn.Softmax(dim=1)
        self.scaler = np.sqrt(output_dim)
        if LFA_ABL == 'text_static':
            # Registered here (before build_optimizer) so model.parameters()
            # includes them; zeros = uniform start. No RNG is consumed.
            n_layer = clip_model.transformer.layers
            self.w_self = nn.Parameter(torch.zeros(n_layer))
            self.w_cross = nn.Parameter(torch.zeros(n_layer))

    def fixed_layer_weights(self, branch, n_layer, device):
        # (n_layer,) float32 layer weights, independent of image and prompt.
        if LFA_ABL == 'text_uniform':
            return torch.full((n_layer,), 1.0 / n_layer, dtype=torch.float32, device=device)
        w = self.w_self if branch == 'self' else self.w_cross
        assert w.shape[0] == n_layer, (w.shape, n_layer)
        return torch.softmax(w.float(), dim=0)

    def forward(self, tokenized_text):
        out_list = []
        x = self.token_embedding(tokenized_text).type(self.dtype)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        for i in range(self.transformer.layers):
            x = self.transformer.resblocks[i](x.float())    # NOTE: half asserts on softmax function
            # print(f"LOG::TYPEs {x.dtype}")
            tmp = x.permute(1, 0, 2)            # LND -> NLD
            out_list.append(tmp)
        text_features = torch.stack(out_list)
        text_features = self.ln_final(text_features).type(self.dtype)
        # text_features = torch.einsum('abcd,de->abce', text_features, self.textual_projection)
        return text_features

    def cross_attention(self, text_features, image_Q):
        # n_layer, n_prompt, width
        x = text_features.permute(1, 0, 2)  # n_prompt, n_layer, width
        if TEXT_FIXED_W:
            n_prompt, n_layer = x.shape[0], x.shape[1]
            attn_prob = self.fixed_layer_weights('cross', n_layer, x.device).view(
                1, 1, n_layer).expand(image_Q.shape[0], n_prompt, n_layer)   # batch_size, n_prompt, n_layer
            V = self.V_cross(x)                                               # n_prompt, n_layer, d_model
            return torch.einsum('abc,bcd->abd', attn_prob, V)                 # batch_size, n_prompt, d_model
        Q = image_Q                  # batch_size, d_model
        # print(f"LOG::text_Q.shape: {Q.shape}")
        K = self.K_cross(x).permute(0, 2, 1)      # n_prompt, d_model, n_layer
        # print(f"LOG::text_K.shape: {K.shape}")
        V = self.V_cross(x)                       # n_prompt, n_layer, d_model
        # print(f"LOG::text_V.shape: {V.shape}")
        attn_score = torch.einsum('ab,cbd->acd',Q,K) / self.scaler    # batch_size, n_prompt, n_layer
        attn_prob = self.softmax_cross(attn_score.float())
        attn_value = torch.einsum('abc,bcd->abd',attn_prob,V)         # batch_size, n_prompt, d_model
        return attn_value

    def self_attention(self, text_features):
        x = text_features.permute(1, 0, 2)      # n_prompt, n_layer, width
        if TEXT_FIXED_W:
            n_prompt, n_layer = x.shape[0], x.shape[1]
            attn_prob = self.fixed_layer_weights('self', n_layer, x.device).view(
                1, n_layer).expand(n_prompt, n_layer)                         # n_prompt, n_layer
            V = self.V_self(x)                                                # n_prompt, n_layer, d_model
            return torch.einsum('ab,abc->ac', attn_prob, V)                   # n_prompt, d_model
        Q = self.Q_self(x)[:,-1,:].squeeze(1)        # n_prompt, 1, d_model -> batch_size, d_model
        # print(f"LOG::image_Q.shape: {Q.shape}")
        K = self.K_self(x).permute(0, 2, 1)          # n_prompt, d_model, n_layer
        # print(f"LOG::image_K.shape: {K.shape}")
        V = self.V_self(x)                           # n_prompt, n_layer, d_model
        # print(f"LOG::image_V.shape: {V.shape}")
        attn_score = torch.einsum('ab,abd->ad',Q,K) / self.scaler   # n_prompt, n_layer
        attn_prob = self.softmax_self(attn_score.float())
        attn_value = torch.einsum('ab,abc->ac',attn_prob,V)         # n_prompt, d_model
        return attn_value

class ImageEncoder(nn.Module):
    def __init__(self, clip_model, width, output_dim):
        super().__init__()
        scale = width ** -0.5
        self.conv1 = clip_model.visual.conv1
        self.transformer = clip_model.visual.transformer
        self.class_embedding = clip_model.visual.class_embedding
        self.positional_embedding = clip_model.visual.positional_embedding
        self.ln_pre = clip_model.visual.ln_pre
        self.ln_post = clip_model.visual.ln_post
        self.dtype = clip_model.dtype
        # self.visual_projection = clip_model.visual.proj
        self.Q = nn.Linear(width, output_dim, bias=False)
        self.K = nn.Linear(width, output_dim, bias=False)
        self.V = nn.Linear(width, output_dim, bias=False)

        self.V.weight = nn.Parameter(clip_model.visual.proj.t())

        self.softmax = nn.Softmax(dim=1)
        self.scaler = np.sqrt(output_dim)


    def forward(self, x: torch.Tensor):
        out_list = []

        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)   # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)                      # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype) +
                    torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)          # NLD -> LND
        for i in range(self.transformer.layers):
            x = self.transformer.resblocks[i](x.float())
            tmp = x.permute(1, 0, 2)    # LND -> NLD
            tmp = tmp[:, 0, :]
            out_list.append(self.ln_post(tmp))
        image_features = torch.stack(out_list)
        # image_features = torch.einsum('abc,cd->abd', image_features, self.visual_projection)
        return image_features

    def self_attention(self, image_features):
        x = image_features.permute(1, 0, 2)     # batch_size, n_layer, width
        Q = self.Q(x)[:,-1,:].squeeze(1)        # batch_size, 1, d_model -> batch_size, d_model
        # print(f"LOG::image_Q.shape: {Q.shape}")
        K = self.K(x).permute(0, 2, 1)          # batch_size, d_model, n_layer
        # print(f"LOG::image_K.shape: {K.shape}")
        V = self.V(x)                           # batch_size, n_layer, d_model
        # print(f"LOG::image_V.shape: {V.shape}")
        attn_score = torch.einsum('ab,abd->ad',Q,K) / self.scaler   # batch_size, n_layer
        attn_prob = self.softmax(attn_score.float())
        attn_value = torch.einsum('ab,abc->ac',attn_prob,V)         # batch_size, d_model
        return attn_value, Q
