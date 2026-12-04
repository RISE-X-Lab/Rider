"""Compact LLaDA execution with per-layer K/V at absolute token positions."""

from types import MethodType

import torch


class LLaDAExecutor:
    """One request per context. Skipped positions retain K/V; active queries attend to all positions.

    K is stored *after* RoPE. Arbitrary position subsets must use their original
    positions, rather than the contiguous-tail offsets of an autoregressive cache.
    """

    def __init__(self, model, sequence_length: int):
        from .vendor.modeling_llada_fast import LLaDALlamaBlock, LLaDAModelLM

        if not isinstance(model, LLaDAModelLM):
            raise TypeError("Load the bundled LLaDAModelLM; generic AutoModel backends are not supported")
        cfg = model.model.config
        if model.training or not cfg.rope or cfg.alibi or cfg.block_group_size != 1:
            raise ValueError("Expected eval-mode LLaDA with RoPE and block_group_size=1")
        if len({p.device for p in model.parameters()}) != 1:
            raise ValueError("This executor supports a model on one device")
        if hasattr(model, "_rider_executor"):
            raise RuntimeError("Model already has an active Rider request")
        self.blocks = list(model.model.transformer.blocks)
        if not all(isinstance(b, LLaDALlamaBlock) for b in self.blocks):
            raise ValueError("Only LLaDA llama blocks are supported")
        self.model = model
        self.sequence_length = sequence_length
        self.layer_kv = [None] * len(self.blocks)
        self.positions = None
        self.closed = False
        self.originals = [b.__dict__.get("attention") for b in self.blocks]
        model._rider_executor = self
        for index, block in enumerate(self.blocks):

            def attention(
                block,
                q,
                k,
                v,
                mask=None,
                attention_bias=None,
                layer_past=None,
                use_cache=False,
                replace_position=None,
                _index=index,
            ):
                if any(arg is not None for arg in (mask, attention_bias, layer_past, replace_position)) or use_cache:
                    raise ValueError("Rider attention owns its cache and expects unpadded inputs")
                return self._attention(_index, block, q, k, v), None

            block.attention = MethodType(attention, block)

    def _attention(self, index, block, q, k, v):
        batch, rows, width = q.shape
        cfg = block.config
        dtype = k.dtype
        if block.q_norm is not None and block.k_norm is not None:
            q = block.q_norm(q).to(dtype=dtype)
            k = block.k_norm(k).to(dtype=dtype)
        head_dim = width // cfg.n_heads
        q = q.view(batch, rows, cfg.n_heads, head_dim).transpose(1, 2)
        k = k.view(batch, rows, cfg.effective_n_kv_heads, head_dim).transpose(1, 2)
        v = v.view(batch, rows, cfg.effective_n_kv_heads, head_dim).transpose(1, 2)

        rotary = block.rotary_emb
        with torch.autocast(q.device.type, enabled=False):
            q_rot, k_rot = (q.float(), k.float()) if cfg.rope_full_precision else (q, k)
            sin, cos = rotary.get_rotary_embedding(self.sequence_length, q.device)
            sin = sin.index_select(-2, self.positions).type_as(q_rot)
            cos = cos.index_select(-2, self.positions).type_as(q_rot)
            q_rot = rotary.apply_rotary_pos_emb(sin, cos, q_rot).type_as(q)
            k_rot = rotary.apply_rotary_pos_emb(sin, cos, k_rot).type_as(k)

        if self.layer_kv[index] is None:
            shape = (batch, cfg.effective_n_kv_heads, self.sequence_length, head_dim)
            self.layer_kv[index] = (k.new_empty(shape), v.new_empty(shape))
        keys, values = self.layer_kv[index]
        keys.index_copy_(-2, self.positions, k_rot)
        values.index_copy_(-2, self.positions, v)
        attention = block._scaled_dot_product_attention(q_rot, keys, values, dropout_p=0.0, is_causal=False)
        return block.attn_out(attention.transpose(1, 2).contiguous().view(batch, rows, width))

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.closed:
            raise RuntimeError("Executor is closed")
        if tokens.shape != (1, self.sequence_length):
            raise ValueError("Expected one unpadded sequence of the configured length")
        if positions.ndim != 1 or positions.dtype != torch.long or positions.device != tokens.device:
            raise ValueError("positions must be a 1-D long tensor on the input device")
        if not positions.numel():
            raise ValueError("At least one active position is required")
        if self.layer_kv[0] is None:
            expected = torch.arange(self.sequence_length, device=tokens.device)
            if not torch.equal(positions.sort().values, expected):
                raise ValueError("The first forward must initialize every position")
        self.positions = positions
        try:
            return self.model(tokens.index_select(1, positions), use_cache=False, return_dict=True).logits
        except Exception:
            # A failed layer may have partly updated K/V; never reuse that request.
            self.close()
            raise

    def close(self):
        if not self.closed:
            for block, original in zip(self.blocks, self.originals):
                if original is None:
                    del block.attention
                else:
                    block.attention = original
            del self.model._rider_executor
            self.layer_kv.clear()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
