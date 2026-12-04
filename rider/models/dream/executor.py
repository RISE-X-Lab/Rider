"""Arbitrary INPUT-row Dream/DiffuCoder KV reuse with absolute RoPE positions."""
from types import MethodType
import sys
import torch


class DreamExecutor:
    def __init__(self, model, sequence_length):
        if model.training or getattr(model.config, 'model_type', None) != 'Dream':
            raise ValueError('Expected eval-mode pinned Dream architecture')
        if getattr(model.config, 'use_sliding_window', False):
            raise ValueError('Sliding-window Dream is not supported')
        if hasattr(model, '_rider_executor'):
            raise RuntimeError('One active request per model')
        self.model, self.sequence_length = model, sequence_length
        self.blocks = list(model.model.layers)
        self.layer_kv = [None] * len(self.blocks)
        self.originals = [b.self_attn.__dict__.get('forward') for b in self.blocks]
        self.positions = None
        self.closed = False
        model._rider_executor = self
        for index, block in enumerate(self.blocks):
            def forward(attn, hidden_states, attention_mask=None, position_ids=None,
                        past_key_value=None, output_attentions=False, use_cache=False,
                        cache_position=None, position_embeddings=None, _index=index, **kwargs):
                if isinstance(attention_mask, torch.Tensor) or past_key_value is not None or output_attentions or use_cache:
                    raise ValueError('Rider owns unpadded bidirectional KV; no external cache/mask')
                return self._attention(_index, attn, hidden_states, position_ids, position_embeddings)
            block.self_attn.forward = MethodType(forward, block.self_attn)

    def _attention(self, index, attn, hidden, position_ids, embeddings):
        b, n, _ = hidden.shape
        q = attn.q_proj(hidden).view(b,n,attn.num_heads,attn.head_dim).transpose(1,2)
        k = attn.k_proj(hidden).view(b,n,attn.num_key_value_heads,attn.head_dim).transpose(1,2)
        v = attn.v_proj(hidden).view(b,n,attn.num_key_value_heads,attn.head_dim).transpose(1,2)
        if embeddings is None:
            embeddings = attn.rotary_emb(v, position_ids)
        module = sys.modules[type(attn).__module__]
        q, k = module.apply_rotary_pos_emb(q, k, *embeddings)
        if self.layer_kv[index] is None:
            shape = (b, attn.num_key_value_heads, self.sequence_length, attn.head_dim)
            self.layer_kv[index] = (k.new_empty(shape), v.new_empty(shape))
        keys, values = self.layer_kv[index]
        keys.index_copy_(-2, self.positions, k)
        values.index_copy_(-2, self.positions, v)
        keys = module.repeat_kv(keys, attn.num_key_value_groups)
        values = module.repeat_kv(values, attn.num_key_value_groups)
        result = torch.nn.functional.scaled_dot_product_attention(
            q.contiguous(), keys.contiguous(), values.contiguous(), dropout_p=0., is_causal=False)
        result = result.transpose(1,2).contiguous().view(b,n,attn.hidden_size)
        return attn.o_proj(result), None, None

    @torch.inference_mode()
    def forward(self, tokens, positions):
        if self.closed or tokens.shape != (1,self.sequence_length):
            raise ValueError('Closed request or wrong token shape')
        if positions.ndim != 1 or positions.dtype != torch.long or positions.device != tokens.device or not positions.numel():
            raise ValueError('Nonempty absolute long positions required')
        if self.layer_kv[0] is None and not torch.equal(positions,torch.arange(self.sequence_length,device=tokens.device)):
            raise ValueError('First forward must initialize all rows in source order')
        self.positions = positions
        try:
            return self.model(tokens.index_select(1,positions), attention_mask='full',
                position_ids=positions.unsqueeze(0), cache_position=positions,
                use_cache=False, return_dict=True).logits
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        for block, original in zip(self.blocks,self.originals):
            if original is None:
                del block.self_attn.forward
            else:
                block.self_attn.forward = original
        del self.model._rider_executor
        self.layer_kv.clear()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
