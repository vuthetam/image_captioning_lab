import torch
from torch import Tensor, nn
from transformers import GPT2Config, GPT2LMHeadModel

from src.shared import config
from src.shared.cues.fusion import SemanticCueFusionEncoder


def build_model_config(visual_feature_dim, cue_feature_dim):
    model_kwargs = dict(
        nheads=config.NHEADS, dropout=config.DROPOUT, decoder_model_id=config.GPT2_MODEL_ID,
        visual_feature_dim=visual_feature_dim, cue_feature_dim=cue_feature_dim, fusion_layers=config.CUE_FUSION_NLAYERS,
    )
    return {
        "pipeline": "viccap_llm", "seed": config.SEED, "model_kwargs": model_kwargs,
        "visual_encoder_model": config.VISUAL_ENCODER_MODEL_ID,
        "retrieval_model": config.RETRIEVAL_OPENCLIP_MODEL_ID,
        "kb_name": config.KB_NAME,
        "fusion_context_type": config.FUSION_CONTEXT_TYPE,
        "fusion_cue_types": list(config.FUSION_CUE_TYPES) if config.FUSION_CONTEXT_TYPE != "captions" else None,
        "top_k": config.CONTEXT_TOP_K, "caption_sort_by": config.TEXT_RAG_CAPTION_SORT_BY,
        "include_cls_token": False,
    }


def validate_model_config(saved, expected):
    for key, value in expected.items():
        if key not in saved or saved[key] != value:
            raise ValueError(f"Checkpoint configuration differs for {key}; use its training configuration.")
class SemanticCueFusionCaptioner(SemanticCueFusionEncoder):
    def __init__(self, nheads: int, dropout: float, visual_feature_dim: int,
                 cue_feature_dim: int, decoder_model_id: str, fusion_layers: int = 1,
                 load_pretrained: bool = True):
        config = GPT2Config.from_pretrained(decoder_model_id)
        config.add_cross_attention = True
        if nheads < 1 or config.n_embd % nheads != 0:
            raise ValueError("GPT-2 hidden size must be divisible by the number of fusion attention heads.")
        super().__init__(visual_feature_dim, cue_feature_dim, config.n_embd, nheads, dropout, fusion_layers)
        if load_pretrained:
            self.decoder = GPT2LMHeadModel.from_pretrained(decoder_model_id, config=config)
        else:
            self.decoder = GPT2LMHeadModel(config)
        self.decoder.requires_grad_(False)
        for block in self.decoder.transformer.h:
            block.crossattention.requires_grad_(True)
            block.ln_cross_attn.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.decoder.eval()
        for block in self.decoder.transformer.h:
            block.crossattention.train(mode)
            block.ln_cross_attn.train(mode)
        return self

    def encode_memory(self, visual_inputs: Tensor, cue_features: Tensor,
                      cue_attention_mask: Tensor, include_cls_token: bool = False) -> Tensor:
        memory, _, _ = self.encode_fusion(
            visual_inputs, cue_features, cue_attention_mask,
            include_cls_token=include_cls_token,
        )
        return memory

    def forward(self, visual_inputs: Tensor, input_ids: Tensor, attention_mask: Tensor,
                cue_features: Tensor, cue_attention_mask: Tensor,
                include_cls_token: bool = False):
        memory = self.encode_memory(
            visual_inputs, cue_features, cue_attention_mask,
            include_cls_token=include_cls_token,
        )
        labels = input_ids.masked_fill(attention_mask == 0, -100)
        return self.decoder(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels,
            encoder_hidden_states=memory, use_cache=False,
        )

    @torch.no_grad()
    def generate(self, memory, tokenizer, beam_size, max_length, length_penalty=1.0):
        if not 2 <= max_length <= self.decoder.config.n_positions:
            raise ValueError("max_length must fit GPT-2's position limit and include BOS and EOS.")
        input_ids = torch.full((memory.size(0), 1), tokenizer.bos_token_id, dtype=torch.long, device=memory.device)
        sequences = self.decoder.generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids), encoder_hidden_states=memory,
            num_beams=beam_size, do_sample=False, max_new_tokens=max_length - 1,
            length_penalty=length_penalty, bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
        # Equal widths are required when gathering sequences from different GPUs.
        padded_sequences = nn.functional.pad(
            sequences, (0, max_length - sequences.size(1)), value=tokenizer.pad_token_id,
        )
        return padded_sequences
