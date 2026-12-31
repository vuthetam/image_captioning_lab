import torch
from transformers import AutoTokenizer

from src.shared.cues.dataset import RAGFeatureDataset as FeatureDataset


def load_tokenizer(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


class FeatureCaptionDataset(FeatureDataset):
    """Tokenize raw captions, retaining EOS when truncating long captions."""

    def __init__(self, df, tokenizer, features_path, contexts_path, max_length, top_k,
                 caption_sort_by="itm", **kwargs):
        super().__init__(df, features_path, contexts_path, top_k, caption_sort_by, **kwargs)
        if max_length < 3:
            raise ValueError("max_length must allow BOS, a caption token and EOS.")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, index):
        visual_inputs, contexts, _ = super().__getitem__(index)
        caption = self.dataframe.iloc[index]["raw"]
        caption_token_ids = self.tokenizer.encode(caption, add_special_tokens=False,
                                                  truncation=True, max_length=self.max_length - 2)
        input_ids = [self.tokenizer.bos_token_id, *caption_token_ids, self.tokenizer.eos_token_id]
        padding_length = self.max_length - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * padding_length
        input_ids += [self.tokenizer.pad_token_id] * padding_length
        return visual_inputs, torch.tensor(input_ids), torch.tensor(attention_mask), contexts
