from typing import Iterable

import torch
from accelerate import Accelerator
from torch import nn
from tqdm.auto import tqdm

from src.shared.cues.encoder import CachedCLIPCueEncoder


@torch.no_grad()
def generate_captions(
    model: nn.Module, dataloader: Iterable, tokenizer, beam_size: int,
    max_length: int, accelerator: Accelerator, cue_encoder: CachedCLIPCueEncoder,
    length_penalty: float = 1.0, show_progress: bool = False,
    include_cls_token: bool = False,
) -> dict[int, list[str]]:
    model.eval()
    base_model = accelerator.unwrap_model(model)
    captions = {}
    iterator = tqdm(dataloader, disable=not (show_progress and accelerator.is_local_main_process),
                    leave=False, miniters=5, desc="Generating ViCCap LLM")
    for visual_inputs, cues, image_ids in iterator:
        visual_inputs = visual_inputs.to(accelerator.device)
        image_ids = image_ids.to(accelerator.device)
        cue_features, cue_mask = cue_encoder.encode(cues)
        with accelerator.autocast():
            memory = base_model.encode_memory(
                visual_inputs, cue_features, cue_mask,
                include_cls_token=include_cls_token,
            )
            sequences = base_model.generate(
                memory, tokenizer, beam_size, max_length, length_penalty,
            )
        gathered_ids, gathered_sequences = accelerator.gather_for_metrics((image_ids, sequences))
        if accelerator.is_main_process:
            for image_id, token_ids in zip(gathered_ids.tolist(), gathered_sequences.tolist()):
                captions[int(image_id)] = tokenizer.decode(token_ids, skip_special_tokens=True).split()
    return captions
