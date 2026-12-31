"""Generate test captions from patches fused with CLIP cues or retrieved captions."""
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.shared.cues.dataset import RAGFeatureDataset as FeatureDataset, collate_cue_batch
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.viccap_llm.inference import generate_captions
from src.shared.checkpoint import load_checkpoint
from src.viccap_llm.dataset import load_tokenizer
from src.viccap_llm.model import SemanticCueFusionCaptioner, build_model_config, validate_model_config
from src.shared.inference_log import InferenceTimer, save_inference_log
from src.shared.config import (
    SEED, KB_NAME, RETRIEVAL_OPENCLIP_MODEL_ID,
    BATCH_SIZE, BEAM_SIZE, BEST_CHECKPOINT_PATH,
    CUE_TEXT_BATCH_SIZE, FUSION_CONTEXT_TYPE, FUSION_CUE_COLUMNS, FUSION_CUE_TYPES,
    MAX_LENGTH, NUM_WORKERS, PREDICTIONS_PATH,
    RUN_MODE, TEST_DF_PATH, TEST_I2T_PATH, TEST_VISUAL_FEATURES_PATH,
    TEXT_RAG_CAPTION_SORT_BY, CONTEXT_TOP_K, VISUAL_ENCODER_MODEL_ID,
)
from src.shared.utils import log_reproducibility, setup_reproducibility


def main() -> None:
    setup_reproducibility(SEED)
    accelerator = Accelerator()
    log_reproducibility(accelerator, SEED)
    test_df = pd.read_parquet(TEST_DF_PATH)
    dataset = FeatureDataset(
        test_df, TEST_VISUAL_FEATURES_PATH, TEST_I2T_PATH,
        CONTEXT_TOP_K, TEXT_RAG_CAPTION_SORT_BY,
        fusion_context_type=FUSION_CONTEXT_TYPE, cue_columns=FUSION_CUE_COLUMNS,
    )
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, collate_fn=collate_cue_batch,
    )
    if not BEST_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {BEST_CHECKPOINT_PATH}")
    with accelerator.main_process_first():
        cue_encoder = CachedCLIPCueEncoder(VISUAL_ENCODER_MODEL_ID, accelerator.device, CUE_TEXT_BATCH_SIZE)
    model_config = build_model_config(dataset.feature_shape[-1], cue_encoder.output_dim)
    model = SemanticCueFusionCaptioner(**model_config["model_kwargs"], load_pretrained=False)
    tokenizer = load_tokenizer(model_config["model_kwargs"]["decoder_model_id"])
    epoch, _, _, metadata = load_checkpoint(BEST_CHECKPOINT_PATH, model, return_metadata=True)
    saved_model_config = metadata["model_config"]
    validate_model_config(saved_model_config, dict(
        pipeline="viccap_llm", model_kwargs=model_config["model_kwargs"],
        visual_encoder_model=VISUAL_ENCODER_MODEL_ID, retrieval_model=RETRIEVAL_OPENCLIP_MODEL_ID,
        kb_name=KB_NAME, fusion_context_type=FUSION_CONTEXT_TYPE,
        fusion_cue_types=list(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != "captions" else None,
        top_k=CONTEXT_TOP_K, caption_sort_by=TEXT_RAG_CAPTION_SORT_BY, include_cls_token=False,
    ))
    accelerator.print(
        f"ViCCap LLM; run mode={RUN_MODE}; epoch={epoch}; KB={KB_NAME}; CLIP Text={VISUAL_ENCODER_MODEL_ID}; "
        f"context={FUSION_CONTEXT_TYPE}; "
        f"cue types={','.join(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != 'captions' else 'n/a'}; "
        f"sort={TEXT_RAG_CAPTION_SORT_BY}; top K captions={CONTEXT_TOP_K}; "
        f"fusion layers={saved_model_config['model_kwargs']['fusion_layers']}; cache=lazy CPU RAM per process"
    )
    model, loader = accelerator.prepare(model, loader)
    inference_timer = InferenceTimer(accelerator)
    inference_timer.start()
    captions = generate_captions(
        model, loader, tokenizer, BEAM_SIZE, MAX_LENGTH, accelerator, cue_encoder, show_progress=True,
        include_cls_token=False,
    )
    total_generation_seconds = inference_timer.stop()
    if accelerator.is_main_process:
        predictions = [
            {
                "imgid": int(imgid),
                "cocoid": int(cocoid),
                "caption": " ".join(captions[int(imgid)]),
            }
            for imgid, cocoid in test_df[["imgid", "cocoid"]].itertuples(index=False, name=None)
        ]
        PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        PREDICTIONS_PATH.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
        accelerator.print(f"Saved {len(predictions):,} captions to {PREDICTIONS_PATH}")
        save_inference_log(
            ROOT_DIR / "inference_log.json",
            metadata={
                "pipeline": "viccap_llm", "run_mode": RUN_MODE, "seed": SEED, "kb_name": KB_NAME,
                "checkpoint_path": str(BEST_CHECKPOINT_PATH), "checkpoint_epoch": epoch,
                "test_df_path": str(TEST_DF_PATH), "visual_features_path": str(TEST_VISUAL_FEATURES_PATH),
                "contexts_path": str(TEST_I2T_PATH), "decoder_model_id": saved_model_config["model_kwargs"]["decoder_model_id"],
                "predictions_path": str(PREDICTIONS_PATH), "visual_encoder_model": VISUAL_ENCODER_MODEL_ID,
                "generation_config": {
                    "batch_size_per_gpu": BATCH_SIZE, "num_workers": NUM_WORKERS,
                    "beam_size": BEAM_SIZE, "max_length": MAX_LENGTH, "length_penalty": 1.0,
                    "top_k": CONTEXT_TOP_K, "caption_sort_by": TEXT_RAG_CAPTION_SORT_BY,
                    "fusion_context_type": FUSION_CONTEXT_TYPE,
                    "fusion_cue_types": list(FUSION_CUE_TYPES) if FUSION_CONTEXT_TYPE != "captions" else None,
                    "fusion_layers": saved_model_config["model_kwargs"]["fusion_layers"], "cue_text_batch_size": CUE_TEXT_BATCH_SIZE,
                },
                "runtime": {
                    "python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "num_processes": accelerator.num_processes, "mixed_precision": accelerator.mixed_precision,
                    "gpu_name": torch.cuda.get_device_name(accelerator.device) if accelerator.device.type == "cuda" else None,
                    "num_gpus": accelerator.num_processes if accelerator.device.type == "cuda" else 0,
                },
                "measurement_scope": "generation_with_precomputed_features_and_contexts",
                "cache_policy": "lazy_cpu_per_process_initially_empty", "warmup_batches": 0,
            },
            total_generation_seconds=total_generation_seconds, num_images=len(captions),
        )
        accelerator.print(f"Generation time={total_generation_seconds:.3f}s; log={ROOT_DIR / 'inference_log.json'}")
    accelerator.wait_for_everyone()
    sys.stdout.flush()
    accelerator.end_training()


if __name__ == "__main__":
    main()
