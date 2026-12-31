"""Offline GPT-2 integration using tiny models and one-batch fixtures."""

import copy
import importlib
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from accelerate import Accelerator
import h5py
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from src.shared import config
from src.shared.cues.dataset import collate_cue_batch
from src.shared.checkpoint import (
    load_checkpoint, save_epoch_checkpoint,
)
from src.viccap_llm.dataset import FeatureCaptionDataset
from src.viccap_llm.engine import _step, train_one_epoch
from src.viccap_llm.inference import generate_captions
from src.viccap_llm.inference_online import generate_captions_online
from src.viccap_llm.model import SemanticCueFusionCaptioner, validate_model_config


def tokenizer():
    backend = Tokenizer(WordLevel({"<eos>": 0, "a": 1, "cat": 2, "sleeps": 3}, unk_token="<eos>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<eos>", eos_token="<eos>", pad_token="<eos>")


def model_kwargs():
    return dict(nheads=2, dropout=0, visual_feature_dim=6, cue_feature_dim=8,
                decoder_model_id="offline-tiny")


class CueEncoder:
    output_dim = 8
    cache = {}

    def encode(self, cues):
        return torch.ones(len(cues), 2, 8), torch.ones(len(cues), 2, dtype=torch.long)


def batch():
    return (torch.randn(2, 4, 6), torch.tensor([[0, 1, 2, 0, 0, 0], [0, 1, 2, 3, 1, 0]]),
            torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]), [["cat"], ["cat"]])


class GPT2CaptionerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(7)
        self.config = GPT2Config(vocab_size=4, n_positions=16, n_embd=16, n_layer=1, n_head=2,
                                 bos_token_id=0, eos_token_id=0, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
        self.config_patch = patch("src.viccap_llm.model.GPT2Config.from_pretrained",
                                  side_effect=lambda *args, **kwargs: copy.deepcopy(self.config))
        self.config_loader = self.config_patch.start()
        self.addCleanup(self.config_patch.stop)
        self.model = SemanticCueFusionCaptioner(**model_kwargs(), load_pretrained=False)
        self.tokenizer = tokenizer()

    def test_native_loss_shifts_once_and_keeps_true_eos(self):
        self.model.eval()
        visual, ids, mask, _ = batch()
        features, cue_mask = CueEncoder().encode([[], []])
        output = self.model(visual, ids, mask, features, cue_mask)
        labels = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        expected = F.cross_entropy(output.logits[:, :-1].reshape(-1, 4), labels.reshape(-1))
        torch.testing.assert_close(output.loss, expected)
        self.assertEqual((labels == 0).sum().item(), 2)
        loss_sum, count = _step(self.model, (visual, ids, mask, [[], []]), CueEncoder(), torch.device("cpu"))
        self.assertEqual(count.item(), 8)
        torch.testing.assert_close(loss_sum, expected * count)

    def test_token_weighting_matches_global_batch_gradients(self):
        self.model.eval()
        visual, input_ids, attention_mask, cues = batch()
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        loss_sum, token_count = _step(self.model, (visual, input_ids, attention_mask, cues),
                                      CueEncoder(), torch.device("cpu"))
        expected = torch.autograd.grad(loss_sum / token_count, parameters)
        local_gradients = []
        for index in range(2):
            local_batch = (visual[index:index + 1], input_ids[index:index + 1],
                           attention_mask[index:index + 1], cues[index:index + 1])
            local_sum, _ = _step(self.model, local_batch, CueEncoder(), torch.device("cpu"))
            # Simulate each rank's loss, followed by DDP's gradient average.
            local_gradients.append(torch.autograd.grad(local_sum / token_count * 2, parameters))
        for target, first, second in zip(expected, *local_gradients):
            torch.testing.assert_close((first + second) / 2, target, atol=2e-6, rtol=2e-4)

    def test_empty_and_mixed_cues_keep_loss_and_gradients_finite(self):
        visual, input_ids, attention_mask, _ = batch()
        for cue_mask in (torch.empty(2, 0), torch.zeros(2, 2), torch.tensor([[1, 1], [0, 0]])):
            with self.subTest(mask=cue_mask.tolist()):
                self.model.zero_grad(set_to_none=True)
                cue_features = torch.randn(2, cue_mask.size(1), 8)
                outputs = self.model(visual, input_ids, attention_mask, cue_features, cue_mask)
                self.assertTrue(torch.isfinite(outputs.loss))
                outputs.loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))

    def test_online_and_precomputed_generation_match_for_same_features(self):
        self.model.eval()
        visual, _, _, cues = batch()
        accelerator = Accelerator(cpu=True)
        image_ids = torch.tensor([7, 8])
        offline = generate_captions(self.model, [(visual, cues, image_ids)], self.tokenizer,
                                    2, 6, accelerator, CueEncoder())
        retriever = unittest.mock.Mock()
        retriever.retrieve.return_value = [[{"caption": "cat"}], [{"caption": "cat"}]]
        image_inputs = dict(visual_pixels=visual, retrieval_pixels=torch.ones(2, 4))
        online = generate_captions_online(
            self.model, [(image_inputs, image_ids)], self.tokenizer, torch.nn.Identity(),
            torch.nn.Identity(), retriever, CueEncoder(), {7: "7.jpg", 8: "8.jpg"}, accelerator,
            beam_size=2, max_length=6, show_progress=False, fusion_context_type="captions",
        )
        self.assertEqual(online, offline)

    def test_one_batch_updates_cross_attention_and_upstream_only(self):
        accelerator = Accelerator(cpu=True)
        before = {name: parameter.detach().clone() for name, parameter in self.model.named_parameters()}
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=.01)
        loader = DataLoader(list(zip(*batch())), batch_size=2, num_workers=0, collate_fn=collate_cue_batch)
        loss = train_one_epoch(self.model, loader, optimizer, accelerator, CueEncoder())
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        changed = []
        for name, parameter in self.model.named_parameters():
            if name.startswith("decoder."):
                expected = ".crossattention." in name or ".ln_cross_attn." in name
                self.assertEqual(parameter.requires_grad, expected, name)
                if not expected:
                    self.assertIsNone(parameter.grad, name)
                    torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
            if not torch.equal(parameter, before[name]):
                changed.append(name)
        for prefix in ("decoder.transformer.h.0.crossattention", "decoder.transformer.h.0.ln_cross_attn",
                       "visual_projector", "cue_projector", "fusion"):
            self.assertTrue(any(name.startswith(prefix) for name in changed), prefix)
        self.assertFalse(self.model.decoder.transformer.h[0].attn.training)
        self.assertTrue(self.model.decoder.transformer.h[0].crossattention.training)

    def test_fusion_matches_gpt2_hidden_size(self):
        self.assertEqual(self.model.visual_projector[0].out_features, self.config.n_embd)
        self.assertEqual(self.model.cue_projector[0].out_features, self.config.n_embd)
        self.assertEqual(self.model.fusion[0].attention.embed_dim, self.config.n_embd)
        memory = self.model.encode_memory(torch.randn(2, 4, 6), torch.randn(2, 2, 8), torch.ones(2, 2))
        self.assertEqual(memory.shape, (2, 3, self.config.n_embd))
        with self.assertRaisesRegex(ValueError, "divisible"):
            SemanticCueFusionCaptioner(**dict(model_kwargs(), nheads=3), load_pretrained=False)

    def test_generate_uses_memory_for_every_beam_and_cached_step(self):
        self.model.eval()
        memory = torch.randn(2, 3, 16)
        calls = []

        def capture(module, args, kwargs):
            calls.append(kwargs["encoder_hidden_states"].detach().clone())

        with patch.object(self.model.decoder.config, "eos_token_id", None):
            handle = self.model.decoder.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                sequences = self.model.generate(memory, self.tokenizer, 2, 6)
            finally:
                handle.remove()
        self.assertEqual(sequences.shape, (2, 6))
        self.assertGreater(len(calls), 1)
        for received in calls:
            torch.testing.assert_close(received, memory.repeat_interleave(2, dim=0))

    def test_early_eos_is_padded_to_gather_width(self):
        self.model.eval()
        with torch.no_grad():
            self.model.decoder.lm_head.weight.zero_()
        sequences = self.model.generate(torch.randn(2, 3, 16), self.tokenizer, 1, 6)
        self.assertEqual(sequences.tolist(), [[0] * 6, [0] * 6])

    def test_new_cross_attention_preserves_pretrained_backbone(self):
        with tempfile.TemporaryDirectory() as tmp:
            pretrained = GPT2LMHeadModel(copy.deepcopy(self.config))
            pretrained.save_pretrained(tmp)
            kwargs = model_kwargs()
            kwargs["decoder_model_id"] = tmp
            self.config_patch.stop()
            model = SemanticCueFusionCaptioner(**kwargs)
            for name, value in pretrained.state_dict().items():
                torch.testing.assert_close(model.decoder.state_dict()[name], value, rtol=0, atol=0)

    def test_checkpoint_roundtrip_loads_weights_into_existing_model(self):
        self.model.eval()
        model_config = dict(pipeline="viccap_llm", model_kwargs=model_kwargs())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "epoch_01.pth"
            save_epoch_checkpoint(path, self.model, 1, 1.25, model_config, None, 42, Accelerator(cpu=True))
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(set(checkpoint), {"epoch", "train_loss", "model_state_dict", "model_config", "seed"})
            restored = SemanticCueFusionCaptioner(**model_kwargs(), load_pretrained=False)
            epoch, loss, _, metadata = load_checkpoint(path, restored, return_metadata=True)
            self.assertEqual(epoch, 1)
            self.assertEqual(loss, 1.25)
            self.assertEqual(metadata["model_config"], model_config)
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)

    def test_raw_caption_tokenization_truncation_and_one_batch_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            features, contexts = Path(tmp) / "features.h5", Path(tmp) / "contexts.parquet"
            with h5py.File(features, "w") as handle:
                handle["imgids"] = [7, 8]
                handle["features"] = torch.randn(2, 4, 6).numpy()
            pd.DataFrame(dict(imgid=[7, 8], captions=[["cat"], ["cat"]])).to_parquet(contexts)
            df = pd.DataFrame(dict(imgid=[7, 8], raw=["a cat", "a cat sleeps a cat sleeps"],
                                   tokens=[["wrong"], ["wrong"]]))
            dataset = FeatureCaptionDataset(df, self.tokenizer, features, contexts, 6, 1,
                                                "clip", fusion_context_type="captions")
            try:
                short, long = dataset[0], dataset[1]
                self.assertEqual(short[1].tolist(), [0, 1, 2, 0, 0, 0])
                self.assertEqual(short[2].tolist(), [1, 1, 1, 1, 0, 0])
                self.assertEqual(long[1].tolist(), [0, 1, 2, 3, 1, 0])
                inference_samples = [(short[0], short[3], 7), (long[0], long[3], 8)]
                loader = DataLoader(inference_samples, batch_size=2, num_workers=0, collate_fn=collate_cue_batch)
                predictions = generate_captions(self.model, loader, self.tokenizer, 2, 6,
                                                 Accelerator(cpu=True), CueEncoder())
                self.assertEqual(set(predictions), {7, 8})
                self.assertTrue(all(isinstance(caption, list) for caption in predictions.values()))
            finally:
                dataset.feature_store._h5_file.close()

    def test_entrypoints_import_without_old_vocab_or_decoder(self):
        for name in ("train_save_epochs", "select_checkpoint", "generate_captions",
                     "generate_captions_online"):
            module = importlib.import_module(f"script.viccap_llm.{name}")
            self.assertFalse(hasattr(module, "Vocabulary"))
            self.assertFalse(hasattr(module, "beam_search"))

    def test_checkpoint_validation_rejects_missing_or_changed_input_settings(self):
        expected = dict(kb_name="mscoco", top_k=6, visual_encoder_model="clip")
        validate_model_config(dict(expected, seed=42), expected)
        for key in expected:
            missing = dict(expected)
            missing.pop(key)
            with self.subTest(key=key, case="missing"), self.assertRaisesRegex(ValueError, key):
                validate_model_config(missing, expected)
            changed = dict(expected, **{key: "different"})
            with self.subTest(key=key, case="changed"), self.assertRaisesRegex(ValueError, key):
                validate_model_config(changed, expected)

    def test_train_select_and_generate_scripts_with_one_batch(self):
        train = importlib.import_module("script.viccap_llm.train_save_epochs")
        select = importlib.import_module("script.viccap_llm.select_checkpoint")
        generate = importlib.import_module("script.viccap_llm.generate_captions")
        accelerator = Accelerator(cpu=True)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as patches:
            root = Path(tmp)
            features, contexts = root / "features.h5", root / "contexts.parquet"
            with h5py.File(features, "w") as handle:
                handle["imgids"] = [7, 8]
                handle["features"] = torch.randn(2, 4, 6).numpy()
            pd.DataFrame(dict(imgid=[7, 8], captions=[["cat"], ["cat"]])).to_parquet(contexts)
            train_path, val_path = root / "train.parquet", root / "val.parquet"
            pd.DataFrame(dict(imgid=[7, 8], raw=["a cat", "a cat sleeps"])).to_parquet(train_path)
            pd.DataFrame(dict(imgid=[7, 8], cocoid=[7, 8], all_raws=[["a cat"], ["a cat sleeps"]])).to_parquet(val_path)
            values = dict(ROOT_DIR=root, BATCH_SIZE=2, MAX_LENGTH=6, NUM_WORKERS=0,
                          RUN_CHECKPOINT_DIR=root / "epochs", BEST_CHECKPOINT_PATH=root / "best.pth",
                          PREDICTIONS_PATH=root / "predictions.json", TRAIN_DF_PATH=train_path,
                          VAL_DF_PATH=val_path, TEST_DF_PATH=val_path, TRAIN_I2T_PATH=contexts,
                          VAL_I2T_PATH=contexts, TEST_I2T_PATH=contexts, TRAIN_VISUAL_FEATURES_PATH=features,
                          VAL_VISUAL_FEATURES_PATH=features, TEST_VISUAL_FEATURES_PATH=features,
                          NUM_EPOCHS=1, FUSION_CONTEXT_TYPE="captions", DMODEL=8, NHEADS=2,
                          DROPOUT=0, CUE_FUSION_NLAYERS=1, GPT2_MODEL_ID="offline-tiny", BEAM_SIZE=2,
                          TEXT_RAG_CAPTION_SORT_BY="clip", CONTEXT_TOP_K=1)
            for module in (train, select, generate, config):
                for key, value in values.items():
                    if hasattr(module, key):
                        patches.enter_context(patch.object(module, key, value))
                if module is config:
                    continue
                patches.enter_context(patch.object(module, "Accelerator", return_value=accelerator))
                patches.enter_context(patch.object(module, "CachedCLIPCueEncoder", return_value=CueEncoder()))
            patches.enter_context(patch.object(train, "load_tokenizer", return_value=self.tokenizer))
            patches.enter_context(patch.object(select, "load_tokenizer", return_value=self.tokenizer))
            patches.enter_context(patch.object(generate, "load_tokenizer", return_value=self.tokenizer))

            def create_model(**kwargs):
                kwargs["load_pretrained"] = False
                return SemanticCueFusionCaptioner(**kwargs)

            patches.enter_context(patch.object(train, "SemanticCueFusionCaptioner", side_effect=create_model))
            scorer = unittest.mock.Mock()
            scorer.compute.return_value = 1.0
            patches.enter_context(patch.object(select, "ValidationCider", return_value=scorer))
            try:
                train.main()
                select.main()
                generate.main()
                self.assertTrue((root / "best.pth").is_file())
                import json
                predictions = json.loads((root / "predictions.json").read_text())
                self.assertEqual([row["imgid"] for row in predictions], [7, 8])
                self.assertTrue(all(isinstance(row["caption"], str) for row in predictions))
            finally:
                for loader in accelerator._dataloaders:
                    store = getattr(loader.dataset, "feature_store", None)
                    if store is not None and store._h5_file is not None:
                        store._h5_file.close()
                        store._h5_file = None
                accelerator.free_memory()


if __name__ == "__main__":
    unittest.main()
