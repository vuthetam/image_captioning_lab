# ViCCap: Structured Semantic Cue Fusion for Retrieval-Augmented Image Captioning

English | [Tiếng Việt](README_VI.md)

**ViCCap** is a retrieval-augmented image captioning model that fuses image patch features with structured semantic cues about objects, attributes, and relations through cross-attention. The cues are drawn from a knowledge base built from training captions.

## Results

### Captioning performance

Comparison of ViCCap and the baseline on the MS COCO Karpathy test split.

<table>
  <thead>
    <tr>
      <th>Method</th>
      <th>Seed</th>
      <th>Trainable params (M)</th>
      <th>B1</th>
      <th>B4</th>
      <th>M</th>
      <th>R</th>
      <th>C</th>
      <th>S</th>
      <th>CHs ↓</th>
      <th>CHi ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4" align="center">Baseline</td>
      <td align="center">42</td>
      <td rowspan="4" align="center">27.5</td>
      <td align="right">72.9</td>
      <td align="right">33.1</td>
      <td align="right">28.2</td>
      <td align="right">55.9</td>
      <td align="right">111.1</td>
      <td align="right">20.9</td>
      <td align="right">10.2</td>
      <td align="right">7.1</td>
    </tr>
    <tr>
      <td align="center">43</td>
      <td align="right">73.1</td>
      <td align="right">33.1</td>
      <td align="right">28.0</td>
      <td align="right">55.9</td>
      <td align="right">111.1</td>
      <td align="right">21.0</td>
      <td align="right">10.7</td>
      <td align="right">7.6</td>
    </tr>
    <tr>
      <td align="center">44</td>
      <td align="right">72.8</td>
      <td align="right">33.0</td>
      <td align="right">28.0</td>
      <td align="right">55.5</td>
      <td align="right">110.9</td>
      <td align="right">21.0</td>
      <td align="right">10.1</td>
      <td align="right">7.1</td>
    </tr>
    <tr>
      <td align="center">Mean</td>
      <td align="right">72.9</td>
      <td align="right">33.1</td>
      <td align="right">28.1</td>
      <td align="right">55.8</td>
      <td align="right">111.0</td>
      <td align="right">20.9</td>
      <td align="right">10.3</td>
      <td align="right">7.2</td>
    </tr>
    <tr>
      <td rowspan="4" align="center">ViCCap</td>
      <td align="center">42</td>
      <td rowspan="4" align="center">30.9</td>
      <td align="right">76.2</td>
      <td align="right">36.7</td>
      <td align="right">29.8</td>
      <td align="right">58.1</td>
      <td align="right">123.8</td>
      <td align="right">22.8</td>
      <td align="right">4.5</td>
      <td align="right">3.0</td>
    </tr>
    <tr>
      <td align="center">43</td>
      <td align="right">76.0</td>
      <td align="right">36.6</td>
      <td align="right">29.7</td>
      <td align="right">58.0</td>
      <td align="right">123.5</td>
      <td align="right">22.7</td>
      <td align="right">4.4</td>
      <td align="right">3.0</td>
    </tr>
    <tr>
      <td align="center">44</td>
      <td align="right">75.7</td>
      <td align="right">36.3</td>
      <td align="right">29.8</td>
      <td align="right">58.1</td>
      <td align="right">122.3</td>
      <td align="right">22.7</td>
      <td align="right">5.3</td>
      <td align="right">3.5</td>
    </tr>
    <tr>
      <td align="center">Mean</td>
      <td align="right"><strong>76.0</strong></td>
      <td align="right"><strong>36.5</strong></td>
      <td align="right"><strong>29.8</strong></td>
      <td align="right"><strong>58.1</strong></td>
      <td align="right"><strong>123.2</strong></td>
      <td align="right"><strong>22.7</strong></td>
      <td align="right"><strong>4.7</strong></td>
      <td align="right"><strong>3.2</strong></td>
    </tr>
  </tbody>
</table>

Mean is computed over seeds 42, 43, and 44 before rounding. Best means are bold.

Across all three seeds, ViCCap improves all six caption quality metrics and reduces both object hallucination rates. With 3.4 million additional trainable parameters, mean CIDEr increases by 12.2 points, while mean CHAIRs and CHAIRi decrease by 54.4% and 55.6%, respectively, relative to the baseline.

### Computational cost

Computational cost and inference latency of ViCCap components.

| Component | Parameters (M) | GFLOPs/image | ms/image |
| --- | --- | --- | --- |
| Input image loading | — | — | 5.28 |
| Visual feature encoding | 87.46 | 8.84 | 25.98 |
| Retrieval and reranking | 855.43 | 650.91 | 516.77 |
| Semantic cue encoding | 63.43 | 12.62 | 23.60 |
| ViC Fusion | 3.81 | 0.34 | 2.50 |
| Transformer decoder and beam search | 27.06 | 29.58 | 122.75 |
| **Total** | **1,037.19** | **702.29** | **696.90** |

Parameters (M) denotes the number of parameters in millions for each component used during inference, including frozen encoders. GFLOPs covers only the neural network components counted. The — symbol denotes quantities that were not measured.

Retrieval and reranking dominate inference cost, accounting for approximately 92.7% of the counted GFLOPs and 74.2% of total inference time. ViC Fusion requires only 0.34 GFLOPs and 2.50 ms per image; the fusion block and decoder together have 30.87 million trainable parameters, approximately 3.0% of all parameters used during inference.

See [FLOPs counting conventions and formulas](docs/FLOPS_COUNTING.md).

## 1. Installation

Create a virtual environment in the project root:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On other operating systems, use the corresponding virtual environment activation command.

Install PyTorch compatible with your CUDA version and the dependencies in the activated environment:

```bash
pip install -r requirements.txt
```

Install Java 11, add its `bin` directory to `PATH`, and verify the installation:

```bash
java -version
```

Download the NLTK resources required by CHAIR:

```bash
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng wordnet
```

On Kaggle, after downloading the source code and configuring the project, run `setup_kaggle_env.py` to install dependencies, Java 11, and metric resources.

Copy `.env.example` to `.env` in the project root; the following sections explain which settings to update in this file.

## 2. Data preparation

1. Visit [COCO Download](https://cocodataset.org/#download) and download **2014 Train images** and **2014 Val images**.
2. Download the [Karpathy splits from Kaggle](https://www.kaggle.com/datasets/shtvkumar/karpathy-splits) and locate `dataset_coco.json`.
3. In the project root, place `dataset_coco.json` in `dataset/mscoco/` and extract both image archives into `dataset/mscoco/images/`:

```text
<project-root>/dataset/mscoco/
├── dataset_coco.json
└── images/
    ├── train2014/
    │   └── COCO_train2014_*.jpg
    └── val2014/
        └── COCO_val2014_*.jpg
```

For CHAIR evaluation, download **2014 Train/Val annotations** from [COCO Download](https://cocodataset.org/#download) and extract the `annotations` directory into `dataset/mscoco/`:

```text
<project-root>/dataset/mscoco/annotations/
├── captions_train2014.json
├── captions_val2014.json
├── instances_train2014.json
└── instances_val2014.json
```

Keep the default paths if you use this layout. Otherwise, update `DATASET_COCO_PATH`, `IMAGES_DIR`, or `COCO_ANNOTATIONS_DIR` in `.env`.

### Prebuilt semantic knowledge base (optional)

Data sources and relevant terms are described in [DATA_LICENSES.md](DATA_LICENSES.md).

This semantic knowledge base uses FACTUAL (`lizhuang144/flan-t5-base-VG-factual-sg-id`) to extract objects, attributes, and triplets from training captions. Captions are encoded with `apple/DFN5B-CLIP-ViT-H-14` to build the FAISS index.

Download the [metadata](https://www.mediafire.com/file/lbjpccn3imhum58/kb_i2t_metadata.parquet/file) and [FAISS index](https://www.mediafire.com/file/gv3xzs5tua5m5ma/kb_i2t_index.faiss/file), then place both files in:

```text
<project-root>/artifacts/apple-DFN5B-CLIP-ViT-H-14/kb/
├── kb_i2t_metadata.parquet
└── kb_i2t_index.faiss
```

- To use both prebuilt files, keep `RETRIEVAL_OPENCLIP_MODEL_ID=hf-hub:apple/DFN5B-CLIP-ViT-H-14` and skip steps 4–5 in section 3.
- To use another retrieval encoder, update `RETRIEVAL_OPENCLIP_MODEL_ID` in `.env`, place the metadata at `artifacts/<retrieval-encoder-model-id>/kb/kb_i2t_metadata.parquet`, and run step 5 to build the corresponding index. The model directory name is obtained by removing the `hf-hub:` prefix, if present, and replacing `/` with `-`.
- To build the entire semantic knowledge base yourself, skip these downloads and follow steps 4–5 in section 3.

## 3. Preprocessing before training

Run commands from the project root. The trees below show the files produced at each step using the default paths. Encoder directory names are derived from the configured model IDs by removing the `hf-hub:` prefix, if present, and replacing `/` with `-`.

**1.** Create the training, validation, and test dataframes using the Karpathy split.

```bash
python script/shared/preprocess_mscoco.py
```

**Output:**

```text
<project-root>/artifacts/splits/
├── train_df.parquet
├── val_caption_df.parquet
├── val_df.parquet
└── test_df.parquet
```

**2.** Build the vocabulary from training captions.

```bash
python script/shared/build_vocab.py
```

**Output:**

```text
<project-root>/artifacts/
└── vocab.json
```

**3.** Extract visual features for training and offline caption generation.

```bash
python script/shared/extract_visual_features.py
```

**Output:**

```text
<project-root>/artifacts/<visual-encoder-model-id>/visual_features/
├── train_visual_features.h5
├── val_visual_features.h5
└── test_visual_features.h5
```

**4.** Build semantic knowledge base metadata from training captions, including objects, attributes, and triplets.

**Note:** Skip this step if you downloaded the prebuilt semantic knowledge base in section 2.

```bash
python script/shared/build_kb_i2t_metadata.py
```

**Output:**

```text
<project-root>/artifacts/<retrieval-encoder-model-id>/kb/
├── kb_i2t_metadata.parquet
└── kb_i2t_manifest.json
```

**5.** Encode captions in the semantic knowledge base and build the FAISS index.

**Note:** Skip this step if you downloaded the prebuilt semantic knowledge base in section 2.

```bash
python script/shared/build_kb_i2t_index.py
```

**Output:**

```text
<project-root>/artifacts/<retrieval-encoder-model-id>/kb/
└── kb_i2t_index.faiss
```

**6.** Extract image embeddings for semantic knowledge base retrieval.

```bash
python script/shared/extract_image_embeddings.py
```

**Output:**

```text
<project-root>/artifacts/<retrieval-encoder-model-id>/image_embeddings/
├── train_image_embeddings.h5
├── val_image_embeddings.h5
└── test_image_embeddings.h5
```

**7.** Retrieve candidate captions, excluding captions belonging to the query image itself.

```bash
python script/shared/retrieve_i2t_kb.py
```

**Output:**

```text
<project-root>/artifacts/<retrieval-encoder-model-id>/rag_contexts/
├── train_i2t_contexts.clip.parquet
├── val_i2t_contexts.clip.parquet
└── test_i2t_contexts.clip.parquet
```

**8.** Compute ITM scores between the retrieved captions and the query image.

```bash
python script/shared/score_i2t_kb.py
```

**Output:**

```text
<project-root>/artifacts/<retrieval-encoder-model-id>/rag_contexts/
├── train_i2t_contexts.parquet
├── val_i2t_contexts.parquet
└── test_i2t_contexts.parquet
```

These contexts are used during training and offline inference.

## 4. Training and evaluation

Replace `<pipeline>` in the commands below with the directory name of the pipeline you want to run:

| Pipeline | Directory name |
| --- | --- |
| Baseline | `baseline` |
| ViCCap | `semantic_cue_fusion` |

`RUN_MODE` names the experiment for checkpoint and result storage; the script path selects the pipeline. Choose a `RUN_MODE` that identifies the pipeline.

Set the seed and `RUN_MODE` in `.env`, for example:

```dotenv
SEED=42
RUN_MODE=semantic_cue_fusion
```

Keep the same configuration for training, checkpoint selection, and caption generation. Use a different `RUN_MODE` for a new experiment with the same seed to avoid checkpoint conflicts.

**1.** Train the model and save a checkpoint after each epoch.

```bash
accelerate launch script/<pipeline>/train_save_epochs.py
```

**Output:**

```text
<project-root>/
├── training_log.json
└── artifacts/checkpoints/seed_<SEED>/<RUN_MODE>/
    ├── epoch_01.pth
    ├── epoch_02.pth
    └── ...
```

**2.** Select the checkpoint with the highest validation CIDEr.

```bash
accelerate launch script/<pipeline>/select_checkpoint.py
```

**Output:**

```text
<project-root>/artifacts/checkpoints/seed_<SEED>/<RUN_MODE>/
├── best_checkpoint.pth
└── checkpoint_scores.json
```

**3.** Choose one of the two caption generation methods:

- Offline: use precomputed visual features and saved contexts.

```bash
accelerate launch script/<pipeline>/generate_captions.py
```

- Online: extract visual features and retrieve contexts during caption generation.

**Note:** Online caption generation is supported only for `semantic_cue_fusion`; Baseline does not provide this script.

```bash
accelerate launch script/<pipeline>/generate_captions_online.py
```

**Output:**

```text
<project-root>/
├── inference_log.json
└── artifacts/results/seed_<SEED>/<RUN_MODE>/
    └── predictions.json
```

**Note:** Both generation methods use the same default output paths; running them again overwrites the results at those paths.

**4.** Evaluate captions using standard metrics and CHAIR.

```bash
python script/shared/evaluate.py
```

**Output:**

```text
<project-root>/artifacts/
├── results/seed_<SEED>/<RUN_MODE>/
│   ├── metrics.json
│   └── chair_details.json
└── chair/
    └── opera_cli.pkl
```

**Note:** `opera_cli.pkl` is a CHAIR cache reused across evaluations with the same ground-truth data. The trees above use the default paths.

## 5. Third-party acknowledgements

CHAIR evaluation uses [the OPERA implementation](https://github.com/shikiw/OPERA/blob/main/chair.py), derived from [the original CHAIR code](https://github.com/LisaAnne/Hallucination). Sources and license notices are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the OPERA MIT license is included in [licenses/OPERA_LICENSE.txt](licenses/OPERA_LICENSE.txt).
