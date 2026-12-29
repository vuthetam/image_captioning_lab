# ViCCap: Structured Semantic Cue Fusion for Retrieval-Augmented Image Captioning

[English](README.md) | Tiếng Việt

**ViCCap** là mô hình sinh chú thích ảnh tăng cường truy hồi, hợp nhất đặc trưng patch ảnh với các gợi ý ngữ nghĩa có cấu trúc về đối tượng, thuộc tính và quan hệ thông qua cross-attention. Các gợi ý được khai thác từ kho tri thức xây dựng từ chú thích huấn luyện.

## Kết quả

### Chất lượng sinh chú thích

So sánh ViCCap với baseline trên tập kiểm tra MS COCO Karpathy.

<table>
  <thead>
    <tr>
      <th>Phương pháp</th>
      <th>Seed</th>
      <th>Tham số trainable (triệu)</th>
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
      <td rowspan="4" align="center">27,5</td>
      <td align="right">72,9</td>
      <td align="right">33,1</td>
      <td align="right">28,2</td>
      <td align="right">55,9</td>
      <td align="right">111,1</td>
      <td align="right">20,9</td>
      <td align="right">10,2</td>
      <td align="right">7,1</td>
    </tr>
    <tr>
      <td align="center">43</td>
      <td align="right">73,1</td>
      <td align="right">33,1</td>
      <td align="right">28,0</td>
      <td align="right">55,9</td>
      <td align="right">111,1</td>
      <td align="right">21,0</td>
      <td align="right">10,7</td>
      <td align="right">7,6</td>
    </tr>
    <tr>
      <td align="center">44</td>
      <td align="right">72,8</td>
      <td align="right">33,0</td>
      <td align="right">28,0</td>
      <td align="right">55,5</td>
      <td align="right">110,9</td>
      <td align="right">21,0</td>
      <td align="right">10,1</td>
      <td align="right">7,1</td>
    </tr>
    <tr>
      <td align="center">TB</td>
      <td align="right">72,9</td>
      <td align="right">33,1</td>
      <td align="right">28,1</td>
      <td align="right">55,8</td>
      <td align="right">111,0</td>
      <td align="right">20,9</td>
      <td align="right">10,3</td>
      <td align="right">7,2</td>
    </tr>
    <tr>
      <td rowspan="4" align="center">ViCCap</td>
      <td align="center">42</td>
      <td rowspan="4" align="center">30,9</td>
      <td align="right">76,2</td>
      <td align="right">36,7</td>
      <td align="right">29,8</td>
      <td align="right">58,1</td>
      <td align="right">123,8</td>
      <td align="right">22,8</td>
      <td align="right">4,5</td>
      <td align="right">3,0</td>
    </tr>
    <tr>
      <td align="center">43</td>
      <td align="right">76,0</td>
      <td align="right">36,6</td>
      <td align="right">29,7</td>
      <td align="right">58,0</td>
      <td align="right">123,5</td>
      <td align="right">22,7</td>
      <td align="right">4,4</td>
      <td align="right">3,0</td>
    </tr>
    <tr>
      <td align="center">44</td>
      <td align="right">75,7</td>
      <td align="right">36,3</td>
      <td align="right">29,8</td>
      <td align="right">58,1</td>
      <td align="right">122,3</td>
      <td align="right">22,7</td>
      <td align="right">5,3</td>
      <td align="right">3,5</td>
    </tr>
    <tr>
      <td align="center">TB</td>
      <td align="right"><strong>76,0</strong></td>
      <td align="right"><strong>36,5</strong></td>
      <td align="right"><strong>29,8</strong></td>
      <td align="right"><strong>58,1</strong></td>
      <td align="right"><strong>123,2</strong></td>
      <td align="right"><strong>22,7</strong></td>
      <td align="right"><strong>4,7</strong></td>
      <td align="right"><strong>3,2</strong></td>
    </tr>
  </tbody>
</table>

TB được tính trên ba seed 42, 43 và 44 trước khi làm tròn. Giá trị TB tốt nhất được in đậm.

ViCCap cải thiện cả sáu độ đo chất lượng và giảm hai tỉ lệ ảo giác đối tượng trên cả ba seed. Với thêm 3,4 triệu tham số huấn luyện, CIDEr trung bình tăng 12,2 điểm, còn CHAIRₛ và CHAIRᵢ giảm tương đối lần lượt 54,4% và 55,6% so với baseline.

### Chi phí tính toán

Chi phí tính toán và thời gian suy luận của các thành phần trong ViCCap.

| Thành phần | Tham số (M) | GFLOPs/ảnh | ms/ảnh |
| --- | --- | --- | --- |
| Đọc ảnh đầu vào | — | — | 5,28 |
| Mã hóa đặc trưng thị giác | 87,46 | 8,84 | 25,98 |
| Truy hồi và xếp hạng lại | 855,43 | 650,91 | 516,77 |
| Mã hóa gợi ý ngữ nghĩa | 63,43 | 12,62 | 23,60 |
| ViC Fusion | 3,81 | 0,34 | 2,50 |
| Bộ giải mã Transformer và Beam Search | 27,06 | 29,58 | 122,75 |
| **Tổng** | **1.037,19** | **702,29** | **696,90** |

Tham số (M) biểu thị số triệu tham số của từng thành phần tham gia suy luận, bao gồm các encoder đóng băng. GFLOPs chỉ bao gồm các thành phần mạng nơ-ron được thống kê. Dấu — biểu thị đại lượng không được thống kê.

Chi phí suy luận tập trung ở nhánh truy hồi và xếp hạng lại, chiếm khoảng 92,7% GFLOPs được thống kê và 74,2% tổng thời gian. ViC Fusion chỉ cần 0,34 GFLOPs và 2,50 ms/ảnh; tổng số tham số được cập nhật của khối fusion và bộ giải mã là 30,87 triệu, tương đương khoảng 3,0% tổng tham số tham gia suy luận.

Xem [quy ước và công thức tính FLOPs](docs/FLOPS_COUNTING_VI.md).

## 1. Cài đặt

Tạo môi trường ảo tại thư mục gốc dự án:

```bash
python -m venv .venv
```

Kích hoạt trên Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Các hệ điều hành khác thực hiện tương tự với lệnh kích hoạt venv tương ứng.

Cài PyTorch phù hợp với CUDA và các dependencies trong môi trường đã kích hoạt:

```bash
pip install -r requirements.txt
```

Cài Java 11, thêm thư mục `bin` vào `PATH` và kiểm tra:

```bash
java -version
```

Tải dữ liệu NLTK cho độ đo CHAIR:

```bash
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng wordnet
```


Nếu chạy trên Kaggle, sau khi tải mã nguồn và cấu hình project, chạy script `setup_kaggle_env.py` để cài dependencies, Java 11 và tải tài nguyên cho các metrics.

Sao chép `.env.example` thành `.env` tại thư mục gốc dự án; các phần bên dưới hướng dẫn chỉnh những biến liên quan trong file này.

## 2. Chuẩn bị dữ liệu

1. Truy cập [COCO Download](https://cocodataset.org/#download), tải **2014 Train images** và **2014 Val images**.
2. Truy cập [Karpathy splits trên Kaggle](https://www.kaggle.com/datasets/shtvkumar/karpathy-splits), tải và lấy file `dataset_coco.json`.
3. Trong thư mục gốc dự án, đặt `dataset_coco.json` vào `dataset/mscoco/`; giải nén hai bộ ảnh vào `dataset/mscoco/images/`:

```text
<project-root>/dataset/mscoco/
├── dataset_coco.json
└── images/
    ├── train2014/
    │   └── COCO_train2014_*.jpg
    └── val2014/
        └── COCO_val2014_*.jpg
```

Để chấm CHAIR, tải **2014 Train/Val annotations** tại [COCO Download](https://cocodataset.org/#download), rồi giải nén thư mục `annotations` vào `dataset/mscoco/`:

```text
<project-root>/dataset/mscoco/annotations/
├── captions_train2014.json
├── captions_val2014.json
├── instances_train2014.json
└── instances_val2014.json
```

Nếu đặt dữ liệu theo cấu trúc trên, giữ các đường dẫn mặc định. Nếu đặt ở nơi khác, cập nhật `DATASET_COCO_PATH`, `IMAGES_DIR` hoặc `COCO_ANNOTATIONS_DIR` trong `.env`.

### Semantic knowledge base dựng sẵn (tuỳ chọn)

Nguồn dữ liệu và các điều khoản liên quan được ghi trong [DATA_LICENSES.md](DATA_LICENSES.md).

Semantic knowledge base này sử dụng FACTUAL (`lizhuang144/flan-t5-base-VG-factual-sg-id`) để trích xuất objects, attributes và triplets từ caption train; captions được encode bằng `apple/DFN5B-CLIP-ViT-H-14` để xây FAISS index.

Tải [metadata](https://www.mediafire.com/file/lbjpccn3imhum58/kb_i2t_metadata.parquet/file) và [FAISS index](https://www.mediafire.com/file/gv3xzs5tua5m5ma/kb_i2t_index.faiss/file), rồi đặt cả hai file vào cùng thư mục:

```text
<project-root>/artifacts/apple-DFN5B-CLIP-ViT-H-14/kb/
├── kb_i2t_metadata.parquet
└── kb_i2t_index.faiss
```

- Khi dùng cả hai file dựng sẵn, giữ `RETRIEVAL_OPENCLIP_MODEL_ID=hf-hub:apple/DFN5B-CLIP-ViT-H-14` và bỏ qua bước 4–5 ở mục 3.
- Nếu dùng retrieval encoder khác, cập nhật `RETRIEVAL_OPENCLIP_MODEL_ID` trong `.env`, đặt metadata vào `artifacts/<retrieval-encoder-model-id>/kb/kb_i2t_metadata.parquet`, rồi chạy bước 5 để tạo index tương ứng. Tên thư mục model được tạo bằng cách bỏ tiền tố `hf-hub:` (nếu có) và thay `/` bằng `-`.
- Nếu muốn tự xây toàn bộ semantic knowledge base, không cần tải hai file này và thực hiện bước 4–5 ở mục 3.

## 3. Tiền xử lý trước huấn luyện

Chạy các lệnh từ thư mục gốc dự án. Các cây bên dưới liệt kê file tạo ra ở từng bước với đường dẫn mặc định. Tên thư mục encoder được tạo từ model ID trong config, bỏ tiền tố `hf-hub:` (nếu có) và thay `/` bằng `-`.

**1.** Tạo các dataframe train, validation và test theo Karpathy split.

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

**2.** Xây vocabulary từ caption train.

```bash
python script/shared/build_vocab.py
```

**Output:**

```text
<project-root>/artifacts/
└── vocab.json
```

**3.** Trích xuất đặc trưng ảnh để train và sinh caption offline.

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

**4.** Xây metadata của semantic knowledge base từ caption train, gồm objects, attributes và triplets.

**Ghi chú:** Bỏ qua bước này nếu đã tải semantic knowledge base dựng sẵn ở mục 2.

```bash
python script/shared/build_kb_i2t_metadata.py
```

**Output:**

```text
<project-root>/artifacts/<retrieval-encoder-model-id>/kb/
├── kb_i2t_metadata.parquet
└── kb_i2t_manifest.json
```

**5.** Encode caption trong semantic knowledge base và xây FAISS index.

**Ghi chú:** Bỏ qua bước này nếu đã tải semantic knowledge base dựng sẵn ở mục 2.

```bash
python script/shared/build_kb_i2t_index.py
```

**Output:**

```text
<project-root>/artifacts/<retrieval-encoder-model-id>/kb/
└── kb_i2t_index.faiss
```

**6.** Trích xuất image embeddings dùng cho truy hồi  semantic knowledge base.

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

**7.** Truy hồi caption ứng viên, loại caption của chính ảnh truy vấn.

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


**8.** Chấm ITM Score giữa caption truy hồi và ảnh truy vấn.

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
Đây là các contexts được sử dụng trong quá trình training và inference offline
## 4. Train và đánh giá

Thay `<pipeline>` trong các lệnh bên dưới bằng tên thư mục pipeline cần chạy:

| Pipeline | Tên thư mục |
| --- | --- |
| Baseline | `baseline` |
| ViCCap | `semantic_cue_fusion` |

`RUN_MODE` là tên thí nghiệm dùng để lưu checkpoint và kết quả; pipeline được chọn bằng đường dẫn script. Nên đặt `RUN_MODE` dễ nhận biết được pipeline.

Đặt seed và `RUN_MODE` trong `.env`, ví dụ:

```dotenv
SEED=42
RUN_MODE=semantic_cue_fusion
```

Giữ cùng cấu hình khi train, chọn checkpoint và sinh caption. Dùng `RUN_MODE` khác khi chạy một thí nghiệm mới trên cùng seed để tránh trùng checkpoint.

**1.** Huấn luyện mô hình và lưu checkpoint sau mỗi epoch.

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

**2.** Chọn checkpoint có validation CIDEr cao nhất.

```bash
accelerate launch script/<pipeline>/select_checkpoint.py
```

**Output:**

```text
<project-root>/artifacts/checkpoints/seed_<SEED>/<RUN_MODE>/
├── best_checkpoint.pth
└── checkpoint_scores.json
```

**3.** Chọn một trong hai cách sinh caption:

- Offline: sử dụng đặc trưng ảnh và context đã lưu.

```bash
accelerate launch script/<pipeline>/generate_captions.py
```

- Online: trích xuất đặc trưng ảnh và truy hồi context khi sinh caption.

**Ghi chú:** Sinh caption online chỉ hỗ trợ `semantic_cue_fusion`; Baseline chưa có script này.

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

**Ghi chú:** Hai cách sinh caption dùng cùng đường dẫn output mặc định; chạy lại sẽ ghi đè kết quả tại đó.

**4.** Đánh giá captions bằng standard metrics và CHAIR.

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

**Ghi chú:** `opera_cli.pkl` là cache CHAIR dùng lại giữa các lần đánh giá trên cùng dữ liệu ground truth. Các cây trên sử dụng đường dẫn mặc định.

## 5. Ghi nhận mã nguồn bên thứ ba

Phần đánh giá CHAIR sử dụng [bản triển khai từ OPERA](https://github.com/shikiw/OPERA/blob/main/chair.py), kế thừa [mã CHAIR gốc](https://github.com/LisaAnne/Hallucination). Nguồn và thông báo giấy phép được ghi trong [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); giấy phép MIT của OPERA được lưu tại [licenses/OPERA_LICENSE.txt](licenses/OPERA_LICENSE.txt).
