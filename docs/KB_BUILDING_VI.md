# Tạo mới và bổ sung kho tri thức

Hai script xây KB sử dụng argument để chọn chế độ và đường dẫn. Các bước retrieval, inference và train sử dụng kho/context được chọn trong `.env`.

## Chế độ và argument

| Argument | Script metadata | Script index | Ý nghĩa |
| --- | --- | --- | --- |
| `--mode overwrite` | Có | Có | Xây lại từ đầu; đích chưa có thì tạo mới, đã có thì thay thế. Đây là chế độ mặc định. |
| `--mode append` | Có | Có | Giữ dữ liệu cũ và bổ sung dữ liệu mới. |
| `--source-dir` | Có | Có | Thư mục KB nguồn, bắt buộc khi append; không dùng với overwrite. |
| `--output-dir` | Có | Không | Thư mục lưu metadata đầu ra. Nếu bỏ qua, dùng đường dẫn trong config. |
| `--metadata-dir` | Không | Có | Thư mục chứa metadata đầu vào. Index cũng được lưu tại đây. Nếu bỏ qua, dùng đường dẫn trong config. |
| `--input-path` | Có | Không | File Parquet chứa caption đầu vào; mặc định là `TRAIN_DF_PATH`. |

Thứ tự chạy luôn là metadata trước, index sau. Hai lệnh dùng cùng chế độ; `--metadata-dir` của bước index trỏ vào đúng `--output-dir` của bước metadata. Khi append, dùng cùng `--source-dir` cho cả hai bước.

Các lệnh bên dưới chạy từ thư mục gốc repo. Trong cell Kaggle, thêm `!` trước lệnh shell. Có thể thay `python` bằng `accelerate launch` để chạy nhiều GPU.

## Dữ liệu đầu vào

File Parquet truyền qua `--input-path` cần các cột:

- `imgid`: định danh ảnh.
- `tokens`: danh sách token của caption.
- `caption` hoặc `raw`: nội dung caption; nếu có cả hai, script dùng `caption`.
- `filepath`, `filename`: không bắt buộc, mặc định là chuỗi rỗng.

Split được phân biệt bằng thư mục dataset, còn tên file dùng `train_df.parquet`, `val_df.parquet`, `test_df.parquet`:

```text
artifacts/split/
├── mscoco/
│   ├── train_df.parquet
│   ├── val_caption_df.parquet
│   ├── val_df.parquet
│   └── test_df.parquet
└── flickr30k/
    ├── train_df.parquet
    └── test_df.parquet
```

COCO giữ thêm `val_caption_df.parquet` ở dạng mỗi caption một dòng để các bước hiện có tiếp tục sử dụng; `val_df.parquet` gom reference theo ảnh. Script Flickr30k hiện tạo train và test. `TRAIN_DF_PATH`, `VAL_CAPTION_DF_PATH`, `VAL_DF_PATH`, `TEST_DF_PATH` trong config trỏ vào `split/mscoco/`. Khi append dữ liệu Flickr30k, truyền `split/flickr30k/train_df.parquet` qua `--input-path`. Cấu hình không tự di chuyển file từ thư mục `splits/` cũ.

## Bổ sung caption train từ Flickr30k

Script `preprocess_flickr30k.py` tạo cả hai file train và test từ annotation Karpathy:

```bash
python script/shared/preprocess_flickr30k.py --dataset-path /duong/dan/dataset_flickr30k.json
```

| Đầu ra mặc định | Cấu trúc | Mục đích |
| --- | --- | --- |
| `artifacts/split/flickr30k/train_df.parquet` | Mỗi caption một dòng: `imgid`, `original_imgid`, `filepath`, `filename`, `split`, `raw`, `tokens`. | Truyền vào `--input-path` của script xây metadata KB. |
| `artifacts/split/flickr30k/test_df.parquet` | Mỗi ảnh một dòng với `all_raws`, `all_tokens`; giữ nguyên ID test. | Reference cho đánh giá như trước. |

Có thể đổi đường dẫn train bằng `--train-output-path` (`args.train_output_path`) và đường dẫn test bằng `--test-output-path` (`args.test_output_path`). Script chỉ lấy `split == "train"` để làm dữ liệu bổ sung; caption val/test không đi vào file train. Không ghi đè các split COCO hiện có.

Flickr30k và COCO dùng các miền `imgid` gốc bị trùng nhau. Vì retrieval offline loại caption của chính ảnh dựa trên `imgid`, script mặc định cộng `1_000_000` vào ID train Flickr30k để tách khỏi miền ID COCO Karpathy. `original_imgid` giữ ID gốc; ID test không đổi. Có thể chỉnh bằng `--train-imgid-offset`; dùng `0` để giữ ID gốc nếu xây kho Flickr30k riêng. Với kho chứa thêm nguồn dữ liệu khác, chọn khoảng ID không trùng các nguồn đó và giữ cùng offset giữa các lần append.

Giữ nguyên retrieval encoder khi append vào index cũ. Nếu tiếp tục dùng captioner/checkpoint hiện có thì không xây lại vocabulary chỉ vì thêm caption vào KB; decoder vẫn sử dụng vocabulary lúc train.

## Tạo mới hoặc ghi đè

Ví dụ dùng retrieval encoder mặc định và lưu vào `kb_v1`:

```bash
python script/shared/build_kb_i2t_metadata.py --mode overwrite --output-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v1
python script/shared/build_kb_i2t_index.py --mode overwrite --metadata-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v1
```

Nếu dùng file caption khác, thêm `--input-path /duong/dan/captions.parquet` vào lệnh metadata. Lệnh index đọc metadata từ `--metadata-dir`, rồi lưu index trong cùng thư mục, nên không nhận `--input-path`.

Overwrite xử lý toàn bộ dữ liệu đầu vào, bao gồm các dòng trùng, và không giữ lại các bản ghi chỉ có trong kho cũ.

## Bổ sung và lưu thành kho khác

Ví dụ kho nguồn nằm trong Kaggle Input, kết quả được lưu vào repo trong Kaggle Working:

```bash
python script/shared/build_kb_i2t_metadata.py --mode append --source-dir /kaggle/input/my-kb --output-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v2 --input-path /kaggle/working/new_captions.parquet
python script/shared/build_kb_i2t_index.py --mode append --source-dir /kaggle/input/my-kb --metadata-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v2
```

Kho nguồn được giữ nguyên. Kho đầu ra chứa metadata/vector cũ trước, phần bổ sung sau. Script chỉ trích xuất scene graph và encode các caption mới.

Bước metadata chỉ cần metadata nguồn, không đọc index. Bước index đọc index nguồn và dùng số vector hiện có để xác định phần caption mới cần encode. Metadata đầu vào của bước index phải giữ nguyên các dòng metadata cũ ở đầu, đúng thứ tự; bước metadata đã thực hiện việc nối này.

Append bỏ qua bản ghi có cùng bộ `(imgid, filepath, filename, caption)` đã tồn tại trong kho nguồn hoặc đã xuất hiện trong đầu vào mới:

- Cùng ảnh nhưng caption khác nhau vẫn được giữ.
- Khác ảnh nhưng caption giống nhau vẫn được giữ.
- Chạy lại với các bản ghi đã bổ sung sẽ không thêm bản sao.

Giữ định danh và đường dẫn ảnh nhất quán giữa các lần bổ sung. Nếu gộp nhiều dataset, cần thống nhất định danh ảnh trước; bước retrieval offline hiện loại caption của chính ảnh truy vấn dựa trên `imgid`.

## Bổ sung tại chỗ

Đặt `--source-dir` và `--output-dir` của bước metadata cùng một đường dẫn, rồi truyền đường dẫn đó qua `--metadata-dir` cho bước index:

```bash
python script/shared/build_kb_i2t_metadata.py --mode append --source-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v1 --output-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v1 --input-path /kaggle/working/new_captions.parquet
python script/shared/build_kb_i2t_index.py --mode append --source-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v1 --metadata-dir artifacts/apple-DFN5B-CLIP-ViT-H-14/knowledge_base/kb_v1
```

Dữ liệu cũ vẫn được giữ, nhưng file tại đường dẫn đó được thay bằng kết quả chứa dữ liệu cũ và mới. Nếu muốn giữ nguyên phiên bản trước, dùng thư mục đầu ra khác.

Metadata và index được cập nhật bằng hai lệnh riêng. Chỉ sử dụng kho sau khi cả hai hoàn tất. Nếu metadata đã xong nhưng index lỗi, chạy lại lệnh index trước khi thực hiện một lần append metadata khác.

## Các file trong kho

| File | Nội dung |
| --- | --- |
| `kb_i2t_metadata.parquet` | Caption, định danh ảnh, scene graph và các cụm từ ngữ nghĩa. |
| `kb_i2t_index.faiss` | Vector caption theo đúng thứ tự dòng metadata. |
| `kb_i2t_manifest.json` | Model và revision dùng để trích xuất scene graph. |

Giữ `kb_i2t_manifest.json` cùng metadata khi sao chép để tiếp tục dùng FACTUAL revision đã lưu. Kho dựng sẵn chưa có manifest vẫn được hỗ trợ. Khi append index, dùng đúng cặp metadata/index nguồn và cùng bộ trọng số retrieval encoder. Script giữ các kiểm tra số dòng, loại index và kích thước vector; không tạo manifest index hay tính checksum.

## Chọn kho cho retrieval và train

Với cấu trúc thư mục theo retrieval model ở các ví dụ trên, chọn kho trong `.env`:

```dotenv
KB_NAME=kb_v2
RUN_MODE=semantic_cue_fusion_kb_v2
```

Config sẽ chọn:

```text
artifacts/<retrieval-model>/
├── knowledge_base/
│   └── kb_v2/
│       ├── kb_i2t_metadata.parquet
│       └── kb_i2t_index.faiss
└── rag_contexts/kb_v2/
    ├── train_i2t_contexts.parquet
    ├── val_i2t_contexts.parquet
    └── test_i2t_contexts.parquet
```

`KB_NAME` chọn tên dùng chung cho `knowledge_base/<name>/` và `rag_contexts/<name>/` trong thư mục retrieval model. Giá trị này phải là tên tương đối, không phải đường dẫn tuyệt đối. Nếu đã dùng `--output-dir` ở nơi khác, cần đặt kho hoàn chỉnh vào vị trí tương ứng trước khi sử dụng theo cấu hình này.

Chạy retrieval và ITM scoring để tạo context từ kho đã chọn, sau đó train:

```bash
python script/shared/retrieve_i2t_kb.py
accelerate launch script/shared/score_i2t_kb.py
accelerate launch script/semantic_cue_fusion/train_save_epochs.py
```

Train và inference offline đọc context đã lưu; inference online đọc trực tiếp KB. Không cần truyền thư mục kho nguồn/đích của bước xây kho vào lệnh train.

Đường dẫn context luôn được suy ra từ `KB_NAME`, không có cấu hình tên folder context riêng. Checkpoint ghi lại `kb_name` để bước chọn checkpoint kiểm tra đúng cấu hình kho đã dùng khi train. Nếu `.env` còn đặt `I2T_KB_METADATA_PATH`, đường dẫn metadata tường minh đó vẫn được ưu tiên; bỏ biến này để metadata tự đi theo kho đã chọn. Các thư mục checkpoint và kết quả tiếp tục được phân biệt bằng `SEED` và `RUN_MODE`.

Mặc định `KB_NAME=kb` chọn kho ở `knowledge_base/kb/` và context ở `rag_contexts/kb/`. Cấu hình không tự di chuyển dữ liệu từ cấu trúc trước; cần đặt các file KB/context hiện có vào đúng thư mục khi chuyển sang cấu trúc này. Sau khi bổ sung tại chỗ, cũng cần chạy lại retrieval/scoring nếu muốn train hoặc inference offline sử dụng dữ liệu bổ sung. Chỉ dùng caption thuộc dữ liệu cho phép xây kho; giữ caption validation/test ngoài KB khi đánh giá mô hình.
