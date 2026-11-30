# Thực nghiệm ExcelFormer (cấu hình mặc định của paper)

Chạy lại ExcelFormer với cấu hình mặc định, Feat-Mix `(d)` và Hid-Mix `(d)`, trên 32 bộ small và 5 bộ large. Sau đó so sánh với Table 14 và Table 15 của paper (`../excelformer.pdf`). Phần model và tiền xử lý dùng code gốc của tác giả trong `../ExcelFormer` (`bin/`, `lib/`).

```
experiments/
├── config.py          # TOÀN BỘ tham số + danh sách dataset (sửa ở đây)
├── data_utils.py      # đọc data, quantile, CatBoostEncoder, sắp feature theo MI, metric
├── train.py           # train (song song trên GPU, tự resume) rồi gọi evaluate
├── run_train.sh       # vài dòng gọi train.py với các tham số chính
├── evaluate.py        # trung bình 5 seed so với số của paper -> results/comparison_<group>.json
├── topk.py            # cải tiến top-k checkpoint ensemble (xem ../README.md)
├── compare_topk.py    # so top-k với cách chọn epoch của paper -> results/topk_<group>_<mix>.md
├── run_topk.sh        # thí nghiệm top-k của báo cáo (small, Hid-Mix, 5 seed)
├── test_topk.py
├── requirements.txt
├── paper_results/     # small.csv (Table 14), large.csv (Table 15): số của paper để đối chiếu
└── artifacts/         # data đã có sẵn: small/<dataset>/, large/<dataset>/
```

## Chạy

```bash
cd <thư mục chứa ExcelFormer/ và experiments/>     # Colab: /content, Kaggle: /kaggle/working/...
pip install -q category_encoders tomli tomli_w      # torch, sklearn, pandas có sẵn trên Colab/Kaggle

# sửa các tham số ở đầu experiments/run_train.sh (GROUP, MIX_TYPES, SEEDS, ...), rồi:
bash experiments/run_train.sh

# chạy thử nhanh: đặt SEEDS="42", MAX_EPOCHS=3, RESULTS="/tmp/smoke" rồi chạy lệnh trên
```

Hoặc gọi thẳng `python experiments/train.py` với flag. Một số flag hay dùng (xem đủ bằng `python experiments/train.py --help`):

| Flag | Ý nghĩa |
|---|---|
| `--group small\|large\|all` | nhóm dataset (mặc định `all`) |
| `--mix-types feat_mix hidden_mix none` | kiểu mix; `none` = không augmentation (còn có `niave_mix`) |
| `--seeds 42 20 31 53 64` | các seed |
| `--datasets A B` | chỉ chạy một số dataset (tên folder) |
| `--workers auto\|N` | số run train cùng lúc; `auto` = 6 mỗi GPU (tối đa bằng số CPU). Nếu GPU-Util thấp thì tăng lên |
| `--artifacts / --results / --cache DIR` | đổi thư mục, ví dụ trên Kaggle khi `/kaggle/input` chỉ đọc được |

- **Resume:** run nào đã có `seed_*.json` với status `success` sẽ được bỏ qua. Bị ngắt giữa chừng thì chạy lại đúng lệnh cũ, chỉ những run chưa xong hoặc bị lỗi mới train lại.
- **Xuất lại bảng so sánh:** muốn xem bảng lúc đang chạy dở, dùng `python experiments/evaluate.py`.

## Kết quả

- `results/<group>/<mix_type>/<dataset>/seed_<seed>.json` là kết quả của một run. File này ghi `test_score_at_best_validation` (điểm test tại epoch có validation tốt nhất, đúng con số paper báo cáo), `test_score_topk_ensemble` (trung bình dự đoán của 5 epoch có validation tốt nhất, tắt bằng `--topk 0`), cùng `best_epoch`, `batch_size` và lịch sử từng epoch.
- `results/comparison_small.json` và `results/comparison_large.json` so sánh với paper (riêng `none` paper không có số từng dataset nên `paper` là `null`). Mỗi dòng gồm `dataset`, `paper`, `ours` và `metric` (`roc_auc`, `accuracy` hay `neg_rmse`), trong đó `ours` là trung bình `test_score_at_best_validation` qua các seed. Cột `metric` cũng là cột cuối của `paper_results/*.csv`.
- **Metric** giống paper, càng cao càng tốt:
  - binary: AUC;
  - multi-class: accuracy;
  - regression: −RMSE theo đơn vị gốc của target.

  Target regression trong file benchmark đã được chuẩn hoá sẵn, nên điểm được nhân lại với `std` trong `info.json`.

## Tham số (`config.py`), theo paper Sec. 6.1 và `ExcelFormer/run_default_config_excel.py`

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Số layer L / d_token / số head | 3 / 256 / 32 | paper + code |
| attention dropout / FFN dropout / residual dropout | 0.3 / 0 / 0 | paper + code |
| init_scale (attenuated init) | 0.01 | code |
| prenormalization, token_bias | True, True | code |
| Optimizer | AdamW, lr 1e-4, weight decay 0 | paper + code |
| Lịch lr | warmup tuyến tính 10 epoch, sau đó cosine (`T_max = 500 − 10`), cập nhật mỗi epoch | code |
| Số epoch tối đa | 500 | code |
| Early stopping patience | **32** | paper (code mặc định 200, xem ghi chú) |
| β của Feat-Mix và Hid-Mix | 0.5 | paper + code |
| Seed | 42, 20, 31, 53, 64 | `run_default_config.sh` |
| Tiền xử lý | quantile (seed 0) + CatBoostEncoder cho cột categorical | code (`--catenc`) |
| Thứ tự feature | mutual information giảm dần, tính một lần cho mỗi dataset | code |
| Batch size | 512 nếu ≤32 feature, 128 nếu ≤100, 32 nếu ≤1000, ngoài ra 16; riêng `eye` = 128 | code |
| Chia tập | train / val / test có sẵn trong `artifacts` (64/16/20) | benchmark |

**Ghi chú:**
- **Patience:** paper ghi patience 32, nhưng `run_default_config.sh` không truyền `--early_stop` nên script chạy với 200. Ở đây dùng 32 theo paper. Muốn giống script thì thêm `--patience 200`.
- **Những thay đổi chỉ để chạy nhanh hơn, không đổi phương pháp:**
  - attention dùng SDPA có causal mask, tương đương với mask của tác giả;
  - mask mixup sinh thẳng trên GPU;
  - AdamW dùng bản fused;
  - mỗi GPU chạy nhiều run song song, thay cho `DataParallel`;
  - batch size lúc evaluate lớn hơn.

  Mutual information dùng `random_state=0` để các seed và các lần chạy cho cùng một thứ tự feature (tác giả không đặt seed, nhưng cũng cache lại và dùng chung cho mọi seed).
