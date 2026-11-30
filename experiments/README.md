# Thực nghiệm ExcelFormer (cấu hình mặc định của paper)

Chạy lại ExcelFormer với cấu hình mặc định, Feat-Mix `(d)` và Hid-Mix `(d)`, trên 32 bộ small và 5 bộ large. Sau đó so sánh với Table 14 và Table 15 của paper (`../excelformer.pdf`). Phần model và tiền xử lý dùng code gốc của tác giả trong `../ExcelFormer` (`bin/`, `lib/`).

```
experiments/
├── config.py          # TOÀN BỘ tham số + danh sách dataset (sửa ở đây)
├── data_utils.py      # đọc data, quantile, CatBoostEncoder, sắp feature theo MI, metric
├── train.py           # train (song song trên GPU, tự resume) rồi gọi evaluate
├── run_train.sh       # vài dòng gọi train.py với các tham số chính
├── evaluate.py        # trung bình 5 seed so với số của paper -> results/comparison_<group>.json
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

- `results/<group>/<mix_type>/<dataset>/seed_<seed>.json` là kết quả của một run. File này ghi `test_score_at_best_validation` (điểm test tại epoch có validation tốt nhất, đúng con số paper báo cáo), cùng `best_epoch`, `batch_size` và lịch sử từng epoch.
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

## Ablation SPA / IAI / GLU (Table 4 của paper)

Paper so sánh các biến thể bằng average rank trên nhiều dataset. Ở đây không tính rank mà so sánh thẳng metric, **mean ± std qua 5 seed**, trên 4 dataset (`config.ABLATION_DATASETS`). Giống Table 4, **không dùng data augmentation**.

| Dataset | Loại | Metric |
|---|---|---|
| `MagicTelescope` | large, binary | AUC (cao hơn là tốt) |
| `Ailerons` | large, regression | RMSE theo đơn vị gốc (thấp hơn là tốt) |
| `Absenteeism at work` | small, binary | AUC |
| `boston_corrected` | small, regression | RMSE |

**Baseline** theo paper (Sec. 6.4): ExcelFormer với self-attention thường, khởi tạo Kaiming bình thường, FFN dạng MLP thường. Mỗi thành phần được bật/tắt như sau (code ở `ablation_model.py`):

| Thành phần | Bật (ExcelFormer) | Tắt (baseline) |
|---|---|---|
| **SPA** | mask causal trên các feature đã sắp theo MI: feature *i* chỉ nhìn feature *j ≤ i* | self-attention đầy đủ, không mask |
| **IAI** | khởi tạo `W_q, W_k, W_v` và lớp linear đầu của khối FFN/GLU với scale 0.01, giống code tác giả | Kaiming uniform chuẩn, scale 1 (mặc định của `nn.Linear`) |
| **GLU** | `Linear(d,2d)` rồi tanh-GLU | `Linear(d,d)` → ReLU → `Linear(d,d)`: cùng số trọng số 2d² |

Phần còn lại giống nhau ở mọi biến thể: tokenizer GLU, head, tiền xử lý, optimizer, lịch lr, patience, batch size. Biến thể `spa_iai_glu` chính là ExcelFormer gốc, trùng từng tham số (đã có test kiểm tra).

Các biến thể (`config.ABLATION_VARIANTS`): `baseline`, `iai`, `spa`, `spa_iai`, `spa_iai_glu` (mặc định), và thêm `glu` (baseline + GLU, dòng thứ 5 của Table 4).

### Chạy trên Colab

```bash
cd <thư mục chứa ExcelFormer/ và experiments/>
pip install -q category_encoders tomli tomli_w
python experiments/test_ablation.py           # kiểm tra model, vài giây
bash experiments/run_ablation.sh              # sửa VARIANTS / SEEDS / ... ở đầu file nếu cần
```

Hoặc gọi thẳng `python experiments/ablation.py` với các flag:
- `--variants ...`
- `--datasets ...`
- `--seeds ...`
- `--workers ...`
- `--results DIR`
- `--max-train-rows N`: chỉ dùng để chạy thử.

Chạy thử nhanh: `python experiments/ablation.py --datasets boston_corrected --seeds 42 --max-epochs 2 --workers 1 --results /tmp/abl_smoke`.

- **Resume:** run nào đã có `seed_*.json` thành công thì được bỏ qua. Bị ngắt thì chạy lại đúng lệnh cũ.
- **Kết quả từng run:** `results/ablation/<group>/<dataset>/<variant>/seed_<seed>.json`, có cùng các trường như của `train.py`.
- **Bảng tổng hợp:** `results/ablation/summary.md` (kèm `.csv` và `.json`). Mỗi dataset một bảng gồm:
  - mean ± std;
  - Δ so với baseline;
  - số seed tốt hơn baseline (so cùng seed);
  - ✓/✗ cho biết mean có tốt hơn baseline không.

  Cuối file là bảng xu hướng: mỗi biến thể tốt hơn baseline trên mấy/4 dataset. Muốn tạo lại bảng mà không train thì chạy `python experiments/ablation.py --summarize-only`.
