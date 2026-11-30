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

## Cải tiến ExcelFormer (`improve.py`)

So sánh ExcelFormer **gốc** với ExcelFormer **sau cải tiến**, trực tiếp bằng metric (AUC cho binary, RMSE theo đơn vị gốc cho regression), mặc định trên 32 bộ small. Mốc so sánh `original` là ExcelFormer cấu hình mặc định + Hid-Mix: cấu hình tốt nhất của paper khi không tune. Mỗi cải tiến chỉ đổi một chỗ so với mốc (code ở `improvements.py`):

| config | thay đổi |
|---|---|
| `periodic` | Tokenizer periodic (PLR embeddings, Gorishniy et al. NeurIPS 2022) thay cho tokenizer GLU: `x_i → ReLU(Linear_i([cos(2πc_i x_i), sin(2πc_i x_i)]))`, 48 tần số `c_i ~ N(0, 0.1)` học được |
| `feat_hid_mix` | Mỗi batch chọn ngẫu nhiên Feat-Mix hoặc Hid-Mix, thay vì chỉ dùng Hid-Mix |
| `ema` | Giữ thêm bản EMA của trọng số (decay 0.9, cập nhật mỗi epoch, có warmup). Bản EMA được dùng để đánh giá, chọn epoch và báo cáo |
| `topk` | Lấy trung bình dự đoán của 5 epoch có validation tốt nhất: trung bình xác suất cho classification, trung bình giá trị cho regression. Không train thêm, dùng lại chính các run của `original` |
| `combined` | Cả 4 cải tiến cùng lúc. Không chạy mặc định; thêm vào khi đã biết từng cải tiến riêng lẻ có tác dụng hay không |

**Vòng 2 (mặc định của `run_improve.sh`).** Vòng 1 cho thấy trên bộ small, batch 512 lớn hơn số dòng train nên 125/160 run chỉ có **1 bước gradient mỗi epoch**. Trung vị chỉ 45 bước Adam (lr 1e-4) là tới best epoch, nên model gần như chưa được train. Tokenizer periodic giúp regression rất mạnh (yacht +27%, bodyfat +22%) nhưng sập trên vài bộ classification cực nhỏ (1.5M tham số tokenizer cho 61 dòng train).

| config | thay đổi |
|---|---|
| `more_steps` | Giới hạn batch size ở `ceil(n_train / 4)` để mỗi epoch có ít nhất 4 bước gradient (patience 32 epoch khi đó tương ứng ≥128 bước). Các bộ đã đủ bước thì không đổi |
| `hybrid` | Tokenizer GLU gốc **cộng** một nhánh periodic dùng **chung một** lớp linear cho mọi feature (PLR-lite): thêm khoảng 25k tham số thay vì 1.5M |
| `c_mixup` | C-Mixup (Yao et al., NeurIPS 2022) cho regression: Hid-Mix chọn mẫu để trộn với xác suất `∝ exp(-(y_i - y_j)² / (2·0.5²))` (nhãn đã chuẩn hoá) thay vì ngẫu nhiên, để nhãn trộn vẫn hợp lý. Chỉ chạy trên 15 bộ regression; classification giữ nguyên |
| `<config>+topk` | Cùng các run của `<config>`, chỉ báo cáo bằng top-5 ensemble (không train thêm) |
| `round2` | `more_steps` + `hybrid` + `c_mixup` + top-k. Không chạy mặc định |

Chi phí: `hybrid` và `c_mixup` có tốc độ gần như như bản gốc. `more_steps` làm số bước mỗi epoch tăng tới 4 lần trên bộ nhỏ (run vẫn chỉ vài chục giây).

Kết quả vòng 2: không cải tiến nào có gain ổn định khi so đúng cặp (`+topk` so với `topk`). `more_steps` làm điểm test tốt nhất trong lúc train cao hơn (21/32 bộ, p = 0.027), nhưng phần lợi này mất ở khâu chọn epoch theo tập val nhỏ.

**Vòng 3 (mặc định của `run_improve.sh`): sửa target leakage khi encode feature categorical.** Code của tác giả (`ExcelFormer/run_default_config_excel.py`, dòng 103–109) fit `CatBoostEncoder` trên train rồi gọi `transform` cho cả tập train **không truyền `y`**. Khi đó mỗi category được thay bằng trung bình nhãn trên toàn bộ train, **gồm cả nhãn của chính dòng đó**: model được train trên feature có chứa một phần đáp án, còn val/test thì không. Đây là hiện tượng "target leakage / prediction shift" mà CatBoost (Prokhorenkova et al., NeurIPS 2018) được thiết kế để tránh. `TargetEncoder` của sklearn cũng dùng cross-fitting trong `fit_transform` vì lý do này.

| config | thay đổi |
|---|---|
| `cat_oof` | Mỗi dòng train được encode bằng `CatBoostEncoder` fit trên 4 fold còn lại (5-fold cross-fitting, chia fold cố định). Val/test encode y hệt như cũ. Công thức encode, kiến trúc và quá trình train giữ nguyên. Chỉ chạy trên 22/32 bộ small có feature categorical; các bộ còn lại không thay đổi |
| `cat_oof+topk` | Cùng các run, báo cáo bằng top-5 ensemble |

Chi phí: không đáng kể (chỉ encode 5 lần lúc nạp dữ liệu).

Kết quả vòng 3: `cat_oof` không cải thiện (7 tốt hơn / 12 kém hơn trên 22 bộ, p = 0.23) và kém ổn định hơn (std nhỏ hơn chỉ trên 6/21 bộ, p = 0.033).

**Vòng 4 (mặc định của `run_improve.sh`): weight soup.** Top-k ensemble output cần giữ 5 model và chạy 5 lần forward khi dự đoán. Weight soup lấy trung bình **trọng số** của các checkpoint, nên khi dự đoán chỉ còn **1 model** (Model Soups, Wortsman et al., ICML 2022; cùng ý tưởng với SWA, Izmailov et al., UAI 2018).

| config | thay đổi |
|---|---|
| `soup_runs` | Chạy lại `original` y hệt (train không đổi), lưu thêm trọng số của 5 epoch có val tốt nhất. Điểm của config này cho biết mức nhiễu giữa hai lần chạy cùng seed trên GPU |
| `uniform_soup` | 1 model, trọng số là trung bình của 5 epoch val tốt nhất |
| `greedy_soup` | 1 model: duyệt các checkpoint theo val giảm dần, chỉ thêm vào soup nếu val của model trung bình không giảm (luôn bắt đầu từ epoch tốt nhất) |
| `soup_runs+topk` | Top-5 ensemble output của chính các run đó, để so trực tiếp với soup |

Cả 4 điểm số đến từ cùng một run, nên không tốn thêm thời gian train. Chỉ có thêm 5–9 lần đánh giá ở cuối mỗi run.

Kết quả vòng 4: uniform soup tăng điểm ngang top-k (23/7 bộ, p = 0.004) mà chỉ cần 1 model khi dự đoán, nhưng kém ổn định hơn. Greedy soup an toàn nhất (bộ tệ nhất −1.7%) nhưng gain nhỏ hơn (p = 0.014).

**Vòng 5 (mặc định của `run_improve.sh`).**

| config | thay đổi |
|---|---|
| `ple` | Piecewise-linear encoding (Gorishniy et al., NeurIPS 2022), đúng chỗ `TODO: replace with PWE` trong `bin/excel_former.py:308`. Bin là các quantile của tập train (≤48 bin mỗi feature, ít hơn trên bộ nhỏ). Giữ nguyên token GLU và cộng thêm `PLE(x_j) @ W_j` với `W_j` khởi tạo bằng 0 ("version B" của rtdl), nên lúc bắt đầu model y hệt bản gốc |
| `hl_gauss` | HL-Gauss loss cho regression (Imani & White, ICML 2018; Farebrother et al. 2024): head ra 51 logit trên các bin phủ khoảng nhãn train (+10% hai đầu). Target là phân phối Gaussian (σ = 0.75 độ rộng bin) tích phân trên từng bin, loss là cross-entropy, dự đoán là giá trị kỳ vọng. Hid-Mix trộn hai phân phối target với hệ số λ, giống cách làm với classification. Chỉ chạy trên 15 bộ regression |
| `ple+topk`, `hl_gauss+topk` | Cùng các run, báo cáo bằng top-5 ensemble |

Các hướng khác đã cân nhắc nhưng không thử: periodic/PBLD (cùng họ với periodic và hybrid đã fail), smooth clipping + scaling layer (quantile transform đã giới hạn giá trị feature; scaling layer cần lr riêng), soft-SPA mask (SPA đóng góp rất ít trong ablation), ModernNCA (vướng với Hid-Mix, nhiều lựa chọn thiết kế).

Kết quả vòng 5: `ple` an toàn (bộ tệ nhất −3.5%) và có vài gain lớn trên regression (AAPL +44%, residential_building +33%), nhưng chưa có ý nghĩa thống kê (18/13 bộ, p = 0.14). `hl_gauss` kém hẳn (1/14 bộ): nó học được nhưng chậm hơn nhiều, không hợp với lịch train có rất ít bước trên bộ small.

**Vòng 6 (mặc định của `run_improve.sh`).**

| config | thay đổi |
|---|---|
| `sam` | SAM (Foret et al., ICLR 2021; SAMformer, ICML 2024 cho Transformer trên dữ liệu nhỏ): lấy gradient tại `w + ρ·g/‖g‖` (ρ = 0.05, mặc định của SAM) rồi AdamW cập nhật từ `w`. Hai lần forward dùng cùng mẫu Hid-Mix và dropout (khôi phục trạng thái RNG). Train khoảng 2 lần lâu hơn, dự đoán không đổi |
| `sam+topk` | Cùng các run, báo cáo bằng top-5 ensemble |
| `rerun` | Chạy lại `original` y hệt trên 17 bộ classification, để có val loss của từng epoch |
| `val_loss_select` | Cùng các run `rerun`: chọn epoch có **val cross-entropy thấp nhất** thay vì val AUC cao nhất. Train không đổi. Với regression hai cách chọn trùng nhau nên không chạy |

Mọi run giờ đều ghi val loss của từng epoch (`history[].val_loss`) và `test_score_at_best_val_loss`. Khi không bật cải tiến nào, kết quả vẫn trùng khớp tuyệt đối với code trước đó (đã so trực tiếp với commit trước).

Kết quả vòng 6: `sam` làm model gần như không học được (2/30 bộ; perturbation ρ = 0.05 lớn hơn mỗi bước Adam ở lr 1e-4 hàng trăm lần). `val_loss_select` không khác cách chọn của paper (10/6 bộ, p = 0.57) và thua top-k (p = 0.041).

**Vòng 7 (mặc định của `run_improve.sh`): gán nhãn mẫu trộn bằng teacher.** Paper phê phán Mixup vì nội suy nhãn tuyến tính, nhưng Feat-Mix vẫn dùng `Λy₁ + (1−Λ)y₂`. Một GBDT teacher (`HistGradientBoosting` của sklearn, tham số mặc định, chỉ fit trên train) gán nhãn cho input đã trộn `x̃`. Chỉ Feat-Mix làm được điều này, vì nó trộn nguyên feature nên `x̃` là một input thật. Hid-Mix trộn chiều ẩn nên GBDT không chấm được. Vì vậy mốc so sánh trực tiếp là `feat_mix`.

| config | thay đổi |
|---|---|
| `feat_mix` | Feat-Mix của paper (thay vì Hid-Mix), làm mốc cho hai config dưới |
| `fm_teacher` | Nhãn của mẫu trộn = `T(x̃)` |
| `fm_teacher_res` | `Λy₁ + (1−Λ)y₂ + [T(x̃) − (ΛT(x₁) + (1−Λ)T(x₂))]`: nội suy của paper cộng phần phi tuyến mà teacher ước lượng. Khi không có gì bị trộn thì đúng bằng nhãn thật |
| `<config>+topk` | Cùng các run, báo cáo bằng top-5 ensemble |

Chi phí: teacher fit một lần, rồi dự đoán trên CPU cho mỗi batch. Trên Colab, tổng thời gian của `fm_teacher_res` lớn hơn `original` 24% và lớn hơn `feat_mix` 52%. Lúc dự đoán vẫn chỉ dùng ExcelFormer.

Kết quả vòng 7 (5 seed):
- `fm_teacher` bị loại: nhãn chỉ tốt bằng teacher (yacht −228%).
- `fm_teacher_res` so với `feat_mix`: 18/12 bộ, p = 0.25. Tách theo tác vụ:
  - regression: 10/5 bộ, +7.7%;
  - classification: +0.02%.
- `fm_teacher_res+topk` so với `original`: 24/7 bộ, +4.1%, p = 0.0009.
- Fish-market −11% đã được kiểm chứng là nhiễu: với 20 seed còn −1.3%, p = 0.20. Bodyfat với 20 seed vẫn +34%, 19/20 seed.

**Kiểm chứng vòng 7 (`run_confirm.sh`), ghi lại trước khi có kết quả.**
- **Giả thuyết:** trên regression, nhãn teacher-residual giúp Feat-Mix.
- **Thiết kế:**
  - 15 bộ regression nhỏ, **20 seed mới** (1..20).
  - Config: `feat_mix`, `fm_teacher_res`, và `original` (tự chạy kèm). Tổng 900 run.
- **Kiểm định chính (duy nhất):**
  - Đại lượng: mức cải thiện tương đối của RMSE trung bình (tại epoch có val tốt nhất), `fm_teacher_res` so với `feat_mix`, tính cho từng bộ.
  - Phép thử: Wilcoxon signed-rank trên 15 bộ, hai phía, α = 0.05.
- **Các so sánh khác `confirm.py` in ra chỉ là phụ:** sign test, kiểm định từng bộ, top-k, so với `original`.

```bash
bash experiments/run_confirm.sh          # 900 run, rồi in và ghi results/confirm/confirm.md
python experiments/confirm.py <folder>   # chỉ phân tích lại
```

Tất cả đều không dùng các tuỳ chọn này nếu không bật: `train.py` khi chạy bình thường cho kết quả y hệt trước. Các thay đổi trong `train.py`:
- vòng lặp train được tách thành `fit()`;
- thêm mix type `feat_hid_mix`;
- thêm tham số `ema_decay`, `topk` và `c_mixup_bandwidth`.

```bash
python experiments/test_improvements.py       # kiểm tra, vài giây
bash experiments/run_improve.sh               # sửa CONFIGS / GROUP / SEEDS ở đầu file
```

- Mỗi run ghi ra `results/improve/<config>/<group>/<dataset>/seed_<seed>.json`. Run nào đã xong thì được bỏ qua.
- Chạy `python experiments/improve.py --summarize-only` để tạo lại bảng tổng hợp.
- **Bảng tổng hợp:** `results/improve/summary.md` (kèm `.csv`, `.json`):
  - **Tổng quan:** với mỗi cải tiến, gồm
    - số dataset được cải thiện;
    - mức cải thiện tương đối trung bình và trung vị (%);
    - dataset tệ nhất;
    - Wilcoxon p và sign test p (p < 0.05 nghĩa là cải thiện khó có thể do nhiễu);
    - số dataset có std giữa các seed nhỏ hơn, kèm Wilcoxon trên `log(std / std gốc)`.
  - **Từng dataset:** mean ± std của bản gốc và bản cải tiến, Δ, % thay đổi, số seed tốt hơn.
