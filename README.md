# ExcelFormer + Top-k checkpoint ensemble

Nhánh này chứa bản chạy lại ExcelFormer (KDD'24) theo cấu hình mặc định của paper, cộng thêm **một cải tiến duy nhất là top-k checkpoint ensemble**. Báo cáo đầy đủ: [`report/bao_cao_topk.pdf`](report/bao_cao_topk.pdf).

## Ý tưởng

Paper chọn mô hình như sau: train đến khi early stopping, rồi báo cáo điểm test của **một** epoch có điểm validation cao nhất. Trên các tập small, validation chỉ có 16–160 dòng (trung vị 62), nên epoch được chọn phụ thuộc nhiều vào may rủi và kết quả dao động mạnh giữa các seed.

Top-k checkpoint ensemble giữ lại dự đoán của **k = 5 epoch có điểm validation cao nhất** rồi lấy trung bình:

- classification: trung bình xác suất;
- regression: trung bình giá trị dự đoán.

Các epoch vẫn được chọn chỉ dựa trên validation, không dùng tập test. Kiến trúc, hyperparameter và quá trình train giữ nguyên. Cách này **không tốn thêm thời gian train**, vì chỉ cần lưu dự đoán val/test của mỗi epoch trong lúc train.

## Kết quả (32 tập small, 5 seed, ExcelFormer + Hid-Mix)

| Tiêu chí | Kết quả |
|---|---|
| Số tập cải thiện | 23/32 (1 tập hoà, 8 tập kém hơn) |
| Mức cải thiện tương đối | trung vị +0.19%, trung bình +1.23% |
| Số cặp so theo cùng seed mà top-k tốt hơn | 99/160 (62%) |
| Mức kém nặng nhất | −2.9% (yacht); 5/8 tập kém hơn chỉ kém dưới 0.2% |
| Std giữa các seed | nhỏ hơn trên 22/31 tập, trung vị giảm 13% |
| Wilcoxon signed-rank trên mức cải thiện | p = 0.003 |
| Sign test (23 tốt hơn, 8 kém hơn) | p = 0.011 |
| Wilcoxon trên log(std top-k / std gốc) | p = 0.004 |

Tóm lại, top-k ensemble tăng điểm có ý nghĩa thống kê nhưng mức tăng điển hình nhỏ, trung vị chỉ +0.2%. Lợi ích rõ nhất là kết quả ổn định hơn giữa các seed. Cách này gần như không làm kết quả tệ đi: không tập nào kém quá 3%. Phân tích chi tiết nằm trong báo cáo.

## Cấu trúc

```
├── ExcelFormer/             # code gốc của tác giả (model, tiền xử lý)
├── excelformer.pdf          # paper
├── report/bao_cao_topk.pdf  # báo cáo cải tiến top-k
└── experiments/
    ├── config.py            # toàn bộ tham số + danh sách dataset; TOPK = 5
    ├── data_utils.py        # đọc data, tiền xử lý, metric
    ├── topk.py              # CẢI TIẾN: TopK (giữ dự đoán k epoch tốt nhất) + lấy trung bình dự đoán
    ├── train.py             # train; mỗi run ghi cả điểm gốc lẫn điểm top-k
    ├── compare_topk.py      # so top-k với cách chọn của paper trên cùng các run + kiểm định thống kê
    ├── test_topk.py         # test nhỏ cho topk.py
    ├── run_topk.sh          # train Hid-Mix trên tập small rồi so sánh (thí nghiệm của báo cáo)
    ├── run_train.sh, evaluate.py, paper_results/   # chạy lại paper và so với Table 14/15
    └── artifacts/           # data
```

So với `main`, chỉ có `topk.py`, `compare_topk.py`, `test_topk.py`, `run_topk.sh` là file mới. Thay đổi trong `train.py` là lưu dự đoán của mỗi epoch vào `TopK` và thêm flag `--topk`, còn `config.py` thêm `TOPK = 5`. Điểm gốc (`test_score_at_best_validation`) không đổi so với `main`.

## Chạy lại thí nghiệm

```bash
pip install -q category_encoders tomli tomli_w      # torch, sklearn, scipy có sẵn trên Colab/Kaggle
python experiments/test_topk.py                     # kiểm tra nhanh trên CPU

# sửa tham số ở đầu experiments/run_topk.sh nếu cần, rồi:
bash experiments/run_topk.sh
```

`run_topk.sh` làm hai bước:

1. `train.py --group small --mix-types hidden_mix --topk 5` train 32 tập × 5 seed. Mỗi run ghi `results/small/hidden_mix/<dataset>/seed_<seed>.json`, trong đó:
   - `test_score_at_best_validation` là cách chọn của paper (một epoch);
   - `test_score_topk_ensemble` là điểm của top-k ensemble;
   - `topk_epochs` là các epoch được lấy trung bình.

   Run nào đã xong sẽ được bỏ qua, nên khi bị ngắt chỉ cần chạy lại đúng lệnh cũ.
2. `compare_topk.py` so hai điểm trên **cùng các run**, rồi ghi `results/topk_small_hidden_mix.md` (và `.json`). File gồm bảng tổng hợp như ở trên và bảng từng dataset (mean ± std, mức cải thiện tương đối, số seed tốt hơn).

Metric: AUC cho binary, accuracy cho multi-class (cao hơn là tốt), RMSE theo đơn vị gốc cho regression (thấp hơn là tốt). Mức cải thiện tương đối của mỗi tập được tính trên trung bình 5 seed, có dấu sao cho dương nghĩa là top-k tốt hơn.

Cấu hình train (L = 3, d = 256, AdamW lr 1e-4, 500 epoch, patience 32, β = 0.5, ...) giống `main`, xem [`experiments/README.md`](experiments/README.md).
