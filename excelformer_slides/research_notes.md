# Phân tích Chuyên sâu Paper & Source Code: ExcelFormer (KDD '24)
> **Bài báo:** *Can a Deep Learning Model be a Sure Bet for Tabular Prediction?* — Jintai Chen*, Jiahuan Yan*, Qiyuan Chen, Danny Z. Chen, Jian Wu, Jimeng Sun (ACM SIGKDD 2024, Barcelona, Spain).  
> **Mục tiêu tài liệu:** Phân tích cặn kẽ bản chất toán học, giải thích mọi khái niệm & ký hiệu bị "nén chặt" từ các paper trích dẫn (khắc phục tuyệt đối *Curse of Knowledge*), đối chiếu chi tiết giữa lý thuyết trong paper và mã nguồn thực tế (`ExcelFormer/`), và chuẩn bị ngân hàng câu hỏi phản biện (Q&A) phục vụ thuyết trình môn **Khai phá dữ liệu và Học máy** (Cao học — Khoa Toán - Cơ - Tin học, ĐH KHTN).

---

## 0. Bảng Tra cứu Nhanh Ký hiệu Toán học (Notation Glossary)
> *Mọi ký hiệu toán học xuất hiện trong tài liệu và trên slide đều được định nghĩa rõ tại đây, đồng thời được nhắc lại ngay tại chỗ khi sử dụng lần đầu.*

### A. Dữ liệu & Kích thước mô hình
| Ký hiệu | Tên gọi & Ý nghĩa chi tiết |
|---|---|
| $N$ | Số lượng mẫu huấn luyện (số hàng trong bảng dữ liệu). |
| $f$ | Tổng số đặc trưng (số cột) của bảng dữ liệu. |
| $f_{\text{noise}}$ | Số lượng đặc trưng vô ích / cột nhiễu (độc lập với nhãn mục tiêu $y$). |
| $x \in \mathbb{R}^f$ | Vector đặc trưng đầu vào của một mẫu, gồm $f$ số thực (tương ứng $f$ cột). |
| $\mathbf{f}_i$ và $f_i$ | **Phân biệt kỹ:** $\mathbf{f}_i$ (in đậm) chỉ *cột đặc trưng thứ $i$* nói chung (biến ngẫu nhiên); $f_i \in \mathbb{R}$ (chữ thường) chỉ *giá trị vô hướng cụ thể* của cột đó tại một mẫu. (Còn $f$ không chỉ số là *tổng số cột*). |
| $y$, $y = f^*(x)$ | $y$: nhãn / biến mục tiêu thực tế của mẫu; $f^*(\cdot)$: hàm mục tiêu thật (ẩn) ánh xạ từ đặc trưng $x$ sang nhãn $y$. |
| $p$ hoặc $\hat{y}$ | Giá trị dự đoán do mô hình xuất ra (xác suất hoặc giá trị hồi quy). |
| $C$ | Số chiều đầu ra ở lớp dự đoán ($C =$ số lớp cho phân lớp đa lớp; $C = 1$ cho phân lớp nhị phân và hồi quy). |
| $d$ | Chiều của vector nhúng (embedding / token dimension) cho mỗi đặc trưng (mặc định $d = 256$). |
| $L$ | Số khối (layer) ExcelFormer xếp chồng lên nhau (mặc định $L = 3$). |
| $z^{(0)}, z^{(L)} \in \mathbb{R}^{f \times d}$ | Ma trận các vector token (kích thước $f$ hàng $\times$ $d$ cột). Chỉ số trên đặt trong ngoặc tròn $(0)$, $(L)$ là **chỉ số tầng** (không phải lũy thừa): $z^{(0)}$ là đầu ra ngay sau lớp Embedding, $z^{(L)}$ là đầu ra sau tầng thứ $L$. |
| $H$ và $d_h$ | $H$: số đầu chú ý (attention heads, mặc định $H = 32$); $d_h = d / H$: số chiều của mỗi head (mặc định $256 / 32 = 8$). |

### B. Đại số tuyến tính, Phép toán ma trận & Độ phức tạp tiệm cận
| Ký hiệu | Tên gọi & Ý nghĩa chi tiết |
|---|---|
| $A^T$ | **Ma trận chuyển vị** (transpose) của $A$: đổi hàng thành cột, $(A^T)_{i,j} = A_{j,i}$. |
| $I$ | **Ma trận đơn vị** (identity matrix): ma trận vuông có đường chéo chính toàn $1$, các vị trí khác bằng $0$ (nhân $Ix = x$). *(Chú ý phân biệt với hàm độ quan trọng $I(\cdot)$ luôn đi kèm cặp ngoặc đơn!).* |
| $R \in O(f)$ | **Ma trận trực giao** (orthogonal matrix) kích thước $f \times f$, thuộc nhóm trực giao $O(f)$, thỏa mãn $R^T R = R R^T = I$. Về hình học, phép nhân $x \mapsto R x$ là **phép quay** (hoặc phản xạ) hệ trục tọa độ, giữ nguyên độ dài vector và góc giữa các vector. |
| $\|W\|_F$ | **Chuẩn Frobenius** (Frobenius norm) của ma trận $W$ — chữ $F$ là viết tắt của nhà toán học *Ferdinand Georg Frobenius*. Định nghĩa: $\|W\|_F = \sqrt{\sum_{i,j} W_{i,j}^2}$ (căn bậc hai tổng bình phương mọi phần tử của $W$, chính là chuẩn Euclid $L_2$ khi duỗi ma trận thành một vector dài). |
| $\operatorname{tr}(A)$ | **Vết (trace)** của ma trận vuông $A$: tổng các phần tử trên đường chéo chính $\sum_i A_{i,i}$. (Dùng để kiểm chứng nhanh $\|W\|_F^2 = \operatorname{tr}(W W^T)$). |
| Chuẩn $L_1$ và $L_2$ | Với vector trọng số $w$: chuẩn $L_1$ là $\|w\|_1 = \sum_j |w_j|$ (có xu hướng ép trọng số về đúng $0$ $\to$ chọn từng cột); chuẩn $L_2$ là $\|w\|_2 = \sqrt{\sum_j w_j^2}$ (bất biến khi xoay tọa độ). |
| $\odot$ | **Tích Hadamard (element-wise product):** nhân từng phần tử ở cùng vị trí của hai vector/ma trận cùng kích thước: $(A \odot B)_{i,j} = A_{i,j} \cdot B_{i,j}$. |
| $\frac{\partial y}{\partial x}$ | **Ma trận Jacobian:** ma trận các đạo hàm riêng bậc nhất $\left[\frac{\partial y_i}{\partial x_j}\right]$, mô tả mức độ thay đổi của vector đầu ra $y$ khi vector đầu vào $x$ thay đổi nhỏ. |
| $\Omega(\cdot)$ và $O(\cdot)$ | **Ký hiệu tiệm cận:** $N = \Omega(g)$ nghĩa là $N$ tăng *ít nhất* nhanh bằng $g$ (cận dưới: $N \ge c \cdot g$); $N = O(g)$ nghĩa là $N$ tăng *nhiều nhất* bằng $g$ (cận trên: $N \le c \cdot g$). |

### C. Xác suất, Thống kê, Hàm kích hoạt & Tăng cường dữ liệu
| Ký hiệu | Tên gọi & Ý nghĩa chi tiết |
|---|---|
| $\sim$ | "Tuân theo phân phối xác suất". Ví dụ $x \sim \mathcal{N}(0, 1)$ nghĩa là $x$ có phân phối chuẩn tắc (trung bình $0$, phương sai $1$). |
| $\mathbb{E}[w],\; \operatorname{Var}(w),\; \sigma$ | Lần lượt là **kỳ vọng** (giá trị trung bình), **phương sai** ($\operatorname{Var}(w) = \mathbb{E}[(w - \mathbb{E}[w])^2]$) và **độ lệch chuẩn** ($\sigma = \sqrt{\operatorname{Var}(w)}$) của trọng số ngẫu nhiên $w$. |
| $I(X_i; Y)$ hay $I(\mathbf{f}_i)$ | **Mutual Information (Thông tin tương hỗ)** đo độ phụ thuộc thống kê (cả tuyến tính lẫn phi tuyến) giữa cột đặc trưng $X_i$ và nhãn $Y$; $p(x_i, y)$ là mật độ xác suất đồng thời, $p(x_i), p(y)$ là các mật độ biên. |
| $\operatorname{Beta}(\alpha, \alpha)$ | **Phân phối Beta đối xứng** trên đoạn $[0, 1]$ với tham số hình dạng $\alpha > 0$, có mật độ $p(\lambda) \propto \lambda^{\alpha-1}(1-\lambda)^{\alpha-1}$. Khi $\alpha = 0.5$, đồ thị có hình chữ U (tập trung gần $0$ và $1$). |
| $\lfloor u \rfloor$ | **Hàm sàn (floor function):** làm tròn xuống số nguyên lớn nhất không vượt quá $u$ (ví dụ $\lfloor 4.8 \rfloor = 4$). |
| $\mathbf{1}_H, \mathbf{1}_F$ | Ma trận (cỡ $f \times d$) hoặc vector (cỡ $f$) gồm **toàn số $1$**. Khi $S_H$ là mặt nạ nhị phân $\{0,1\}$, thì $(\mathbf{1}_H - S_H)$ là mặt nạ đảo ngược ($0 \leftrightarrow 1$). |
| $\lambda_H, \lambda_F$ vs. $\Lambda$ | $\lambda_H, \lambda_F \in [0, 1]$ (lambda viết thường): tỷ lệ rút từ $\operatorname{Beta}(\alpha, \alpha)$ dùng để chọn số chiều/số cột; $\Lambda \in [0, 1]$ (Lambda viết hoa): hệ số trộn nhãn **đã cân trọng số theo MI** trong FEAT-MIX. |
| $\operatorname{softmax}, \tanh, \operatorname{PReLU}$ | $\operatorname{softmax}(a)_j = \frac{e^{a_j}}{\sum_k e^{a_k}}$ (chuyển điểm thành xác suất tổng bằng $1$); $\tanh(u) = \frac{e^u - e^{-u}}{e^u + e^{-u}} \in (-1, 1)$; $\operatorname{PReLU}(u) = \max(0, u) + a\min(0, u)$ ($a$ học được). |
| $\oplus$ | Trong bài toán **XOR** ($y = x_1 \oplus x_2$): phép cộng modulo 2 (bằng $1$ nếu $x_1 \neq x_2$, bằng $0$ nếu $x_1 = x_2$). *(Lưu ý: riêng ở Eq. (1) của bài báo gốc, tác giả mượn ký hiệu $\oplus$ để chỉ phép cộng từng phần tử hai ma trận cùng cỡ).* |
| $\downarrow$ và $\pm$ | $\downarrow$: độ đo **càng nhỏ càng tốt** (như Average Rank); $a \pm b$: giá trị trung bình $a$ và độ lệch chuẩn $b$. |

---

## 1. Bối cảnh & Động lực nghiên cứu: Tại sao dữ liệu bảng vẫn là "pháo đài cuối cùng" của GBDT?

### 1.1. Đặc thù của dữ liệu bảng (Tabular Data)
Khác với ảnh (CV) có tính bất biến tịnh tiến/cục bộ không gian (spatial locality) và văn bản (NLP) có cấu trúc tuần tự ngữ nghĩa (sequential alignment), dữ liệu bảng:
- **Dị biệt giữa các cột (Heterogeneous features):** Mỗi cột mang ý nghĩa vật lý/nghiệp vụ, miền giá trị và phân phối hoàn toàn khác nhau (ví dụ: tuổi, thu nhập, mã bưu chính, cờ nhị phân). Không có cấu trúc chuẩn chung giữa bảng y tế và bảng tài chính.
- **Do người dùng thông thường tự tạo (Casual users):** Cột và biến mục tiêu được chọn chủ quan, thường xuyên thêm/bớt tùy tiện $\Rightarrow$ chứa nhiều **đặc trưng vô ích/nhiễu (uninformative features)** và giá trị thiếu.

### 1.2. Hai nỗi đau lớn của người dùng hiện tại
1. **Tiến thoái lưỡng nan khi chọn mô hình (Model Selection Dilemma):**
   - **GBDTs (XGBoost, CatBoost)** thống trị trên bảng nhỏ/vừa ($<10{,}000$ mẫu), nhiều nhiễu, biên quyết định gấp khúc.
   - **DNNs (FT-Transformer, SAINT, ResNet...)** lại vượt trội trên bảng rất lớn ($>50{,}000$ mẫu) — minh chứng ở **Hình 1** trên 3 bộ dữ liệu lớn (*higgs-small* 63K, *segmm-gpu* 155K, *jannis* 54K): ở 1%–10% dữ liệu train, XGBoost/CatBoost thắng tuyệt đối; nhưng từ 50%–100% dữ liệu, FT-Transformer/SAINT vươn lên dẫn đầu.
   - Ngay cả trong từng nhóm nhỏ (Bảng 3): TabPFN chỉ làm được phân lớp bảng nhỏ; CatBoost giỏi bảng nhiều cột ($\ge 16$); FT-Transformer giỏi bảng ít cột ($<16$); XGBoost giỏi hồi quy.
2. **Gánh nặng tinh chỉnh siêu tham số (Heavy Hyperparameter Tuning):**
   - Muốn mô hình đạt hiệu năng tốt, người dùng phải chạy Optuna/Grid Search từ **50 đến 500 vòng** cho mỗi tập dữ liệu mới. Với người dùng không chuyên (*casual users*), điều này quá tốn kém và khó tiếp cận.

$\Rightarrow$ **Câu hỏi trung tâm của bài báo:** *Liệu có thể thiết kế một mô hình Deep Learning đóng vai trò **"Sure Bet"** (lựa chọn chắc thắng/an toàn) trên mọi loại dữ liệu bảng — từ nhỏ đến lớn, từ ít đến nhiều cột, cả phân lớp lẫn hồi quy — và vẫn mạnh ngay cả khi dùng **tham số mặc định**?*

---

## 2. Giải mã 3 hạn chế cốt lõi của Deep Learning trên dữ liệu bảng (P1, P2, P3)
> *Phần này paper nén rất chặt và trích dẫn chủ yếu từ Andrew Ng (ICML 2004) [26] và Grinsztajn et al. (NeurIPS 2022) [13]. Người trình bày CẦN hiểu rõ bản chất toán học để không bị lúng túng khi thầy hỏi.*

### (P1) Thiếu tính biến thiên quay / Quá bất biến với phép quay (Lack of Rotational Variance)
- **Định nghĩa trực quan & toán học:**
  Một thuật toán học $\mathcal{A}$ gọi là **bất biến quay (rotationally invariant)** nếu với mọi **ma trận trực giao** $R \in O(f)$ (kích thước $f \times f$, thỏa mãn $R^T R = I$, trong đó $R^T$ là ma trận chuyển vị và $I$ là ma trận đơn vị), việc xoay toàn bộ không gian đặc trưng đầu vào theo ánh xạ $x \mapsto R x$ **không làm thay đổi** phân phối hàm dự đoán mà $\mathcal{A}$ học được (về mặt xác suất tổng quát hóa là như nhau).
- **Tại sao MLP và Vanilla Self-Attention lại bất biến quay?**
  - Xét lớp tuyến tính đầu tiên $h = W x$ (với $W$ là ma trận trọng số). Nếu xoay dữ liệu đầu vào thành $x' = R x$, ta luôn tìm được ma trận trọng số mới $W' = W R^T$ sao cho:
    1. **Đầu ra giữ nguyên tuyệt đối:** $W' x' = (W R^T)(R x) = W (R^T R) x = W I x = W x$.
    2. **Phạt điều chuẩn $L_2$ (weight decay) giữ nguyên tuyệt đối:** $\|W'\|_F = \|W\|_F$, trong đó **$\|W\|_F = \sqrt{\sum_{i,j} W_{i,j}^2}$ là chuẩn Frobenius** (chữ $F$ là tên nhà toán học *Frobenius*, tức căn bậc hai tổng bình phương mọi phần tử của ma trận $W$ — chính là chuẩn $L_2$ khi trải phẳng ma trận thành vector).  
       *Kiểm chứng nhanh:* $\|W'\|_F^2 = \operatorname{tr}(W' {W'}^T) = \operatorname{tr}(W R^T R W^T) = \operatorname{tr}(W I W^T) = \operatorname{tr}(W W^T) = \|W\|_F^2$ (với $\operatorname{tr}(\cdot)$ là tổng các phần tử trên đường chéo chính).
  - Khởi tạo trọng số đẳng hướng (Gaussian/Xavier/He) + tối ưu gradient descent cũng không ưu tiên trục tọa độ nào hơn trục nào.
  - Với Vanilla Self-Attention (khi xem tất cả các token ngang hàng và tương tác đối xứng toàn phần), thông tin từ mọi cột được trộn đều qua phép tích vô hướng và tổ hợp tuyến tính.
- **Tại sao tính bất biến quay lại GÂY HẠI cho dữ liệu bảng?**
  - Dữ liệu bảng **không bất biến quay**: mỗi trục tọa độ (cột) có ngữ nghĩa độc lập. Xoay hệ trục tạo ra các tổ hợp như $0.6 \times \text{Tuổi} + 0.8 \times \text{Huyết áp}$ phá vỡ cấu trúc tự nhiên của bài toán.
  - **Định lý Andrew Ng (ICML 2004) [26] (thường bị hỏi!):**
    - Nếu dữ liệu có $f_{\text{noise}}$ đặc trưng vô ích (cột nhiễu độc lập với $y$), **mọi thuật toán bất biến quay** đều có độ phức tạp mẫu trường hợp xấu nhất (*worst-case sample complexity*, tức số mẫu tối thiểu $N$ cần để đạt sai số cho trước) tăng **ít nhất tuyến tính** theo số cột nhiễu: $N = \Omega(f_{\text{noise}})$ (cận dưới $\Omega$: tăng nhanh ít nhất bằng hằng số nhân $f_{\text{noise}}$).
    - Ngược lại, các thuật toán **biến thiên quay (rotationally variant)** như **Cây quyết định (Decision Tree)** (chỉ cắt song song từng trục tọa độ $x_j > \theta$ với ngưỡng $\theta$) hay Hồi quy Logistic với **phạt $L_1$** ($\|w\|_1 = \sum_j |w_j|$, ép trọng số cột nhiễu về đúng $0$) chỉ cần số mẫu tăng theo **logarithm**: $N = O(\log f_{\text{noise}})$ (cận trên $O$: chậm hơn tuyến tính rất nhiều!).
  - **Hệ quả:** Khi người dùng đưa vào nhiều cột dư thừa/nhiễu, DNN mất rất nhiều mẫu chỉ để học cách "gán trọng số bằng 0" cho cột nhiễu, trong khi GBDT bỏ qua chúng gần như tức thì.

### (P2) Nhu cầu dữ liệu lớn (Large Data Demand) — *Rào cản gốc rễ*
- Không gian giả thuyết (hypothesis space — tập hợp tất cả các hàm mà mô hình có thể biểu diễn) của DNN rất lớn (hàng trăm nghìn đến hàng triệu tham số) nên dễ quá khớp (overfit) trên tập dữ liệu nhỏ ($N < 10{,}000$ mẫu).
- **Nhận định chiến lược của tác giả:** (P2) là rào cản **cốt lõi nhất** liên kết cả (P1) và (P3):
  - Nếu có dữ liệu cực lớn, ngay cả DNN bất biến quay cũng đủ mẫu để loại bỏ nhiễu (khắc phục P1) [26].
  - Theo Định lý Xấp xỉ Phổ quát (*Universal Approximation* [10]), nếu các điểm dữ liệu dày đặc khắp không gian đặc trưng, DNN đủ sức khớp các hàm mục tiêu gấp khúc mà không bị quá trơn (khắc phục P3).
  - Do đó, **nâng cao hiệu năng DNN trên dữ liệu nhỏ** (bằng tăng cường dữ liệu phù hợp + giảm yêu cầu mẫu thông qua inductive bias đúng) là chìa khóa cho một mô hình *sure bet*.

### (P3) Lời giải quá trơn (Over-smooth Solution)
- **Thực tế trên dữ liệu bảng:** Hàm mục tiêu thật $y = f^*(x)$ thường **bất quy tắc (irregular)**, có các bước nhảy sắc nét hoặc biên phân lớp phức tạp (xem **Hình 3** — biên $k$-láng giềng gần nhất $k\text{NN}$ trên tập Higgs có các vùng lồi lõm đan xen phức tạp).
- **Cây quyết định (GBDT):** Phân hoạch không gian bằng tập hợp các siêu phẳng vuông góc trục tọa độ ($x_j \le t_1, x_j \le t_2, \dots$ với các ngưỡng chia $t_k$) $\Rightarrow$ tạo ra hàm từng khúc (piecewise constant) với biên sắc nét cực tự nhiên.
- **DNN truyền thống:** Các lớp tuyến tính + kích hoạt trơn (và đặc biệt là FFN chuẩn 2 lớp $\text{Linear}_1(\text{ReLU}(\text{Linear}_2(z)))$, trong đó $\operatorname{ReLU}(u) = \max(0, u)$) hay Vanilla Mixup có thiên kiến quy nạp ưu tiên các hàm biến thiên mượt mà $\Rightarrow$ làm nhòe ranh giới quyết định gấp khúc.

---

## 3. Phân tích Chi tiết Kiến trúc ExcelFormer (Paper vs. Source Code)

Luồng xử lý tổng thể (với $f$ cột đặc trưng, chiều embedding $d$, và $L$ khối Transformer):  
$$\text{Bảng thô} \xrightarrow{\text{Pre-proc + Sort MI}} x \in \mathbb{R}^f \xrightarrow{\text{GLU Tokenizer}} z^{(0)} \in \mathbb{R}^{f \times d} \xrightarrow{L \times (\text{SPA} + \text{Tanh-GLU})} z^{(L)} \in \mathbb{R}^{f \times d} \xrightarrow{\text{Pred. Head}} p$$

### 3.1. Tiền xử lý & Sắp xếp đặc trưng theo Mutual Information (MI)
1. **Biến số (Numerical):** Chuẩn hóa bằng `QuantileTransformer(output_distribution='normal')` (ánh xạ phân vị về phân phối chuẩn tắc Gauss $\mathcal{N}(0, 1)$). Trong code (`lib/data.py:193-200`), cộng thêm một nhiễu Gauss nhỏ (`noise = 1e-3`) vào tập train trước khi fit để tránh hiện tượng suy biến khi có nhiều giá trị trùng nhau (ties).
2. **Biến phân loại (Categorical):** Mã hóa thành số thực bằng **CatBoost Encoder** (`category_encoders.CatBoostEncoder`, fit trên tập train với nhãn $y_{\text{train}}$). Sau bước này, *toàn bộ $f$ cột* đều là số thực $x \in \mathbb{R}^f$ (không còn nhánh embedding riêng cho categorical như FT-Transformer!).
3. **Tính độ quan trọng $I(\mathbf{f}_i)$ bằng Mutual Information (Thông tin tương hỗ):**
   $$I(X_i; Y) = \iint p(x_i, y) \log \frac{p(x_i, y)}{p(x_i)p(y)} \, dx_i \, dy \ge 0$$
   trong đó $X_i$ đại diện cho cột đặc trưng $\mathbf{f}_i$, $Y$ là biến mục tiêu; $p(x_i, y)$ là hàm mật độ xác suất đồng thời, còn $p(x_i)$ và $p(y)$ là các hàm mật độ biên (với biến rời rạc, tích phân $\iint$ trở thành tổng kép $\sum_{x_i}\sum_y$). Khi $X_i$ và $Y$ độc lập thống kê ($p(x_i, y) = p(x_i)p(y)$) thì $\log 1 = 0 \Rightarrow I(X_i; Y) = 0$.
   - *Tại sao dùng MI mà không dùng Pearson Correlation?* Pearson chỉ phát hiện quan hệ **tuyến tính** (ví dụ $y = x^2$ với $x \sim \mathcal{N}(0,1)$ — $x$ theo phân phối chuẩn trung bình $0$, phương sai $1$ — có Pearson $= 0$ nhưng MI rất lớn!). MI bắt được **mọi phụ thuộc phi tuyến** và không đòi hỏi giả định phân phối.
   - *Cách tính trong code (`run_default_config_excel.py:125-126`):* Dùng `sklearn.feature_selection.mutual_info_classif` (phân lớp) hoặc `mutual_info_regression` (hồi quy) trên tập train (ước lượng phi tham số dựa trên khoảng cách $k$-láng giềng gần nhất của Kraskov et al., 2004).
4. **Sắp xếp giảm dần theo MI (`mi_ranks = np.argsort(-mi_scores)`):**
   - Đặt lại thứ tự cột sao cho $I(\mathbf{f}_1) \ge I(\mathbf{f}_2) \ge \dots \ge I(\mathbf{f}_f)$.

### 3.2. GLU Embedding Layer (Feature Tokenizer)
- Trong **FT-Transformer**: biến đổi giá trị vô hướng $f_i \in \mathbb{R}$ của cột thứ $i$ bằng ánh xạ tuyến tính $z_i = f_i W_i + b_i \in \mathbb{R}^d$ (với $W_i \in \mathbb{R}^{1 \times d}, b_i \in \mathbb{R}^d$) và gắn thêm 1 token `[CLS]`.
- Trong **ExcelFormer** (`bin/excel_former.py:74-79`): **Bỏ `[CLS]` token**, thay bằng biến đổi phi tuyến có cổng **Tanh-GLU** riêng cho từng cột $i \in \{1,\dots,f\}$:
  $$z_i = \tanh(f_i W_{i,1} + b_{i,1}) \odot (f_i W_{i,2} + b_{i,2}), \quad W_{i,1}, W_{i,2} \in \mathbb{R}^{1 \times d}, \; b_{i,1}, b_{i,2} \in \mathbb{R}^d$$
  trong đó $\tanh(u) = \frac{e^u - e^{-u}}{e^u + e^{-u}} \in (-1, 1)$ áp dụng lên từng phần tử, còn **$\odot$ là tích Hadamard (nhân từng phần tử ở cùng vị trí)**.
- Xếp $f$ vector $z_i$ thành ma trận token đầu vào ở tầng $0$: $z^{(0)} = [z_1, \dots, z_f]^T \in \mathbb{R}^{f \times d}$ (dấu $^T$ là chuyển vị để mỗi token $z_i$ nằm trên một hàng).

### 3.3. Giải quyết (P1): Semi-Permeable Attention (SPA) & Interaction Attenuated Initialization (IAI)

#### A. Semi-Permeable Attention (SPA — Chú ý bán thấm)
- **Công thức (Eq. 1 & 2):**
  $$z' = \operatorname{softmax}\!\left(\frac{(z W_q)(z W_k)^T + M}{\sqrt{d_h}}\right)(z W_v)$$
  trong đó:
  - $z \in \mathbb{R}^{f \times d}$ là ma trận token đầu vào, $z' \in \mathbb{R}^{f \times d}$ là ma trận token đầu ra.
  - $W_q, W_k, W_v \in \mathbb{R}^{d \times d}$ là 3 ma trận trọng số học được chiếu $z$ sang không gian Truy vấn (**Q**uery), Khóa (**K**ey), Giá trị (**V**alue).
  - $\operatorname{softmax}(\cdot)$ chuẩn hóa từng hàng ma trận $f \times f$ thành các trọng số xác suất dương có tổng bằng $1$.
  - $d_h = d / H$ là chiều của mỗi attention head (paper viết $\sqrt{d}$ cho trường hợp 1 head; cài đặt Multi-head mặc định $H=32, d=256 \Rightarrow d_h = 8$, chia cho $\sqrt{8}$ để giữ phương sai tích vô hướng ổn định).
  - $M \in \mathbb{R}^{f \times f}$ là **ma trận mặt nạ cố định (không học)**, với phần tử hàng $i$, cột $j$ là $M[i, j]$:
  $$M[i, j] = \begin{cases} -\infty & \text{nếu } I(\mathbf{f}_i) > I(\mathbf{f}_j) \\ 0 & \text{nếu } I(\mathbf{f}_i) \le I(\mathbf{f}_j) \end{cases}$$
- **Cơ chế "màng bán thấm" (Semi-Permeable):**
  - Hàng $i$ (Query = đặc trưng $i$) chỉ được phép "nhìn" (chú ý tới) các cột $j$ (Key/Value = đặc trưng $j$) có độ quan trọng **lớn hơn hoặc bằng nó** ($I(\mathbf{f}_j) \ge I(\mathbf{f}_i)$).
  - **Luồng thông tin chảy MỘT CHIỀU:** $\text{Đặc trưng quan trọng} \longrightarrow \text{Đặc trưng kém quan trọng hơn}$. Chiều ngược lại bị cộng thêm $-\infty$, khiến $e^{-\infty} = 0$ sau $\operatorname{softmax}$ (cắt hoàn toàn trọng số chú ý)!
  - *Lợi ích kép:*
    1. **Cách ly nhiễu:** Đặc trưng nhiễu ($I \approx 0$) **không thể làm ô nhiễm** biểu diễn của các đặc trưng cốt lõi ($I$ cao).
    2. **Vẫn bảo toàn tương tác cặp bất kỳ:** Giữa đặc trưng mạnh $A$ và yếu $B$, dù $A$ không nhận tin từ $B$, nhưng $B$ *vẫn nhận tin từ $A$* $\Rightarrow$ tương tác $(A, B)$ được mã hóa tại token $B$ rồi đưa vào Prediction Head!
    3. **Phá vỡ một phần tính bất biến quay:** Chặn một nửa các đường truyền thông tin không đối xứng khiến tính bất biến quay của Vanilla Self-Attention bị phá vỡ một phần (nằm giữa FT-Transformer bất biến quay và mạng độc lập biến thiên quay hoàn toàn).
- **Mẹo cài đặt cực gọn trong Source Code (`bin/excel_former.py:115-121`):**
  Vì các cột đã được sắp xếp giảm dần theo MI trước khi vào mạng ($I(\mathbf{f}_0) \ge I(\mathbf{f}_1) \ge \dots \ge I(\mathbf{f}_{f-1})$), điều kiện $I(\mathbf{f}_i) \le I(\mathbf{f}_j)$ tương đương với $j \le i$ — tức là **chính xác mặt nạ tam giác dưới (Causal Mask)** như trong GPT! Token $0$ (MI cao nhất) chỉ nhìn $0$; token $1$ nhìn $\{0,1\}$; token cuối nhìn tất cả $\{0,\dots,f-1\}$.

#### B. Interaction Attenuated Initialization (IAI — Khởi tạo suy giảm tương tác)
- **Động lực:** Nếu loại bỏ hẳn Self-Attention, Transformer xử lý từng cột độc lập $\Rightarrow$ gần như **biến thiên quay (non-rotationally invariant)**. Tuy nhiên tương tác đặc trưng vẫn cần thiết nếu dữ liệu đòi hỏi. Vậy hãy để mô hình **khởi đầu gần như KHÔNG có tương tác**, rồi chỉ "mọc" ra những tương tác thực sự cần thiết dưới lực đẩy của dữ liệu!
- **Công thức (Eq. 3):** Xây dựng trên khởi tạo chuẩn He (Kaiming) [16] hoặc Xavier [9], thu nhỏ phương sai trọng số bởi hệ số suy giảm $\gamma = 10^{-4}$ (giữ nguyên kỳ vọng $\mathbb{E}[w] = 0$):
  $$\operatorname{Var}(w) = \gamma \cdot \operatorname{Var}_{\text{prev}}(w), \quad \mathbb{E}[w] = 0, \quad \gamma = 10^{-4}$$
  trong đó $\operatorname{Var}_{\text{prev}}(w)$ là phương sai trọng số theo khởi tạo He/Xavier chuẩn. Vì độ lệch chuẩn $\sigma = \sqrt{\operatorname{Var}(w)}$, việc nhân phương sai với $\gamma = 10^{-4}$ tương đương nhân độ lệch chuẩn (và cận phân phối đều) với $\sqrt{\gamma} = 10^{-2} = 0.01$ — khớp chính xác `init_scale = 0.01` trong `run_default_config_excel.py:207`!
- **Tại sao tốt hơn ReZero [3] / LayerScale [36] & liên hệ Dynamical Isometry [30]?**
  - Xét khối kết nối tắt (residual block) $y = \mathcal{F}(x) + x$, với $\mathcal{F}(\cdot)$ là nhánh biến đổi phi tuyến (SPA hoặc GLU). Khi trọng số trong $\mathcal{F}$ rất nhỏ ($\sim 10^{-2}$), lúc khởi tạo $\mathcal{F}(x) \approx 0 \Rightarrow y \approx x$.
  - Khi đó **ma trận Jacobian** $\frac{\partial y}{\partial x} = \frac{\partial \mathcal{F}(x)}{\partial x} + I \approx I$ (ma trận đơn vị), nên mọi **giá trị kỳ dị (singular values)** của nó đều gần $1$ (nghĩa là gradient khi nhân ngược qua ma trận Jacobian không bị co về $0$ cũng không bị phóng đại bùng nổ). Tính chất bảo toàn chuẩn gradient này gọi là **Dynamical Isometry** [Saxe et al., 2014].
  - ReZero/LayerScale dùng một hệ số vô hướng $\eta$ (hoặc ma trận đường chéo) nhân bên ngoài toàn bộ khối $y = \eta \mathcal{F}(x) + x$ $\Rightarrow$ bật/tắt cả khối đồng loạt. Ngược lại, IAI thu nhỏ *trực tiếp từng trọng số* của $W_q, W_k, W_v$ $\Rightarrow$ cho phép từng đường tương tác đặc trưng bật lên chọn lọc (**sparse attention**)!

### 3.4. Giải quyết (P3): Attentive Feedforward Network với Tanh-GLU
- **Thay đổi kiến trúc:** Thay thế FFN 2 lớp chuẩn của Transformer:
  $$\text{Vanilla FFN: } z' = \text{Linear}_1(\text{ReLU}(\text{Linear}_2(z)))$$
  bằng **Tanh-GLU** (Eq. 4):
  $$\text{Tanh-GLU: } z' = \tanh(\text{Linear}_1(z)) \odot \text{Linear}_2(z)$$
  trong đó $\text{Linear}_1, \text{Linear}_2$ là hai phép chiếu tuyến tính tác động lên chiều embedding $d$ của $z$, và $\odot$ là phép nhân từng phần tử (Hadamard).
- **Tại sao khắc phục được (P3) Over-smooth Solution?**
  - Phép nhân từng phần tử $\odot$ đóng vai trò **cơ chế cổng chú ý theo từng chiều (gating / element-wise attention)**: nhánh $\tanh(\text{Linear}_1(z)) \in (-1, 1)$ điều biến biên độ và dấu của nhánh tuyến tính $\text{Linear}_2(z)$. Điều này tạo ra biểu diễn phi tuyến bậc cao sắc nét hơn, mô hình hóa tốt các biên quyết định bất quy tắc mà không tăng số lớp tuyến tính!
  - **Tại sao chọn $\tanh$ thay vì $\text{sigmoid}(u) = \frac{1}{1+e^{-u}} \in (0, 1)$ (GLU gốc [31])?** Theo LeCun et al. [24], $\tanh$ có đầu ra đối xứng quanh $0$ (*zero-centered*, nhận cả giá trị âm/dương), tránh hiện tượng gradient luôn cùng dấu (*zig-zagging* trong tối ưu) như sigmoid.
  - **Chi phí:** Trong code (`bin/excel_former.py:222, 308-309`), chỉ cần **1 lớp** `nn.Linear(d, 2*d)` rồi tách đôi (`chunk(2, dim=-1)`) thành $(a, b)$ và tính $a \odot \tanh(b)$. Tổng số tham số của khối FFN này là $2d^2$, tương đương hoặc thậm chí nhẹ hơn Vanilla FFN ($2 \cdot d \cdot d_{\text{ffn}}$ với chiều ẩn $d_{\text{ffn}} \ge d$)!

### 3.5. Prediction Head (Đầu ra dự đoán)
- Đầu ra của tầng Transformer cuối cùng (tầng $L$) là tensor $z^{(L)} \in \mathbb{R}^{f \times d}$.
- Khác với FT-Transformer (chỉ lấy 1 vector `[CLS]` rồi qua 1 lớp Linear), ExcelFormer tổng hợp **tất cả $f$ token** qua 2 bước nén tách biệt (Eq. 5):
  $$p = \phi\!\left(\text{Linear}_d\!\left(\text{PReLU}\!\left(\text{Linear}_f(z^{(L)})\right)\right)\right)$$
  1. $\text{Linear}_f$: nén dọc theo chiều đặc trưng $f \to 1$ (ánh xạ $\mathbb{R}^{f \times d} \to \mathbb{R}^{d}$, thực chất là tổ hợp tuyến tính có trọng số học được của $f$ token đặc trưng).
  2. (Code: `LayerNorm` nếu pre-norm) + kích hoạt **PReLU** (Parametric ReLU: $\text{PReLU}(u) = \max(0,u) + a\min(0,u)$ với độ dốc nhánh âm $a$ là tham số học được).
  3. $\text{Linear}_d$: chiếu theo chiều embedding từ $\mathbb{R}^d \to \mathbb{R}^C$ ($C =$ số lớp cho đa lớp; $C = 1$ cho nhị phân/hồi quy).
  4. $\phi(\cdot)$: hàm kích hoạt đầu ra cuối cùng (`softmax` cho phân lớp đa lớp, `sigmoid` cho phân lớp nhị phân, tuyến tính cho hồi quy trong mã nguồn).

---

## 4. Giải quyết (P2): Hai kỹ thuật Tăng cường Dữ liệu Chuyên biệt cho Bảng

### 4.1. Tại sao Vanilla Mixup thất bại trên dữ liệu bảng?
- **Vanilla Mixup [51]:** Trộn 2 mẫu $(x_1, y_1)$ và $(x_2, y_2)$ bằng tổ hợp lồi với hệ số $\lambda \in [0, 1]$:
  $$x_m = \lambda x_1 + (1-\lambda) x_2, \qquad y_m = \lambda y_1 + (1-\lambda) y_2$$
- Mixup ép mô hình hành xử **tuyến tính** trên đoạn thẳng nối $x_1$ và $x_2$.
- **Xung đột với tính bất quy tắc của dữ liệu bảng:**
  - *Ví dụ y khoa trong paper (Sec. 2.2):* Bệnh nhân $x_1$ (70 tuổi) và $x_2$ (10 tuổi) đều **không** phù hợp điều trị ($y_1 = y_2 = 0$). Mixup ($\lambda = 0.5$) tạo ra bệnh nhân 40 tuổi với nhãn $y_m = 0$, trong khi thực tế người 40 tuổi **phù hợp** điều trị ($y^* = 1$)!
  - *Minh họa hình học (Hình 3 — tập Higgs):* Đoạn thẳng nối hai điểm cùng lớp cắt ngang qua vùng của lớp khác $\Rightarrow$ sinh nhãn sai (*error cases*) và đẩy mô hình về lời giải quá trơn.
  - *Thực nghiệm (Bảng 5):* Vanilla Mixup làm **giảm** hiệu năng của FT-Transformer (từ rank 3.28 xuống 3.80)!

### 4.2. HID-MIX (Hidden / Dimension-wise Mixup — trên không gian Embedding)
- **Áp dụng tại đâu?** Ngay sau lớp Embedding trên $z_1^{(0)}, z_2^{(0)} \in \mathbb{R}^{f \times d}$ của hai mẫu chọn ngẫu nhiên.
- **Công thức (Eq. 6):**
  $$\begin{cases} z_m^{(0)} = S_H \odot z_1^{(0)} + (\mathbf{1}_H - S_H) \odot z_2^{(0)} \\ y_m = \lambda_H y_1 + (1 - \lambda_H) y_2 \end{cases}$$
  Giải thích từng ký hiệu:
  - $\lambda_H \sim \operatorname{Beta}(\alpha_H, \alpha_H)$: số thực $\lambda_H \in [0, 1]$ lấy mẫu từ **phân phối Beta đối xứng** với siêu tham số $\alpha_H$ (mặc định $\alpha_H = 0.5$: mật độ hình chữ U, xác suất cao gần $0$ hoặc $1$, hạn chế pha trộn quá cực đoan ở $0.5$).
  - $\lfloor \lambda_H d \rfloor$: **hàm sàn (floor)** — làm tròn xuống số nguyên của tích $\lambda_H \times d$.
  - Vector mặt nạ nhị phân $s_h \in \{0,1\}^d$: có đúng $\lfloor \lambda_H d \rfloor$ phần tử bằng $1$ (chọn ngẫu nhiên), còn lại bằng $0$.
  - **Điểm then chốt:** Ma trận mặt nạ $S_H = [s_h, s_h, \dots, s_h]^T \in \{0,1\}^{f \times d}$ lặp lại **cùng một vector $s_h$ cho cả $f$ đặc trưng**! Nghĩa là ta hoán đổi *nguyên từng chiều embedding* (toàn bộ cột dọc của ma trận $f \times d$) giữa 2 mẫu.
  - $\mathbf{1}_H \in \mathbb{R}^{f \times d}$: ma trận toàn số $1$ cùng kích thước với $S_H$, nên $(\mathbf{1}_H - S_H)$ là mặt nạ bù (chỗ nào $S_H = 1$ thì $\mathbf{1}_H - S_H = 0$ và ngược lại).
- **Trực giác sâu sắc — Cơ chế giống Bagging Predictor [Breiman, 1996]:**
  - Vì mỗi giá trị $z_{i,k}$ (phần tử hàng $i$, cột $k$ của ma trận token $z^{(0)}$) được chiếu độc lập từ đặc trưng vô hướng $f_i$, nên mỗi chiều embedding $k \in \{1,\dots,d\}$ giống như một **"bản sao hồ sơ" (profile)** của cả dòng dữ liệu.
  - Khi trộn ngẫu nhiên các chiều $k$ từ mẫu 1 và mẫu 2, mạng bị ép phải học cách xử lý **độc lập và đồng đều** từng chiều embedding (không được ỷ lại vào vài chiều trội) $\Rightarrow$ tạo hiệu ứng **ensemble/bagging** nội tại, vừa tăng kích thước dữ liệu, vừa kháng nhiễu cực tốt mà KHÔNG làm méo giá trị đặc trưng gốc!

### 4.3. FEAT-MIX (Feature-wise Mixup có trọng số MI — trên không gian Đặc trưng)
- **Áp dụng tại đâu?** Hoán đổi trực tiếp tập con các **đặc trưng (cột)** giữa hai mẫu $x_1, x_2 \in \mathbb{R}^f$ (giữ nguyên giá trị hợp lệ của từng cột, không nội suy tuyến tính!).
- **Công thức (Eq. 7 & 8):**
  $$\begin{cases} x_m = s_F \odot x_1 + (\mathbf{1}_F - s_F) \odot x_2 \\ y_m = \Lambda y_1 + (1 - \Lambda) y_2 \end{cases}, \qquad \Lambda = \frac{\sum_{s_F^{(i)}=1} I(\mathbf{f}_i)}{\sum_{i=1}^f I(\mathbf{f}_i)}$$
  Giải thích từng ký hiệu:
  - $\lambda_F \sim \operatorname{Beta}(\alpha_F, \alpha_F)$ (mặc định $\alpha_F = 0.5$): tỷ lệ số cột cần chọn từ mẫu $x_1$.
  - $s_F \in \{0,1\}^f$: vector mặt nạ nhị phân độ dài $f$, có $\lfloor \lambda_F f \rfloor$ phần tử bằng $1$ chọn ngẫu nhiên; $s_F^{(i)}$ là phần tử thứ $i$ của $s_F$; $\mathbf{1}_F \in \mathbb{R}^f$ là vector toàn số $1$.
  - $\Lambda \in [0, 1]$ (Lambda viết hoa): **hệ số trộn nhãn có trọng số MI**, bằng tỷ số giữa *tổng điểm MI của các cột lấy từ $x_1$* ($\sum_{s_F^{(i)}=1} I(\mathbf{f}_i)$) chia cho *tổng điểm MI của toàn bộ $f$ cột* ($\sum_{i=1}^f I(\mathbf{f}_i)$).
- **Tại sao vượt trội hơn CutMix [50] (dùng trong SAINT [32])?**
  - CutMix trộn nhãn theo *tỷ lệ số cột*: $\Lambda_{\text{CutMix}} = \lambda_F$. Nếu 4 cột lấy từ $x_1$ đều là cột nhiễu ($I \approx 0$) còn 2 cột lấy từ $x_2$ là cột quyết định nhãn, CutMix vẫn gán $2/3$ trọng số nhãn cho $x_1$ $\Rightarrow$ nhãn bị sai nghiêm trọng!
  - FEAT-MIX cân trọng số nhãn $\Lambda$ theo **tổng Mutual Information** của các cột được chọn (như ví dụ Hình 4b: 4 cột của $x_1$ có tổng MI $= 0.2+0.1+0.1+0.1 = 0.5$, 2 cột của $x_2$ có tổng MI $= 0.1+0.4 = 0.5 \Rightarrow \Lambda = 0.5$, không phải $2/3$!).
- **Tác dụng kép phá vỡ bất biến quay:** Việc ghép ngẫu nhiên cột của 2 mẫu khác nhau phá vỡ các tương quan giả tạo giữa các cột, thúc đẩy mô hình học giải pháp ít tương tác thừa (đồng nhất mục tiêu với SPA và IAI!).
- **Lưu ý triển khai:** Có thể dùng nối tiếp `Hid-Mix(Emb(Feat-Mix(x,y)))`, nhưng thực nghiệm cho thấy dùng **duy nhất một trong hai** (chọn loại tốt nhất theo từng bảng, hoặc mặc định `Hid-Mix`) đạt hiệu quả cao nhất.

---

## 5. Đối chiếu Chi tiết giữa Paper và Source Code (Điểm cộng lớn khi vấn đáp!)
Đọc trực tiếp mã nguồn chính thức (`bin/excel_former.py`, `lib/aug_utils.py`, `lib/data.py`, `run_default_config_excel.py`, `tune_only_mix.py`, `tune_fully_after_mix_tune.py`) phát hiện **6 chi tiết kỹ thuật cực thú vị** không ghi rõ hoặc hơi khác so với bài báo:

| Khía cạnh | Trong Paper (KDD '24) | Trong Source Code chính thức (`ExcelFormer/`) | Ý nghĩa / Ghi chú |
|---|---|---|---|
| **1. Mask của SPA** | Eq. (2): $M[i,j] = -\infty$ nếu $I(\mathbf{f}_i) > I(\mathbf{f}_j)$, ghi cài đặt dùng $-10^5$. | Sắp xếp cột giảm dần theo MI trước, rồi dùng **Causal Mask** `j <= i` với giá trị `-1e4` (`bin/excel_former.py:118-120`). | Tối ưu tốc độ cực tốt; nếu 2 cột có MI bằng nhau hệt nhau, mask vẫn chặn 1 chiều theo thứ tự sort. |
| **2. Phạm vi IAI** | Sec. 3.1 nói áp dụng Eq. (3) ($\gamma=10^{-4}$) cho toàn bộ tham số trong module **SPA**. | Áp dụng `scale=0.01` ($\sigma \times 0.01 \Leftrightarrow \text{Var} \times 10^{-4}$) cho `W_q, W_k, W_v` của SPA **VÀ** cả `linear0` của khối **GLU**! (`W_out` giữ `scale=1`). | Mở rộng Dynamical Isometry cho cả 2 nhánh residual (SPA và GLU). |
| **3. Vị trí FEAT-MIX** | Hình 4(b) & Eq. (7) mô tả áp dụng trên dữ liệu đầu vào $x_1, x_2 \in \mathbb{R}^f$. | Thực tế chạy sau `self.tokenizer(x_num)` trên $z^{(0)} \in \mathbb{R}^{f \times d}$ với mask `(b, f, 1)` (`bin/excel_former.py:287-293`). | **Tương đương toán học hoàn toàn** vì `Tokenizer` biến đổi độc lập từng cột $z_i = g_i(x_i)$. |
| **4. Lấy mẫu mask Mix** | Ghi chọn đúng $\lfloor \lambda d \rfloor$ (Hid-Mix) hay $\lfloor \lambda f \rfloor$ (Feat-Mix) phần tử. | Lấy mẫu Bernoulli độc lập: `rand(b, d) < shuffle_rates` và `rand(b, f) > shuffle_rates` (`lib/aug_utils.py:9, 24`). | Kỳ vọng số phần tử đúng bằng $\lambda d$ (hoặc $(1-\lambda)f$); nhanh và dễ vector hóa theo batch. |
| **5. Prediction Head cho Hồi quy** | Eq. (5) viết: *"For regression and binary classification, $C=1$ and $\phi$ is sigmoid."* | Đầu ra `self.head(x)` là **tuyến tính (logits / raw value)**; hồi quy dùng `F.mse_loss` trực tiếp trên đầu ra không qua sigmoid (`run_default_config_excel.py:248`). | Đây là **typo nhỏ trong paper**: mục tiêu hồi quy được chuẩn hóa zero-mean unit-std (có giá trị âm và $>1$), không thể dùng sigmoid! |
| **6. Lịch học (LR Schedule) & Pre-Norm** | Chỉ nêu AdamW, $\text{lr}=10^{-4}$, early stop patience 32. | Có **10 epoch Linear Warmup** + **CosineAnnealingLR** (`T_max=490`); `prenormalization=True` nhưng lớp 0 bỏ `norm0`; đầu ra có `last_normalization` trước `PReLU`. | Chi tiết quan trọng khi bạn tiến hành chạy lại thực nghiệm (reproduce). |

---

## 6. Tổng hợp Kết quả Thực nghiệm & Luận điểm Cốt lõi

### 6.1. Thiết lập thực nghiệm nghiêm khắc
- **117 tập dữ liệu thực tế:** 96 tập nhỏ ($<10\text{K}$ mẫu, từ Taptap) + 21 tập lớn ($10\text{K} \to 581{,}835$ mẫu).
- **Chia dữ liệu:** 80% Train (trong đó 20% làm Val) / 20% Test, lặp **5 random seeds**.
- **Độ đo:** AUC (phân lớp nhị phân), Accuracy (đa lớp), nRMSE ($-\text{RMSE}$, hồi quy — thêm dấu âm để càng cao càng tốt) $\rightarrow$ quy về **Average Rank ($\downarrow$)** (hạng trung bình càng nhỏ càng tốt).
- **Đối thủ mạnh được tuning tối đa:** XGBoost và CatBoost được tăng từ 2000 lên **4096 cây** và từ 100 lên **500 vòng Optuna**; các DNN (FTT, SAINT, MLP, DCNv2, AutoInt, TabPFN) được tuning 50 vòng; TransTab và XTab dùng pretrained rồi fine-tune.
- **Hai chế độ tuning của ExcelFormer (chỉ 50 vòng Optuna):**
  - **Mix Tuned:** Giữ cố định kiến trúc mặc định ($L=3, d=256, H=32, \text{lr}=10^{-4}$), chỉ tìm `mix_type` $\in \{\text{feat}, \text{hid}, \text{none}\}$ và $\beta \in [0.1, 3.0]$.
  - **Fully Tuned:** Khởi đầu từ cấu hình tốt nhất của Mix Tuned (`study.enqueue_trial`), tối ưu thêm `n_layers` $\in [2,5]$, `n_heads` $\in \{4,8,16,32\}$, `d_token` $\in \{64,128,256\}$, `residual_dropout` $\in [0, 0.5]$, `lr` $\in [3\cdot 10^{-5}, 10^{-3}]$, `weight_decay`.

### 6.2. Bốn kết luận thực nghiệm đắt giá
1. **Thắng toàn diện trên 96 bảng nhỏ (Bảng 1):**
   - Không dùng DA (`No DA (t)`): ExcelFormer hạng **4.11** > XGBoost tuned (4.20) > FTT tuned (4.32).
   - **Mặc định không tuning:** `Hid-Mix (d)` (**3.62**) và `Feat-Mix (d)` (**3.91**) đều thắng toàn bộ đối thủ đã tuning nặng!
   - `Mix Tuned` (**3.20 ± 2.10**) thắng cả `Fully Tuned` (**3.41 ± 2.12**) trên bảng nhỏ $\Rightarrow$ với ngân sách 50 vòng trên bảng nhỏ, tìm trong không gian nhỏ (chỉ 2 siêu tham số mixup) hiệu quả và ít overfit tập validation hơn!
2. **Thắng áp đảo trên 21 bảng lớn (Bảng 2):**
   - Mặc định: `Excel w/ Hid-Mix` (**4.76**) vượt xa FTT (6.71), CatBoost (7.52), XGBoost (8.52) mặc định, và vượt cả FTT tuned (5.19), CatBoost tuned (6.24)!
   - Tinh chỉnh: `Excel (Fully Tuned)` (**2.05 ± 1.40**) > `Excel (Mix Tuned)` (**2.38 ± 1.53**) $\gg$ XGBoost tuned (4.29) > FTT tuned (5.19) > CatBoost tuned (6.24). Trên dữ liệu lớn, `Fully Tuned` phát huy tối đa sức mạnh.
3. **Chứng minh "Sure Bet" qua phân tầng 7 nhóm (Bảng 3):**
   - `Mix Tuned` đứng **#1 ở 7/7 phân nhóm** (Classification, Regression, $N \ge 500$, $N < 500$, $f < 8$, $8 \le f < 16$, $f \ge 16$).
   - `Hid-Mix (default)` đứng **#1 ở 6/7 phân nhóm** (chỉ đứng #2 sau XGBoost tuned ở Regression: 3.81 vs 3.43).
   - Vị trí #2 liên tục thay đổi (TabPFN, XGBoost, FTT, CatBoost) $\Rightarrow$ các mô hình khác có "sở trường cục bộ", còn ExcelFormer ổn định trên mọi kịch bản.
4. **Ablation Study khẳng định từng đóng góp (Bảng 4 & 5):**
   - Kiến trúc (không DA): Baseline (4.31) $\to$ +SPA (3.87) $\to$ +IAI (3.73) $\to$ +GLU (3.71) $\to$ **+SPA+IAI (2.45 — cộng hưởng nhảy vọt!)** $\to$ **Đầy đủ +SPA+IAI+GLU (2.31)**.
   - Tăng cường dữ liệu: Thứ tự bất biến trên cả FT-Transformer lẫn ExcelFormer: **Hid-Mix > Feat-Mix > CutMix > N/A > Vanilla Mixup**.

---

## 7. Phản biện Khoa học & Ngân hàng Câu hỏi Vấn đáp (Q&A Survival Guide)

### Câu 1: *Tại sao gọi là "Semi-Permeable Attention"? Nếu thông tin chỉ chảy từ cột quan trọng sang cột kém quan trọng, vậy cột quan trọng không bao giờ học được tương tác với cột yếu hơn sao?*
- **Trả lời:** Đúng là biểu diễn của token quan trọng $A$ không bị thay đổi bởi token yếu $B$ (nhằm bảo vệ $A$ khỏi nhiễu). Tuy nhiên, **tương tác giữa $A$ và $B$ KHÔNG hề mất đi**: token $B$ nhận thông tin từ $A$ qua SPA, nên token $B$ sau khối attention chứa thông tin kết hợp $(A, B)$. Ở cuối mạng, **Prediction Head** dùng lớp `Linear_f` tổng hợp tuyến tính **tất cả $f$ token** (cả $A$ lẫn $B$), nên thông tin tương tác tại $B$ vẫn đóng góp vào dự đoán cuối cùng! (Đây cũng là lý do ExcelFormer bỏ `[CLS]` token!).

### Câu 2: *Mutual Information chỉ là độ đo đơn biến $I(\mathbf{f}_i; y)$. Điều gì xảy ra nếu 2 cột riêng lẻ có MI rất thấp nhưng kết hợp lại cực kỳ quan trọng (ví dụ hàm XOR $y = x_1 \oplus x_2$, với $\oplus$ là phép logic XOR: bằng $1$ khi $x_1 \neq x_2$ và bằng $0$ khi $x_1 = x_2$)?*
- **Trả lời:** Đây chính là **một hạn chế thực sự của paper** (và là hướng cải tiến tiềm năng rất hay cho phần bài tập sau!). Trong trường hợp XOR, $I(x_1; y) \approx 0$ và $I(x_2; y) \approx 0$, cả hai cột đều bị xếp ở cuối dãy sau khi sort. May mắn là trong SPA, hai cột đứng cuối *vẫn nhìn thấy nhau* (nếu $x_2$ đứng sau $x_1$, $x_2$ vẫn attend tới $x_1$ để tính XOR), nhưng chúng đồng thời cũng bị nhận thêm thông tin từ các cột nhiễu khác nếu cột nhiễu vô tình có ước lượng MI cao hơn một chút. Ngoài ra, trong **FEAT-MIX**, trọng số $\Lambda$ sẽ đánh giá thấp đóng góp của hai cột này. $\Rightarrow$ *Hướng cải tiến nhỏ:* Dùng độ quan trọng xét đến tương tác (ví dụ Permutation Importance, SHAP, hoặc Conditional MI / Tree-based feature importance) thay cho Univariate MI!

### Câu 3: *Trong Bảng 1 (96 bảng nhỏ), tại sao "Mix Tuned" (3.20) lại tốt hơn "Fully Tuned" (3.41), dù không gian tìm kiếm của Fully Tuned bao trùm cả Mix Tuned?*
- **Trả lời:** Cả hai cùng bị giới hạn ngân sách tìm kiếm là **50 vòng Optuna**. Mix Tuned chỉ phải tối ưu 2 tham số (`mix_type` và $\beta$) nên Optuna nhanh chóng tìm ra điểm tối ưu mà không bị overfit tập validation. Ngược lại, Fully Tuned phải tìm trong không gian ~8 chiều (kiến trúc + optimizer + mixup) chỉ với 50 mẫu thử trên tập dữ liệu nhỏ (tập validation rất nhỏ, phương sai cao) $\Rightarrow$ vừa khó hội tụ tới nghiệm tối ưu toàn cục, vừa dễ **overfit lên tập validation**! Bằng chứng: trên 21 bảng lớn (Bảng 2, tập val lớn và ổn định), `Fully Tuned` (2.05) đã vượt qua `Mix Tuned` (2.38).

### Câu 4: *Tại sao không dùng luôn cả Hid-Mix và Feat-Mix cùng lúc mà chỉ chọn một trong hai?*
- **Trả lời:** Về mặt kỹ thuật hoàn toàn nối tiếp được: `Hid-Mix(Emb(Feat-Mix(x,y)))`. Tuy nhiên cả hai đều là điều chuẩn mạnh (strong regularizers) làm nhiễu hóa dữ liệu huấn luyện; kết hợp cả hai cùng lúc trên nhiều bảng (nhất là bảng nhỏ hoặc ít nhiễu) có thể gây **underfitting** (điều chuẩn quá mạnh làm mất tín hiệu gốc). Thực nghiệm tác giả xác nhận chọn một phương pháp phù hợp (thường `Hid-Mix` nhỉnh hơn chút ở mặc định) cho kết quả tốt hơn.

### Câu 5: *Tại sao phân phối Beta trong Mixup/Hid-Mix/Feat-Mix lại đặt mặc định $\alpha = 0.5$?*
- **Trả lời:** Mật độ của $\operatorname{Beta}(0.5, 0.5)$ có **hình chữ U** (tập trung xác suất lớn ở gần $0$ và gần $1$, thấp ở giữa $0.5$). Điều này nghĩa là phần lớn các mẫu tổng hợp vẫn nằm **gần với một trong hai mẫu thực** (chỉ thay đổi một phần nhỏ chiều embedding hoặc đặc trưng), tránh sinh ra quá nhiều mẫu lai 50-50 quá xa phân phối dữ liệu thật!

### Câu 6: *IAI có đơn giản là đặt tất cả trọng số về 0 không? Nếu đặt về 0 thì sao?*
- **Trả lời:** KHÔNG đặt về $0$ hoàn toàn! Nếu đặt $W_q = W_k = W_v = 0$, mạng rơi vào điểm yên ngựa đối xứng (*symmetry problem*), gradient của $W_q, W_k$ qua phép nhân $Q K^T$ đều bằng $0$ nên attention không bao giờ học được! IAI giữ phân phối ngẫu nhiên kỳ vọng $0$ nhưng thu nhỏ phương sai rất bé ($\gamma = 10^{-4} \Leftrightarrow \text{std} \times 0.01$): đủ nhỏ để ban đầu $y = \mathcal{F}(x) + x \approx x$ (phá vỡ tương tác sớm + giữ Dynamical Isometry), nhưng vẫn khác $0$ để phá vỡ đối xứng và cho phép gradient nuôi lớn các đường tương tác cần thiết.

### Câu 7: *Độ phức tạp tính toán của ExcelFormer so với FT-Transformer và GBDT như thế nào?*
- **So với FT-Transformer:** Tương đương về số tham số và chi phí: $O(L \cdot f^2 \cdot d + L \cdot f \cdot d^2)$ (trong đó $L$ là số tầng, $f$ là số cột, $d$ là chiều embedding — hạng tử $f^2 d$ đến từ phép nhân ma trận attention, còn $f d^2$ đến từ các phép chiếu tuyến tính $W_q, W_k, W_v$ và Tanh-GLU). SPA chỉ cộng thêm mask cố định $M$ (tốn $0$ tham số); Tanh-GLU dùng 1 lớp `Linear(d, 2d)` còn nhẹ hơn FFN mở rộng của FTT; không có `[CLS]` token.
- **So với GBDT:** Khi số cột $f$ rất lớn ($f > 1000$), độ phức tạp bậc hai $O(f^2)$ của attention theo số cột là điểm nghẽn bộ nhớ (trong code phải giảm batch size xuống 16, hoặc bật tùy chọn `kv_compression` kiểu Linformer). Ngoài ra thời gian suy luận trên CPU của DNN vẫn chậm hơn GBDT.

### Câu 8: *Đọc code thấy CatBoostEncoder fit trên tập train — có vấn đề gì cần lưu ý khi chạy lại thực nghiệm không?*
- **Trả lời:** Có! Trong `run_default_config_excel.py:103-109`, `CatBoostEncoder` được `.fit(X_cat['train'], y['train'])` rồi gọi `.transform(X_cat['train'])` thay vì `.fit_transform(...)`. Trong thư viện `category_encoders`, `.fit_transform` mới áp dụng cơ chế *ordered target statistics* (tránh target leakage trên tập train), còn `.transform` trên tập train sẽ dùng thống kê của toàn tập train bao gồm cả chính dòng đó! Ngoài ra, `QuantileTransformer` chỉ chạy cho `X_num` *trước* khi ghép cột categorical đã encode (vì `build_dataset` chạy trước `CatBoostEncoder`), nên các cột categorical sau khi encode không qua `QuantileTransformer`. Đây là chi tiết cực kỳ đáng giá khi tái lập thực nghiệm và đề xuất cải tiến!
