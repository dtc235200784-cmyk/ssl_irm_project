# CHƯƠNG 3. PHƯƠNG PHÁP VÀ THIẾT KẾ THÍ NGHIỆM

Chương này mô tả chi tiết phương pháp nhóm sử dụng và cách thiết kế thí nghiệm để trả lời câu hỏi nghiên cứu. Mục 3.1 giới thiệu quy trình tổng thể. Các mục 3.2 đến 3.5 trình bày dữ liệu, phép tăng cường, kiến trúc mô hình và hàm mất mát. Mục 3.6 là trọng tâm của chương: hai chiến lược chọn mẫu âm và phân tích kỳ vọng số mẫu âm giả theo từng lớp. Các mục 3.7 đến 3.9 trình bày thiết lập huấn luyện, giao thức đánh giá và cách so sánh theo cặp.

## 3.1. Tổng quan quy trình

Hình 3.1 tóm tắt quy trình thí nghiệm. Từ CIFAR-10, Bước 1 tạo một tập huấn luyện mất cân bằng 10:1 cố định và một tập xác thực cân bằng tách riêng. Với mỗi seed, nhóm huấn luyện **hai** mô hình SimCLR giống hệt nhau về mọi mặt, chỉ khác cách chọn 32 mẫu âm. Sau 100 vòng, mỗi bộ mã hoá được đóng băng và đánh giá bằng một bộ phân loại tuyến tính. Bước 5 đối chiếu kết quả của hai mô hình **trong cùng cặp**, rồi tổng hợp qua các cặp.

![Hình 3.1. Quy trình thí nghiệm: hai cấu hình trong một cặp dùng chung dữ liệu, trọng số ban đầu và phép biến đổi ảnh](figures/fig_3_1_pipeline.png){width=16cm}

Thiết kế theo cặp có mục đích loại bỏ các nguồn khác biệt không liên quan. Kết quả học sâu dao động đáng kể theo seed [53]. Nếu hai cấu hình dùng trọng số ban đầu hoặc thứ tự lô khác nhau, chênh lệch đo được có thể chỉ do may rủi. Khi hai cấu hình trong cặp chỉ khác đúng một yếu tố, chênh lệch giữa chúng phản ánh tác động của yếu tố đó rõ hơn.

## 3.2. Dữ liệu

### 3.2.1. Bộ dữ liệu CIFAR-10

CIFAR-10 [50] gồm 60.000 ảnh màu kích thước 32 × 32 điểm ảnh, thuộc 10 lớp đối tượng. Tập huấn luyện chuẩn có 50.000 ảnh và tập kiểm thử chuẩn có 10.000 ảnh. Cả hai tập đều cân bằng, lần lượt 5.000 và 1.000 ảnh mỗi lớp. Ảnh có độ phân giải thấp, đối tượng thường chiếm phần lớn khung hình nhưng nền và góc chụp rất đa dạng.

Một số cặp lớp trong CIFAR-10 dễ nhầm với nhau vì có hình dạng hoặc bối cảnh tương tự: mèo và chó; ô tô và xe tải; máy bay và tàu thủy, do cùng có nền trời hoặc biển màu xanh; hươu và ngựa. Đáng chú ý là với cách đánh số lớp chuẩn, **mỗi lớp ít ảnh đều có một "lớp anh em" dễ nhầm thuộc nhóm nhiều ảnh hoặc trung gian**: tàu thủy với máy bay, xe tải với ô tô, ngựa với hươu. Vì vậy, nếu biểu diễn của lớp ít ảnh bị kéo về phía lớp nhiều ảnh, lỗi sẽ tập trung vào các cặp này. Ma trận nhầm lẫn ở Chương 5 được đọc theo hướng đó.

### 3.2.2. Tạo tập huấn luyện mất cân bằng CIFAR-10-LT

Nhóm tạo CIFAR-10-LT theo quy ước phổ biến [22], [23]: số ảnh giảm theo hàm mũ của chỉ số lớp. Với $n_{\max} = 4.500$, $\rho = 10$ và $C = 10$, số ảnh của lớp $c$ là:

$$n_c = 10 \cdot \operatorname{round}\!\left( \frac{4500 \cdot 10^{-c/9}}{10} \right), \qquad c = 0, 1, \dots, 9 \qquad (3.1)$$

Phép làm tròn đến hàng chục giúp con số gọn và dễ kiểm tra, mà vẫn giữ đúng tỷ lệ $4.500 / 450 = 10$. Thuật toán chia dữ liệu như sau:

1. Với mỗi lớp $c$, lấy 5.000 chỉ số ảnh của lớp đó trong tập huấn luyện gốc và xáo trộn bằng bộ sinh số ngẫu nhiên `numpy.random.RandomState(42)`.
2. Lấy 500 chỉ số đầu tiên làm **tập xác thực**.
3. Lấy $n_c$ chỉ số tiếp theo làm **tập huấn luyện LT**. Hai tập vì vậy không giao nhau.
4. Ghi tất cả chỉ số vào tệp `splits/cifar10_lt_r10_seed42.json`. Mọi bước sau đều đọc tệp này, không chia lại.

Bảng 3.1 cho kết quả chia dữ liệu. Các số liệu này do chương trình Bước 1 tính và tự kiểm tra (Mục 4.4).

Table: Bảng 3.1. Tập huấn luyện CIFAR-10-LT (tỷ lệ 10:1, seed 42) và tập xác thực

| Mã | Lớp | Ảnh huấn luyện | Tỷ trọng | Ảnh xác thực | Nhóm |
|:----:|:--------------|----------:|----------:|----------:|:----------|
| 0 | Máy bay (airplane) | 4.500 | 24,47% | 500 | Nhiều ảnh |
| 1 | Ô tô (automobile) | 3.480 | 18,92% | 500 | Nhiều ảnh |
| 2 | Chim (bird) | 2.700 | 14,68% | 500 | Nhiều ảnh |
| 3 | Mèo (cat) | 2.090 | 11,36% | 500 | Trung gian |
| 4 | Hươu (deer) | 1.620 | 8,81% | 500 | Trung gian |
| 5 | Chó (dog) | 1.250 | 6,80% | 500 | Trung gian |
| 6 | Ếch (frog) | 970 | 5,27% | 500 | Trung gian |
| 7 | Ngựa (horse) | 750 | 4,08% | 500 | Ít ảnh |
| 8 | Tàu thủy (ship) | 580 | 3,15% | 500 | Ít ảnh |
| 9 | Xe tải (truck) | 450 | 2,45% | 500 | Ít ảnh |
| | **Tổng** | **18.390** | **100,00%** | **5.000** | |

Ba nhóm lớp được cố định trước khi chạy thí nghiệm: **nhiều ảnh** gồm lớp 0–2 (10.680 ảnh, 58,08%), **trung gian** gồm lớp 3–6 (5.930 ảnh, 32,25%) và **ít ảnh** gồm lớp 7–9 (1.780 ảnh, 9,68%). Nhóm ít ảnh là đối tượng của giả thuyết H2.

![Hình 3.2. Cách chia tập huấn luyện gốc thành tập xác thực cân bằng và tập huấn luyện mất cân bằng](figures/fig_3_2_split.png){width=16cm}

### 3.2.3. Tập xác thực và tập kiểm thử

Hai tập dùng để đánh giá đều **cân bằng**. Tập xác thực gồm 5.000 ảnh lấy từ tập huấn luyện gốc, chỉ dùng để chọn phiên bản bộ phân loại tuyến tính tốt nhất. Tập kiểm thử chuẩn gồm 10.000 ảnh, chỉ dùng **một lần** cho mỗi mô hình sau khi đã chốt bộ phân loại. Nhãn của tập huấn luyện LT không được dùng khi học biểu diễn; nhãn chỉ dùng khi huấn luyện bộ phân loại tuyến tính.

Tập xác thực cân bằng có hai lợi ích. Thứ nhất, Macro-F1 trên tập này phản ánh đúng mục tiêu cuối cùng, tức nhận dạng tốt mọi lớp. Thứ hai, mỗi lớp có đủ 500 ảnh để ước lượng recall ổn định; sai số chuẩn của recall quanh 50% chỉ khoảng 2,2 điểm phần trăm.

## 3.3. Tăng cường dữ liệu

Phép tăng cường quyết định thế nào là "cùng một ảnh" đối với mô hình, nên ảnh hưởng mạnh tới chất lượng biểu diễn [1]. Nhóm dùng bộ tăng cường của SimCLR cho CIFAR-10, theo đúng sườn dự án (Bảng 3.2). Không dùng làm mờ Gauss, vì với ảnh 32 × 32 phép này làm mất quá nhiều chi tiết [1].

Table: Bảng 3.2. Chuỗi tăng cường dữ liệu tạo hai phiên bản của mỗi ảnh

| Thứ tự | Phép biến đổi | Tham số | Mục đích |
|:------:|:----------------|:--------------------|:--------------------|
| 1 | Cắt ngẫu nhiên và đổi kích thước | Diện tích cắt 20–100% ảnh gốc; đưa về 32 × 32 | Mô hình phải nhận ra đối tượng khi chỉ thấy một phần |
| 2 | Lật ngang | Xác suất 0,5 | Bất biến với chiều trái/phải |
| 3 | Biến dạng màu | Độ sáng, tương phản, bão hoà 0,4; sắc độ 0,1; áp dụng với xác suất 0,8 | Không cho mô hình "gian lận" bằng biểu đồ màu |
| 4 | Chuyển ảnh xám | Xác suất 0,2 | Giảm phụ thuộc vào màu |
| 5 | Chuẩn hoá | Trung bình (0,4914; 0,4822; 0,4465), độ lệch chuẩn (0,2470; 0,2435; 0,2616) | Đưa giá trị điểm ảnh về thang chuẩn |

Mỗi ảnh $x$ trong lô được biến đổi **hai lần độc lập** để tạo $\tilde{x} = t(x)$ và $\tilde{x}' = t'(x)$. Khi đánh giá tuyến tính, ảnh chỉ được chuẩn hoá (bước 5), không cắt, không lật và không đổi màu.

## 3.4. Kiến trúc mô hình

Mô hình SimCLR gồm bộ mã hoá ResNet-18 bản CIFAR và đầu chiếu MLP (Hình 3.3). Bảng 3.3 liệt kê các khối và số tham số; các con số được đếm trực tiếp từ mã nguồn.

![Hình 3.3. Kiến trúc mô hình: ResNet-18 bản CIFAR và đầu chiếu MLP](figures/fig_3_3_resnet.png){width=16cm}

Table: Bảng 3.3. Các khối của mô hình và số tham số

| Khối | Cấu hình | Kích thước đầu ra | Số tham số |
|:------------|:--------------------|:------------|----------:|
| conv1 + bn1 | Tích chập 3 × 3, 64 kênh, bước 1; BN; ReLU | 64 × 32 × 32 | 1.856 |
| layer1 | 2 khối dư, 64 kênh | 64 × 32 × 32 | 147.968 |
| layer2 | 2 khối dư, 128 kênh, khối đầu bước 2 | 128 × 16 × 16 | 525.568 |
| layer3 | 2 khối dư, 256 kênh, khối đầu bước 2 | 256 × 8 × 8 | 2.099.712 |
| layer4 | 2 khối dư, 512 kênh, khối đầu bước 2 | 512 × 4 × 4 | 8.393.728 |
| Gộp trung bình toàn cục | — | 512 | 0 |
| **Bộ mã hoá $f$** | | $h \in \mathbb{R}^{512}$ | **11.168.832** |
| Đầu chiếu $g$ | Linear 512 → 512, ReLU, Linear 512 → 128 | 128 | 328.320 |
| Chuẩn hoá L2 | $z = g(h)/\lVert g(h) \rVert_2$ | 128 | 0 |
| **Toàn bộ mô hình SimCLR** | | | **11.497.152** |

Có ba điểm cần lưu ý:

- **Hai phiên bản dùng chung một mạng.** 128 phiên bản của một lô được ghép thành một tensor và đi qua mạng **một lần**. Lớp chuẩn hoá theo lô vì vậy tính thống kê trên cả 128 phiên bản.
- **Đầu chiếu chỉ dùng khi tiền huấn luyện.** Sau khi huấn luyện xong, đầu chiếu bị bỏ. Đánh giá tuyến tính dùng đặc trưng 512 chiều $h$ [1].
- **Vector $z$ được chuẩn hoá L2.** Nhờ vậy, tích vô hướng $z_i^\top z_k$ chính là độ tương đồng cosine, nằm trong khoảng $[-1, 1]$.

## 3.5. Hàm mất mát

### 3.5.1. Ma trận độ tương đồng và tập ứng viên âm

Một lô gồm $B = 64$ ảnh gốc tạo ra $2B = 128$ phiên bản. Chương trình xếp chúng thành ma trận $Z = [z_1; z_2] \in \mathbb{R}^{128 \times 128}$: 64 hàng đầu là phiên bản thứ nhất, 64 hàng sau là phiên bản thứ hai của cùng các ảnh theo đúng thứ tự. Ma trận độ tương đồng là:

$$S = Z Z^\top \in \mathbb{R}^{2B \times 2B}, \qquad s_{i,k} = z_i^\top z_k \qquad (3.2)$$

Với cách xếp này, cặp dương của phiên bản $i$ có chỉ số $p(i) = (i + B) \bmod 2B$. Tập **ứng viên âm** của $i$ gồm mọi phiên bản trừ chính nó và cặp dương:

$$\mathcal{C}_i = \left\{ k : 0 \le k \le 2B-1,\ k \ne i,\ k \ne p(i) \right\}, \qquad \operatorname{card}(\mathcal{C}_i) = 2B - 2 = 126 \qquad (3.3)$$

Hình 3.4 minh hoạ cấu trúc này với lô nhỏ $B = 4$. Trong mã nguồn, hàm `candidate_index` tạo ma trận chỉ số kích thước $128 \times 126$; hàng $i$ liệt kê 126 ứng viên của phiên bản $i$. Ma trận độ giống với ứng viên `cand_sim` cũng có kích thước $128 \times 126$. Cả hai cách chọn đều làm việc trên ma trận này.

![Hình 3.4. Cấu trúc ma trận độ tương đồng: đường chéo bị loại, cặp dương nằm trên hai đường chéo phụ, các ô còn lại là ứng viên âm](figures/fig_3_4_matrix.png){width=9cm}

### 3.5.2. NT-Xent với K mẫu âm được chọn

Gọi $\mathcal{N}_i \subset \mathcal{C}_i$ là tập mẫu âm được chọn cho phiên bản $i$, với $|\mathcal{N}_i| = K = 32$. Hàm mất mát của phiên bản $i$ là:

$$\ell_i = -\log \frac{\exp\big(s_{i,p(i)}/\tau\big)}{\exp\big(s_{i,p(i)}/\tau\big) + \sum_{k \in \mathcal{N}_i} \exp\big(s_{i,k}/\tau\big)} \qquad (3.4)$$

Mất mát của cả lô là trung bình trên 128 phiên bản:

$$\mathcal{L} = \frac{1}{2B} \sum_{i=0}^{2B-1} \ell_i \qquad (3.5)$$

So với NT-Xent gốc (2.10), công thức (3.4) chỉ khác ở **tập chỉ số** của tổng trong mẫu số: 32 mẫu âm được chọn thay vì toàn bộ 126 ứng viên. Nhiệt độ $\tau = 0{,}5$ được giữ cố định.

Về mặt cài đặt, (3.4) chính là entropy chéo của bài toán phân loại 33 lớp. Logit là $[s_{i,p(i)}, s_{i,k_1}, \dots, s_{i,k_{32}}]/\tau$, và lớp đúng luôn ở vị trí 0. Bước chọn chỉ trả về **chỉ số**, nên gradient chỉ đi qua 33 độ tương đồng được dùng; bản thân thao tác chọn không có gradient.

Một kiểm tra đơn giản: khi mô hình chưa học, mọi độ tương đồng xấp xỉ nhau, nên $\ell_i \approx \log(K+1) = \log 33 \approx 3{,}4965$. Chương trình Bước 2 đo được 3,4788 với 32 mẫu âm và 4,8239 với đủ 126 mẫu âm, so với giá trị lý thuyết $\log 127 \approx 4{,}844$ (Mục 4.4).

## 3.6. Hai chiến lược chọn mẫu âm

### 3.6.1. Chọn ngẫu nhiên

Với mỗi phiên bản $i$, cách chọn ngẫu nhiên lấy 32 trong 126 ứng viên một cách ngẫu nhiên đều, không lặp. Cài đặt dùng một mẹo vector hoá: sinh ma trận $U$ kích thước $128 \times 126$ gồm các số ngẫu nhiên đều trong khoảng từ 0 đến 1, sắp xếp từng hàng, rồi lấy chỉ số của 32 phần tử nhỏ nhất. Thứ tự sắp xếp của các số ngẫu nhiên độc lập là một hoán vị ngẫu nhiên đều, nên 32 phần tử đầu là một tập con ngẫu nhiên đều.

```text
Thuật toán 3.1. Chọn ngẫu nhiên K mẫu âm
Vào : n = 2B phiên bản, m = 2B - 2 ứng viên/phiên bản, K = 32, bộ sinh số G
Ra  : ma trận chỉ số N kích thước n × K
1. U ← số ngẫu nhiên đều trong [0, 1), kích thước n × m, sinh bởi G
2. Với mỗi hàng i: π_i ← argsort(U[i])        # hoán vị ngẫu nhiên của 0..m-1
3. N[i] ← π_i[0 : K]                          # 32 vị trí đầu tiên
4. Trả về N
```

Mỗi ứng viên được chọn với xác suất $32/126 \approx 0{,}254$. Vì cách chọn không phụ thuộc vào độ giống, tỷ lệ mẫu âm giả trong 32 mẫu được chọn có **kỳ vọng bằng** tỷ lệ mẫu âm giả trong 126 ứng viên.

### 3.6.2. Chọn thích nghi

Cách chọn thích nghi chia quá trình huấn luyện thành hai giai đoạn.

**Giai đoạn khởi động.** Trong $\lfloor 0{,}2 \times 100 \rceil = 20$ vòng đầu, dùng Thuật toán 3.1. Lúc này biểu diễn còn gần ngẫu nhiên, nên độ giống chưa mang thông tin ngữ nghĩa; chọn theo độ giống không có ý nghĩa và có thể làm huấn luyện mất ổn định.

**Giai đoạn thích nghi** (vòng 21 đến 100). Với mỗi lô, dùng chính mô hình hiện tại để tính độ giống, rồi chọn theo Thuật toán 3.2.

```text
Thuật toán 3.2. Chọn thích nghi K mẫu âm
Vào : cand_sim (n × m) độ giống với ứng viên, K = 32, tỷ lệ bỏ q = 0,10,
      số mẫu khó H = 16, bộ sinh số G
Ra  : ma trận chỉ số N kích thước n × K
1. D ← ⌈q · m⌉ = ⌈12,6⌉ = 13                   # số ứng viên bị bỏ
2. T ← topk(cand_sim, D + H, theo hàng)        # 29 ứng viên giống nhất, xếp giảm dần
3. Dropped ← T[:, 0 : D]                       # 13 giống nhất: nghi là cùng lớp, bỏ
4. Hard    ← T[:, D : D + H]                   # 16 giống tiếp theo: mẫu âm khó
5. U ← số ngẫu nhiên đều kích thước n × m, sinh bởi G
6. U[i, j] ← +∞ với mọi j ∈ T[i]               # loại 29 ứng viên đã dùng
7. Rand ← argsort(U, theo hàng)[:, 0 : K - H]  # 16 ngẫu nhiên trong 97 còn lại
8. N ← nối Hard và Rand                        # 32 chỉ số khác nhau
9. Trả về N  (không lan truyền gradient qua các bước 1–8)
```

Bảng 3.4 tóm tắt cách 126 ứng viên được phân loại. Hình 3.5 minh hoạ với một hàng độ giống mô phỏng.

Table: Bảng 3.4. Phân loại 126 ứng viên âm trong cách chọn thích nghi

| Nhóm | Thứ hạng theo độ giống | Số lượng | Xử lý | Lý do |
|:------------|:------------|----------:|:------------|:--------------------|
| Bị bỏ | 1–13 | 13 | Không dùng | Rất giống anchor, nhiều khả năng cùng lớp |
| Mẫu âm khó | 14–29 | 16 | Chọn tất cả | Khá giống nhưng có thể khác lớp; mang nhiều thông tin |
| Còn lại | 30–126 | 97 | Chọn ngẫu nhiên 16 | Giữ độ phủ và lực đẩy đều trên toàn không gian |
| — trong đó được chọn | | 16 | | |
| — trong đó không dùng | | 81 | | |
| **Tổng được chọn** | | **32** | | Bằng cách chọn ngẫu nhiên |

![Hình 3.5. Minh hoạ cách chọn thích nghi trên 126 ứng viên xếp theo độ giống giảm dần](figures/fig_3_5_adaptive.png){width=16cm}

Mỗi thành phần của quy tắc có lý do riêng:

- **Bỏ 13 ứng viên ($q = 10\%$).** Trong CIFAR-10 **cân bằng**, tỷ lệ ứng viên cùng lớp kỳ vọng là $4.999/49.999 \approx 10\%$, tức khoảng 12,6 trên 126 ứng viên. Nếu biểu diễn đủ tốt để các ảnh cùng lớp đứng đầu bảng xếp hạng, bỏ 13 ứng viên giống nhất sẽ loại gần đúng toàn bộ mẫu âm giả. Nói cách khác, $q = 10\%$ được **hiệu chỉnh cho dữ liệu cân bằng**. Mục 3.6.3 cho thấy hệ quả khi dữ liệu mất cân bằng.
- **Lấy 16 mẫu âm khó.** Đây là các mẫu nhận gradient lớn nhất theo (2.13) và giúp học ranh giới tinh tế giữa các lớp gần nhau [5], [12].
- **Thêm 16 mẫu ngẫu nhiên.** Nếu chỉ dùng mẫu khó, lực đẩy chỉ tác động trong một vùng hẹp quanh anchor. Phần ngẫu nhiên duy trì tính phân bố đều của biểu diễn [10], [14] và giảm rủi ro khi việc xếp hạng sai.
- **Tính lại độ giống ở mỗi lô.** Độ giống được tính bằng mô hình hiện tại, ngay trong lô đang xét. Vì vậy, tập mẫu âm "thích nghi" theo mức độ học của mô hình mà không cần bộ nhớ ngoài.

### 3.6.3. Phân tích kỳ vọng số mẫu âm giả theo lớp

Phần này phân tích **trước khi chạy thí nghiệm** số mẫu âm giả mà mỗi cách chọn tạo ra cho anchor thuộc từng lớp. Kết quả phân tích là cơ sở của giả thuyết H3.

**Chọn ngẫu nhiên.** Xét anchor thuộc lớp $c$. Lô được lấy bằng cách xáo trộn toàn bộ tập huấn luyện, nên mỗi ảnh trong 63 ảnh còn lại của lô cùng lớp với anchor với xác suất $(n_c - 1)/(N - 1)$. Mỗi ảnh cùng lớp đóng góp hai phiên bản vào tập ứng viên. Do đó:

$$E_c = \mathbb{E}\left[ F_c \right] = 126 \cdot \frac{n_c - 1}{N - 1} \approx 126\,\pi_c \qquad (3.6)$$

$$\mathbb{E}\left[ F_c^{(32)} \right] = 32 \cdot \frac{n_c - 1}{N - 1} \approx 32\,\pi_c \qquad (3.7)$$

Lấy trung bình trên mọi anchor, tức có trọng số theo $\pi_c$, tỷ lệ mẫu âm giả của cách chọn ngẫu nhiên là $\sum_c \pi_c^2 = 14{,}86\%$. Con số này cao hơn mức 10% của dữ liệu cân bằng. Theo nhóm lớp, tỷ lệ là **20,19%** với anchor thuộc nhóm nhiều ảnh, **8,71%** với nhóm trung gian và **3,36%** với nhóm ít ảnh.

**Chọn thích nghi trong trường hợp lý tưởng.** Giả sử biểu diễn đã tốt đến mức mọi ứng viên cùng lớp đều giống anchor hơn mọi ứng viên khác lớp. Khi đó, 13 ứng viên bị bỏ là các ứng viên cùng lớp, theo thứ tự ưu tiên. Có hai trường hợp:

- Nếu số ứng viên cùng lớp **không vượt quá 13**, chúng bị bỏ hết. 16 mẫu khó và 16 mẫu ngẫu nhiên đều là mẫu âm thật. Tỷ lệ mẫu âm giả bằng 0.
- Nếu số ứng viên cùng lớp **vượt quá 13**, phần dư sẽ đứng đầu nhóm 16 mẫu khó. Tỷ lệ mẫu âm giả trong nhóm mẫu khó xấp xỉ $\min(16, E_c - 13)/16$, với $E_c$ là giá trị (3.6).

Bảng 3.5 tính các đại lượng trên cho từng lớp.

Table: Bảng 3.5. Kỳ vọng số mẫu âm giả theo lớp của anchor (lô 64 ảnh, 126 ứng viên)

| Lớp | Ảnh huấn luyện | Ứng viên cùng lớp (trên 126) | Mẫu âm giả khi chọn ngẫu nhiên (trên 32) | P(lô có ảnh cùng lớp) | Tỷ lệ cùng lớp trong 16 mẫu khó (lý tưởng) |
|:------------|----------:|----------:|----------:|----------:|----------:|
| Máy bay | 4.500 | 30,83 | 7,83 | 100,0% | 100,0% |
| Ô tô | 3.480 | 23,84 | 6,05 | 100,0% | 67,7% |
| Chim | 2.700 | 18,49 | 4,70 | 100,0% | 34,3% |
| Mèo | 2.090 | 14,31 | 3,64 | 99,9% | 8,2% |
| Hươu | 1.620 | 11,09 | 2,82 | 99,7% | 0,0% |
| Chó | 1.250 | 8,56 | 2,17 | 98,8% | 0,0% |
| Ếch | 970 | 6,64 | 1,69 | 96,7% | 0,0% |
| Ngựa | 750 | 5,13 | 1,30 | 92,7% | 0,0% |
| Tàu thủy | 580 | 3,97 | 1,01 | 86,7% | 0,0% |
| Xe tải | 450 | 3,08 | 0,78 | 79,0% | 0,0% |

![Hình 3.6. Tỷ lệ và số mẫu âm giả kỳ vọng theo lớp của anchor khi chọn ngẫu nhiên](figures/fig_3_6_expected.png){width=16cm}

Bảng 3.5 cho thấy một hiện tượng quan trọng. Quy tắc "bỏ 13" là **một con số cố định**, trong khi số ứng viên cùng lớp thay đổi gấp 10 lần giữa các lớp:

- Với **máy bay**, trung bình có 30,8 ứng viên cùng lớp. Bỏ 13 vẫn còn khoảng 17,8, nhiều hơn cả 16 vị trí mẫu khó. Nếu biểu diễn tốt, **toàn bộ** 16 mẫu khó của anchor máy bay là ảnh máy bay khác. Kết quả là số mẫu âm giả trong 32 mẫu được chọn **tăng** từ 7,8 lên khoảng 16, gấp đôi so với chọn ngẫu nhiên.
- Với **ô tô** và **chim**, hiện tượng tương tự nhưng nhẹ hơn: khoảng 68% và 34% mẫu khó là mẫu âm giả.
- Với các lớp **ít ảnh**, ứng viên cùng lớp chỉ có 3–5 nên bị bỏ hết. Mẫu âm giả gần như **biến mất**. Bù lại, 16 mẫu khó của anchor xe tải sẽ là những ảnh khác lớp giống xe tải nhất, nhiều khả năng là ô tô. Đây đúng là tín hiệu cần để phân biệt xe tải với ô tô.

Như vậy, cách chọn thích nghi **không trung tính** với phân phối lớp. Cách này làm lợi cho anchor thuộc lớp ít ảnh nhưng có thể gây hại cho anchor thuộc lớp nhiều ảnh. Hơn nữa, anchor thuộc lớp nhiều ảnh chiếm 58% số anchor nên chi phối tổng mất mát. Tác động ròng lên Macro-F1 vì vậy **không thể đoán trước** chỉ bằng lập luận, mà cần thực nghiệm. Đây là nội dung của giả thuyết H3.

Phân tích trên dựa trên giả định lý tưởng. Trong thực tế, biểu diễn không hoàn hảo: một số ứng viên cùng lớp có độ giống thấp, và một số ứng viên khác lớp có độ giống cao. Mục 5.2 dùng mô phỏng để xem kết luận trên thay đổi thế nào khi chất lượng biểu diễn giảm dần.

### 3.6.4. Chi phí tính toán

Cách chọn thích nghi gần như không làm tăng chi phí:

- Ma trận $S$ (3.2) **đã phải tính** cho hàm mất mát. Phép nhân $128 \times 128$ với $128 \times 128$ cần khoảng 2,1 triệu phép nhân–cộng, không đáng kể so với khoảng 71 tỷ phép nhân–cộng cho lượt truyền xuôi của ResNet-18 trên 128 ảnh 32 × 32.
- Phép `topk` lấy 29 phần tử lớn nhất trên mỗi hàng 126 phần tử, và phép sắp xếp hàng $128 \times 126$ số ngẫu nhiên, đều có chi phí cỡ $10^5$ phép so sánh.
- Bộ nhớ thêm chỉ gồm vài ma trận kích thước $128 \times 126$.

Do đó, hai cấu hình có thời gian huấn luyện thực tế như nhau. Mục 4.6 xác nhận điều này bằng phép đo.

## 3.7. Thiết lập huấn luyện

Bảng 3.6 liệt kê toàn bộ siêu tham số huấn luyện. Các giá trị được giữ giống nhau cho hai cấu hình, trừ cách chọn mẫu âm.

Table: Bảng 3.6. Siêu tham số huấn luyện SimCLR

| Siêu tham số | Giá trị | Ghi chú |
|:--------------------|:------------|:--------------------|
| Kích thước lô | 64 ảnh gốc (128 phiên bản) | Bỏ lô cuối thiếu ảnh |
| Số lô mỗi vòng | 287 | $18.390 = 287 \times 64 + 22$ |
| Số vòng | 100 | Tổng 28.700 bước cập nhật |
| Bộ tối ưu | Adam [39], $\beta = (0{,}9;\ 0{,}999)$ | Không dùng suy giảm trọng số |
| Tốc độ học ban đầu $\eta_0$ | 0,001 | |
| Lịch tốc độ học | CosineAnnealingLR [40], $T_{\max} = 100$ vòng | Cập nhật sau mỗi vòng |
| Nhiệt độ $\tau$ | 0,5 | |
| Số mẫu âm $K$ | 32 | Cả hai cấu hình |
| Khởi động (thích nghi) | 20 vòng đầu chọn ngẫu nhiên | $0{,}2 \times 100$ |
| Tỷ lệ bỏ / số bị bỏ | 10% / 13 ứng viên | $\lceil 12{,}6 \rceil$ |
| Số mẫu khó / ngẫu nhiên | 16 / 16 | |
| Độ chính xác hỗn hợp | Tuỳ chọn `--amp` trên GPU [42] | Tính độ giống và mất mát bằng float32 |
| Lưu checkpoint | Mỗi 10 vòng | Gồm trạng thái ngẫu nhiên |
| Seed | 0, 1, 2 | Mỗi seed là một cặp |

Lịch tốc độ học cosine giảm tốc độ học từ $\eta_0$ về 0 theo nửa chu kỳ cosine:

$$\eta_t = \frac{\eta_0}{2}\left( 1 + \cos\frac{\pi t}{T_{\max}} \right), \qquad t = 0, 1, \dots, T_{\max} \qquad (3.8)$$

22 ảnh bị bỏ ở cuối mỗi vòng là các ảnh khác nhau giữa các vòng, vì thứ tự xáo trộn thay đổi; mọi ảnh vẫn được dùng. Bỏ lô thiếu ảnh giúp mọi lô có đúng 126 ứng viên, nên quy tắc "bỏ 13, lấy 16 + 16" luôn áp dụng được.

So với SimCLR gốc, vốn dùng lô 4.096 ảnh với bộ tối ưu LARS [1], thiết lập trên khiêm tốn hơn nhiều. Lý do là đề tài bị giới hạn bởi GPU miễn phí. Vì vậy, kết quả tuyệt đối sẽ thấp hơn các công bố. Tuy nhiên, mục tiêu của đề tài là **so sánh tương đối** giữa hai cách chọn trong cùng điều kiện, nên điều này chấp nhận được.

## 3.8. Giao thức đánh giá

### 3.8.1. Đánh giá tuyến tính

Sau khi huấn luyện SimCLR, mỗi bộ mã hoá được đánh giá theo các bước sau:

1. **Đóng băng bộ mã hoá** và bỏ đầu chiếu.
2. **Trích đặc trưng một lần.** Đưa ảnh qua bộ mã hoá với phép biến đổi đánh giá, chỉ chuẩn hoá, để lấy $h \in \mathbb{R}^{512}$ cho cả ba tập: 18.390 ảnh huấn luyện, 5.000 ảnh xác thực và 10.000 ảnh kiểm thử.
3. **Huấn luyện bộ phân loại tuyến tính** $W \in \mathbb{R}^{10 \times 512}$ cùng độ lệch $b \in \mathbb{R}^{10}$, tổng 5.130 tham số. Dùng entropy chéo (2.2) trên đặc trưng của tập huấn luyện LT có nhãn, Adam với tốc độ học 0,01, lô 256 và 30 vòng.
4. **Chọn vòng tốt nhất.** Sau mỗi vòng, tính Macro-F1 trên tập xác thực. Giữ lại trọng số của vòng có Macro-F1 xác thực cao nhất.
5. **Chấm một lần** trên tập kiểm thử với trọng số đã chọn.

Bộ phân loại được huấn luyện trên tập **mất cân bằng** và không dùng kỹ thuật cân bằng lại nào. Theo Mục 2.2.2, điều này làm bộ phân loại thiên về lớp nhiều ảnh. Nhóm chủ động giữ thiết lập này theo sườn dự án vì hai lý do. Thứ nhất, thiên lệch tác động **như nhau** lên hai cấu hình, nên chênh lệch giữa chúng vẫn phản ánh chất lượng biểu diễn. Thứ hai, thiết lập này gần với cách sử dụng thực tế, khi người dùng chỉ có dữ liệu mất cân bằng. Phương án huấn luyện lại bộ phân loại với lấy mẫu cân bằng [21] được nêu ở hướng phát triển.

### 3.8.2. Các chỉ số đánh giá

Công thức của các chỉ số đã nêu ở Mục 2.2.4. **Macro-F1** trên tập kiểm thử là chỉ số chính (giả thuyết H1). **Recall trung bình của ngựa, tàu thủy và xe tải** $\overline{R}_{\text{few}}$ là chỉ số chính cho lớp ít ảnh (H2). Recall từng lớp và recall trung bình theo nhóm (nhiều ảnh, trung gian, ít ảnh) cho biết lớp nào được lợi hoặc bị hại. Ma trận nhầm lẫn chuẩn hoá theo hàng cho biết lớp ít ảnh bị nhầm sang lớp nào. Accuracy chỉ để tham khảo, vì tập kiểm thử cân bằng nên accuracy bằng recall trung bình. Cuối cùng, tỷ lệ mẫu âm cùng lớp (Mục 3.8.3) là chỉ số **chẩn đoán** cơ chế (H3).

### 3.8.3. Chỉ số chẩn đoán: tỷ lệ mẫu âm cùng lớp

Để kiểm chứng H3, chương trình dùng nhãn thật **chỉ để thống kê**, không đưa vào hàm mất mát. Với tập anchor $\mathcal{A}$, tỷ lệ mẫu âm cùng lớp trong tập được chọn là:

$$r(\mathcal{A}) = \frac{1}{|\mathcal{A}|} \sum_{i \in \mathcal{A}} \frac{1}{K} \sum_{k \in \mathcal{N}_i} \mathbb{1}\big[y_k = y_i\big] \qquad (3.9)$$

Đại lượng (3.9) được tính theo nhiều cách cắt:

- theo **nhóm lớp của anchor**: $\mathcal{A}$ là các phiên bản thuộc nhóm nhiều ảnh, trung gian hoặc ít ảnh;
- theo **thành phần** của cách chọn thích nghi: 13 ứng viên bị bỏ, 16 mẫu khó, 16 mẫu ngẫu nhiên;
- trên **toàn bộ 126 ứng viên**, làm mức nền để so sánh.

Các tỷ lệ này được ghi theo từng vòng trong nhật ký huấn luyện. Ngoài ra, sau khi huấn luyện xong, chương trình đánh giá áp dụng **cả hai quy tắc chọn** lên cùng mô hình cuối, trên 100 lô, để so sánh trực tiếp.

## 3.9. Thiết kế so sánh theo cặp và phân tích thống kê

### 3.9.1. Kiểm soát các yếu tố gây nhiễu

Bảng 3.7 liệt kê các yếu tố được giữ giống nhau trong một cặp và cách mã nguồn bảo đảm điều đó.

Table: Bảng 3.7. Các yếu tố được kiểm soát trong một cặp thí nghiệm

| Yếu tố | Giống nhau trong cặp? | Cách bảo đảm |
|:--------------------|:----------:|:--------------------|
| Danh sách ảnh huấn luyện, xác thực | Có | Cùng tệp JSON chia dữ liệu |
| Trọng số ban đầu | Có | Đặt seed rồi khởi tạo mô hình ngay; ghi tổng kiểm tra trọng số vào nhật ký |
| Thứ tự lô | Có | Bộ sinh số riêng cho DataLoader, khởi tạo bằng seed |
| Phép tăng cường của từng ảnh | Có | Seed của các tiến trình nạp dữ liệu sinh từ bộ sinh số của DataLoader |
| Số ngẫu nhiên khi chọn mẫu âm | Có (trong 20 vòng đầu) | Bộ sinh số **tách riêng**, seed + 10.000 |
| Siêu tham số, số vòng | Có | Cùng giá trị mặc định; checkpoint kiểm tra khớp tham số khi chạy tiếp |
| **Quy tắc chọn mẫu âm từ vòng 21** | **Khác** | Biến số được nghiên cứu |

Việc tách riêng bộ sinh số cho bước chọn mẫu âm rất quan trọng. Nếu dùng chung bộ sinh số toàn cục, hai quy tắc tiêu thụ số lượng số ngẫu nhiên khác nhau. Khi đó, phép tăng cường ở các lô sau sẽ lệch nhau, và hai cấu hình khác nhau ở **hai** yếu tố chứ không phải một.

Một hệ quả của thiết kế: trong 20 vòng khởi động, hai cấu hình chạy **giống hệt nhau** vì dùng cùng thuật toán và cùng chuỗi số ngẫu nhiên. Trên CPU, trọng số ở cuối vòng 20 trùng khớp; trên GPU có thể sai khác rất nhỏ do một số phép tính không tất định của cuDNN. Như vậy, mọi khác biệt về kết quả cuối đều bắt nguồn từ 80 vòng sau.

### 3.9.2. Phân tích thống kê

Với mỗi chỉ số $M$ và mỗi seed $s$, tính chênh lệch trong cặp:

$$\Delta_s = M_s^{\text{thích nghi}} - M_s^{\text{ngẫu nhiên}}, \qquad s \in \{0, 1, 2\} \qquad (3.10)$$

Báo cáo gồm từng $\Delta_s$, trung bình $\bar{\Delta}$ và độ lệch chuẩn $s_\Delta$. Thống kê $t$ của phép kiểm định t theo cặp là:

$$t = \frac{\bar{\Delta}}{s_\Delta / \sqrt{n}}, \qquad n = \text{số cặp} \qquad (3.11)$$

Với số cặp nhỏ, khả năng kết luận thống kê rất hạn chế [51], [52]:

- **Kiểm định dấu.** Với 3 cặp, nếu cả 3 chênh lệch cùng dấu thì p-value một phía chỉ là $(1/2)^3 = 0{,}125$, và p-value hai phía là 0,25. Không bao giờ đạt mức 0,05.
- **Kiểm định t theo cặp.** Với 2 bậc tự do, ngưỡng hai phía ở mức 0,05 là $t = 4{,}303$. Kiểm định này còn giả định chênh lệch có phân phối chuẩn, điều khó kiểm tra với 3 điểm.

Vì vậy, nhóm **không** tuyên bố "có ý nghĩa thống kê". Kết luận được đưa ra theo quy tắc mô tả ở Bảng 3.8. Quy tắc này kết hợp **tính nhất quán về hướng** qua các cặp và **độ lớn** của chênh lệch so với dao động giữa các seed.

Table: Bảng 3.8. Quy tắc diễn giải kết quả so sánh theo cặp

| Tình huống | Kết luận |
|:------------------------------|:------------------------------|
| $\Delta_s > 0$ ở cả 3 cặp và $\bar{\Delta}$ lớn hơn độ lệch chuẩn giữa các seed của cấu hình ngẫu nhiên | Ủng hộ giả thuyết (thích nghi tốt hơn) |
| $\Delta_s < 0$ ở cả 3 cặp và độ lớn của $\bar{\Delta}$ lớn hơn độ lệch chuẩn giữa các seed | Bác bỏ giả thuyết (thích nghi kém hơn) |
| Dấu của $\Delta_s$ không nhất quán, hoặc độ lớn của $\bar{\Delta}$ nhỏ hơn dao động giữa các seed | Chưa đủ bằng chứng; không kết luận |
| Chỉ chạy được 1 cặp | Chỉ mô tả kết quả, không kết luận |

## 3.10. Tiểu kết chương 3

Chương 3 đã trình bày đầy đủ phương pháp và thiết kế thí nghiệm:

- Dữ liệu CIFAR-10-LT gồm 18.390 ảnh, tỷ lệ 10:1, cố định bằng seed 42. Tập xác thực cân bằng 5.000 ảnh tách riêng và tập kiểm thử chuẩn 10.000 ảnh.
- Mô hình SimCLR gồm ResNet-18 bản CIFAR (11.168.832 tham số) và đầu chiếu MLP. Hàm mất mát NT-Xent dùng 32 mẫu âm được chọn trong 126 ứng viên.
- Hai cách chọn: ngẫu nhiên đều; hoặc thích nghi (khởi động 20 vòng, sau đó bỏ 13, lấy 16 khó và 16 ngẫu nhiên).
- Phân tích kỳ vọng cho thấy quy tắc "bỏ 13" được hiệu chỉnh cho dữ liệu cân bằng. Với dữ liệu mất cân bằng, cách chọn thích nghi có thể **tăng** mẫu âm giả cho anchor thuộc lớp nhiều ảnh và **loại bỏ** mẫu âm giả cho anchor thuộc lớp ít ảnh.
- Thiết kế theo cặp bảo đảm hai cấu hình chỉ khác nhau ở quy tắc chọn mẫu âm từ vòng 21. Kết luận được rút ra theo quy tắc mô tả, do số cặp ít.

Chương 4 trình bày cách cài đặt các thành phần trên thành mã nguồn và kết quả kiểm thử mã nguồn.
