# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÁC NGHIÊN CỨU LIÊN QUAN

Chương này trình bày các kiến thức nền tảng cho đề tài, theo thứ tự từ tổng quát đến cụ thể. Mục 2.1 nhắc lại bài toán phân loại có giám sát. Mục 2.2 trình bày dữ liệu mất cân bằng và các chỉ số đánh giá phù hợp. Mục 2.3 và 2.4 trình bày học tự giám sát và học tương phản. Mục 2.5 phân tích vai trò của mẫu âm, là trọng tâm của đề tài. Mục 2.6 tổng quan các nghiên cứu về học tự giám sát trên dữ liệu mất cân bằng. Mục 2.7 và 2.8 trình bày kiến trúc ResNet và giao thức đánh giá biểu diễn.

## 2.1. Bài toán phân loại có giám sát

Cho tập dữ liệu có nhãn $\{(x_n, y_n)\}_{n=1}^{N}$, với $x_n$ là ảnh và $y_n \in \{0, 1, \dots, C-1\}$ là nhãn lớp. Mô hình phân loại $F_\theta$ ánh xạ ảnh thành vector điểm số (logit) $F_\theta(x) \in \mathbb{R}^C$. Hàm softmax biến logit thành phân phối xác suất trên các lớp:

$$p_\theta(y = c \mid x) = \frac{\exp\big(F_\theta(x)_c\big)}{\sum_{c'=0}^{C-1} \exp\big(F_\theta(x)_{c'}\big)} \qquad (2.1)$$

Mô hình được huấn luyện bằng cách cực tiểu hoá **rủi ro thực nghiệm** với hàm mất mát entropy chéo (cross-entropy):

$$\mathcal{L}_{\text{CE}}(\theta) = -\frac{1}{N} \sum_{n=1}^{N} \log p_\theta(y_n \mid x_n) \qquad (2.2)$$

Hàm (2.2) lấy trung bình đều trên các **mẫu**. Khi dữ liệu cân bằng, mỗi lớp đóng góp như nhau. Khi dữ liệu mất cân bằng, lớp nhiều mẫu chiếm phần lớn tổng mất mát và chi phối hướng cập nhật của tham số. Đây là gốc rễ của nhiều vấn đề trình bày ở mục sau.

Trong học sâu, $F_\theta$ thường được tách thành hai phần: **bộ mã hoá** (encoder) $f$ biến ảnh thành vector đặc trưng $h = f(x)$, và **bộ phân loại** $W$ biến đặc trưng thành logit, $F(x) = W f(x)$. Cách tách này cho phép học $f$ bằng phương pháp khác, chẳng hạn học tự giám sát, rồi huấn luyện $W$ riêng. Đề tài dùng đúng cách tách này.

## 2.2. Dữ liệu mất cân bằng

### 2.2.1. Định nghĩa và phân phối đuôi dài

Gọi $n_c$ là số mẫu của lớp $c$ và $N = \sum_c n_c$. Tỷ trọng (prior) của lớp $c$ là $\pi_c = n_c / N$. Dữ liệu được gọi là **mất cân bằng** khi các $\pi_c$ chênh lệch đáng kể. Mức độ mất cân bằng thường đo bằng **tỷ lệ mất cân bằng**:

$$\rho = \frac{\max_c n_c}{\min_c n_c} \qquad (2.3)$$

Trong các nghiên cứu về nhận dạng đuôi dài (long-tailed recognition), tập dữ liệu thường được tạo từ một tập cân bằng bằng cách giảm số mẫu theo **hàm mũ** của chỉ số lớp [22], [23]:

$$n_c = n_{\max} \cdot \rho^{-\frac{c}{C-1}}, \qquad c = 0, 1, \dots, C-1 \qquad (2.4)$$

Với công thức (2.4), lớp 0 có $n_{\max}$ mẫu, lớp $C-1$ có $n_{\max}/\rho$ mẫu, và số mẫu giảm đều theo thang logarit. Các lớp thường được chia làm ba nhóm: **nhiều mẫu** (head, many-shot), **trung gian** (medium-shot) và **ít mẫu** (tail, few-shot) [48]. Đề tài dùng $n_{\max} = 4.500$, $\rho = 10$, $C = 10$. Kết quả làm tròn đến hàng chục cho tổng cộng 18.390 ảnh (Chương 3).

Phân phối đuôi dài xuất hiện tự nhiên trong nhiều bộ dữ liệu lớn. Ví dụ, iNaturalist 2017 có hơn 5.000 loài sinh vật, và số ảnh giữa loài phổ biến nhất và loài hiếm nhất chênh lệch hàng trăm lần [49].

### 2.2.2. Ảnh hưởng của mất cân bằng tới mô hình

Huấn luyện thông thường trên dữ liệu mất cân bằng gây ra một số hiện tượng đã được ghi nhận rộng rãi [4], [27]:

1. **Thiên lệch của bộ phân loại.** Bộ phân loại có xu hướng dự đoán lớp nhiều mẫu, vì làm vậy giảm mất mát (2.2) hiệu quả nhất. Với bộ phân loại tuyến tính, chuẩn (norm) của vector trọng số ứng với lớp nhiều mẫu thường lớn hơn, làm biên quyết định lấn sang vùng của lớp ít mẫu [21].
2. **Biểu diễn kém cho lớp ít mẫu.** Bộ mã hoá nhận ít tín hiệu từ lớp ít mẫu, nên đặc trưng của các lớp này kém tách biệt và dễ bị trộn với lớp nhiều mẫu.
3. **Độ chính xác tổng thể gây hiểu lầm.** Khi tập kiểm thử cũng mất cân bằng, mô hình có thể đạt độ chính xác cao chỉ nhờ dự đoán tốt lớp nhiều mẫu.

Kang và cộng sự [21] cho thấy có thể **tách rời** hai vấn đề trên. Trong nghiên cứu của họ, biểu diễn học bằng cách lấy mẫu thông thường đã khá tốt; phần lớn thiệt hại đến từ bộ phân loại. Chỉ cần huấn luyện lại bộ phân loại với lấy mẫu cân bằng là cải thiện đáng kể. Phát hiện này có ý nghĩa với đề tài: kết quả đánh giá tuyến tính phản ánh **cả** chất lượng biểu diễn **lẫn** độ thiên lệch của bộ phân loại.

### 2.2.3. Các hướng xử lý dữ liệu mất cân bằng

Bảng 2.1 tóm tắt các hướng xử lý chính trong học có giám sát.

Table: Bảng 2.1. Các hướng xử lý dữ liệu mất cân bằng trong học có giám sát

| Hướng | Ý tưởng | Ví dụ tiêu biểu | Hạn chế |
|:-------------|:--------------------|:-------------|:--------------------|
| Lấy mẫu lại | Lấy thêm mẫu lớp ít (oversampling) hoặc bớt mẫu lớp nhiều (undersampling) | Lấy mẫu cân bằng theo lớp, SMOTE [26] | Dễ quá khớp với lớp ít mẫu; bỏ phí dữ liệu |
| Trọng số lại hàm mất mát | Nhân mất mát của mỗi mẫu với trọng số nghịch với tần suất lớp | Class-balanced loss [22], focal loss [25] | Huấn luyện kém ổn định khi trọng số quá lớn |
| Điều chỉnh lề / logit | Ép lớp ít mẫu có lề lớn hơn, hoặc trừ $\log \pi_c$ khỏi logit | LDAM [23], logit adjustment [24] | Cần biết tần suất lớp, tức là cần nhãn |
| Tách học biểu diễn và bộ phân loại | Học đặc trưng như bình thường, sau đó cân bằng lại bộ phân loại | Decoupling, cRT, $\tau$-norm [21] | Hai giai đoạn huấn luyện |
| Học tương phản có giám sát cân bằng | Dùng nhãn để tạo cặp dương và cân bằng số mẫu mỗi lớp | KCL [20], BCL [46], PaCo [47] | Cần nhãn trong giai đoạn học biểu diễn |
| Học tự giám sát | Học đặc trưng không dùng nhãn, ít bị ảnh hưởng bởi phân phối nhãn | SSL tiền huấn luyện [15], [16]; SDCLR [17] | Vẫn chịu ảnh hưởng gián tiếp của mất cân bằng (Mục 2.6) |

Điểm chung của hầu hết các hướng trên là **cần nhãn** để biết lớp nào là lớp ít mẫu. Trong học tự giám sát, giai đoạn học biểu diễn **không có nhãn**. Vì vậy, các kỹ thuật cân bằng phải dựa vào tín hiệu khác, chẳng hạn độ giống giữa các mẫu. Đó cũng là cơ sở của cách chọn mẫu âm thích nghi.

### 2.2.4. Chỉ số đánh giá cho dữ liệu mất cân bằng

Với bài toán nhiều lớp, ma trận nhầm lẫn $M \in \mathbb{N}^{C \times C}$ có phần tử $M_{ab}$ là số mẫu lớp thật $a$ bị dự đoán là lớp $b$. Đối với lớp $c$, ta định nghĩa:

- $TP_c = M_{cc}$: số mẫu lớp $c$ được dự đoán đúng;
- $FN_c = \sum_{b \neq c} M_{cb}$: số mẫu lớp $c$ bị dự đoán thành lớp khác;
- $FP_c = \sum_{a \neq c} M_{ac}$: số mẫu lớp khác bị dự đoán thành lớp $c$.

Từ đó có các chỉ số theo lớp:

$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}, \qquad F1_c = \frac{2\,\text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c} \qquad (2.5)$$

**Macro-F1** là trung bình **không trọng số** của $F1_c$ trên các lớp, nên mỗi lớp có vai trò như nhau bất kể số mẫu [54]:

$$\text{Macro-F1} = \frac{1}{C}\sum_{c=0}^{C-1} F1_c \qquad (2.6)$$

Đề tài dùng thêm **recall trung bình của ba lớp ít ảnh** (ngựa, tàu thủy, xe tải), ký hiệu $\overline{R}_{\text{few}}$, để đo trực tiếp khả năng nhận đúng các lớp hiếm:

$$\overline{R}_{\text{few}} = \frac{1}{3}\big(\text{Recall}_7 + \text{Recall}_8 + \text{Recall}_9\big) \qquad (2.7)$$

Table: Bảng 2.2. So sánh các chỉ số đánh giá khi dữ liệu mất cân bằng

| Chỉ số | Cách tính | Ưu điểm | Nhược điểm |
|:-------------|:--------------------|:--------------------|:--------------------|
| Accuracy | Tỷ lệ mẫu dự đoán đúng | Đơn giản, trực quan | Bị lớp nhiều mẫu chi phối khi tập kiểm thử mất cân bằng |
| Recall từng lớp | $TP_c/(TP_c+FN_c)$ | Cho biết lớp nào bị bỏ sót | Không phạt việc dự đoán thừa |
| Macro-F1 | Trung bình $F1_c$ | Cân bằng giữa các lớp, phạt cả bỏ sót lẫn dự đoán thừa | Khó diễn giải trực tiếp |
| Recall TB 3 lớp ít ảnh | Công thức (2.7) | Đo trực tiếp mục tiêu của đề tài | Chỉ phản ánh 3 lớp |
| Ma trận nhầm lẫn | Bảng $C \times C$ | Thấy được lớp nào bị nhầm với lớp nào | Không phải một con số |

Trong đề tài, tập kiểm thử **cân bằng** (1.000 ảnh/lớp). Vì vậy, accuracy bằng đúng trung bình recall các lớp (balanced accuracy). Mặc dù vậy, Macro-F1 vẫn là chỉ số chính để chọn mô hình và báo cáo, theo sườn dự án.

## 2.3. Học biểu diễn và học tự giám sát

**Học biểu diễn** (representation learning) là việc học một ánh xạ $f$ từ dữ liệu thô sang không gian đặc trưng, sao cho các bài toán phía sau như phân loại hay truy vấn ảnh trở nên dễ hơn. Biểu diễn tốt đặt ảnh cùng lớp gần nhau, ảnh khác lớp xa nhau, và bất biến với các biến đổi không làm đổi ngữ nghĩa như dịch chuyển hay đổi độ sáng.

**Học tự giám sát** học biểu diễn bằng các nhiệm vụ phụ có nhãn sinh tự động từ dữ liệu. Thời kỳ đầu, các nhiệm vụ phụ gồm đoán góc xoay của ảnh [34], ghép lại các mảnh ảnh bị xáo trộn [35] và tô màu ảnh xám [36]. Đặc trưng học từ các nhiệm vụ này thường bị gắn chặt với nhiệm vụ phụ. Từ năm 2018, hướng **phân biệt từng mẫu** (instance discrimination) [45] coi mỗi ảnh là một lớp riêng và dẫn tới các phương pháp học tương phản hiện đại. Bảng 2.3 tóm tắt các họ phương pháp chính.

Table: Bảng 2.3. Các họ phương pháp học tự giám sát cho ảnh

| Họ phương pháp | Ý tưởng | Đại diện | Có dùng mẫu âm? |
|:-------------|:------------------------|:-------------|:---------:|
| Tương phản | Kéo cặp dương lại gần, đẩy mẫu âm ra xa | SimCLR [1], MoCo [2] | Có |
| Không tương phản (tự chưng cất) | Dự đoán biểu diễn của nhánh kia; dùng mạng mục tiêu hoặc dừng gradient để tránh sụp đổ | BYOL [29], SimSiam [30] | Không |
| Giảm dư thừa | Ép ma trận tương quan chéo giữa hai nhánh về ma trận đơn vị | Barlow Twins [31] | Không |
| Phân cụm | Gán ảnh vào cụm và dự đoán cụm của phiên bản kia | SwAV [32] | Gián tiếp (qua cụm) |
| Mô hình hoá ảnh bị che | Che phần lớn ảnh và khôi phục phần bị che | MAE [33] | Không |

Đề tài tập trung vào **học tương phản**, vì đây là họ phương pháp mà mẫu âm đóng vai trò trực tiếp.

## 2.4. Học tương phản

### 2.4.1. Ý tưởng và hàm mất mát InfoNCE

Ý tưởng học tương phản có từ hàm mất mát tương phản của Hadsell và cộng sự [44] và ước lượng tương phản nhiễu (NCE) của Gutmann và Hyvärinen [43]. Dạng hiện đại phổ biến nhất là **InfoNCE**, do van den Oord và cộng sự đề xuất [9]. Cho một anchor $x$, một mẫu dương $x^+$ và $K$ mẫu âm $\{x^-_k\}_{k=1}^{K}$, InfoNCE có dạng:

$$\mathcal{L}_{\text{InfoNCE}} = -\mathbb{E}\left[ \log \frac{e^{\,\text{sim}(x, x^+)/\tau}}{e^{\,\text{sim}(x, x^+)/\tau} + \sum_{k=1}^{K} e^{\,\text{sim}(x, x^-_k)/\tau}} \right] \qquad (2.8)$$

Hàm (2.8) chính là entropy chéo của bài toán phân loại $K + 1$ lớp: mô hình phải chỉ ra đâu là mẫu dương trong $K+1$ ứng viên. Van den Oord và cộng sự chứng minh InfoNCE cho một **cận dưới** của thông tin tương hỗ giữa hai phiên bản:

$$I(x; x^+) \;\geq\; \log(K+1) - \mathcal{L}_{\text{InfoNCE}} \qquad (2.9)$$

Cận (2.9) gợi ý rằng **nhiều mẫu âm hơn** cho cận chặt hơn. Đây là một lý do SimCLR cần lô rất lớn và MoCo dùng hàng đợi 65.536 mẫu âm. Tuy nhiên, các nghiên cứu sau [14] cho thấy quan hệ giữa số mẫu âm và chất lượng biểu diễn phức tạp hơn. Khi số mẫu âm tăng, xác suất gặp mẫu âm cùng lớp với anchor cũng tăng.

![Hình 2.1. Minh hoạ học tương phản trên mặt cầu đơn vị: kéo cặp dương lại gần, đẩy mẫu âm ra xa; mẫu âm giả cùng lớp cũng bị đẩy ra xa](figures/fig_2_1_contrastive.png){width=11cm}

### 2.4.2. SimCLR

SimCLR [1] (Hình 2.2) là khung học tương phản đơn giản, không cần bộ nhớ ngoài hay mạng phụ. Khung này gồm bốn thành phần:

1. **Tăng cường dữ liệu ngẫu nhiên** $\mathcal{T}$: mỗi ảnh $x$ được biến đổi hai lần độc lập, $\tilde{x}_i = t(x)$ và $\tilde{x}_j = t'(x)$ với $t, t' \sim \mathcal{T}$. Chen và cộng sự cho thấy tổ hợp **cắt ngẫu nhiên** và **biến dạng màu** là quan trọng nhất. Nếu chỉ cắt mà không đổi màu, mô hình có thể "gian lận" bằng cách so biểu đồ màu của hai phiên bản.
2. **Bộ mã hoá** $f(\cdot)$, thường là ResNet, cho vector đặc trưng $h = f(\tilde{x})$.
3. **Đầu chiếu** $g(\cdot)$, một MLP nhỏ, cho $z = g(h)$. Hàm mất mát tính trên $z$, nhưng đặc trưng dùng cho bài toán sau là $h$. Theo [1], $h$ giữ được nhiều thông tin hơn $z$, vì $z$ bị ép bất biến với các phép biến đổi.
4. **Hàm mất mát NT-Xent** trên lô gồm $B$ ảnh, tức $2B$ phiên bản.

![Hình 2.2. Khung SimCLR: hai phiên bản của cùng một ảnh đi qua bộ mã hoá và đầu chiếu dùng chung trọng số](figures/fig_2_2_simclr.png){width=15.5cm}

Gọi $z_1, \dots, z_{2B}$ là các vector đầu chiếu đã chuẩn hoá L2 ($\lVert z \rVert_2 = 1$). Độ tương đồng cosine là $s_{i,k} = z_i^\top z_k \in [-1, 1]$. Với cặp dương $(i, j)$, NT-Xent định nghĩa:

$$\ell(i, j) = -\log \frac{\exp(s_{i,j}/\tau)}{\sum_{k=1}^{2B} \mathbb{1}_{[k \neq i]} \exp(s_{i,k}/\tau)} \qquad (2.10)$$

Mất mát toàn lô là trung bình $\ell$ trên cả $2B$ phiên bản, mỗi phiên bản lần lượt đóng vai anchor. Mẫu số của (2.10) gồm cặp dương và $2B - 2$ mẫu âm, tức các phiên bản của $B - 1$ ảnh còn lại. Trong SimCLR gốc, **mọi** phiên bản khác trong lô đều là mẫu âm. Đề tài thay đổi đúng điểm này: chỉ dùng $K = 32$ mẫu âm được chọn theo một trong hai cách.

### 2.4.3. MoCo và các biến thể

MoCo [2] tách số mẫu âm khỏi kích thước lô bằng **hàng đợi** lưu biểu diễn của các lô trước. Biểu diễn trong hàng đợi được tính bởi **bộ mã hoá động lượng**, có trọng số cập nhật chậm theo trung bình trượt của bộ mã hoá chính với hệ số 0,999. Nhờ vậy, MoCo dùng được hàng chục nghìn mẫu âm với lô nhỏ. Đề tài dùng SimCLR vì cấu trúc đơn giản hơn, và vì mẫu âm lấy trực tiếp trong lô nên **độ giống được tính lại ở mỗi lô** bằng mô hình hiện tại, đúng như yêu cầu của cách chọn thích nghi.

### 2.4.4. Căn chỉnh và phân bố đều

Wang và Isola [10] phân tích hàm mất mát tương phản thành hai thành phần. **Căn chỉnh** (alignment) đo độ gần của cặp dương:

$$\mathcal{L}_{\text{align}} = \mathbb{E}_{(x, x^+)} \big\lVert f(x) - f(x^+) \big\rVert_2^2 \qquad (2.11)$$

**Phân bố đều** (uniformity) đo mức trải đều của các biểu diễn trên mặt cầu:

$$\mathcal{L}_{\text{uniform}} = \log \mathbb{E}_{x, y \sim p_{\text{data}}} \, e^{-2 \lVert f(x) - f(y) \rVert_2^2} \qquad (2.12)$$

Khi số mẫu âm tiến tới vô cùng, InfoNCE tương đương tối ưu đồng thời hai thành phần này. Số hạng ở **tử số** của (2.8) tương ứng với căn chỉnh. Số hạng **mẫu âm** ở mẫu số tương ứng với phân bố đều. Như vậy, mẫu âm là nguồn gốc của lực đẩy giúp biểu diễn trải đều và không sụp đổ.

Điểm quan trọng với đề tài: tính chất phân bố đều được định nghĩa theo **phân phối dữ liệu** $p_{\text{data}}$. Khi dữ liệu mất cân bằng, lớp nhiều ảnh chiếm phần lớn cặp $(x, y)$ trong (2.12). Vì vậy, mô hình dành nhiều "không gian" cho các lớp nhiều ảnh. Các lớp ít ảnh nhận ít lực đẩy riêng và dễ bị ép vào vùng nhỏ.

### 2.4.5. Vai trò của nhiệt độ và tính "nhạy với mẫu khó"

Xét gradient của $\ell(i,j)$ theo độ tương đồng với một mẫu âm $k$:

$$\frac{\partial \ell(i,j)}{\partial s_{i,k}} = \frac{1}{\tau} \cdot \frac{\exp(s_{i,k}/\tau)}{\exp(s_{i,j}/\tau) + \sum_{k'} \exp(s_{i,k'}/\tau)} = \frac{1}{\tau}\, P_{i,k} \qquad (2.13)$$

Trong đó $P_{i,k}$ là "xác suất" softmax mà mô hình gán cho mẫu âm $k$. Công thức (2.13) cho thấy mỗi mẫu âm nhận gradient **tỷ lệ với $\exp(s_{i,k}/\tau)$**. Mẫu âm càng giống anchor càng bị đẩy mạnh. Wang và Liu [11] gọi đây là tính **nhạy với mẫu khó** (hardness-aware) của hàm mất mát tương phản. Nhiệt độ $\tau$ điều khiển mức độ nhạy này:

- $\tau$ **nhỏ**: phân phối $P_{i,k}$ rất nhọn; chỉ vài mẫu âm giống nhất nhận gần hết gradient.
- $\tau$ **lớn**: gradient chia đều hơn cho mọi mẫu âm.

![Hình 2.3. Tỷ trọng gradient của 126 mẫu âm theo độ tương đồng với anchor, với các nhiệt độ khác nhau (tính theo công thức 2.13)](figures/fig_2_3_temperature.png){width=15.5cm}

Hình 2.3 tính trực tiếp từ (2.13) cho 126 mẫu âm có độ tương đồng trải từ $-0{,}6$ đến $0{,}95$. Với $\tau = 0{,}5$ như trong đề tài, 32 mẫu âm giống nhất nhận khoảng 57% tổng gradient. Với $\tau = 0{,}1$, tỷ lệ này gần 100%.

Hệ quả: ngay cả khi chọn ngẫu nhiên, hàm mất mát **đã tự** ưu tiên mẫu âm khó. Cách chọn thích nghi tăng thêm mức ưu tiên này bằng cách đưa 16 mẫu khó vào chắc chắn. Mặt trái là nếu các mẫu "khó" đó thực ra là mẫu âm giả, chúng cũng nhận gradient lớn nhất. Wang và Liu gọi đây là **thế lưỡng nan giữa phân bố đều và dung thứ** (uniformity–tolerance dilemma) [11]: đẩy mạnh mẫu khó giúp tách biệt tốt hơn, nhưng làm vỡ cấu trúc ngữ nghĩa khi mẫu khó là cùng lớp.

## 2.5. Mẫu âm trong học tương phản

### 2.5.1. Mẫu âm giả và va chạm lớp

Arora và cộng sự [3] đưa ra khung lý thuyết đầu tiên cho học tương phản không giám sát. Trong khung này, mẫu dương lấy từ cùng một lớp ẩn, còn mẫu âm lấy ngẫu nhiên từ toàn bộ dữ liệu. Nếu mẫu âm tình cờ cùng lớp với anchor, ta có **va chạm lớp** (class collision). Hàm mất mát khi đó phạt mô hình vì đặt hai mẫu cùng lớp gần nhau, trái với mục tiêu phân loại. Xác suất va chạm với anchor thuộc lớp $c$ chính bằng $\pi_c$. Với dữ liệu cân bằng 10 lớp, xác suất này là 10%. Với CIFAR-10-LT của đề tài, xác suất này lên tới 24,47% cho lớp máy bay (Mục 3.6.3).

### 2.5.2. Học tương phản giảm thiên lệch (DCL)

Chuang và cộng sự [8] đề xuất **Debiased Contrastive Learning** (DCL) để bù trừ ảnh hưởng của mẫu âm giả mà không cần nhãn. Gọi $\tau^+$ là xác suất một mẫu ngẫu nhiên cùng lớp với anchor. Với $N$ mẫu âm và $M$ mẫu dương, số hạng mẫu âm trong mẫu số được thay bằng ước lượng:

$$g = \max\left\{ \frac{1}{1-\tau^+}\left( \frac{1}{N}\sum_{k=1}^{N} e^{s_{i,k}/\tau} - \tau^+ \cdot \frac{1}{M}\sum_{m=1}^{M} e^{s_{i,m}^{+}/\tau} \right),\; e^{-1/\tau} \right\} \qquad (2.14)$$

DCL giả định $\tau^+$ **như nhau** cho mọi anchor, thường bằng $1/C$. Giả định này đúng với dữ liệu cân bằng nhưng sai với dữ liệu mất cân bằng: $\tau^+$ thực tế dao động từ 2,45% đến 24,47% tuỳ lớp của anchor trong CIFAR-10-LT.

### 2.5.3. Mẫu âm khó

Nhiều nghiên cứu cho thấy không phải mẫu âm nào cũng có giá trị như nhau. Mẫu âm quá dễ, ví dụ ảnh máy bay so với ảnh ếch, cho gradient gần bằng 0 theo (2.13). Mẫu âm **khó**, tức khác lớp nhưng trông giống anchor, mới giúp mô hình học ranh giới tinh tế.

- **HCL** (Robinson và cộng sự [5]) lấy mẫu âm theo phân phối có trọng số $q_\beta(x^-) \propto e^{\beta\, s(x, x^-)} \cdot p(x^-)$. Tham số $\beta$ điều khiển mức tập trung vào mẫu khó. HCL kết hợp thêm với cách giảm thiên lệch của DCL để không tập trung vào mẫu âm giả.
- **MoCHi** (Kalantidis và cộng sự [6]) tổng hợp thêm mẫu âm khó bằng cách **trộn** biểu diễn của các mẫu âm khó nhất trong không gian đặc trưng.
- **Ring** (Wu và cộng sự [12]) đề xuất **lấy mẫu âm có điều kiện**: chỉ chọn mẫu âm nằm trong một "vành" độ giống, không quá xa (quá dễ) và không quá gần (có thể là mẫu âm giả). Ý tưởng này **rất gần với cách chọn thích nghi** của đề tài. Cách chọn thích nghi bỏ phần quá gần (13 ứng viên giống nhất) và ưu tiên phần gần tiếp theo (16 ứng viên).

### 2.5.4. Phát hiện và loại bỏ mẫu âm giả

- **FNC** (Huynh và cộng sự [7]) phát hiện mẫu âm giả bằng cách so độ giống của mỗi mẫu âm với một tập phiên bản hỗ trợ của anchor. Mẫu âm giả sau đó bị **loại bỏ** khỏi mẫu số, hoặc được **chuyển thành mẫu dương**.
- **IFND** (Chen và cộng sự [13]) phát hiện mẫu âm giả **tăng dần**: ban đầu khi biểu diễn còn kém thì phát hiện rất ít; khi biểu diễn tốt dần thì phát hiện nhiều hơn, dựa trên phân cụm.

Điểm chung: phát hiện mẫu âm giả chỉ đáng tin khi biểu diễn đã đủ tốt. Đây cũng là lý do cách chọn thích nghi của đề tài có giai đoạn **khởi động** 20% số vòng đầu dùng chọn ngẫu nhiên.

### 2.5.5. Số lượng mẫu âm

Ash và cộng sự [14] phân tích vai trò của **số lượng** mẫu âm qua sự đánh đổi giữa **độ phủ** (coverage) và **va chạm** (collision). Nhiều mẫu âm giúp phủ được nhiều lớp khác, tức có đủ tín hiệu phân biệt. Nhưng nhiều mẫu âm cũng làm tăng số mẫu âm cùng lớp. Với số lớp nhỏ như CIFAR-10, quá nhiều mẫu âm có thể gây hại. Đề tài **cố định** 32 mẫu âm cho cả hai cấu hình để loại bỏ yếu tố số lượng; chỉ còn khác biệt về **cách chọn**.

Table: Bảng 2.4. So sánh các phương pháp xử lý mẫu âm trong học tương phản

| Phương pháp | Xử lý mẫu âm giả | Ưu tiên mẫu khó | Cần nhãn? | Xét đến mất cân bằng? |
|:-------------|:--------:|:--------:|:--------:|:--------:|
| SimCLR [1] | Không | Gián tiếp (qua $\tau$) | Không | Không |
| DCL [8] | Có (hiệu chỉnh mẫu số, $\tau^+$ cố định) | Không | Không | Không |
| HCL [5] | Có (như DCL) | Có (trọng số $e^{\beta s}$) | Không | Không |
| MoCHi [6] | Không | Có (tổng hợp mẫu khó) | Không | Không |
| Ring [12] | Có (bỏ mẫu quá gần) | Có (chọn trong vành) | Không | Không |
| FNC [7] | Có (loại bỏ hoặc hút về) | Không | Không | Không |
| SupCon [28] | Có (dùng nhãn thật) | Gián tiếp | **Có** | Không |
| KCL, BCL [20], [46] | Có (dùng nhãn thật) | Gián tiếp | **Có** | **Có** |
| **Đề tài: chọn thích nghi** | Có (bỏ 13 giống nhất) | Có (16 giống tiếp theo) | Không | Khảo sát tác động |

## 2.6. Học tự giám sát trên dữ liệu mất cân bằng

### 2.6.1. Học tự giám sát có ít bị ảnh hưởng bởi mất cân bằng?

Yang và Xu [15] chỉ ra rằng tiền huấn luyện tự giám sát, rồi mới học bộ phân loại trên dữ liệu mất cân bằng, cải thiện rõ kết quả trên các lớp ít mẫu so với học có giám sát từ đầu. Lý do là biểu diễn học không dùng nhãn nên không bị thiên lệch trực tiếp bởi phân phối nhãn.

Liu và cộng sự [16] nghiên cứu sâu hơn và kết luận học tự giám sát **bền vững hơn** học có giám sát trước mất cân bằng: khoảng cách hiệu năng giữa huấn luyện trên dữ liệu cân bằng và mất cân bằng nhỏ hơn nhiều. Tuy nhiên, khoảng cách này **không bằng 0**. Biểu diễn vẫn dành nhiều "dung lượng" hơn cho các vùng dữ liệu dày đặc. Nhóm tác giả đề xuất tăng trọng số cho các mẫu khó học, ước lượng bằng mật độ dữ liệu.

### 2.6.2. Các phương pháp tự giám sát dành cho dữ liệu đuôi dài

- **SDCLR** (Jiang và cộng sự [17]) dùng một bản **cắt tỉa** (pruned) của chính mô hình làm nhánh thứ hai. Mẫu thuộc lớp hiếm thường bị bản cắt tỉa "quên" trước, nên được nhấn mạnh tự động trong hàm mất mát tương phản.
- **BCL** (Zhou và cộng sự [18]) dùng **mức ghi nhớ** của mô hình qua các vòng để ước lượng mẫu nào thuộc đuôi, rồi tăng cường dữ liệu mạnh hơn cho những mẫu đó.
- **Lịch nhiệt độ** (Kukleva và cộng sự [19]) thay đổi $\tau$ theo chu kỳ trong quá trình huấn luyện. Khi $\tau$ lớn, mô hình học cấu trúc theo nhóm (cấp lớp). Khi $\tau$ nhỏ, mô hình phân biệt từng mẫu. Cách này giúp các lớp đuôi hình thành cụm riêng.

### 2.6.3. Khoảng trống nghiên cứu

Các phương pháp trên can thiệp vào **trọng số mẫu**, **phép tăng cường** hoặc **nhiệt độ**. Rất ít nghiên cứu xem xét trực tiếp **cách chọn mẫu âm** khi dữ liệu mất cân bằng. Các phương pháp mẫu âm khó và loại bỏ mẫu âm giả ở Mục 2.5 đều được thiết kế và đánh giá chủ yếu trên dữ liệu **cân bằng**. Chúng ngầm giả định số mẫu âm giả của mọi anchor là xấp xỉ nhau, giả định không còn đúng khi dữ liệu mất cân bằng. Đề tài nhắm vào khoảng trống này với câu hỏi cụ thể: một quy tắc chọn **cố định số lượng**, gồm bỏ 13, lấy 16 khó và 16 ngẫu nhiên, ảnh hưởng thế nào tới các lớp nhiều ảnh và ít ảnh?

## 2.7. Mạng nơ-ron tích chập và ResNet

Mạng nơ-ron tích chập (CNN) gồm các lớp **tích chập**: mỗi bộ lọc nhỏ, ví dụ 3 × 3, trượt trên ảnh để phát hiện mẫu cục bộ như cạnh hay góc; các lớp sâu hơn tổ hợp chúng thành mẫu phức tạp hơn. Đi kèm tích chập thường có chuẩn hoá theo lô (Batch Normalization, BN) [38] giúp huấn luyện ổn định, hàm kích hoạt $\text{ReLU}(x) = \max(0, x)$, và phép gộp trung bình toàn cục biến bản đồ đặc trưng thành một vector.

### 2.7.1. Mạng dư ResNet

Khi mạng rất sâu, gradient dễ bị triệt tiêu, khiến mạng sâu hơn lại huấn luyện kém hơn. He và cộng sự [37] giải quyết bằng **khối dư** (residual block, Hình 2.4). Thay vì học trực tiếp ánh xạ $H(x)$, khối học phần dư $F(x) = H(x) - x$ và cộng lại với đầu vào qua **kết nối tắt**:

$$y = \text{ReLU}\big(F(x) + x\big) \qquad (2.15)$$

Nếu kích thước đầu vào và đầu ra khác nhau, kết nối tắt dùng tích chập 1 × 1 để khớp kích thước. Kết nối tắt cho gradient đi thẳng về các lớp đầu, nhờ đó huấn luyện được mạng hàng trăm lớp.

![Hình 2.4. Khối dư cơ bản (BasicBlock) của ResNet-18](figures/fig_2_4_residual.png){width=8.5cm}

### 2.7.2. ResNet-18 cho ảnh nhỏ

ResNet-18 gồm một lớp tích chập đầu, bốn tầng (layer1–layer4), mỗi tầng hai khối dư, và một lớp phân loại. Bản gốc được thiết kế cho ImageNet (ảnh 224 × 224). Bản gốc dùng tích chập đầu 7 × 7 bước 2 và max-pool, giảm kích thước 4 lần ngay từ đầu. Với ảnh CIFAR 32 × 32, việc giảm sớm như vậy làm mất quá nhiều thông tin. Vì vậy, các nghiên cứu học tương phản trên CIFAR [1] thay tích chập đầu bằng 3 × 3 bước 1 và bỏ max-pool (Bảng 2.5).

Table: Bảng 2.5. Khác biệt giữa ResNet-18 cho ImageNet và cho CIFAR

| Thành phần | ResNet-18 (ImageNet) | ResNet-18 (CIFAR, dùng trong đề tài) |
|:-------------|:----------------|:----------------|
| Kích thước ảnh vào | 3 × 224 × 224 | 3 × 32 × 32 |
| Tích chập đầu | 7 × 7, 64 kênh, bước 2, đệm 3 | 3 × 3, 64 kênh, bước 1, đệm 1 |
| Max-pool đầu | 3 × 3, bước 2 | Bỏ |
| Kích thước sau layer4 | 512 × 7 × 7 | 512 × 4 × 4 |
| Lớp cuối | Fully-connected 512 → 1000 | Bỏ; dùng đầu chiếu MLP khi tiền huấn luyện |
| Số tham số bộ mã hoá | 11.176.512 (không tính lớp cuối) | 11.168.832 |

## 2.8. Đánh giá chất lượng biểu diễn

Có ba giao thức phổ biến để đánh giá biểu diễn tự giám sát [1], [55]. **Đánh giá tuyến tính** (linear probing) đóng băng bộ mã hoá và chỉ huấn luyện một lớp tuyến tính trên đặc trưng; kết quả phản ánh trực tiếp mức độ **tách được tuyến tính** của các lớp. **Láng giềng gần nhất** (k-NN) phân loại mỗi ảnh theo nhãn của $k$ ảnh huấn luyện có đặc trưng gần nhất, không cần huấn luyện thêm. **Tinh chỉnh** (fine-tuning) huấn luyện tiếp toàn bộ mạng với nhãn, cho kết quả cao nhất nhưng phản ánh kém chất lượng biểu diễn ban đầu. Đề tài dùng đánh giá tuyến tính, là giao thức chuẩn trong các nghiên cứu học tương phản.

Trong đánh giá tuyến tính, cần một **tập xác thực tách riêng** để chọn siêu tham số hoặc thời điểm dừng. Tập kiểm thử chỉ được dùng **một lần** để báo cáo. Nếu chọn mô hình theo tập kiểm thử, kết quả báo cáo sẽ lạc quan một cách thiếu cơ sở. Đề tài tuân thủ nguyên tắc này: phiên bản bộ phân loại được chọn theo Macro-F1 trên tập xác thực 5.000 ảnh.

## 2.9. Tiểu kết chương 2

Chương 2 đã trình bày:

- Dữ liệu mất cân bằng làm bộ phân loại thiên lệch và biểu diễn của lớp ít mẫu kém. Cần dùng Macro-F1 và recall từng lớp để đánh giá.
- Học tương phản học biểu diễn bằng cách kéo cặp dương lại gần và đẩy mẫu âm ra xa. Hàm mất mát tự ưu tiên mẫu âm khó theo (2.13).
- Mẫu âm giả là hệ quả tất yếu khi không có nhãn. Tỷ lệ mẫu âm giả của anchor thuộc lớp $c$ bằng $\pi_c$, nên **không đồng đều** khi dữ liệu mất cân bằng.
- Các phương pháp chọn mẫu âm khó hoặc loại mẫu âm giả hiện có được thiết kế chủ yếu cho dữ liệu cân bằng. Tác động của chúng trên dữ liệu mất cân bằng là khoảng trống mà đề tài khảo sát.

Chương 3 trình bày chi tiết phương pháp và thiết kế thí nghiệm dựa trên các cơ sở này.
