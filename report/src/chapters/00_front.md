::: {custom-style="CoverTop"}
[TÊN TRƯỜNG]{custom-style="Fill"}
:::

::: {custom-style="CoverTop"}
[TÊN KHOA]{custom-style="Fill"}
:::

::: {custom-style="CoverTop"}
───────── ✦ ─────────
:::

::: {custom-style="CoverKind"}
BÁO CÁO BÀI TẬP LỚN
:::

::: {custom-style="CoverTop"}
HỌC PHẦN: HỌC MÁY
:::

::: {custom-style="CoverLabel"}
Đề tài
:::

::: {custom-style="CoverTitle"}
Học tương phản tự giám sát kết hợp lựa chọn mẫu âm thích nghi cho dữ liệu mất cân bằng
:::

::: {custom-style="CoverInfo"}
Nhóm thực hiện:	**Nhóm 05**
:::

::: {custom-style="CoverInfo"}
Thành viên 1 (TV1):	[Họ và tên – Mã sinh viên]{custom-style="Fill"}
:::

::: {custom-style="CoverInfo"}
Thành viên 2 (TV2):	[Họ và tên – Mã sinh viên]{custom-style="Fill"}
:::

::: {custom-style="CoverInfo"}
Thành viên 3 (TV3):	[Họ và tên – Mã sinh viên]{custom-style="Fill"}
:::

::: {custom-style="CoverInfo"}
Lớp học phần:	[Mã lớp]{custom-style="Fill"}
:::

::: {custom-style="CoverInfo"}
Giảng viên hướng dẫn:	[Học hàm, học vị, họ và tên]{custom-style="Fill"}
:::

::: {custom-style="CoverDate"}
[Địa điểm]{custom-style="Fill"}, tháng 12 năm 2026
:::

<!--COVER_BREAK-->

::: {custom-style="FrontHeading"}
LỜI CẢM ƠN
:::

Nhóm 05 xin chân thành cảm ơn [giảng viên hướng dẫn]{custom-style="Fill"} đã định hướng đề tài, góp ý cho sườn dự án và theo dõi nhóm trong suốt quá trình thực hiện. Những nhận xét về cách đặt câu hỏi nghiên cứu, cách chia dữ liệu và cách so sánh công bằng giữa các cấu hình đã giúp nhóm hoàn thiện thiết kế thí nghiệm.

Nhóm cũng cảm ơn các tác giả của những công trình được trích dẫn trong báo cáo, đặc biệt là các nhóm nghiên cứu đã công bố mã nguồn và bộ dữ liệu CIFAR-10. Đây là nền tảng để nhóm học tập và kiểm chứng.

Do thời gian và tài nguyên tính toán có hạn, báo cáo khó tránh khỏi thiếu sót. Nhóm rất mong nhận được ý kiến đóng góp của thầy cô và các bạn.

::: {custom-style="FrontHeading"}
MỤC LỤC
:::

<!--TOC-->

::: {custom-style="FrontHeading"}
DANH MỤC TỪ VIẾT TẮT VÀ KÝ HIỆU
:::

| Viết tắt / ký hiệu | Tiếng Anh | Ý nghĩa |
|:----------|:------------------------|:------------------------------|
| SSL | Self-Supervised Learning | Học tự giám sát |
| CL | Contrastive Learning | Học tương phản |
| SimCLR | Simple framework for Contrastive Learning of visual Representations | Khung học tương phản đơn giản của Chen và cộng sự (2020) |
| NT-Xent | Normalized Temperature-scaled Cross Entropy | Hàm mất mát entropy chéo có chuẩn hoá và nhiệt độ |
| InfoNCE | Info Noise-Contrastive Estimation | Hàm mất mát ước lượng tương phản nhiễu |
| LT | Long-Tailed | Phân phối đuôi dài |
| CIFAR-10-LT | – | CIFAR-10 được lấy mẫu lại theo phân phối đuôi dài |
| ResNet | Residual Network | Mạng nơ-ron tích chập có kết nối tắt |
| MLP | Multi-Layer Perceptron | Mạng nơ-ron truyền thẳng nhiều lớp |
| BN | Batch Normalization | Chuẩn hoá theo lô |
| FN | False Negative (sample) | Mẫu âm giả: mẫu bị coi là âm nhưng cùng lớp với anchor |
| F1, Macro-F1 | F1-score, macro-averaged F1 | Trung bình điều hoà của precision và recall; trung bình F1 của các lớp |
| TV1, TV2, TV3 | – | Thành viên 1, 2, 3 của nhóm |
| $B$ | batch size | Số ảnh gốc trong một lô (64) |
| $K$ | number of negatives | Số mẫu âm dùng cho mỗi phiên bản (32) |
| $\tau$ | temperature | Nhiệt độ trong hàm mất mát (0,5) |
| $z_i$ | embedding | Vector đầu ra của đầu chiếu, đã chuẩn hoá L2 |
| $s_{i,k}$ | similarity | Độ tương đồng cosine giữa $z_i$ và $z_k$ |
| $\pi_c$ | class prior | Tỷ trọng của lớp $c$ trong tập huấn luyện |
| $\rho$ | imbalance ratio | Tỷ lệ mất cân bằng $n_{\max}/n_{\min}$ (10) |

::: {custom-style="FrontHeading"}
DANH MỤC BẢNG
:::

<!--LOT-->

::: {custom-style="FrontHeading"}
DANH MỤC HÌNH
:::

<!--LOF-->

# LỜI MỞ ĐẦU

Trong vài năm gần đây, học tự giám sát đã trở thành một trong những hướng phát triển nhanh nhất của học máy. Thay vì phụ thuộc vào hàng triệu ảnh có nhãn, mô hình học biểu diễn từ chính dữ liệu thô. Mô hình tự tạo ra "bài tập" cho mình, chẳng hạn nhận ra hai phiên bản biến đổi khác nhau của cùng một bức ảnh. Học tương phản (contrastive learning), với các đại diện tiêu biểu như SimCLR và MoCo, đã cho thấy biểu diễn học không cần nhãn có thể đạt chất lượng gần với học có giám sát trên ImageNet.

Phần lớn các kết quả đó được báo cáo trên dữ liệu **cân bằng**, nơi mỗi lớp có số ảnh gần như nhau. Dữ liệu thực tế hiếm khi như vậy. Ảnh y khoa có rất ít ca bệnh hiếm. Dữ liệu giám sát giao thông có rất ít tình huống nguy hiểm. Ảnh sinh vật hoang dã có rất ít mẫu của loài quý hiếm. Khi một vài lớp chiếm phần lớn dữ liệu, các lớp còn lại trở thành "đuôi dài", và mô hình thường học tốt lớp phổ biến nhưng bỏ sót lớp hiếm.

Trong học tương phản, mỗi ảnh được so với các ảnh khác trong lô, gọi là **mẫu âm**. Khi dữ liệu mất cân bằng, mẫu âm ngẫu nhiên phần lớn đến từ lớp nhiều ảnh. Nhiều mẫu âm khi đó thực ra cùng lớp với ảnh đang xét, gọi là mẫu âm giả. Vì vậy, nhóm đặt câu hỏi: nếu chọn mẫu âm một cách **thích nghi** theo độ giống mà mô hình tính được, thay vì chọn ngẫu nhiên, thì biểu diễn học được có phân biệt các lớp ít ảnh tốt hơn không?

Báo cáo này trình bày đề tài *"Học tương phản tự giám sát kết hợp lựa chọn mẫu âm thích nghi cho dữ liệu mất cân bằng"* của Nhóm 05. Nhóm xây dựng tập CIFAR-10-LT với tỷ lệ mất cân bằng 10:1 và cài đặt SimCLR với bộ mã hoá ResNet-18. Hai cách chọn 32 mẫu âm, ngẫu nhiên và thích nghi, được so sánh trong cùng điều kiện. Báo cáo cũng phân tích lý thuyết và mô phỏng để giải thích **vì sao** cách chọn thích nghi có thể giúp hoặc gây hại cho từng nhóm lớp.

**Bố cục báo cáo** gồm sáu chương:

- **Chương 1** giới thiệu bối cảnh, phát biểu bài toán, câu hỏi nghiên cứu, mục tiêu và phạm vi.
- **Chương 2** trình bày cơ sở lý thuyết về dữ liệu mất cân bằng, học tự giám sát, học tương phản, vai trò của mẫu âm và các nghiên cứu liên quan.
- **Chương 3** mô tả phương pháp và thiết kế thí nghiệm: dữ liệu, mô hình, hàm mất mát, hai chiến lược chọn mẫu âm, phân tích kỳ vọng số mẫu âm giả và giao thức đánh giá.
- **Chương 4** trình bày phần cài đặt chương trình, cách bảo đảm tính tái lập và kết quả kiểm thử mã nguồn.
- **Chương 5** trình bày kết quả chạy thử, phân tích mô phỏng, khung trình bày kết quả chính và thảo luận.
- **Chương 6** tổng kết, nêu hạn chế và hướng phát triển.

> **Về số liệu trong báo cáo.** Các ô [tô vàng]{custom-style="Fill"} là phần nhóm điền sau khi chạy đủ thí nghiệm trên GPU. Mỗi ô đều ghi rõ lấy số từ file nào do chương trình xuất ra. Các số liệu khác trong báo cáo đến từ ba nguồn: bài chạy thử của nhóm, phép tính lý thuyết, và mô phỏng chạy bằng chính mã nguồn. Báo cáo không dùng số liệu ước đoán.
