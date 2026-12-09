# CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI

## 1.1. Bối cảnh và lý do chọn đề tài

### 1.1.1. Học sâu và chi phí gán nhãn

Thành công của học sâu trong thị giác máy tính gắn liền với các tập dữ liệu lớn có nhãn. ImageNet có hơn một triệu ảnh được gán nhãn thủ công. Gán nhãn tốn kém, chậm và nhiều khi cần chuyên gia, chẳng hạn bác sĩ đọc ảnh X-quang hay kỹ sư phân loại lỗi sản phẩm. Trong khi đó, dữ liệu **không nhãn** lại rất dồi dào: camera, điện thoại và cảm biến tạo ra hàng tỷ ảnh mỗi ngày.

Học tự giám sát (self-supervised learning, SSL) ra đời để tận dụng nguồn dữ liệu không nhãn này. Ý tưởng chung là tạo ra một nhiệm vụ phụ (pretext task) mà nhãn của nó lấy được trực tiếp từ dữ liệu. Ví dụ: đoán góc xoay của ảnh, ghép lại các mảnh ảnh bị xáo trộn, hay nhận ra hai phiên bản biến đổi của cùng một ảnh. Khi giải nhiệm vụ phụ, mô hình buộc phải học các đặc trưng có ích cho nhiều bài toán khác. Sau đó chỉ cần một lượng nhỏ dữ liệu có nhãn để huấn luyện bộ phân loại trên các đặc trưng đó.

### 1.1.2. Học tương phản

Trong các hướng SSL, **học tương phản** (contrastive learning) đạt nhiều kết quả nổi bật từ năm 2020. Ý tưởng cốt lõi rất trực quan: hai phiên bản của cùng một ảnh, chẳng hạn một bản cắt góc và một bản đổi màu, phải có biểu diễn gần nhau (gọi là **cặp dương**). Biểu diễn của các ảnh khác phải nằm xa (gọi là **mẫu âm**). SimCLR [1] và MoCo [2] là hai khung tiêu biểu. Với ResNet-50 lớn, SimCLR đạt độ chính xác đánh giá tuyến tính 76,5% trên ImageNet, ngang với ResNet-50 học có giám sát [1].

Mẫu âm giữ vai trò quan trọng trong học tương phản. Không có mẫu âm, mô hình có thể "lười" bằng cách ánh xạ mọi ảnh về cùng một điểm, gọi là sụp đổ biểu diễn (representation collapse). Mẫu âm tạo lực đẩy giúp các biểu diễn trải đều trên không gian đặc trưng. Tuy vậy, học tự giám sát không có nhãn, nên mọi ảnh khác trong lô đều bị coi là mẫu âm, kể cả ảnh **cùng lớp**. Ví dụ, hai ảnh chó khác nhau vẫn bị đẩy ra xa nhau. Hiện tượng này gọi là **mẫu âm giả** (false negative) hay va chạm lớp (class collision) [3].

### 1.1.3. Dữ liệu mất cân bằng

Dữ liệu thực tế thường **mất cân bằng**: một số lớp có rất nhiều mẫu, nhiều lớp khác chỉ có vài mẫu. Khi xếp các lớp theo số mẫu giảm dần, biểu đồ có dạng một "cái đuôi dài" (long tail). Bảng 1.1 liệt kê một số lĩnh vực có dữ liệu mất cân bằng điển hình.

Table: Bảng 1.1. Một số lĩnh vực có dữ liệu mất cân bằng điển hình

| Lĩnh vực | Lớp nhiều mẫu | Lớp ít mẫu | Hệ quả khi bỏ sót lớp ít mẫu |
|:-----------|:----------------|:----------------|:--------------------------|
| Chẩn đoán hình ảnh y khoa | Ảnh bình thường, bệnh phổ biến | Bệnh hiếm | Bỏ sót ca bệnh cần can thiệp sớm |
| Phát hiện gian lận tài chính | Giao dịch hợp lệ | Giao dịch gian lận | Thiệt hại tài chính |
| Xe tự hành | Xe con, đường thông thoáng | Người đi xe lăn, vật cản lạ | Nguy cơ tai nạn |
| Kiểm tra lỗi sản phẩm | Sản phẩm đạt chuẩn | Các dạng lỗi hiếm | Sản phẩm lỗi lọt ra thị trường |
| Nhận dạng loài sinh vật | Loài phổ biến | Loài quý hiếm | Sai lệch trong giám sát đa dạng sinh học |

Trong các ví dụ trên, lớp ít mẫu thường lại là lớp **quan trọng nhất**. Một mô hình đạt độ chính xác 99% nhưng bỏ sót toàn bộ ca bệnh hiếm là vô dụng trong thực tế. Do đó, khi đánh giá mô hình trên dữ liệu mất cân bằng, cần các chỉ số như recall từng lớp và Macro-F1, không chỉ độ chính xác tổng thể [4].

![Hình 1.1. Phân phối số ảnh huấn luyện của CIFAR-10-LT dùng trong đề tài (đường liền: tỷ lệ tích luỹ)](figures/fig_1_1_distribution.png){width=15.5cm}

Hình 1.1 minh hoạ tập dữ liệu đề tài sử dụng. Ba lớp nhiều ảnh nhất (máy bay, ô tô, chim) chiếm 58,08% tập huấn luyện. Ba lớp ít ảnh nhất (ngựa, tàu thủy, xe tải) chỉ chiếm 9,68%.

### 1.1.4. Giao điểm của hai vấn đề

Khi học tương phản gặp dữ liệu mất cân bằng, vấn đề mẫu âm giả trở nên **không đồng đều giữa các lớp**:

- Với ảnh thuộc lớp **nhiều ảnh**, chẳng hạn máy bay chiếm 24,47% dữ liệu, gần một phần tư số mẫu âm ngẫu nhiên cũng là máy bay. Mô hình liên tục bị yêu cầu đẩy các ảnh máy bay ra xa nhau.
- Với ảnh thuộc lớp **ít ảnh**, chẳng hạn xe tải chỉ chiếm 2,45%, gần như mọi mẫu âm đều thuộc lớp khác. Tuy nhiên, phần lớn mẫu âm lại đến từ các lớp nhiều ảnh. Mô hình ít có cơ hội học cách phân biệt xe tải với các lớp gần giống nó.

Một hướng tự nhiên là **chọn lọc mẫu âm**: thay vì lấy ngẫu nhiên, dựa vào độ giống mà mô hình đang tính để quyết định mẫu nào nên dùng. Các mẫu quá giống có thể là mẫu âm giả nên bỏ đi. Các mẫu khá giống nhưng không quá giống là "mẫu âm khó", mang nhiều thông tin, nên ưu tiên. Đây chính là ý tưởng của cách chọn **thích nghi** mà đề tài khảo sát. Chiến lược này có cơ sở từ các nghiên cứu về mẫu âm khó [5], [6] và loại bỏ mẫu âm giả [7], nhưng tác động của nó lên dữ liệu **mất cân bằng** chưa được hiểu rõ. Đó là lý do nhóm chọn đề tài.

## 1.2. Phát biểu bài toán

**Đầu vào.** Tập ảnh huấn luyện $\mathcal{D} = \{x_n\}_{n=1}^{N}$ **không dùng nhãn** trong giai đoạn học biểu diễn. Phân phối lớp ẩn của tập này mất cân bằng với tỷ lệ $\rho = n_{\max}/n_{\min} = 10$. Trong đề tài, $\mathcal{D}$ là CIFAR-10-LT gồm $N = 18.390$ ảnh.

**Mục tiêu.** Học bộ mã hoá $f_\theta: \mathbb{R}^{3\times 32\times 32} \to \mathbb{R}^{512}$ bằng học tương phản SimCLR, sao cho đặc trưng $h = f_\theta(x)$ phân biệt tốt các lớp, **đặc biệt là các lớp ít ảnh**.

**Biến số được nghiên cứu.** Cách chọn tập mẫu âm $\mathcal{N}_i$ gồm $K = 32$ phần tử cho mỗi phiên bản ảnh $i$, trong số $2B - 2 = 126$ ứng viên của lô. Có hai cách:

1. **Ngẫu nhiên:** $\mathcal{N}_i$ là tập con ngẫu nhiên đều của 126 ứng viên.
2. **Thích nghi:** $\mathcal{N}_i$ được chọn dựa trên độ tương đồng cosine mà mô hình tính ở lô hiện tại. Cách này bỏ 13 ứng viên giống nhất, lấy 16 ứng viên giống tiếp theo, và thêm 16 ứng viên ngẫu nhiên trong phần còn lại.

**Đánh giá.** Sau khi học, đóng băng $f_\theta$, huấn luyện một bộ phân loại tuyến tính có nhãn, rồi đo Macro-F1 và recall của ba lớp ít ảnh trên tập kiểm thử cân bằng 10.000 ảnh.

## 1.3. Câu hỏi nghiên cứu và giả thuyết

> **Câu hỏi của nhóm.** Khi cùng dùng 32 mẫu âm, cách chọn thích nghi có làm tăng Macro-F1 và tỷ lệ nhận đúng (recall) của ba lớp ít ảnh so với chọn ngẫu nhiên không?

Câu hỏi chính được tách thành các giả thuyết có thể kiểm chứng:

- **H1 (Macro-F1).** Cách chọn thích nghi cho Macro-F1 trên tập kiểm thử cao hơn cách chọn ngẫu nhiên, trong cùng cặp thí nghiệm.
- **H2 (lớp ít ảnh).** Cách chọn thích nghi cho recall trung bình của ngựa, tàu thủy và xe tải cao hơn cách chọn ngẫu nhiên.
- **H3 (cơ chế).** Ảnh hưởng của cách chọn thích nghi lên tỷ lệ mẫu âm giả **khác nhau theo nhóm lớp**. Với anchor thuộc lớp ít ảnh, tỷ lệ mẫu âm giả giảm vì các ảnh cùng lớp hiếm hoi rơi vào nhóm 13 ứng viên bị bỏ. Với anchor thuộc lớp nhiều ảnh, tỷ lệ này có thể **tăng**, vì sau khi bỏ 13 ứng viên vẫn còn nhiều ảnh cùng lớp trong nhóm "giống nhất".

Giả thuyết H3 do nhóm đề xuất sau khi phân tích kết quả chạy thử. Nhóm kiểm chứng H3 bằng phép tính kỳ vọng (Mục 3.6.3), bằng mô phỏng (Mục 5.2), và bằng số liệu thật ghi trong nhật ký huấn luyện. Chương trình ghi tỷ lệ mẫu âm cùng lớp ở mỗi vòng, dùng nhãn chỉ để thống kê.

## 1.4. Mục tiêu và phạm vi

### 1.4.1. Mục tiêu

1. Tìm hiểu cơ sở lý thuyết của học tương phản, vai trò của mẫu âm và ảnh hưởng của dữ liệu mất cân bằng.
2. Xây dựng tập CIFAR-10-LT cố định, tái lập được (seed 42), có tập xác thực cân bằng tách riêng.
3. Cài đặt SimCLR với ResNet-18 và hai cách chọn 32 mẫu âm trên cùng một mã nguồn.
4. Thiết kế quy trình so sánh công bằng theo cặp: cùng dữ liệu, cùng trọng số ban đầu, cùng phép biến đổi ảnh và cùng số vòng huấn luyện.
5. Đánh giá bằng Macro-F1, recall từng lớp, recall trung bình ba lớp ít ảnh và ma trận nhầm lẫn. Đo thêm tỷ lệ mẫu âm cùng lớp để giải thích kết quả.
6. Phân tích, thảo luận và rút ra khuyến nghị.

### 1.4.2. Phạm vi

- **Dữ liệu:** chỉ dùng CIFAR-10 (ảnh 32 × 32, 10 lớp), với tỷ lệ mất cân bằng 10:1.
- **Phương pháp tự giám sát:** chỉ dùng SimCLR. Hàm mất mát NT-Xent giữ nguyên; chỉ thay đổi cách chọn mẫu âm.
- **Số mẫu âm:** cố định 32 cho cả hai cấu hình, để so sánh **cách chọn** chứ không phải **số lượng**.
- **Đánh giá:** đánh giá tuyến tính (linear evaluation) với bộ mã hoá đóng băng.
- **Tài nguyên:** GPU miễn phí của Google Colab hoặc Kaggle. Số vòng huấn luyện dự kiến là 100, và tối đa 3 cặp thí nghiệm.

Ngoài phạm vi: các bộ dữ liệu lớn như ImageNet-LT, các khung SSL khác như MoCo hay BYOL, và việc tinh chỉnh toàn bộ mạng (fine-tuning).

## 1.5. Đóng góp của đề tài

1. **Mã nguồn hoàn chỉnh, có kiểm thử.** Mã nguồn đi từ chia dữ liệu đến đối chiếu kết quả, chia theo năm bước của sườn dự án. Mã có cơ chế lưu và chạy tiếp từ checkpoint, đã được kiểm tra là cho kết quả giống hệt khi chạy liền mạch.
2. **Thiết kế so sánh theo cặp.** Bộ sinh số ngẫu nhiên cho việc chọn mẫu âm được tách riêng. Nhờ đó, hai cấu hình cùng seed chỉ khác nhau ở đúng một yếu tố là cách chọn mẫu âm.
3. **Phân tích định lượng về mẫu âm giả trong dữ liệu mất cân bằng.** Báo cáo tính kỳ vọng số mẫu âm giả theo từng lớp và mô phỏng cách chọn thích nghi bằng chính mã nguồn. Kết quả cho thấy tác động của cách chọn này phụ thuộc mạnh vào nhóm lớp. Phân tích này giúp diễn giải kết quả thực nghiệm, kể cả khi cách chọn thích nghi không tốt hơn.
4. **Công cụ chẩn đoán.** Chương trình đo tỷ lệ mẫu âm cùng lớp trong từng nhóm ứng viên: 13 ứng viên bị bỏ, 16 mẫu khó, 16 mẫu ngẫu nhiên. Phép đo này cho phép kiểm chứng trực tiếp giả thuyết bỏ 13 ứng viên giống nhất.

## 1.6. Phương pháp thực hiện và tổ chức nhóm

Nhóm làm theo năm bước trong sườn dự án (Bảng 1.2). Ba thành viên cùng dùng một mã nguồn, cùng chạy thử và đọc chéo báo cáo. Phân công chi tiết nằm ở Phụ lục A.

Table: Bảng 1.2. Năm bước thực hiện đề tài

| Bước | Việc cần làm | Vai trò và phối hợp | Đầu ra |
|:-----:|:----------------|:----------------|:--------------------|
| 1 | Chia dữ liệu | TV1, TV2 hỗ trợ | Danh sách ảnh cho từng tập |
| 2 | Dựng chương trình SimCLR | TV1, cả nhóm chạy thử | Mã huấn luyện chạy được với một lô ảnh |
| 3 | Kiểm tra hai cách chọn mẫu âm | TV1 và TV2 | Hai cách chọn đủ 32 mẫu mỗi lần |
| 4 | Huấn luyện và đánh giá | Cả nhóm, TV3 tổng hợp số liệu | Trọng số, nhật ký và bảng kết quả |
| 5 | Đối chiếu kết quả, hoàn thiện bài | TV3, TV1 và TV2 đọc chéo | Báo cáo và mã nguồn chạy lại được |

## 1.7. Tiểu kết chương 1

Chương 1 đã trình bày bối cảnh của đề tài: học tương phản phụ thuộc vào mẫu âm, còn dữ liệu mất cân bằng làm mẫu âm ngẫu nhiên lệch về các lớp nhiều ảnh. Bài toán được phát biểu dưới dạng so sánh hai cách chọn 32 mẫu âm trong SimCLR trên CIFAR-10-LT. Câu hỏi nghiên cứu được tách thành ba giả thuyết H1–H3. Chương tiếp theo trình bày cơ sở lý thuyết cần thiết.
