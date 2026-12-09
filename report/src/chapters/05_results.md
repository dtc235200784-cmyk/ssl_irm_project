# CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN

Chương này trình bày ba nguồn bằng chứng, theo thứ tự từ sơ bộ đến đầy đủ:

1. **Kết quả chạy thử** của nhóm trên tập con nhỏ, đã nêu trong sườn dự án (Mục 5.1).
2. **Mô phỏng** cơ chế chọn mẫu âm, dùng chính các hàm chọn trong mã nguồn, trên không gian biểu diễn tổng hợp mà ta kiểm soát được chất lượng (Mục 5.2).
3. **Thí nghiệm chính** trên CIFAR-10-LT đầy đủ với 100 vòng huấn luyện (Mục 5.3 đến 5.5).

> **Lưu ý về số liệu.** Tại thời điểm hoàn thành bản báo cáo này, thí nghiệm chính đang chờ chạy trên GPU. Các ô và khung **tô vàng** là chỗ cần điền số liệu thật. Mỗi ô ghi rõ tệp nguồn do chương trình tạo ra. Nhóm không điền số ước đoán vào các ô này. Các kết quả ở Mục 5.1 và 5.2 là số liệu thật, lần lượt từ lần chạy thử và từ mô phỏng.

## 5.1. Kết quả chạy thử

### 5.1.1. Thiết lập

Trước khi chạy thí nghiệm chính, nhóm chạy thử ba cặp để kiểm tra quy trình. Thiết lập chạy thử nhỏ hơn nhiều so với kế hoạch:

- **Dữ liệu:** 1.839 ảnh huấn luyện, tức 10% tập CIFAR-10-LT, vẫn giữ tỷ lệ 10:1; đánh giá trên 1.000 ảnh tách riêng.
- **Mô hình:** ResNet-18 thu nhỏ, với số kênh giảm so với bản đầy đủ.
- **Huấn luyện:** 5 vòng mỗi lượt. Với cấu hình thích nghi, vòng đầu tiên là khởi động.
- **Số cặp:** 3 cặp, mỗi cặp dùng một cách khởi tạo khác nhau.

### 5.1.2. Kết quả

Bảng 5.1 và Hình 5.1 cho kết quả trung bình trên ba cặp.

Table: Bảng 5.1. Kết quả chạy thử (trung bình 3 cặp)

| Cách chọn mẫu âm | Macro-F1 trung bình | Recall TB 3 lớp ít ảnh |
|:------------------------------|----------:|----------:|
| Ngẫu nhiên (32 mẫu) | 22,15% | 2,33% |
| Thích nghi (32 mẫu) | 20,39% | 1,11% |
| Chênh lệch (thích nghi − ngẫu nhiên) | −1,76 điểm | −1,22 điểm |

![Hình 5.1. Kết quả chạy thử: Macro-F1 và recall trung bình ba lớp ít ảnh của hai cách chọn](figures/fig_5_1_pilot.png){width=12cm}

Macro-F1 của cách chọn thích nghi thấp hơn cách chọn ngẫu nhiên ở **cả ba cặp**, trung bình 1,76 điểm phần trăm. Recall trung bình của ba lớp ít ảnh rất thấp ở cả hai cấu hình, chỉ 1–2%.

### 5.1.3. Nhận xét

Kết quả chạy thử chưa đủ để kết luận, vì ba lý do:

1. **Biểu diễn còn rất yếu.** Với 1.839 ảnh và lô 64, mỗi vòng chỉ có 28 lô; 5 vòng tương ứng khoảng 140 bước cập nhật. Macro-F1 khoảng 20% cho thấy biểu diễn chỉ tốt hơn đoán ngẫu nhiên (10%) không nhiều.
2. **Bộ phân loại thiên lệch mạnh.** Recall 1–2% của lớp ít ảnh nghĩa là bộ phân loại gần như không bao giờ dự đoán các lớp này. Với biểu diễn yếu, bộ phân loại tuyến tính huấn luyện trên dữ liệu mất cân bằng chủ yếu học tỷ trọng lớp (Mục 2.2.2). Vì vậy, chỉ số này phản ánh thiên lệch của bộ phân loại nhiều hơn chất lượng biểu diễn.
3. **Cỡ mẫu đánh giá nhỏ.** Với 1.000 ảnh đánh giá, mỗi lớp chỉ có khoảng 100 ảnh. Một ảnh đoán đúng hay sai làm recall của lớp đó thay đổi 1 điểm phần trăm.

Tuy vậy, việc cách chọn thích nghi kém hơn ở **cả ba cặp** là một tín hiệu đáng chú ý. Tín hiệu này dẫn nhóm tới phân tích ở Mục 3.6.3 và giả thuyết H3. Mục 5.2 dùng mô phỏng để kiểm tra xem cơ chế nào có thể gây ra kết quả này.

## 5.2. Mô phỏng cơ chế chọn mẫu âm

### 5.2.1. Mục đích và thiết lập

Phân tích ở Mục 3.6.3 giả định biểu diễn **lý tưởng**. Trong thực tế, chất lượng biểu diễn tăng dần trong quá trình huấn luyện và không bao giờ hoàn hảo. Mô phỏng trả lời câu hỏi: với chất lượng biểu diễn khác nhau, mỗi cách chọn tạo ra bao nhiêu mẫu âm giả cho anchor thuộc từng nhóm lớp?

Mô phỏng tách riêng **bước chọn mẫu âm** khỏi quá trình huấn luyện. Thay vì huấn luyện mạng, nhóm tạo trực tiếp các vector biểu diễn có chất lượng điều khiển được, rồi gọi **chính các hàm** `similarity_parts`, `select_random` và `select_adaptive` trong mã nguồn. Thiết lập như sau:

1. **Nguyên mẫu lớp.** Mỗi lớp $c$ có một vector nguyên mẫu $\mu_c$ trên mặt cầu đơn vị 128 chiều. Năm cặp lớp dễ nhầm của CIFAR-10 (máy bay – tàu thủy, ô tô – xe tải, hươu – ngựa, mèo – chó, chim – ếch) được cho chung 55% thành phần, nên nằm gần nhau hơn các lớp khác.
2. **Biểu diễn ảnh.** Ảnh thuộc lớp $c$ có biểu diễn $e = \operatorname{normalize}(\mu_c + \sigma \xi / \sqrt{128})$, với $\xi$ là nhiễu Gauss chuẩn. Tham số $\sigma$ điều khiển chất lượng: $\sigma$ nhỏ cho các lớp tách biệt rõ, $\sigma$ lớn cho biểu diễn gần như ngẫu nhiên.
3. **Hai phiên bản.** $z = \operatorname{normalize}(e + 0{,}25\,\nu/\sqrt{128})$ với hai nhiễu $\nu$ độc lập, mô phỏng tác động của phép tăng cường.
4. **Lô dữ liệu.** Mỗi lô gồm 64 ảnh, nhãn rút theo đúng phân phối CIFAR-10-LT ở Bảng 3.1. Mỗi mức $\sigma$ dùng 400 lô, tức 51.200 anchor.
5. **Thước đo chất lượng biểu diễn.** Tỷ lệ anchor có ứng viên giống nhất cùng lớp với nó, gọi là **độ chính xác láng giềng gần nhất** (NN). Giá trị này càng cao thì biểu diễn càng tốt.

Nhóm xét bảy mức $\sigma \in \{1{,}0;\ 1{,}5;\ 2{,}0;\ 2{,}5;\ 3{,}0;\ 4{,}0;\ 6{,}0\}$. Các mức này cho độ chính xác NN từ 97,9% xuống 23,5%.

### 5.2.2. Kết quả

Bảng 5.2 cho tỷ lệ mẫu âm giả, tức tỷ lệ mẫu âm thực ra cùng lớp với anchor, trong 32 mẫu được chọn. Cột "Chung" là trung bình có trọng số theo tỷ trọng anchor của ba nhóm (58,08%, 32,25% và 9,68%).

Table: Bảng 5.2. Mô phỏng: tỷ lệ mẫu âm giả (%) trong 32 mẫu được chọn theo chất lượng biểu diễn

| $\sigma$ | Độ chính xác NN | Nhiều ảnh: NN → TN | Trung gian: NN → TN | Ít ảnh: NN → TN | Chung: NN → TN |
|:----:|----------:|:----------:|:----------:|:----------:|:----------:|
| 1,0 | 97,9% | 20,1 → **34,2** | 8,8 → 4,9 | 3,3 → **0,1** | 14,8 → 21,4 |
| 1,5 | 92,6% | 20,1 → **32,9** | 8,8 → 7,6 | 3,3 → 1,3 | 14,8 → 21,7 |
| 2,0 | 81,5% | 20,1 → **28,8** | 8,8 → 9,8 | 3,3 → 3,0 | 14,8 → 20,1 |
| 2,5 | 66,6% | 20,1 → 26,0 | 8,8 → 10,4 | 3,3 → 3,8 | 14,8 → 18,8 |
| 3,0 | 52,8% | 20,1 → 24,5 | 8,8 → 10,4 | 3,3 → 3,9 | 14,8 → 17,9 |
| 4,0 | 35,8% | 20,1 → 22,7 | 8,8 → 10,0 | 3,3 → 3,7 | 14,8 → 16,8 |
| 6,0 | 23,5% | 20,1 → 21,4 | 8,8 → 9,4 | 3,3 → 3,5 | 14,8 → 15,8 |

*Ghi chú: NN → TN là tỷ lệ của cách chọn ngẫu nhiên → cách chọn thích nghi.*

![Hình 5.2. Mô phỏng: tỷ lệ mẫu âm giả theo chất lượng biểu diễn, tách theo nhóm lớp của anchor (trục hoành đảo ngược: biểu diễn tốt dần từ trái sang phải)](figures/fig_5_2_sim_rates.png){width=16.5cm}

Table: Bảng 5.3. Mô phỏng: tỷ lệ cùng lớp (%) trong từng thành phần của cách chọn thích nghi

| $\sigma$ | Nhóm anchor | 13 bị bỏ | 16 mẫu khó | 16 ngẫu nhiên |
|:----:|:------------|----------:|----------:|----------:|
| 1,0 | Nhiều ảnh | 98,8 | 66,4 | 1,9 |
| 1,0 | Trung gian | 73,0 | 9,7 | 0,0 |
| 1,0 | Ít ảnh | 31,8 | 0,3 | 0,0 |
| 3,0 | Nhiều ảnh | 52,5 | 35,7 | 13,2 |
| 3,0 | Trung gian | 27,9 | 15,6 | 5,1 |
| 3,0 | Ít ảnh | 11,1 | 6,0 | 1,8 |

![Hình 5.3. Mô phỏng với biểu diễn tốt (σ = 1,0): số mẫu âm giả trong 32 mẫu được chọn theo nhóm lớp của anchor](figures/fig_5_3_sim_composition.png){width=13cm}

### 5.2.3. Nhận xét

Kết quả mô phỏng cho bốn nhận xét chính.

**(1) Với anchor thuộc lớp nhiều ảnh, cách chọn thích nghi luôn làm tăng mẫu âm giả.** Ở mọi mức chất lượng, tỷ lệ mẫu âm giả của anchor nhóm nhiều ảnh tăng khi chuyển từ ngẫu nhiên sang thích nghi. Mức tăng từ 1,2 điểm phần trăm khi biểu diễn gần ngẫu nhiên tới 14,0 điểm khi biểu diễn tốt. Khi biểu diễn tốt, 66,4% trong 16 mẫu khó là mẫu âm giả, gần với con số lý tưởng 72,9% tính từ Bảng 3.5. Cụ thể, Hình 5.3 cho thấy số mẫu âm giả trong 32 mẫu tăng từ 6,4 lên 10,9.

**(2) Với anchor thuộc lớp ít ảnh, lợi ích chỉ xuất hiện khi biểu diễn đã tốt.** Khi độ chính xác NN từ khoảng 80% trở lên, cách chọn thích nghi giảm mẫu âm giả của nhóm ít ảnh, tới gần 0 khi NN đạt 97,9%. Khi biểu diễn ở mức trung bình (NN 36–67%), cách chọn thích nghi lại làm tỷ lệ này **tăng nhẹ**, từ 3,3% lên 3,7–3,9%. Lý do: khi biểu diễn chưa tốt, ảnh cùng lớp không nằm trong 13 ứng viên giống nhất. Một phần trong số đó rơi vào nhóm 16 mẫu khó, vốn giống anchor hơn mức trung bình.

**(3) Tính chung trên mọi anchor, cách chọn thích nghi luôn có nhiều mẫu âm giả hơn.** Cột "Chung" của Bảng 5.2 cho thấy tỷ lệ mẫu âm giả trung bình tăng ở mọi mức chất lượng, từ 14,8% lên 15,8–21,7%. Nguyên nhân là nhóm nhiều ảnh chiếm 58% số anchor; mức tăng của nhóm này lấn át mức giảm của nhóm ít ảnh.

**(4) Quy tắc "bỏ 13" có tác dụng gần như hoàn hảo với nhóm nhiều ảnh, nhưng không đủ.** Khi biểu diễn tốt, 98,8% trong 13 ứng viên bị bỏ của anchor nhóm nhiều ảnh đúng là cùng lớp. Như vậy, việc xếp hạng theo độ giống **hoạt động tốt**; vấn đề nằm ở con số 13 cố định, nhỏ hơn số ứng viên cùng lớp của các lớp lớn. Ngược lại, với nhóm ít ảnh, chỉ 31,8% trong 13 ứng viên bị bỏ là cùng lớp. Như vậy, gần 9 trong 13 ứng viên bị bỏ là **mẫu âm thật khó nhất**, vốn là những mẫu có giá trị nhất để phân biệt lớp hiếm với lớp anh em của nó.

Các nhận xét trên phù hợp với kết quả chạy thử. Trong chạy thử, biểu diễn rất yếu nên mô phỏng dự báo cách chọn thích nghi làm tăng mẫu âm giả ở **mọi** nhóm lớp. Kết quả quan sát được, Macro-F1 thấp hơn ở cả ba cặp, nhất quán với dự báo này. Tuy nhiên, đây mới là sự nhất quán, chưa phải bằng chứng nhân quả. Dữ liệu nhật ký của thí nghiệm chính (Mục 5.5) cho phép kiểm tra trực tiếp.

Mô phỏng có những giới hạn cần lưu ý. Phân phối biểu diễn được giả định là cụm Gauss quanh nguyên mẫu, đơn giản hơn nhiều so với biểu diễn thật. Mô phỏng chỉ đo **thành phần** mẫu âm, chưa đo tác động của thành phần đó lên quá trình học. Mẫu âm giả trong nhóm 16 khó nhận gradient lớn theo (2.13), nên tác hại thực tế có thể lớn hơn tỷ lệ phản ánh.

## 5.3. Kết quả chính trên CIFAR-10-LT

### 5.3.1. Quá trình huấn luyện

Hình 5.4 sẽ thể hiện đường mất mát và tỷ lệ mẫu âm cùng lớp theo vòng của hai cấu hình. Khi đọc hình, cần chú ý ba điểm:

- Trong 20 vòng đầu, hai đường của cùng một seed phải **trùng nhau**, vì hai cấu hình chạy giống hệt nhau (Mục 3.9.1). Nếu không trùng, cần kiểm tra lại việc cài đặt.
- Từ vòng 21, mất mát của cấu hình thích nghi dự kiến **tăng vọt**, vì 16 mẫu khó làm mẫu số của (3.4) lớn hơn. Hiện tượng này đã thấy khi chạy kiểm thử trên dữ liệu giả. Giá trị mất mát của hai cấu hình vì vậy **không so sánh trực tiếp được** sau vòng 20.
- Đường tỷ lệ mẫu âm cùng lớp cho biết diễn biến của mẫu âm giả trong quá trình học, theo từng nhóm lớp của anchor.

::: {custom-style="Placeholder"}
[Chèn hình outputs/step5_train_curves.png]
:::

::: {custom-style="ImageCaption"}
Hình 5.4. Mất mát huấn luyện và tỷ lệ mẫu âm cùng lớp theo vòng của hai cấu hình
:::

### 5.3.2. Kết quả từng lượt chạy

Bảng 5.4 ghi kết quả của từng lượt chạy, **trước khi** tính trung bình, theo yêu cầu của sườn dự án. Số liệu lấy từ `outputs/step5_results.md`, hoặc từ `metrics.json` của từng lượt.

Table: Bảng 5.4. Kết quả trên tập kiểm thử của từng lượt chạy (%)

| Seed | Cách chọn | Vòng tốt nhất (xác thực) | Macro-F1 xác thực | Macro-F1 kiểm thử | Accuracy kiểm thử | Recall TB 3 lớp ít ảnh |
|:----:|:------------|:---------:|----------:|----------:|----------:|----------:|
| 0 | Ngẫu nhiên | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 0 | Thích nghi | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 1 | Ngẫu nhiên | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 1 | Thích nghi | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 2 | Ngẫu nhiên | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 2 | Thích nghi | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |

Nếu chỉ chạy được một hoặc hai cặp, xoá các hàng còn thiếu và ghi rõ số cặp đã chạy trong phần nhận xét.

### 5.3.3. Trung bình và chênh lệch theo cặp

Bảng 5.5 tổng hợp trung bình ± độ lệch chuẩn qua các seed, cùng chênh lệch theo cặp (3.10). Cột "Số cặp Δ > 0" dùng cho quy tắc diễn giải ở Bảng 3.8.

Table: Bảng 5.5. Trung bình qua các seed và chênh lệch theo cặp (điểm phần trăm)

| Chỉ số | Ngẫu nhiên | Thích nghi | Δ từng cặp (seed 0 / 1 / 2) | $\bar{\Delta}$ | Số cặp Δ > 0 |
|:--------------------|:----------:|:----------:|:----------:|:----------:|:--------:|
| Macro-F1 | [TB ± ĐLC]{custom-style="Fill"} | [TB ± ĐLC]{custom-style="Fill"} | [… / … / …]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| Accuracy | [TB ± ĐLC]{custom-style="Fill"} | [TB ± ĐLC]{custom-style="Fill"} | [… / … / …]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| Recall TB 3 lớp ít ảnh | [TB ± ĐLC]{custom-style="Fill"} | [TB ± ĐLC]{custom-style="Fill"} | [… / … / …]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| Recall TB nhóm nhiều ảnh | [TB ± ĐLC]{custom-style="Fill"} | [TB ± ĐLC]{custom-style="Fill"} | [… / … / …]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| Recall TB nhóm trung gian | [TB ± ĐLC]{custom-style="Fill"} | [TB ± ĐLC]{custom-style="Fill"} | [… / … / …]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |

::: {custom-style="Placeholder"}
[Nhận xét Bảng 5.5 theo Bảng 3.8: H1 và H2 được ủng hộ, bị bác bỏ, hay chưa đủ bằng chứng? So sánh $\bar{\Delta}$ với độ lệch chuẩn giữa các seed của cấu hình ngẫu nhiên.]
:::

## 5.4. Phân tích theo lớp

### 5.4.1. Recall từng lớp

Bảng 5.6 và Hình 5.5 cho recall của từng lớp, lấy trung bình qua các seed. Cột cuối là chênh lệch giữa hai cấu hình. Theo phân tích ở Mục 3.6.3 và 5.2, nếu cơ chế H3 đúng và biểu diễn đủ tốt, có thể kỳ vọng chênh lệch **âm** ở các lớp đầu bảng, đặc biệt là máy bay và ô tô, và **dương** ở các lớp cuối bảng.

Table: Bảng 5.6. Recall từng lớp trên tập kiểm thử, trung bình qua các seed (%)

| Mã | Lớp | Nhóm | Ngẫu nhiên | Thích nghi | Δ (TN − NN) |
|:----:|:------------|:------------|----------:|----------:|----------:|
| 0 | Máy bay | Nhiều ảnh | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 1 | Ô tô | Nhiều ảnh | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 2 | Chim | Nhiều ảnh | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 3 | Mèo | Trung gian | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 4 | Hươu | Trung gian | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 5 | Chó | Trung gian | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 6 | Ếch | Trung gian | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 7 | Ngựa | Ít ảnh | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 8 | Tàu thủy | Ít ảnh | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 9 | Xe tải | Ít ảnh | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |

::: {custom-style="Placeholder"}
[Chèn hình outputs/step5_per_class_recall.png]
:::

::: {custom-style="ImageCaption"}
Hình 5.5. Recall từng lớp của hai cách chọn mẫu âm trên tập kiểm thử
:::

### 5.4.2. Ma trận nhầm lẫn

Hình 5.6 đặt cạnh nhau hai ma trận nhầm lẫn của cùng một seed. Khi đọc ma trận, nhóm tập trung vào ba ô ứng với ba "lớp anh em" đã nêu ở Mục 3.2.1: tàu thủy bị nhầm thành máy bay (hàng 8, cột 0), xe tải bị nhầm thành ô tô (hàng 9, cột 1) và ngựa bị nhầm thành hươu (hàng 7, cột 4). Nếu cách chọn thích nghi thực sự giúp lớp ít ảnh, giá trị các ô này phải **giảm**. Lý do là 16 mẫu khó của anchor xe tải chủ yếu là ô tô, buộc mô hình đẩy xe tải ra xa ô tô.

::: {custom-style="Placeholder"}
[Chèn hai hình runs/random_seed0/confusion_matrix.png và runs/adaptive_seed0/confusion_matrix.png đặt cạnh nhau]
:::

::: {custom-style="ImageCaption"}
Hình 5.6. Ma trận nhầm lẫn chuẩn hoá theo hàng của hai cấu hình (seed 0)
:::

## 5.5. Phân tích mẫu âm giả trên dữ liệu thật

Mục này kiểm chứng trực tiếp giả thuyết H3 bằng số liệu thật. Số liệu lấy từ trường `negatives_analysis` trong `metrics.json`, nơi cả hai quy tắc được áp dụng lên **cùng** mô hình cuối, và từ các cột `same_class_*` của `train_log.csv` ở vòng 100.

Table: Bảng 5.7. Tỷ lệ mẫu âm cùng lớp (%) trên CIFAR-10-LT, so với kỳ vọng và mô phỏng

| Nhóm anchor | Kỳ vọng ngẫu nhiên (Mục 3.6.3) | Đo được: ngẫu nhiên | Đo được: thích nghi | Mô phỏng σ = 2,0: NN → TN |
|:------------|----------:|----------:|----------:|:----------:|
| Nhiều ảnh | 20,19 | […]{custom-style="Fill"} | […]{custom-style="Fill"} | 20,1 → 28,8 |
| Trung gian | 8,71 | […]{custom-style="Fill"} | […]{custom-style="Fill"} | 8,8 → 9,8 |
| Ít ảnh | 3,36 | […]{custom-style="Fill"} | […]{custom-style="Fill"} | 3,3 → 3,0 |
| Tất cả | 14,86 | […]{custom-style="Fill"} | […]{custom-style="Fill"} | 14,8 → 20,1 |

Table: Bảng 5.8. Tỷ lệ cùng lớp (%) trong từng thành phần của cách chọn thích nghi, mô hình cuối

| Thành phần | Seed 0 | Seed 1 | Seed 2 | Trung bình |
|:--------------------|:----------:|:----------:|:----------:|:----------:|
| 126 ứng viên (mức nền) | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 13 bị bỏ | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 16 mẫu khó | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |
| 16 ngẫu nhiên | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} | […]{custom-style="Fill"} |

Cách đọc Bảng 5.7 và 5.8:

- Cột "Đo được: ngẫu nhiên" phải **xấp xỉ** cột kỳ vọng. Nếu lệch nhiều, cần kiểm tra lại cách chia dữ liệu hoặc cách thống kê.
- Nếu tỷ lệ của nhóm nhiều ảnh **tăng** và của nhóm ít ảnh **giảm** khi chuyển sang thích nghi, phần cơ chế của H3 được xác nhận.
- Tỷ lệ cùng lớp trong 13 ứng viên bị bỏ đo **độ chính xác của việc xếp hạng**. Tỷ lệ càng cao, việc "đoán" mẫu âm giả bằng độ giống càng chính xác. So sánh giá trị này với cột tương ứng của Bảng 5.3 sẽ cho biết biểu diễn thật tương ứng với mức $\sigma$ nào trong mô phỏng.

## 5.6. Thảo luận

### 5.6.1. Các kịch bản kết quả và cách diễn giải

Do kết quả chính chưa có, nhóm xây dựng trước Bảng 5.9. Bảng liệt kê các kịch bản có thể xảy ra và cách diễn giải từng kịch bản dựa trên chỉ số chẩn đoán. Việc định trước cách diễn giải giúp tránh "kể chuyện sau khi biết kết quả".

Table: Bảng 5.9. Các kịch bản kết quả và cách diễn giải

| Kịch bản | Dấu hiệu trong số liệu | Diễn giải |
|:--------------------|:------------------------------|:------------------------------|
| A. Thích nghi tốt hơn toàn diện | Δ Macro-F1 > 0 và Δ $\overline{R}_{\text{few}}$ > 0 ở mọi cặp | H1, H2 được ủng hộ. Lợi ích từ mẫu khó cho lớp ít ảnh lớn hơn tác hại của mẫu âm giả ở lớp nhiều ảnh. Kiểm tra ma trận nhầm lẫn: các cặp lớp anh em có bớt nhầm không? |
| B. Lợi cho lớp ít, hại cho lớp nhiều | Δ $\overline{R}_{\text{few}}$ > 0, Δ recall nhóm nhiều ảnh < 0; Δ Macro-F1 nhỏ | Đúng với cơ chế H3. Cách chọn thích nghi **phân phối lại** chất lượng biểu diễn giữa các nhóm lớp. Tỷ lệ mẫu âm giả của nhóm nhiều ảnh phải tăng trong Bảng 5.7. |
| C. Thích nghi kém hơn (như chạy thử) | Δ Macro-F1 < 0 ở mọi cặp; Δ $\overline{R}_{\text{few}}$ ≤ 0 | H1, H2 bị bác bỏ trong thiết lập này. Nếu tỷ lệ mẫu âm giả tăng ở mọi nhóm, biểu diễn chưa đủ tốt để việc xếp hạng có ích (vùng NN < 80% của mô phỏng). Nếu chỉ tăng ở nhóm nhiều ảnh, tác hại ở nhóm này lấn át. |
| D. Không khác biệt | Dấu của Δ không nhất quán; độ lớn của $\bar{\Delta}$ nhỏ hơn dao động giữa seed | Chưa đủ bằng chứng. Hai cơ chế có thể triệt tiêu nhau, hoặc 80 vòng thích nghi chưa đủ để tạo khác biệt. |

### 5.6.2. Vì sao một quy tắc cố định không phù hợp với dữ liệu mất cân bằng

Phân tích kỳ vọng và mô phỏng cùng chỉ ra một điểm: quy tắc "bỏ 10% giống nhất" **ngầm giả định** mỗi anchor có khoảng 10% ứng viên cùng lớp. Giả định này đúng với CIFAR-10 cân bằng nhưng sai với CIFAR-10-LT, nơi tỷ lệ thực tế dao động từ 2,45% đến 24,47%. Hệ quả có tính hệ thống:

- Với lớp **nhiều ảnh**, quy tắc bỏ **quá ít**. Phần mẫu âm giả còn lại chiếm chỗ trong nhóm mẫu khó, đúng chỗ nhận gradient lớn nhất.
- Với lớp **ít ảnh**, quy tắc bỏ **quá nhiều**. Ngoài vài mẫu âm giả, quy tắc còn bỏ những mẫu âm thật khó nhất, tức đúng các ảnh thuộc lớp anh em mà mô hình cần học để phân biệt.

Điều này gợi ý một hướng cải tiến tự nhiên: **số ứng viên bị bỏ nên thích nghi theo từng anchor**, thay vì cố định. Ví dụ, có thể ước lượng mật độ cục bộ quanh anchor bằng số láng giềng có độ giống vượt một ngưỡng, hoặc bằng phân cụm biểu diễn như IFND [13]. Sau đó, anchor nằm trong vùng dày đặc, có thể thuộc lớp lớn, sẽ bỏ nhiều ứng viên hơn; anchor nằm trong vùng thưa sẽ bỏ ít hơn. Cách làm này vẫn không cần nhãn, phù hợp với tinh thần tự giám sát. Một cách khác là thay việc **bỏ hẳn** bằng **giảm trọng số** theo xác suất cùng lớp ước lượng được, tương tự cách hiệu chỉnh của DCL [8] nhưng với $\tau^+$ khác nhau cho từng anchor.

### 5.6.3. Liên hệ với các nghiên cứu khác

Nhận định của đề tài nhất quán với một số kết quả đã công bố:

- Chuang và cộng sự [8] chỉ ra mẫu âm giả làm giảm chất lượng biểu diễn, và việc hiệu chỉnh chúng có ích. Đề tài bổ sung rằng khi dữ liệu mất cân bằng, **mức độ** mẫu âm giả khác nhau theo lớp, nên một mức hiệu chỉnh chung, như $\tau^+$ cố định của DCL hay tỷ lệ bỏ cố định của đề tài, là không đủ.
- Robinson và cộng sự [5] nhấn mạnh rằng chọn mẫu âm khó phải đi kèm cơ chế tránh mẫu âm giả. Trong HCL, tham số $\beta$ và $\tau^+$ được tinh chỉnh trên dữ liệu cân bằng. Đề tài cho thấy trên dữ liệu mất cân bằng, phần "tránh mẫu âm giả" là điểm yếu.
- Wang và Liu [11] mô tả thế lưỡng nan giữa phân bố đều và dung thứ. Kết quả mô phỏng cho thấy thế lưỡng nan này **khác nhau theo lớp**: lớp nhiều ảnh cần dung thứ, còn lớp ít ảnh cần tách biệt.
- Liu và cộng sự [16] cho rằng học tự giám sát khá bền vững trước mất cân bằng. Phát hiện của đề tài không mâu thuẫn mà bổ sung: sự bền vững này có thể bị phá vỡ bởi các kỹ thuật chọn mẫu âm thiết kế cho dữ liệu cân bằng.

## 5.7. Hạn chế

Đề tài có các hạn chế sau:

1. **Số cặp thí nghiệm ít.** Tối đa 3 cặp nên không thể đạt mức ý nghĩa thống kê 0,05 (Mục 3.9.2). Kết luận chỉ mang tính mô tả.
2. **Quy mô huấn luyện nhỏ.** Lô 64 ảnh và 100 vòng nhỏ hơn nhiều so với SimCLR gốc. Với lô nhỏ, số ứng viên chỉ có 126, nên ước lượng độ giống và việc chọn mẫu khó kém ổn định hơn so với lô lớn.
3. **Một bộ dữ liệu, một tỷ lệ mất cân bằng.** Chỉ thử CIFAR-10-LT với tỷ lệ 10:1. Với tỷ lệ 50:1 hoặc 100:1, chênh lệch số mẫu âm giả giữa các lớp còn lớn hơn, nên tác động của quy tắc cố định có thể mạnh hơn.
4. **Siêu tham số không được tinh chỉnh.** Tỷ lệ bỏ 10%, tỷ lệ 16/16, nhiệt độ 0,5 và 20 vòng khởi động được giữ cố định theo sườn dự án. Kết luận chỉ áp dụng cho bộ siêu tham số này.
5. **Bộ phân loại tuyến tính không cân bằng lại.** Thiên lệch của bộ phân loại có thể che lấp khác biệt về biểu diễn, nhất là ở lớp ít ảnh.
6. **Mô phỏng đơn giản hoá.** Mô phỏng chỉ đo thành phần mẫu âm trên biểu diễn tổng hợp, không mô phỏng quá trình học.
7. **Kết quả chính chưa có tại thời điểm viết.** Các bảng và hình ở Mục 5.3–5.5 cần được điền sau khi chạy trên GPU.

## 5.8. Tiểu kết chương 5

Chương 5 đã trình bày ba nguồn bằng chứng. Kết quả chạy thử cho thấy cách chọn thích nghi kém hơn ở cả ba cặp, với Macro-F1 thấp hơn trung bình 1,76 điểm phần trăm, nhưng thiết lập quá nhỏ để kết luận. Mô phỏng dùng chính mã nguồn cho thấy cách chọn thích nghi **luôn** làm tăng mẫu âm giả của anchor thuộc lớp nhiều ảnh. Cách chọn này chỉ giảm mẫu âm giả cho lớp ít ảnh khi biểu diễn đã tốt. Tính chung trên mọi anchor, cách chọn thích nghi luôn có nhiều mẫu âm giả hơn chọn ngẫu nhiên. Các bảng kết quả chính, kèm hướng dẫn đọc và quy tắc diễn giải định trước, sẵn sàng để điền số liệu khi chạy xong trên GPU.
