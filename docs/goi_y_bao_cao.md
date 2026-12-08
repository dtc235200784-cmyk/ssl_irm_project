# Gợi ý dàn ý báo cáo và cách dùng kết quả thực nghiệm

Tài liệu này gợi ý cách sắp xếp báo cáo và chỉ ra mỗi hình/bảng trong `outputs/` nên đặt ở đâu.
**Số liệu trong báo cáo phải lấy từ lần chạy của chính bạn**, không chép số từ README.

---

## Chương 1. Mở đầu

- **Lý do chọn đề tài.** Mô hình học máy huấn luyện theo ERM thường học cả các **tương quan giả**. Vì vậy mô hình chính xác trên dữ liệu huấn luyện nhưng sụp đổ khi phân phối dữ liệu thay đổi, và thường **tự tin sai**.
- **Mục tiêu.** Kết hợp học tương phản tự giám sát (biểu diễn tốt từ dữ liệu không nhãn) với IRM (bất biến giữa các môi trường) để tăng độ tin cậy.
- **Đối tượng và phạm vi.** Phân loại ảnh nhị phân, dữ liệu Colored MNIST, encoder MLP.
- **Đóng góp.**
  1. Cài đặt pipeline SSL → IRM.
  2. Đề xuất hàm mục tiêu kết hợp có regularizer tương phản.
  3. Đánh giá độ tin cậy bằng accuracy OOD, accuracy ở môi trường xấu nhất và độ hiệu chỉnh (ECE, NLL, Brier).

## Chương 2. Cơ sở lý thuyết

1. **Bài toán tổng quát hoá ngoài phân phối (OOD).** Định nghĩa môi trường e ∈ E, rủi ro Rₑ, ERM.
2. **Tương quan giả và đặc trưng bất biến.** Lấy Colored MNIST làm ví dụ minh hoạ.
3. **IRM** (Arjovsky và cộng sự, 2019):
   - Bài toán hai tầng.
   - Phiên bản nới lỏng IRMv1: `Σₑ Rₑ + λ‖∇_{w|w=1} Rₑ‖²`.
   - Các hạn chế đã biết (Rosenfeld và cộng sự, 2021).
4. **Học tương phản tự giám sát.** SimCLR, hàm NT-Xent, vai trò của tăng cường dữ liệu và projection head.
5. **Độ tin cậy và hiệu chỉnh xác suất.** ECE, NLL, Brier, reliability diagram (Guo và cộng sự, 2017).

## Chương 3. Phương pháp đề xuất

- **Sơ đồ hai giai đoạn** (xem sơ đồ mermaid trong README).
- **Kiến trúc.** Encoder Φ là MLP 392→256→256. Projection head g có dạng 256→256→128. Bộ phân loại w là tuyến tính.
- **Tăng cường dữ liệu.** Mô tả random-resized-crop và color distortion. Hình: `outputs/step2_augmentations.png`.
- **Hàm mục tiêu kết hợp.** `L = (1/|E|) Σₑ [Rₑ + λPₑ] + α·L_NT-Xent`. Giải thích vai trò của từng số hạng.
- **Thuật toán (mã giả).**

```
Giai đoạn 1: for epoch: for batch x (không nhãn):
                 v1, v2 = aug(x), aug(x);  L = NT-Xent(g(Φ(v1)), g(Φ(v2)));  cập nhật Φ, g
Giai đoạn 2: khởi tạo Φ từ giai đoạn 1; for step = 1..T:
                 với mỗi môi trường e: Rₑ = BCE(w·Φ(xₑ), yₑ);  Pₑ = ‖∇_{s|s=1} BCE(s·w·Φ(xₑ), yₑ)‖²
                 λ_t = 1 nếu t < T_anneal, ngược lại λ
                 L = mean(Rₑ) + λ_t·mean(Pₑ) + β‖θ‖² + α·NT-Xent  (chia cho λ_t khi λ_t > 1)
                 cập nhật Φ, w, g
```

## Chương 4. Thực nghiệm và đánh giá

### 4.1 Dữ liệu và thiết lập

- Bảng thống kê môi trường: `outputs/step1_env_stats.json`.
- Hình ảnh mẫu: `outputs/step1_samples.png`.
- Bảng cấu hình phần cứng/phần mềm: lấy từ kết quả `python check_env.py`.
- Siêu tham số: xem `config` trong các file `outputs/results/*.json`.

### 4.2 Thí nghiệm động cơ: ERM bị đánh lừa bởi màu

- Dùng `outputs/step1_motivation.json`.
- Điểm cần nêu: trên ảnh màu, accuracy train khoảng 89%, nhưng trên test_e0.9 chỉ khoảng 11%, thấp hơn cả đoán ngẫu nhiên.

### 4.3 Phân tích biểu diễn học tương phản (linear probe)

- Dùng `outputs/step3_probes_color.json` (thêm `step3_probes_crop.json` nếu chạy ablation).
- Hình đường loss: `outputs/step3_ssl_loss_color.png`.
- **Nhận xét gợi ý:**
  - SimCLR làm tăng mạnh lượng thông tin **hình dạng** trong biểu diễn so với pixel thô.
  - Nhưng thông tin **màu** vẫn giải mã được gần như 100%.
  - Vì vậy probe ERM trên biểu diễn SSL vẫn dựa vào màu. **SSL một mình không đủ, cần IRM.**

### 4.4 So sánh các phương pháp

- Bảng chính: `outputs/step7_main.md` (3 seed, trung bình ± độ lệch chuẩn).
- Hình: `outputs/step6_accuracy.png`, `outputs/step4_curves.png`, `outputs/step5_curves.png`.
- Thảo luận theo các câu hỏi:
  - ERM so với IRM: IRM đánh đổi accuracy train để có accuracy OOD.
  - SSL + ERM so với ERM: tiền huấn luyện tự giám sát có giúp gì khi tinh chỉnh bằng ERM không?
  - SSL + IRM so với IRM: khởi tạo từ SSL giúp IRM tìm được bộ dự đoán bất biến tốt hơn bao nhiêu?
  - Regularizer tương phản (CL) có thêm lợi ích không, và có ổn định giữa các seed không?

### 4.5 Đánh giá độ tin cậy (hiệu chỉnh xác suất)

- Hình reliability diagram: `outputs/step6_reliability.png`.
- Nhận xét:
  - ERM **quá tự tin mà sai** trên test_e0.9 (ECE rất lớn).
  - Các phương pháp có IRM có ECE thấp hơn nhiều.
  - So sánh ECE giữa các biến thể IRM một cách trung thực.

### 4.6 Ablation

- Dùng `outputs/step7_ablation.md` và `outputs/step7_ablation.png`.
- **λ:** λ = 0 (không phạt IRM) thì mô hình vẫn học màu. λ đủ lớn thì mới đạt bất biến.
- **α:** α quá lớn làm chậm hội tụ và giảm accuracy.
- **Augmentation:** so sánh SimCLR có color distortion với chỉ crop.

## Chương 5. Kết luận và hướng phát triển

- Tóm tắt kết quả chính bằng số liệu cụ thể của bạn.
- **Hạn chế.**
  - Dữ liệu tổng hợp.
  - Encoder nhỏ.
  - Siêu tham số IRM lấy từ bài báo gốc; α chọn có tham khảo môi trường test (cần nói rõ).
  - IRMv1 nhạy với siêu tham số.
- **Hướng phát triển.**
  - Encoder CNN/ResNet.
  - Bộ dữ liệu thực: Waterbirds, PACS, Office-Home (theo DomainBed).
  - Thay IRMv1 bằng V-REx hoặc Fishr.
  - Tăng cường dữ liệu có mục tiêu.
  - Chọn mô hình bằng validation khác môi trường (leave-one-environment-out).
