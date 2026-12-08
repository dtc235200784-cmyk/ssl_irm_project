# Học tương phản tự giám sát kết hợp tối ưu hóa rủi ro bất biến nhằm nâng cao độ tin cậy của mô hình học máy

Mã nguồn thực nghiệm cho đề tài **SSL + IRM**:

- **Học tương phản tự giám sát** (Self-Supervised Contrastive Learning, SimCLR): học biểu diễn từ dữ liệu **không nhãn**.
- **Tối ưu hóa rủi ro bất biến** (Invariant Risk Minimization, IRMv1): buộc bộ phân loại chỉ dựa vào các đặc trưng **ổn định giữa các môi trường**.

Đề tài đánh giá **độ tin cậy** của mô hình theo ba khía cạnh: độ chính xác khi phân phối dữ liệu thay đổi (OOD), độ chính xác ở môi trường xấu nhất, và mức độ hiệu chỉnh xác suất (ECE, NLL, Brier).

## 1. Bài toán và phương pháp

**Dữ liệu: Colored MNIST** (Arjovsky và cộng sự, 2019)

- Nhãn được tính theo hình dạng: `y = 1[chữ số ≥ 5]`, sau đó lật ngẫu nhiên 25% nhãn. Vì vậy đặc trưng **bất biến** (hình dạng) chỉ đoán đúng tối đa khoảng 75%.
- Màu tương quan với nhãn: `màu = y ⊕ Bernoulli(e)`. Đặc trưng **giả** (màu) đoán đúng khoảng `1 − e`.
- Các môi trường:
  - Train: `e ∈ {0.1, 0.2}`, màu đúng 80–90%, **mạnh hơn** hình dạng.
  - Test (OOD): `e = 0.5` (màu vô nghĩa) và `e = 0.9` (màu bị đảo ngược).

**Phương pháp đề xuất: SSL + IRM + CL**

```mermaid
flowchart LR
    A[Ảnh train<br/>không nhãn] -->|2 view tăng cường| B[Encoder Φ<br/>+ Projection g]
    B -->|NT-Xent| C[Φ đã tiền huấn luyện]
    C --> D[Tinh chỉnh với nhãn + môi trường]
    D --> E["L = Σₑ Rₑ + λ·Σₑ ‖∇_w Rₑ‖² + α·L_NT-Xent"]
    E --> F[Mô hình w∘Φ<br/>bất biến, tin cậy hơn]
```

1. **Giai đoạn 1: SimCLR.** Tiền huấn luyện encoder Φ bằng loss NT-Xent trên ảnh train, không dùng nhãn y và không dùng nhãn môi trường. Tăng cường dữ liệu gồm random-resized-crop và color distortion (thay đổi độ sáng, hoán đổi kênh màu, chuyển ảnh xám).
2. **Giai đoạn 2: tinh chỉnh.** Khởi tạo từ Φ, tối ưu hàm mục tiêu:

   `L(Φ, w) = (1/|E|) Σₑ [ Rₑ(w∘Φ) + λ · ‖∇_{w|w=1} Rₑ(w∘Φ)‖² ] + α · L_NT-Xent(g∘Φ)`

   - Số hạng thứ nhất là rủi ro trung bình (ERM).
   - Số hạng thứ hai là phạt bất biến IRMv1.
   - Số hạng thứ ba là **regularizer tương phản**, giữ cấu trúc biểu diễn đã học ở Giai đoạn 1.

## 2. Cấu trúc thư mục

```
ssl_irm_project/
├── check_env.py               # 1.2  Kiểm tra môi trường cài đặt
├── step1_prepare_data.py      # B1   Dữ liệu đa môi trường + thí nghiệm động cơ
├── step2_test_components.py   # B2   Kiểm tra augmentation, mô hình, NT-Xent, IRM penalty
├── step3_pretrain_ssl.py      # B3   Tiền huấn luyện SimCLR + linear probe
├── step4_baselines.py         # B4   ERM, IRM (huấn luyện từ đầu)
├── step5_ssl_irm.py           # B5   SSL+ERM, SSL+IRM, SSL+IRM+CL (đề xuất)
├── step6_evaluate.py          # B6   Bảng kết quả, reliability diagram
├── step7_experiments.py       # B7   Nhiều seed + ablation (α, λ, augmentation)
├── src/
│   ├── config.py              # Cấu hình dữ liệu, đường dẫn
│   ├── utils.py               # set_seed, get_device, save_json
│   ├── datasets.py            # Colored MNIST đa môi trường
│   ├── augment.py             # Tăng cường dữ liệu SimCLR (vector hoá trên batch)
│   ├── models.py              # Encoder MLP, projection head, classifier
│   ├── losses.py              # NT-Xent, IRMv1 penalty
│   ├── trainer.py             # Vòng lặp tiền huấn luyện SSL và huấn luyện ERM/IRM/CL
│   ├── probe.py               # Linear probe (nhãn / màu / hình dạng)
│   ├── metrics.py             # Accuracy, ECE, NLL, Brier, reliability bins
│   ├── pipeline.py            # Danh sách phương pháp + hàm chạy thí nghiệm
│   └── plots.py               # Vẽ hình cho báo cáo
├── outputs/                   # Hình, bảng, kết quả JSON (đã kèm kết quả tham khảo)
├── data/                      # (tự tạo) MNIST + cache, không đẩy lên GitHub
└── checkpoints/               # (tự tạo) trọng số mô hình, không đẩy lên GitHub
```

## 3. Cài đặt

Yêu cầu Python ≥ 3.10. Có thể chạy hoàn toàn trên CPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python check_env.py
```

Nếu máy có GPU NVIDIA, cài PyTorch theo lệnh ở https://pytorch.org/get-started/locally trước khi chạy `pip install -r requirements.txt`.

## 4. Chạy từng bước

| Bước | Lệnh | Kết quả chính | Thời gian (CPU 4 nhân) |
|---|---|---|---|
| 1 | `python step1_prepare_data.py` | `step1_samples.png`, `step1_env_stats.json`, `step1_motivation.json` | ~10 giây |
| 2 | `python step2_test_components.py` | `step2_augmentations.png` | ~5 giây |
| 3 | `python step3_pretrain_ssl.py` (thêm `--no-color-aug` cho ablation) | `checkpoints/simclr_color_seed0.pt`, `step3_probes_color.json`, `step3_ssl_loss_color.png` | ~1 phút |
| 4 | `python step4_baselines.py` | `results/{erm,irm}_seed0.json`, `step4_curves.png` | ~2 phút |
| 5 | `python step5_ssl_irm.py` | `results/ssl_*_seed0.json`, `step5_curves.png` | ~4 phút |
| 6 | `python step6_evaluate.py` | `step6_results.md`, `step6_accuracy.png`, `step6_reliability.png`, `step6_curves.png` | vài giây |
| 7 | `python step7_experiments.py` | `step7_main.md`, `step7_ablation.md`, `step7_ablation.png` | ~40 phút |

- Mọi kết quả nằm trong thư mục `outputs/`.
- Lần chạy nào đã có file kết quả sẽ được bỏ qua; thêm `--force` để chạy lại.
- Chạy nhanh Bước 7 với 1 seed: `python step7_experiments.py --seeds 0 --groups main`.

## 5. Kết quả tham khảo

Kết quả dưới đây là trung bình ± độ lệch chuẩn trên 3 seed, đo bằng accuracy (%). Ở mọi phương pháp, test_e0.9 là môi trường xấu nhất. Các số được tạo bởi `step7_experiments.py` (xem `outputs/step7_main.md`).

| Phương pháp | Train | Validation (ID) | test_e0.5 | test_e0.9 (OOD, xấu nhất) | ECE test_e0.9 ↓ |
|---|---|---|---|---|---|
| ERM | 85.7 ± 0.0 | 85.0 ± 0.0 | 51.0 ± 0.1 | 12.9 ± 0.1 | 0.637 |
| SSL + ERM | 85.4 ± 0.0 | 85.1 ± 0.1 | 50.6 ± 0.1 | 12.2 ± 0.1 | 0.643 |
| IRM | 69.9 ± 0.3 | 68.4 ± 0.3 | 68.4 ± 0.0 | 67.0 ± 0.5 | **0.072** |
| SSL + IRM | 70.6 ± 0.3 | 69.5 ± 0.4 | 69.5 ± 0.3 | 68.3 ± 0.2 | 0.075 |
| **SSL + IRM + CL (đề xuất)** | 71.2 ± 0.3 | 70.1 ± 0.3 | **69.9 ± 0.2** | **68.7 ± 0.2** | 0.087 |
| *Trần lý thuyết (bất biến tối ưu)* | 75 | 75 | 75 | 75 | – |

**Nhận xét chính:**

- ERM bám vào màu: đạt 85% trên validation nhưng chỉ 12.9% khi tương quan màu bị đảo ngược, đồng thời **tự tin mà sai** (ECE 0.637).
- SimCLR một mình không đủ. Linear probe cho thấy biểu diễn vẫn chứa 99.8% thông tin màu, và SSL + ERM vẫn sụp đổ (12.2%).
- SSL kết hợp với IRM cho kết quả tốt nhất (68.7%). Phương pháp đề xuất vượt IRM thuần ở cả 3 seed và giảm độ lệch chuẩn. ECE vẫn thấp (0.087), dù cao hơn IRM thuần một chút.
- Ablation (`outputs/step7_ablation.md`):
  - λ = 0 thì mô hình rơi về 11.5%; từ λ ≥ 10⁴ kết quả bão hoà.
  - α = 0.1 là tốt nhất; α = 1 làm giảm còn 66.3%.
  - SimCLR **chỉ crop** (không biến dạng màu) vẫn đạt 68.6%. Vậy lợi ích của SSL đến từ thông tin hình dạng, không phải từ tri thức cài sẵn về màu.

| Đường cong huấn luyện | Biểu đồ độ tin cậy (test_e0.9) |
|---|---|
| ![curves](outputs/step6_curves.png) | ![reliability](outputs/step6_reliability.png) |

![ablation](outputs/step7_ablation.png)


## 6. Lưu ý khi viết báo cáo

- **Chọn siêu tham số.** λ, số bước ủ (anneal) và learning rate lấy theo bài báo IRM gốc. α = 0.1 được chọn sau khi chạy thử, có tham khảo môi trường test. Vì vậy cần nêu rõ hạn chế này, hoặc chọn lại α bằng tập validation (xem Gulrajani & Lopez-Paz, 2021).
- **Validation.** Tập `val_e0.1` và `val_e0.2` là validation **trong phân phối**. Accuracy trên test chỉ dùng để báo cáo, không dùng để chọn mô hình.
- **Giới hạn.** Colored MNIST là dữ liệu tổng hợp, có tương quan giả biết trước. Khi mở rộng, có thể thử Colored/Rotated MNIST, Waterbirds, PACS (DomainBed) hoặc encoder CNN/ResNet.

## 7. Tài liệu tham khảo

1. M. Arjovsky, L. Bottou, I. Gulrajani, D. Lopez-Paz. *Invariant Risk Minimization*. arXiv:1907.02893, 2019.
2. T. Chen, S. Kornblith, M. Norouzi, G. Hinton. *A Simple Framework for Contrastive Learning of Visual Representations*. ICML 2020.
3. I. Gulrajani, D. Lopez-Paz. *In Search of Lost Domain Generalization*. ICLR 2021.
4. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks*. ICML 2017.
5. E. Rosenfeld, P. Ravikumar, A. Risteski. *The Risks of Invariant Risk Minimization*. ICLR 2021.
