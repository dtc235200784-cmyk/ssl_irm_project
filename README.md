# Học tương phản tự giám sát kết hợp lựa chọn mẫu âm thích nghi cho dữ liệu mất cân bằng

Mã nguồn thực nghiệm của **Nhóm 05**, theo đúng sườn dự án.

**Câu hỏi của nhóm.** Khi cùng dùng 32 mẫu âm, cách chọn **thích nghi** có làm tăng **Macro-F1** và **tỷ lệ nhận đúng (recall) của ba lớp ít ảnh** so với chọn **ngẫu nhiên** không?

## 1. Tóm tắt phương pháp

```mermaid
flowchart LR
    A[CIFAR-10-LT<br/>18.390 ảnh, tỷ lệ 10:1] -->|2 phiên bản biến đổi| B[ResNet-18<br/>512 chiều]
    B --> C[MLP 512→512→128<br/>chuẩn hoá L2]
    C --> D["S = Z·Zᵀ<br/>126 ứng viên âm"]
    D -->|Ngẫu nhiên| E1[32 mẫu âm]
    D -->|Thích nghi| E2[32 mẫu âm]
    E1 --> F[NT-Xent, τ = 0,5]
    E2 --> F
    F --> G[Đóng băng ResNet-18<br/>+ lớp tuyến tính 512→10]
    G --> H[Macro-F1, recall 3 lớp ít ảnh,<br/>ma trận nhầm lẫn]
```

- **Dữ liệu.** CIFAR-10-LT: lấy riêng 500 ảnh/lớp làm tập xác thực, rồi lấy 18.390 ảnh huấn luyện theo phân phối đuôi dài, từ 4.500 ảnh (máy bay) xuống 450 ảnh (xe tải). Tập kiểm thử chuẩn có 10.000 ảnh. Seed 42.
- **SimCLR.** Mỗi ảnh tạo hai phiên bản biến đổi; hai phiên bản của cùng một ảnh là **cặp dương**. Một lô 64 ảnh gốc cho 128 phiên bản, nên mỗi phiên bản có **126 ứng viên âm**. Cả hai cấu hình chỉ dùng **32** ứng viên để tính NT-Xent.
- **Chọn ngẫu nhiên.** Lấy 32 trong 126 ứng viên, ngẫu nhiên đều, không lặp.
- **Chọn thích nghi.** 20% số vòng đầu chọn ngẫu nhiên (khởi động). Từ vòng sau, xếp 126 ứng viên theo độ giống (tính lại ở mỗi lô) rồi:
  1. Bỏ **13** ứng viên giống nhất (làm tròn lên từ 10%), vì có thể cùng lớp.
  2. Trong 113 ứng viên còn lại, lấy **16** ứng viên giống nhất (mẫu âm khó).
  3. Lấy ngẫu nhiên thêm **16** trong 97 ứng viên chưa chọn.
- **Đánh giá.** Đóng băng ResNet-18 và bỏ đầu chiếu. Huấn luyện lớp tuyến tính 512→10 trong 30 vòng (Adam, lr 0,01) trên ảnh train có nhãn. Chọn vòng có Macro-F1 cao nhất trên tập xác thực, rồi chấm **một lần** trên tập kiểm thử.

## 2. Các bước trong sườn và file tương ứng

| Bước (theo sườn) | File | Đầu ra chính |
|---|---|---|
| – | `check_env.py` | Phiên bản thư viện, GPU, thời gian một lô |
| 1. Chia dữ liệu | `step1_split_data.py` | `splits/cifar10_lt_r10_seed42.json` (danh sách chỉ số ảnh), `outputs/step1_split_table.md`, `outputs/step1_class_distribution.png` |
| 2. Chuẩn bị SimCLR | `step2_check_simclr.py` | Kiểm tra 2 phiên bản, cặp dương, 126 ứng viên, NT-Xent khớp công thức tính tay; `outputs/step2_views.png` |
| 3. Hai cách chọn mẫu âm | `step3_check_negatives.py` | Kiểm tra đúng 32 chỉ số khác nhau, không chọn chính nó, cặp dương hay 13 ứng viên đã bỏ |
| 4. Huấn luyện | `step4_train.py` | `runs/<cấu hình>_seed<k>/`: `train_log.csv`, `ckpt_last.pt`, `encoder.pt`, `config.json` |
| 4. Đánh giá | `step4_evaluate.py` | `metrics.json`, `linear_log.csv`, `confusion_matrix.png` |
| 5. Đối chiếu kết quả | `step5_compare.py` | `outputs/step5_results.md` / `.csv`, `step5_per_class_recall.png`, `step5_train_curves.png` |

Mã dùng chung nằm trong `src/`:

```
src/
├── data.py        # CIFAR-10-LT: chia dữ liệu, tập con, phép biến đổi ảnh SimCLR
├── model.py       # ResNet-18 cho ảnh 32x32 (conv đầu 3x3, bỏ max-pool) + đầu chiếu MLP
├── negatives.py   # chọn ngẫu nhiên / chọn thích nghi 32 mẫu âm
├── losses.py      # S = Z·Zᵀ, NT-Xent trên các mẫu âm đã chọn
├── trainer.py     # một vòng huấn luyện, thống kê tỷ lệ mẫu âm cùng lớp, trích đặc trưng
├── metrics.py     # Macro-F1, recall từng lớp, recall TB 3 lớp ít ảnh, ma trận nhầm lẫn
└── utils.py       # seed, JSON/CSV, lưu và khôi phục trạng thái ngẫu nhiên
```

## 3. Cài đặt

Cần Python ≥ 3.10. ResNet-18 nên chạy trên GPU (Colab hoặc Kaggle).

```bash
pip install -r requirements.txt
python check_env.py
```

**Chạy trên Colab/Kaggle:** mở [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb). Notebook làm lần lượt: clone mã, chia dữ liệu, kiểm tra, đo thời gian, chạy từng cặp (lưu vào Google Drive) và đối chiếu kết quả.

## 4. Chạy từng bước

```bash
# Bước 1: chia dữ liệu (tự tải CIFAR-10 về data/)
python step1_split_data.py

# Bước 2, 3: kiểm tra thành phần
python step2_check_simclr.py
python step3_check_negatives.py

# Đo thời gian 1 vòng trước khi chốt số vòng
python step4_train.py --negatives adaptive --seed 0 --epochs 1 --out runs_timing/adaptive --no-resume

# Bước 4: một cặp (seed 0) = 2 lần huấn luyện + 2 lần đánh giá
python step4_train.py --negatives random   --seed 0
python step4_evaluate.py --run runs/random_seed0
python step4_train.py --negatives adaptive --seed 0
python step4_evaluate.py --run runs/adaptive_seed0
#   (hoặc gọn hơn: bash scripts/run_pair.sh 0)

# Thêm cặp với cách khởi tạo khác nếu đủ GPU
bash scripts/run_pair.sh 1
bash scripts/run_pair.sh 2

# Bước 5: bảng so sánh + biểu đồ
python step5_compare.py
```

- **Một cặp** là hai lần chạy cùng `--seed`. Hai lần này dùng cùng danh sách ảnh, cùng trọng số ban đầu, cùng thứ tự lô và cùng phép biến đổi ảnh; **chỉ khác cách chọn mẫu âm**. Việc chọn mẫu âm dùng bộ sinh số ngẫu nhiên riêng. `config.json` ghi tổng kiểm tra trọng số ban đầu để đối chiếu, và vòng 1 của hai cấu hình phải cho cùng loss.
- **Bị ngắt giữa chừng:** chạy lại đúng lệnh cũ. Checkpoint gồm trọng số, trạng thái bộ tối ưu, scheduler, số vòng và trạng thái ngẫu nhiên, được lưu mỗi 10 vòng (`--ckpt-every`). Kết quả chạy tiếp giống hệt chạy liền mạch (đã kiểm tra trên CPU).
- `--amp` bật mixed precision trên GPU cho nhanh hơn. Nếu dùng thì dùng cho **cả hai** cấu hình.
- **Chạy thử nhanh** như bài thử trong sườn (tập con 10% = 1.839 ảnh, 5 vòng, ResNet-18 thu nhỏ, 1.000 ảnh kiểm thử):
  ```bash
  python step4_train.py --negatives random --seed 0 --epochs 5 --width 32 --train-fraction 0.1 --out runs_pilot/random_seed0
  python step4_evaluate.py --run runs_pilot/random_seed0 --test-per-class 100
  ```
- `--fake-data` dùng dữ liệu giả cùng kích thước để kiểm tra mã khi không có mạng. Kết quả trên dữ liệu giả **không có ý nghĩa khoa học**.

## 5. Thiết lập (bám theo sườn dự án)

| Thành phần | Giá trị | Tham số dòng lệnh |
|---|---|---|
| Dữ liệu huấn luyện | CIFAR-10-LT 10:1, 18.390 ảnh, seed 42 | `step1_split_data.py --ratio --seed` |
| Tập xác thực / kiểm thử | 500 ảnh/lớp / 10.000 ảnh chuẩn | `--val-per-class` |
| Biến đổi ảnh | Cắt 0,2–1,0; lật ngang 0,5; độ sáng, tương phản, bão hoà 0,4, sắc độ 0,1 (p = 0,8); ảnh xám p = 0,2 | `src/data.py` |
| Bộ mã hoá | ResNet-18, conv đầu 3×3 (bước 1, đệm 1), bỏ max-pool, 512 chiều | `--width 64` |
| Đầu chiếu | MLP 512 → 512 → 128, ReLU, chuẩn hoá L2 | |
| Lô / mẫu âm | 64 ảnh gốc (bỏ lô thiếu), 126 ứng viên, chọn 32 | `--batch-size --num-neg` |
| Hàm mất mát | NT-Xent, τ = 0,5 | `--tau` |
| Tối ưu | Adam, lr 0,001, CosineAnnealingLR | `--lr` |
| Số vòng | 100 (chốt sau khi đo thời gian) | `--epochs` |
| Chọn thích nghi | Khởi động 20%; bỏ 13, lấy 16 giống nhất, 16 ngẫu nhiên | `--warmup-frac --drop-frac --num-hard` |
| Bộ phân loại | Tuyến tính 512 → 10, 30 vòng, Adam lr 0,01, chọn theo Macro-F1 xác thực | `step4_evaluate.py --epochs --lr` |

## 6. Nhật ký và số liệu được ghi

`train_log.csv` (mỗi vòng một dòng):

| Cột | Ý nghĩa |
|---|---|
| `mode` | `random` hoặc `adaptive` (cấu hình thích nghi ghi `random` trong giai đoạn khởi động) |
| `loss`, `lr`, `time_s` | NT-Xent trung bình, tốc độ học, thời gian một vòng |
| `same_class_selected` | Tỷ lệ mẫu âm **được chọn** thực ra cùng lớp với anchor (dùng nhãn, **không** dùng trong huấn luyện) |
| `same_class_candidates` | Tỷ lệ đó trên cả 126 ứng viên (mốc so sánh) |
| `same_class_selected_many/medium/few` | Tỷ lệ trên, tách theo nhóm lớp của anchor |
| `same_class_dropped/hard/random` | Chỉ ở cấu hình thích nghi: tỷ lệ trong 13 ứng viên bị bỏ, 16 mẫu khó, 16 mẫu ngẫu nhiên |

`metrics.json` gồm: Macro-F1, accuracy, recall và F1 từng lớp, **recall trung bình của ngựa, tàu thủy, xe tải**, recall theo nhóm, ma trận nhầm lẫn, vòng phân loại được chọn. Phần `negatives_analysis` áp dụng **cả hai** cách chọn lên cùng các lô với mô hình cuối, rồi đo tỷ lệ mẫu âm cùng lớp ("dùng nhãn sau huấn luyện" như sườn đề xuất).

## 7. Đã kiểm tra những gì

Môi trường viết mã không tải được CIFAR-10, nên mã được kiểm tra trên **dữ liệu giả** (`--fake-data`), trên CPU:

- Bước 1 tạo đúng số ảnh từng lớp như bảng trong sườn (4.500 … 450, tổng 18.390; 3 lớp ít ảnh là 1.780 ảnh, chiếm 9,68%). Tập huấn luyện và tập xác thực không trùng nhau.
- Bước 2: số tham số ResNet-18 trùng với `torchvision.models.resnet18` đã chỉnh (11.168.832). NT-Xent khớp với công thức tính tay.
- Bước 3: kiểm tra trên 200 lô ngẫu nhiên. Cả hai cách chọn đều cho 32 chỉ số khác nhau. Cách thích nghi không chọn phải chính nó, cặp dương hay 13 ứng viên đã bỏ. Cách ngẫu nhiên chọn mỗi ứng viên với tần suất 32/126.
- Bước 4: chạy đủ hai cấu hình, cùng seed thì cùng trọng số ban đầu. Ngắt rồi chạy tiếp cho nhật ký giống hệt chạy liền mạch. Đánh giá và Bước 5 xuất đủ bảng và hình.

**Báo cáo** (Word, 71 trang) và mã nguồn dựng báo cáo nằm trong thư mục [`report/`](report/).

**Chưa có kết quả thật trên CIFAR-10.** Nhóm cần chạy trên GPU rồi đưa `splits/`, `outputs/` và các file nhẹ trong `runs/` lên repo (không đưa file `.pt`).

## 8. Lưu ý khi viết báo cáo

- **Chọn mô hình.** Chỉ dùng tập xác thực để chọn vòng của bộ phân loại. Tập kiểm thử chỉ dùng một lần để báo cáo.
- **Giải thích kết quả.** Cột `same_class_hard` cho biết bao nhiêu trong 16 "mẫu âm khó" thực ra cùng lớp với anchor. Với lớp nhiều ảnh, tỷ lệ này có thể cao, nghĩa là mô hình bị đẩy ra xa chính các ảnh cùng lớp. Đây là một giả thuyết cần kiểm chứng bằng số liệu khi so sánh hai cách chọn, nhất là khi cách thích nghi cho Macro-F1 thấp hơn như bài chạy thử.
- **Bộ phân loại học trên tập mất cân bằng.** Theo sườn, lớp tuyến tính được huấn luyện trên chính 18.390 ảnh train (mất cân bằng). Vì vậy recall của lớp ít ảnh phản ánh cả chất lượng đặc trưng lẫn độ lệch của bộ phân loại. Có thể ghi đây là một hạn chế.
- **Tính ngẫu nhiên trên GPU.** cuDNN không hoàn toàn tất định, nên hai lần chạy cùng seed trên GPU có thể lệch nhau chút ít. Vì vậy nên chạy nhiều cặp và báo cáo trung bình ± độ lệch chuẩn.

## 9. Tài liệu tham khảo

1. T. Chen, S. Kornblith, M. Norouzi, G. Hinton. *A Simple Framework for Contrastive Learning of Visual Representations*. ICML 2020.
2. J. Robinson, C.-Y. Chuang, S. Sra, S. Jegelka. *Contrastive Learning with Hard Negative Samples*. ICLR 2021.
3. C.-Y. Chuang, J. Robinson, L. Yen-Chen, A. Torralba, S. Jegelka. *Debiased Contrastive Learning*. NeurIPS 2020.
4. Y. Kalantidis, M. B. Sariyildiz, N. Pion, P. Weinzaepfel, D. Larlus. *Hard Negative Mixing for Contrastive Learning*. NeurIPS 2020.
5. T. Huynh, S. Kornblith, M. R. Walter, M. Maire, M. Khademi. *Boosting Contrastive Self-Supervised Learning with False Negative Cancellation*. WACV 2022.
6. Z. Jiang, T. Chen, B. Mortazavi, Z. Wang. *Self-Damaging Contrastive Learning*. ICML 2021.
7. H. Liu, J. Z. HaoChen, A. Gaidon, T. Ma. *Self-supervised Learning is More Robust to Dataset Imbalance*. ICLR 2022.
8. K. Cao, C. Wei, A. Gaidon, N. Arechiga, T. Ma. *Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss*. NeurIPS 2019.
9. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016.
10. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*. Technical Report, 2009.
