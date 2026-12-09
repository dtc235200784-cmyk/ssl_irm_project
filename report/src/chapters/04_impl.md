# CHƯƠNG 4. CÀI ĐẶT VÀ KIỂM THỬ

Chương này trình bày cách nhóm hiện thực phương pháp ở Chương 3 thành mã nguồn: môi trường, cấu trúc chương trình, các đoạn mã chính, cách kiểm thử và cách bảo đảm tái lập. Mã nguồn đặt tại nhánh `simclr-adaptive-negatives` của kho GitHub `dtc235200784-cmyk/ssl_irm_project`.

## 4.1. Môi trường và công cụ

Bảng 4.1 liệt kê môi trường phát triển và môi trường chạy thí nghiệm. Mã nguồn được viết và kiểm thử trên máy chỉ có CPU, sau đó chạy thí nghiệm chính trên GPU miễn phí của Google Colab hoặc Kaggle.

Table: Bảng 4.1. Môi trường phát triển và chạy thí nghiệm

| Thành phần | Môi trường phát triển, kiểm thử | Môi trường chạy thí nghiệm |
|:------------|:--------------------|:--------------------|
| Phần cứng | CPU Intel Xeon 2,30 GHz, 4 luồng; không có GPU | GPU NVIDIA T4 (Colab) hoặc P100/T4 (Kaggle) |
| Hệ điều hành | Linux | Linux (Colab/Kaggle) |
| Ngôn ngữ | Python 3.13 | Python 3.10 trở lên |
| Thư viện học sâu | PyTorch 2.15, torchvision 0.29 [41] | PyTorch ≥ 2.1, torchvision ≥ 0.16 |
| Thư viện khác | NumPy, Matplotlib, scikit-learn, Pillow | Như cột bên |
| Dữ liệu | Dữ liệu giả cùng định dạng CIFAR-10 (không có mạng) | CIFAR-10 tải tự động qua torchvision |
| Quản lý mã | Git, GitHub | Notebook `notebooks/colab_run.ipynb` |

Môi trường phát triển không tải được CIFAR-10. Vì vậy, nhóm viết thêm lớp `FakeCIFAR10`: dữ liệu giả có **cùng định dạng** với CIFAR-10, gồm ảnh 32 × 32 × 3 kiểu `uint8`, 10 lớp, 5.000 ảnh mỗi lớp ở tập huấn luyện và 1.000 ảnh mỗi lớp ở tập kiểm thử. Mỗi lớp có một màu nền và hoạ tiết riêng cộng nhiễu, nên các lớp phân biệt được. Mọi chương trình đều nhận tuỳ chọn `--fake-data`. Nhờ đó, toàn bộ quy trình từ Bước 1 đến Bước 5 chạy được và kiểm thử được mà không cần mạng. **Dữ liệu giả chỉ dùng để kiểm thử mã**; mọi số liệu của dữ liệu giả không được dùng làm kết quả thí nghiệm.

## 4.2. Cấu trúc mã nguồn

Mã nguồn được tổ chức theo năm bước của sườn dự án. Các chương trình `stepN_*.py` ở thư mục gốc là điểm chạy của từng bước. Các mô-đun dùng chung nằm trong thư mục `src/`.

Thư mục gốc gồm `step1_split_data.py`, `step2_check_simclr.py`, `step3_check_negatives.py`, `step4_train.py`, `step4_evaluate.py` và `step5_compare.py`, cùng kịch bản `scripts/run_pair.sh`, notebook `notebooks/colab_run.ipynb`, chương trình kiểm tra môi trường `check_env.py` và tệp hướng dẫn `README.md`. Thư mục `splits/` chứa tệp chia dữ liệu; thư mục `outputs/` chứa bảng và hình của Bước 1, 2 và 5.

Bảng 4.2 mô tả chức năng của từng mô-đun và số dòng mã. Toàn bộ mã gồm khoảng 1.600 dòng Python, có chú thích tiếng Việt.

Table: Bảng 4.2. Các mô-đun trong thư mục src và chức năng

| Mô-đun | Số dòng | Thành phần chính | Chức năng |
|:------------|----------:|:--------------------|:--------------------|
| `data.py` | 222 | `long_tail_counts`, `make_split`, `simclr_transform`, `CIFARSubset`, `FakeCIFAR10` | Tính số ảnh mỗi lớp theo (3.1), chia tập, tạo hai phiên bản ảnh |
| `model.py` | 99 | `BasicBlock`, `ResNet18`, `ProjectionHead`, `SimCLRNet` | Kiến trúc ở Bảng 3.3; đếm tham số, tổng kiểm tra trọng số |
| `negatives.py` | 80 | `positive_index`, `candidate_index`, `select_random`, `select_adaptive` | Thuật toán 3.1 và 3.2 |
| `losses.py` | 39 | `similarity_parts`, `nt_xent_selected`, `nt_xent_full` | Công thức (3.2)–(3.5) |
| `trainer.py` | 103 | `train_one_epoch`, `negative_stats`, `extract_features` | Vòng huấn luyện, chỉ số chẩn đoán (3.9) |
| `metrics.py` | 24 | `classification_metrics` | Các chỉ số ở Mục 3.8.2 |
| `utils.py` | 91 | `set_seed`, `CSVLogger`, `rng_state`, `set_rng_state` | Tái lập, nhật ký, chạy tiếp |

## 4.3. Cài đặt các thành phần chính

### 4.3.1. Tách cặp dương và ứng viên âm

Hai hàm `positive_index` và `candidate_index` hiện thực công thức (3.3). Hàm thứ hai dùng một mặt nạ boolean để loại đường chéo và cặp dương, rồi định hình lại thành ma trận $n \times (n-2)$. Cách làm này hoàn toàn vector hoá, không có vòng lặp Python.

### 4.3.2. Hai cách chọn mẫu âm

Hàm `select_adaptive` hiện thực Thuật toán 3.2. Hàm dùng một lần `torch.topk` để lấy 29 ứng viên giống nhất, tách thành 13 bị bỏ và 16 mẫu khó. Sau đó, hàm gán $+\infty$ cho các ứng viên đã dùng trong ma trận số ngẫu nhiên, nên các ứng viên này bị đẩy xuống cuối khi sắp xếp. Toàn bộ thao tác nằm trong `torch.no_grad()`.

```python
def select_adaptive(cand_sim, k=32, drop_frac=0.10, num_hard=16,
                    generator=None, return_parts=False):
    n, m = cand_sim.shape
    n_drop = num_dropped(m, drop_frac)               # ceil(0,1 * 126) = 13
    n_rand = k - num_hard                            # 16
    with torch.no_grad():
        top = torch.topk(cand_sim.detach(), n_drop + num_hard, dim=1).indices
        dropped, hard = top[:, :n_drop], top[:, n_drop:]
        taken = torch.zeros(n, m, dtype=torch.bool, device=cand_sim.device)
        taken.scatter_(1, top, True)
        scores = torch.rand(n, m, generator=generator, device=cand_sim.device)
        scores = scores.masked_fill(taken, float("inf"))   # loại 29 ứng viên đã dùng
        rand = scores.argsort(dim=1)[:, :n_rand]           # 16 ngẫu nhiên trong 97
        selected = torch.cat([hard, rand], dim=1)
    if return_parts:
        return selected, {"dropped": dropped, "hard": hard, "random": rand}
    return selected
```

Hàm `num_dropped` tính số ứng viên bị bỏ bằng `ceil(round(drop_frac * m, 6))`. Phép làm tròn đến 6 chữ số trước khi lấy trần tránh lỗi số thực. Ví dụ, nếu $0{,}1 \times 130$ được biểu diễn thành `13.000000000000002`, hàm trần sẽ cho 14 thay vì 13.

### 4.3.3. Hàm mất mát

Hàm `nt_xent_selected` hiện thực (3.4)–(3.5) bằng entropy chéo. Cột 0 của ma trận logit là cặp dương; 32 cột sau là mẫu âm đã chọn.

```python
def nt_xent_selected(pos_sim, cand_sim, selected, tau=0.5):
    neg_sim = cand_sim.gather(1, selected)                       # (n, K)
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1) / tau
    target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target)                       # cột 0 là cặp dương
```

### 4.3.4. Một bước huấn luyện

Hình 4.1 mô tả luồng dữ liệu trong một bước huấn luyện. Nhãn $y$ đi cùng lô ảnh nhưng **chỉ** được dùng để thống kê tỷ lệ mẫu âm cùng lớp; nhãn không tham gia hàm mất mát hay bước chọn mẫu âm.

![Hình 4.1. Luồng dữ liệu trong một bước huấn luyện](figures/fig_4_1_train_step.png){width=16cm}

Đoạn mã chính của một bước huấn luyện như sau. Biến `mode` nhận giá trị `random` trong 20 vòng khởi động và `adaptive` từ vòng 21 với cấu hình thích nghi. Với cấu hình ngẫu nhiên, `mode` luôn là `random`.

```python
for v1, v2, y, _ in loader:
    labels = torch.cat([y, y]).to(device)        # chỉ để thống kê
    with torch.autocast(device_type=device.type, enabled=use_amp):
        _, z = model(torch.cat([v1, v2], dim=0).to(device))
    z1, z2 = z.float().chunk(2, dim=0)           # độ giống, mất mát tính bằng float32
    pos_sim, cand_sim, cand_idx = similarity_parts(z1, z2)
    selected, parts = choose_negatives(mode, cand_sim, args.num_neg,
                                       args.drop_frac, args.num_hard, neg_gen)
    loss = nt_xent_selected(pos_sim, cand_sim, selected, args.tau)
    optimizer.zero_grad(set_to_none=True)
    loss.backward(); optimizer.step()
    negative_stats(meter, labels, cand_idx, selected, parts)
```

### 4.3.5. Đánh giá tuyến tính

Chương trình `step4_evaluate.py` đọc cấu hình của lần chạy, nên dùng đúng tệp chia dữ liệu mà lần huấn luyện đã dùng. Chương trình nạp bộ mã hoá, trích đặc trưng một lần cho ba tập, huấn luyện lớp tuyến tính 30 vòng và giữ trọng số có Macro-F1 xác thực cao nhất. Sau đó, chương trình chấm trên tập kiểm thử, vẽ ma trận nhầm lẫn và ghi `metrics.json`. Cuối cùng, chương trình áp dụng **cả hai** quy tắc chọn trên mô hình cuối với 100 lô để tính các tỷ lệ chẩn đoán (Mục 3.8.3).

## 4.4. Kiểm thử mã nguồn

Mỗi bước có chương trình kiểm thử riêng, dùng câu lệnh `assert` để dừng ngay khi có sai sót. Bảng 4.3 tổng hợp các kiểm thử và kết quả. Các kiểm thử về dữ liệu chạy trên dữ liệu giả có cùng số ảnh mỗi lớp với CIFAR-10. Các kiểm thử còn lại không phụ thuộc dữ liệu.

Table: Bảng 4.3. Các kiểm thử tự động và kết quả

| Bước | Nội dung kiểm thử | Kết quả |
|:-----:|:------------------------------|:--------------------|
| 1 | Số ảnh từng lớp đúng theo (3.1); tổng 18.390 | Đạt; khớp Bảng 3.1 |
| 1 | Tập huấn luyện và tập xác thực không có ảnh chung; không có chỉ số trùng | Đạt |
| 1 | Tập xác thực có đúng 500 ảnh mỗi lớp | Đạt |
| 2 | Hai phiên bản của một lô có kích thước (64, 3, 32, 32) và khác nhau | Đạt |
| 2 | Số tham số bộ mã hoá bằng số tham số của `torchvision.resnet18` đã chỉnh tương ứng | Đạt: 11.168.832 = 11.168.832 |
| 2 | $h$ có kích thước (128, 512), $z$ có kích thước (128, 128), $\lVert z \rVert_2 = 1$ | Đạt |
| 2 | Cặp dương: $p(p(i)) = i$ và hai phiên bản đến từ cùng ảnh gốc; mỗi phiên bản có 126 ứng viên | Đạt |
| 2 | Mất mát của một hàng tính tay khớp với chương trình | Đạt: 3,5283 = 3,5283 |
| 2 | Mất mát ban đầu gần $\log 33$ | 3,4788 so với 3,4965 |
| 3 | Mỗi phiên bản có đúng 32 chỉ số khác nhau; không chứa chính nó, cặp dương (200 lô thử) | Đạt cả hai cách |
| 3 | Thích nghi: 13 bị bỏ có thứ hạng 1–13; 16 khó có thứ hạng 14–29; 16 ngẫu nhiên có thứ hạng từ 30 | Đạt |
| 3 | Thích nghi: không chọn ứng viên đã bị bỏ, kể cả ở lượt ngẫu nhiên | Đạt |
| 3 | Ngẫu nhiên: tần suất chọn mỗi ứng viên bằng $32/126 = 0{,}2540$ | 0,2540 (nhỏ nhất 0,2482; lớn nhất 0,2596) |
| 4 | Chạy liền mạch và chạy bị ngắt rồi chạy tiếp cho kết quả giống hệt | Đạt (Mục 4.5) |
| 4–5 | Toàn bộ quy trình chạy hết trên dữ liệu giả, tạo đủ tệp đầu ra | Đạt |

Chương trình Bước 2 còn lưu hình minh hoạ hai phiên bản biến đổi của mười ảnh, mỗi ảnh thuộc một lớp (Hình 4.2). Hình này giúp kiểm tra bằng mắt rằng phép tăng cường hoạt động đúng như Bảng 3.2.

::: {custom-style="Placeholder"}
[Chèn hình outputs/step2_views.png sau khi chạy step2_check_simclr.py trên CIFAR-10 thật]
:::

::: {custom-style="ImageCaption"}
Hình 4.2. Hai phiên bản biến đổi của mười ảnh CIFAR-10, mỗi ảnh thuộc một lớp
:::

## 4.5. Tái lập và chạy tiếp từ checkpoint

Phiên GPU miễn phí có thể bị ngắt bất cứ lúc nào. Một lượt huấn luyện 100 vòng cần vài giờ, nên chương trình phải chạy tiếp được mà **không làm thay đổi kết quả**. Nhóm thực hiện ba biện pháp:

1. **Lưu đủ trạng thái.** Mỗi 10 vòng, chương trình lưu trọng số mô hình, trạng thái bộ tối ưu Adam, lịch tốc độ học, bộ co giãn độ chính xác hỗn hợp, số vòng đã xong và **trạng thái của mọi bộ sinh số ngẫu nhiên**. Danh sách gồm Python, NumPy, PyTorch CPU, PyTorch GPU, bộ sinh số của DataLoader và bộ sinh số chọn mẫu âm.
2. **Ghi tệp an toàn.** Checkpoint được ghi ra tệp tạm rồi mới đổi tên thành `ckpt_last.pt`. Nếu phiên bị ngắt giữa lúc ghi, checkpoint cũ vẫn còn nguyên.
3. **Kiểm tra khớp tham số.** Khi chạy tiếp, chương trình so các tham số quan trọng (cách chọn, seed, số vòng, kích thước lô) với checkpoint, và dừng nếu khác. Nhật ký CSV được cắt về đúng vòng của checkpoint để không có dòng trùng.

Để kiểm chứng, nhóm chạy cùng một cấu hình hai lần trên dữ liệu giả với mô hình thu nhỏ, 6 vòng và checkpoint mỗi 2 vòng. Lần A chạy liền mạch. Lần B bị dừng cưỡng bức trong vòng 3, rồi chạy lại đúng lệnh cũ, nên tiếp tục từ checkpoint vòng 2. Kết quả: nhật ký 6 vòng của hai lần **trùng khớp hoàn toàn** ở mọi cột trừ thời gian chạy, và tổng trị tuyệt đối trọng số cuối của hai lần đều bằng 33.701,5744960733.

Trong quá trình kiểm thử, nhóm phát hiện và sửa một lỗi: khi chạy tiếp trên GPU, trạng thái bộ sinh số CPU bị nạp lên GPU và gây lỗi. Lỗi được sửa bằng cách luôn nạp checkpoint lên CPU (`map_location="cpu"`) rồi mới chuyển trọng số sang thiết bị.

## 4.6. Chi phí tính toán

Nhóm đo thời gian huấn luyện ResNet-18 đầy đủ trên CPU của môi trường phát triển, mỗi cấu hình 20 lô. Cấu hình ngẫu nhiên mất 24,2 giây và cấu hình thích nghi mất 21,6 giây, tức khoảng 1,1–1,2 giây mỗi lô. Chênh lệch nằm trong dao động đo, xác nhận nhận định ở Mục 3.6.4 rằng cách chọn thích nghi không làm tăng chi phí. Với 287 lô mỗi vòng, một vòng mất khoảng 5,9 phút trên CPU, và 100 vòng mất gần 10 giờ. Thời gian này quá lâu để chạy 6 lượt, nên thí nghiệm chính phải chạy trên GPU.

Notebook có sẵn một ô đo thời gian một vòng trên GPU để nhóm chốt số vòng huấn luyện. Bảng 4.4 để trống các ô cần điền sau khi đo.

Table: Bảng 4.4. Thời gian huấn luyện trên GPU (điền sau khi đo)

| Hạng mục | Giá trị |
|:------------------------------|:--------------------|
| Loại GPU | [Điền: T4 / P100]{custom-style="Fill"} |
| Thời gian một vòng (287 lô, có `--amp`) | [Điền]{custom-style="Fill"} |
| Thời gian 100 vòng một cấu hình | [Điền]{custom-style="Fill"} |
| Thời gian đánh giá tuyến tính một mô hình | [Điền]{custom-style="Fill"} |
| Tổng thời gian cho số cặp đã chạy | [Điền]{custom-style="Fill"} |

## 4.7. Hướng dẫn chạy

Toàn bộ thí nghiệm có thể chạy bằng notebook `notebooks/colab_run.ipynb`. Các lệnh tương ứng khi chạy trực tiếp như sau:

```bash
git clone -b simclr-adaptive-negatives \
    https://github.com/dtc235200784-cmyk/ssl_irm_project.git nhom05
cd nhom05 && pip install -r requirements.txt
python check_env.py                       # kiểm tra thư viện, GPU
python step1_split_data.py                # Bước 1: tải CIFAR-10, chia LT
python step2_check_simclr.py              # Bước 2: kiểm tra SimCLR
python step3_check_negatives.py           # Bước 3: kiểm tra hai cách chọn
bash scripts/run_pair.sh 0 runs --amp     # Bước 4: cặp seed 0
bash scripts/run_pair.sh 1 runs --amp     #         cặp seed 1 (nếu đủ GPU)
bash scripts/run_pair.sh 2 runs --amp     #         cặp seed 2 (nếu đủ GPU)
python step5_compare.py --runs-dir runs   # Bước 5: bảng, biểu đồ so sánh
```

Kịch bản `run_pair.sh` lần lượt huấn luyện và đánh giá cấu hình ngẫu nhiên rồi cấu hình thích nghi với cùng seed. Nếu phiên bị ngắt, chỉ cần chạy lại đúng lệnh. Lượt đã xong sẽ tự chạy tiếp từ checkpoint cuối, hoặc chỉ đánh giá lại nếu đã huấn luyện xong. Trên Colab, nên đặt thư mục `runs` trong Google Drive để không mất checkpoint khi phiên kết thúc.

## 4.8. Nhật ký và tệp đầu ra

Mỗi lượt chạy tạo thư mục `runs/<cách chọn>_seed<k>/` gồm: `config.json` (toàn bộ tham số, số lô mỗi vòng, số vòng khởi động, tổng kiểm tra trọng số ban đầu); `train_log.csv` (nhật ký từng vòng, Bảng 4.5); `linear_log.csv` (mất mát, accuracy, Macro-F1 và recall lớp ít ảnh trên tập xác thực theo từng vòng của bộ phân loại); `metrics.json` (chỉ số trên tập kiểm thử, vòng tốt nhất, phân tích mẫu âm của mô hình cuối); `confusion_matrix.png`; và hai tệp trọng số nặng `ckpt_last.pt`, `encoder.pt`. Khi nộp kết quả, nhóm nộp mọi tệp trừ hai tệp trọng số.

Table: Bảng 4.5. Các cột của nhật ký huấn luyện train_log.csv

| Cột | Ý nghĩa |
|:--------------------|:------------------------------|
| `epoch`, `mode` | Số vòng; cách chọn dùng trong vòng (`random` hoặc `adaptive`) |
| `loss`, `lr` | Mất mát trung bình của vòng; tốc độ học |
| `same_class_candidates` | Tỷ lệ cùng lớp trong 126 ứng viên (mức nền) |
| `same_class_selected` | Tỷ lệ cùng lớp trong 32 mẫu âm được chọn, công thức (3.9) |
| `same_class_selected_many` / `_medium` / `_few` | Như trên, tách theo nhóm lớp của anchor |
| `same_class_dropped` / `_hard` / `_random` | Tỷ lệ cùng lớp trong 13 bị bỏ, 16 khó, 16 ngẫu nhiên (chỉ khi `mode = adaptive`) |
| `steps`, `time_s` | Số lô đã chạy; thời gian của vòng (giây) |

Chương trình Bước 5 đọc tất cả các thư mục trên và tạo ra:

- `outputs/step5_results.md` và `.csv`: bảng kết quả từng lượt, trung bình ± độ lệch chuẩn, chênh lệch theo cặp, recall từng lớp và tỷ lệ mẫu âm cùng lớp;
- `outputs/step5_per_class_recall.png`: biểu đồ recall từng lớp của hai cấu hình;
- `outputs/step5_train_curves.png`: đường mất mát và tỷ lệ mẫu âm cùng lớp theo vòng, có vạch đánh dấu cuối giai đoạn khởi động.

## 4.9. Tiểu kết chương 4

Chương 4 đã trình bày cách cài đặt phương pháp thành mã nguồn khoảng 1.600 dòng Python, chia theo năm bước của sườn dự án. Các thành phần quan trọng, gồm tách cặp dương và ứng viên, hai cách chọn mẫu âm và hàm mất mát, đều được vector hoá và có kiểm thử tự động. Mã nguồn bảo đảm tái lập: chạy bị ngắt rồi chạy tiếp cho kết quả giống hệt chạy liền mạch. Cách chọn thích nghi không làm tăng thời gian huấn luyện. Chương 5 trình bày các kết quả thực nghiệm và phân tích.
