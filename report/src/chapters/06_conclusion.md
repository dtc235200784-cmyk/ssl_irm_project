# CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 6.1. Kết luận

Đề tài nghiên cứu một câu hỏi cụ thể: **khi cùng dùng 32 mẫu âm, cách chọn thích nghi có làm tăng Macro-F1 và recall của ba lớp ít ảnh so với chọn ngẫu nhiên hay không**, trong học tương phản SimCLR trên dữ liệu mất cân bằng CIFAR-10-LT. Nhóm đã hoàn thành các nội dung sau.

**Về lý thuyết và thiết kế thí nghiệm.** Nhóm đã tổng hợp cơ sở lý thuyết về dữ liệu mất cân bằng, học tương phản và vai trò của mẫu âm, từ đó xác định khoảng trống: các phương pháp chọn mẫu âm hiện có chủ yếu được thiết kế cho dữ liệu cân bằng. Nhóm đã xây dựng tập CIFAR-10-LT cố định (18.390 ảnh, tỷ lệ 10:1) và thiết kế so sánh theo cặp, trong đó hai cấu hình chỉ khác nhau ở quy tắc chọn mẫu âm từ vòng 21.

**Về phân tích.** Phép tính kỳ vọng cho thấy quy tắc "bỏ 13 ứng viên giống nhất" thực chất được hiệu chỉnh cho dữ liệu cân bằng, nơi mỗi anchor có khoảng 12,6 ứng viên cùng lớp. Trên CIFAR-10-LT, số này dao động từ 3,1 với xe tải đến 30,8 với máy bay. Mô phỏng dùng chính mã nguồn cho các kết quả định lượng sau:

- Cách chọn thích nghi **luôn** làm tăng tỷ lệ mẫu âm giả của anchor thuộc lớp nhiều ảnh, tới 34,2% so với 20,1% khi biểu diễn tốt.
- Cách chọn này chỉ giảm mẫu âm giả cho lớp ít ảnh khi biểu diễn đã tốt, với độ chính xác láng giềng gần nhất từ khoảng 80% trở lên.
- Tính chung trên mọi anchor, cách chọn thích nghi luôn có nhiều mẫu âm giả hơn chọn ngẫu nhiên.

Kết quả chạy thử, với Macro-F1 thấp hơn 1,76 điểm phần trăm ở cả ba cặp, nhất quán với phân tích này. Tuy vậy, thiết lập chạy thử quá nhỏ để kết luận.

**Về cài đặt.** Mã nguồn khoảng 1.600 dòng Python, chia theo năm bước, có kiểm thử tự động, chạy tiếp được từ checkpoint với kết quả giống hệt, và ghi đầy đủ chỉ số chẩn đoán về mẫu âm giả. Mã nguồn và notebook cho Colab/Kaggle đã được đưa lên GitHub.

**Về câu hỏi nghiên cứu.** Câu trả lời cuối cùng cho H1 và H2 phụ thuộc vào kết quả thí nghiệm chính:

::: {custom-style="Placeholder"}
[Điền sau khi có Bảng 5.5: kết luận về H1 (Macro-F1) và H2 (recall 3 lớp ít ảnh) theo quy tắc Bảng 3.8; kết luận về H3 dựa trên Bảng 5.7 và 5.8.]
:::

Dù kết quả nghiêng về phía nào, phân tích của đề tài đã chỉ ra một điểm có giá trị độc lập: **một quy tắc chọn mẫu âm với số lượng cố định không trung tính với phân phối lớp**. Quy tắc như vậy phân phối lại chất lượng biểu diễn giữa các lớp nhiều ảnh và ít ảnh. Vì vậy, khi áp dụng các kỹ thuật chọn mẫu âm khó hoặc loại mẫu âm giả cho dữ liệu mất cân bằng, cần đánh giá theo từng nhóm lớp chứ không chỉ theo chỉ số tổng hợp.

## 6.2. Đóng góp của nhóm

Table: Bảng 6.1. Tổng hợp kết quả đạt được so với mục tiêu

| Mục tiêu (Mục 1.4.1) | Kết quả | Mức độ |
|:------------------------------|:------------------------------|:----------:|
| 1. Tìm hiểu cơ sở lý thuyết | Chương 2; 55 tài liệu tham khảo | Hoàn thành |
| 2. Xây dựng CIFAR-10-LT tái lập được | Bước 1, tệp chia dữ liệu seed 42, có kiểm thử | Hoàn thành |
| 3. Cài đặt SimCLR và hai cách chọn | Bước 2–4, có kiểm thử 200 lô | Hoàn thành |
| 4. Thiết kế so sánh công bằng theo cặp | Bộ sinh số tách riêng; kiểm thử chạy tiếp | Hoàn thành |
| 5. Đánh giá bằng Macro-F1, recall, ma trận nhầm lẫn, tỷ lệ mẫu âm cùng lớp | Mã đánh giá và đối chiếu hoàn chỉnh; chờ số liệu GPU | [Điền]{custom-style="Fill"} |
| 6. Phân tích, thảo luận, khuyến nghị | Phân tích kỳ vọng, mô phỏng, kịch bản diễn giải | Hoàn thành phần phân tích; [điền phần kết luận]{custom-style="Fill"} |

## 6.3. Hướng phát triển

Từ các phân tích và hạn chế đã nêu, nhóm đề xuất các hướng phát triển sau.

1. **Số ứng viên bị bỏ thích nghi theo từng anchor.** Thay vì bỏ cố định 13 ứng viên, có thể ước lượng số ứng viên cùng lớp của từng anchor mà không cần nhãn. Có thể dùng mật độ cục bộ, tức số ứng viên có độ giống vượt một ngưỡng, hoặc phân cụm biểu diễn định kỳ như IFND [13]. Anchor ở vùng dày đặc sẽ bỏ nhiều ứng viên hơn.
2. **Giảm trọng số thay vì bỏ hẳn.** Gán cho mỗi ứng viên một trọng số giảm dần theo xác suất cùng lớp ước lượng được, theo tinh thần DCL [8] và HCL [5], nhưng với tham số $\tau^+$ riêng cho từng anchor.
3. **Kết hợp với cân bằng lại bộ phân loại.** Huấn luyện lại bộ phân loại tuyến tính với lấy mẫu cân bằng hoặc điều chỉnh logit [21], [24]. Cách này tách bạch tác động của biểu diễn và tác động của bộ phân loại.
4. **Mở rộng thí nghiệm.** Thử các tỷ lệ mất cân bằng 50:1 và 100:1, các bộ dữ liệu khác như CIFAR-100-LT, và lô lớn hơn. Chạy thêm seed để có thể kiểm định thống kê, ví dụ 10 cặp cho phép kiểm định dấu đạt mức 0,05.
5. **Khảo sát siêu tham số của cách chọn thích nghi.** Thử tỷ lệ bỏ từ 0% đến 30%, tỷ lệ mẫu khó/ngẫu nhiên và độ dài giai đoạn khởi động. Đặc biệt, cấu hình "chỉ bỏ, không chọn khó" và "chỉ chọn khó, không bỏ" giúp tách riêng tác động của từng thành phần.
6. **Kết hợp với lịch nhiệt độ.** Kukleva và cộng sự [19] cho thấy lịch nhiệt độ giúp lớp đuôi hình thành cụm. Có thể kết hợp lịch nhiệt độ với cách chọn mẫu âm, vì nhiệt độ quyết định mức tập trung gradient vào mẫu khó (Mục 2.4.5).

# TÀI LIỆU THAM KHẢO

::: {custom-style="Bibliography"}
[1] T. Chen, S. Kornblith, M. Norouzi, G. Hinton, "A Simple Framework for Contrastive Learning of Visual Representations," in *Proc. International Conference on Machine Learning (ICML)*, 2020, pp. 1597–1607.

[2] K. He, H. Fan, Y. Wu, S. Xie, R. Girshick, "Momentum Contrast for Unsupervised Visual Representation Learning," in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2020, pp. 9729–9738.

[3] S. Arora, H. Khandeparkar, M. Khodak, O. Plevrakis, N. Saunshi, "A Theoretical Analysis of Contrastive Unsupervised Representation Learning," in *Proc. ICML*, 2019, pp. 5628–5637.

[4] H. He, E. A. Garcia, "Learning from Imbalanced Data," *IEEE Transactions on Knowledge and Data Engineering*, vol. 21, no. 9, pp. 1263–1284, 2009.

[5] J. Robinson, C.-Y. Chuang, S. Sra, S. Jegelka, "Contrastive Learning with Hard Negative Samples," in *Proc. International Conference on Learning Representations (ICLR)*, 2021.

[6] Y. Kalantidis, M. B. Sariyildiz, N. Pion, P. Weinzaepfel, D. Larlus, "Hard Negative Mixing for Contrastive Learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.

[7] T. Huynh, S. Kornblith, M. R. Walter, M. Maire, M. Khademi, "Boosting Contrastive Self-Supervised Learning with False Negative Cancellation," in *Proc. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2022, pp. 2785–2795.

[8] C.-Y. Chuang, J. Robinson, L. Yen-Chen, A. Torralba, S. Jegelka, "Debiased Contrastive Learning," in *Advances in NeurIPS*, 2020.

[9] A. van den Oord, Y. Li, O. Vinyals, "Representation Learning with Contrastive Predictive Coding," *arXiv preprint arXiv:1807.03748*, 2018.

[10] T. Wang, P. Isola, "Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere," in *Proc. ICML*, 2020, pp. 9929–9939.

[11] F. Wang, H. Liu, "Understanding the Behaviour of Contrastive Loss," in *Proc. CVPR*, 2021, pp. 2495–2504.

[12] M. Wu, M. Mosse, C. Zhuang, D. Yamins, N. Goodman, "Conditional Negative Sampling for Contrastive Learning of Visual Representations," in *Proc. ICLR*, 2021.

[13] T.-S. Chen, W.-C. Hung, H.-Y. Tseng, S.-Y. Chien, M.-H. Yang, "Incremental False Negative Detection for Contrastive Learning," in *Proc. ICLR*, 2022.

[14] J. T. Ash, S. Goel, A. Krishnamurthy, D. Misra, "Investigating the Role of Negatives in Contrastive Representation Learning," in *Proc. International Conference on Artificial Intelligence and Statistics (AISTATS)*, 2022.

[15] Y. Yang, Z. Xu, "Rethinking the Value of Labels for Improving Class-Imbalanced Learning," in *Advances in NeurIPS*, 2020.

[16] H. Liu, J. Z. HaoChen, A. Gaidon, T. Ma, "Self-supervised Learning is More Robust to Dataset Imbalance," in *Proc. ICLR*, 2022.

[17] Z. Jiang, T. Chen, B. Mortazavi, Z. Wang, "Self-Damaging Contrastive Learning," in *Proc. ICML*, 2021, pp. 4927–4939.

[18] Z. Zhou, J. Yao, Y.-F. Wang, B. Han, Y. Zhang, "Contrastive Learning with Boosted Memorization," in *Proc. ICML*, 2022, pp. 27367–27377.

[19] A. Kukleva, M. Böhle, B. Schiele, H. Kuehne, C. Rupprecht, "Temperature Schedules for Self-Supervised Contrastive Methods on Long-Tail Data," in *Proc. ICLR*, 2023.

[20] B. Kang, Y. Li, S. Xie, Z. Yuan, J. Feng, "Exploring Balanced Feature Spaces for Representation Learning," in *Proc. ICLR*, 2021.

[21] B. Kang, S. Xie, M. Rohrbach, Z. Yan, A. Gordo, J. Feng, Y. Kalantidis, "Decoupling Representation and Classifier for Long-Tailed Recognition," in *Proc. ICLR*, 2020.

[22] Y. Cui, M. Jia, T.-Y. Lin, Y. Song, S. Belongie, "Class-Balanced Loss Based on Effective Number of Samples," in *Proc. CVPR*, 2019, pp. 9268–9277.

[23] K. Cao, C. Wei, A. Gaidon, N. Arechiga, T. Ma, "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss," in *Advances in NeurIPS*, 2019.

[24] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, S. Kumar, "Long-tail Learning via Logit Adjustment," in *Proc. ICLR*, 2021.

[25] T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, "Focal Loss for Dense Object Detection," in *Proc. IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 2980–2988.

[26] N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002.

[27] M. Buda, A. Maki, M. A. Mazurowski, "A Systematic Study of the Class Imbalance Problem in Convolutional Neural Networks," *Neural Networks*, vol. 106, pp. 249–259, 2018.

[28] P. Khosla, P. Teterwak, C. Wang, A. Sarna, Y. Tian, P. Isola, A. Maschinot, C. Liu, D. Krishnan, "Supervised Contrastive Learning," in *Advances in NeurIPS*, 2020.

[29] J.-B. Grill *et al.*, "Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning," in *Advances in NeurIPS*, 2020.

[30] X. Chen, K. He, "Exploring Simple Siamese Representation Learning," in *Proc. CVPR*, 2021, pp. 15750–15758.

[31] J. Zbontar, L. Jing, I. Misra, Y. LeCun, S. Deny, "Barlow Twins: Self-Supervised Learning via Redundancy Reduction," in *Proc. ICML*, 2021, pp. 12310–12320.

[32] M. Caron, I. Misra, J. Mairal, P. Goyal, P. Bojanowski, A. Joulin, "Unsupervised Learning of Visual Features by Contrasting Cluster Assignments," in *Advances in NeurIPS*, 2020.

[33] K. He, X. Chen, S. Xie, Y. Li, P. Dollár, R. Girshick, "Masked Autoencoders Are Scalable Vision Learners," in *Proc. CVPR*, 2022, pp. 16000–16009.

[34] S. Gidaris, P. Singh, N. Komodakis, "Unsupervised Representation Learning by Predicting Image Rotations," in *Proc. ICLR*, 2018.

[35] M. Noroozi, P. Favaro, "Unsupervised Learning of Visual Representations by Solving Jigsaw Puzzles," in *Proc. European Conference on Computer Vision (ECCV)*, 2016, pp. 69–84.

[36] R. Zhang, P. Isola, A. A. Efros, "Colorful Image Colorization," in *Proc. ECCV*, 2016, pp. 649–666.

[37] K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. CVPR*, 2016, pp. 770–778.

[38] S. Ioffe, C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift," in *Proc. ICML*, 2015, pp. 448–456.

[39] D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," in *Proc. ICLR*, 2015.

[40] I. Loshchilov, F. Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts," in *Proc. ICLR*, 2017.

[41] A. Paszke *et al.*, "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in *Advances in NeurIPS*, 2019.

[42] P. Micikevicius *et al.*, "Mixed Precision Training," in *Proc. ICLR*, 2018.

[43] M. Gutmann, A. Hyvärinen, "Noise-Contrastive Estimation: A New Estimation Principle for Unnormalized Statistical Models," in *Proc. AISTATS*, 2010, pp. 297–304.

[44] R. Hadsell, S. Chopra, Y. LeCun, "Dimensionality Reduction by Learning an Invariant Mapping," in *Proc. CVPR*, 2006, pp. 1735–1742.

[45] Z. Wu, Y. Xiong, S. X. Yu, D. Lin, "Unsupervised Feature Learning via Non-Parametric Instance Discrimination," in *Proc. CVPR*, 2018, pp. 3733–3742.

[46] J. Zhu, Z. Wang, J. Chen, Y.-P. P. Chen, Y.-G. Jiang, "Balanced Contrastive Learning for Long-Tailed Visual Recognition," in *Proc. CVPR*, 2022, pp. 6908–6917.

[47] J. Cui, Z. Zhong, S. Liu, B. Yu, J. Jia, "Parametric Contrastive Learning," in *Proc. ICCV*, 2021, pp. 715–724.

[48] Z. Liu, Z. Miao, X. Zhan, J. Wang, B. Gong, S. X. Yu, "Large-Scale Long-Tailed Recognition in an Open World," in *Proc. CVPR*, 2019, pp. 2537–2546.

[49] G. Van Horn *et al.*, "The iNaturalist Species Classification and Detection Dataset," in *Proc. CVPR*, 2018, pp. 8769–8778.

[50] A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," Technical Report, University of Toronto, 2009.

[51] J. Demšar, "Statistical Comparisons of Classifiers over Multiple Data Sets," *Journal of Machine Learning Research*, vol. 7, pp. 1–30, 2006.

[52] T. G. Dietterich, "Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms," *Neural Computation*, vol. 10, no. 7, pp. 1895–1923, 1998.

[53] X. Bouthillier *et al.*, "Accounting for Variance in Machine Learning Benchmarks," in *Proc. Machine Learning and Systems (MLSys)*, 2021.

[54] M. Sokolova, G. Lapalme, "A Systematic Analysis of Performance Measures for Classification Tasks," *Information Processing & Management*, vol. 45, no. 4, pp. 427–437, 2009.

[55] A. Kolesnikov, X. Zhai, L. Beyer, "Revisiting Self-Supervised Visual Representation Learning," in *Proc. CVPR*, 2019, pp. 1920–1929.
:::

# PHỤ LỤC

## Phụ lục A. Phân công và tiến độ

Ba thành viên cùng làm mã nguồn, kiểm tra số liệu và viết báo cáo. Bảng A.1 mô tả vai trò chính của từng thành viên theo sườn dự án.

Table: Bảng A.1. Vai trò của ba thành viên

| Vai trò | Họ và tên | Việc chính và cách phối hợp | Đầu ra |
|:------:|:------------|:------------------------------|:--------------------|
| TV1 | [Điền]{custom-style="Fill"} | Phụ trách chính phần mã. Tạo danh sách chia dữ liệu, dựng SimCLR và cùng nhóm chạy hai cấu hình. Viết cách chạy và phần phương pháp. | Mã nguồn chung, danh sách ảnh, trọng số và nhật ký |
| TV2 | [Điền]{custom-style="Fill"} | Hỗ trợ cả mã và báo cáo. Cùng TV1 kiểm tra cách chọn 32 mẫu. Cùng TV3 đối chiếu số liệu, làm bảng và rà soát báo cáo. | Phần chọn mẫu, biểu đồ và bảng so sánh |
| TV3 | [Điền]{custom-style="Fill"} | Phụ trách chính báo cáo Word. Tổng hợp cách làm và kết quả. Tham gia viết mã đánh giá, chạy thử và kiểm tra số liệu. | Báo cáo Word/PDF, mã đánh giá, slide nếu cần |

Table: Bảng A.2. Lộ trình ba tuần

| Mốc | Việc cần xong | Kiểm tra đầu ra | Trạng thái |
|:------:|:------------------------------|:--------------------|:----------:|
| Tuần 1 | Chia ảnh, hoàn thiện mã chung và đo tốc độ GPU để chốt số vòng | Có danh sách ảnh và mã chạy thử một lô | [Điền]{custom-style="Fill"} |
| Tuần 2 | Chạy một cặp với cùng thiết lập; nếu đủ thời gian, lặp thêm 1 hoặc 2 cặp | Có trọng số và nhật ký cho cả hai cách | [Điền]{custom-style="Fill"} |
| Tuần 3 | Chấm trên tập kiểm thử, đối chiếu kết quả và hoàn thiện báo cáo | Có bảng chỉ số, ma trận nhầm lẫn và mã nguồn chạy lại được | [Điền]{custom-style="Fill"} |

Nếu phiên GPU bị ngắt, nhóm chạy tiếp từ checkpoint đã lưu. Chương trình lưu trọng số, trạng thái bộ tối ưu, số vòng và trạng thái ngẫu nhiên sau mỗi 10 vòng (Mục 4.5).
