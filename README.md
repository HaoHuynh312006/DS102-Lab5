# Lab 5 — K-Means Clustering
Họ và tên: Huỳnh Gia Hào
Mã số sinh viên (MSSV): 24520457
Lớp/Chuyên ngành: Khoa học Dữ liệu (Data Science) — Trường Đại học Công nghệ Thông tin (UIT)

## Cấu trúc thư mục

```
.
├── assignment.ipynb   # Notebook chính, chứa code và nhận xét
├── kmeans.py          # Class KMeans
├── utils.py           # Hàm plot
└── cow.jpg            # Ảnh dùng cho bài GMM (nếu có)
```

## Yêu cầu

```
numpy
scipy
matplotlib
```

## Cách chạy

Đặt tất cả file trong cùng một thư mục, sau đó chạy `assignment.ipynb` từ đầu đến cuối.

## Nội dung

**Assignment 1** — Dataset 600 điểm, 3 cụm bằng nhau (200 mỗi cụm), $\Sigma = I$. Phân tích ảnh hưởng của khởi tạo centroids ngẫu nhiên qua 30 lần chạy.

**Assignment 2** — Dataset 2400 điểm, 3 cụm kích thước lệch (1200 / 200 / 1000), $\Sigma = I$. Phân tích ảnh hưởng của kích thước cụm không đồng đều.

**Assignment 3** — Dataset 600 điểm, cụm thứ 3 dùng $\Sigma_2 = \text{diag}(10, 1)$. Phân tích ảnh hưởng của phân phối có covariance phi cầu lên K-Means.
