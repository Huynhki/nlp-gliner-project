# Chạy lại thực nghiệm GLiNER (zero-shot NER)

Đồ án nhóm, môn **Xử lý ngôn ngữ tự nhiên** – Trường ĐH Công nghệ Thông tin, ĐHQG TP.HCM (link Github: https://github.com/Huynhki/nlp-gliner-project)

Repo này hướng dẫn và lưu kết quả của phần **chạy lại thực nghiệm bài báo gốc**:

> Zaratiana et al. *GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer.* NAACL 2024. [arXiv:2311.08526](https://arxiv.org/abs/2311.08526) · [Code gốc](https://github.com/urchade/GLiNER)

**Phạm vi:** cấu hình **GLiNER-S** (nhỏ nhất, phù hợp phần cứng sinh viên), đánh giá zero-shot trên **7 bộ dữ liệu OOD NER** của Bảng 1 trong paper. Nhóm **đánh giá lại** checkpoint đã huấn luyện sẵn, **không huấn luyện lại**.

Đọc xong README này, bạn tự làm lại được toàn bộ thực nghiệm trên một máy Windows có GPU NVIDIA.

## Mục lục

- [1. Cách đọc README này](#1-cách-đọc-readme-này)
- [2. Tóm tắt nhanh](#2-tóm-tắt-nhanh)
  - [2.1. Toàn bộ lệnh theo thứ tự](#21-toàn-bộ-lệnh-theo-thứ-tự)
  - [2.2. Kết quả mong đợi](#22-kết-quả-mong-đợi)
- [3. Bài toán và phương pháp](#3-bài-toán-và-phương-pháp)
  - [3.1. Bài toán NER và NER zero-shot](#31-bài-toán-ner-và-ner-zero-shot)
  - [3.2. Ý tưởng của GLiNER](#32-ý-tưởng-của-gliner)
  - [3.3. Dữ liệu huấn luyện và các cấu hình trong paper](#33-dữ-liệu-huấn-luyện-và-các-cấu-hình-trong-paper)
- [4. Yêu cầu trước khi bắt đầu](#4-yêu-cầu-trước-khi-bắt-đầu)
  - [4.1. Phần cứng và phần mềm](#41-phần-cứng-và-phần-mềm)
  - [4.2. Kiểm tra GPU và driver](#42-kiểm-tra-gpu-và-driver)
- [5. Cài đặt môi trường và thư viện](#5-cài-đặt-môi-trường-và-thư-viện)
  - [5.1. Cấu trúc thư mục](#51-cấu-trúc-thư-mục)
  - [5.2. Lấy code](#52-lấy-code)
  - [5.3. Tạo và bật môi trường ảo](#53-tạo-và-bật-môi-trường-ảo)
  - [5.4. Cài PyTorch bản GPU](#54-cài-pytorch-bản-gpu)
  - [5.5. Cài các thư viện còn lại](#55-cài-các-thư-viện-còn-lại)
  - [5.6. (Tuỳ chọn) Thử cài đặt bằng một câu ví dụ](#56-tuỳ-chọn-thử-cài-đặt-bằng-một-câu-ví-dụ)
- [6. Thiết lập dữ liệu](#6-thiết-lập-dữ-liệu)
  - [6.1. Nguồn dữ liệu](#61-nguồn-dữ-liệu)
  - [6.2. Tải và giải nén](#62-tải-và-giải-nén)
  - [6.3. Chọn 7 bộ cần dùng](#63-chọn-7-bộ-cần-dùng)
  - [6.4. Chép 7 bộ vào đúng chỗ](#64-chép-7-bộ-vào-đúng-chỗ)
  - [6.5. Đối chiếu dữ liệu với paper (tuỳ chọn)](#65-đối-chiếu-dữ-liệu-với-paper-tuỳ-chọn)
  - [6.6. Định dạng dữ liệu](#66-định-dạng-dữ-liệu)
  - [6.7. Xem một mẫu thật trong dữ liệu](#67-xem-một-mẫu-thật-trong-dữ-liệu)
- [7. Chạy thực nghiệm](#7-chạy-thực-nghiệm)
  - [7.1. Luồng chạy của `eval.py`](#71-luồng-chạy-của-evalpy)
  - [7.2. Vá hai lỗi của code gốc](#72-vá-hai-lỗi-của-code-gốc)
  - [7.3. Chạy thử nhanh trên một bộ (khuyên làm trước)](#73-chạy-thử-nhanh-trên-một-bộ-khuyên-làm-trước)
  - [7.4. Chạy đánh giá đầy đủ](#74-chạy-đánh-giá-đầy-đủ)
  - [7.5. (Tuỳ chọn) Chạy các cỡ khác](#75-tuỳ-chọn-chạy-các-cỡ-khác)
- [8. Input, output và cách tính điểm](#8-input-output-và-cách-tính-điểm)
  - [8.1. Input](#81-input)
  - [8.2. Output](#82-output)
  - [8.3. Cách tính điểm](#83-cách-tính-điểm)
  - [8.4. Cách đọc kết quả](#84-cách-đọc-kết-quả)
- [9. Quá trình thực nghiệm của nhóm](#9-quá-trình-thực-nghiệm-của-nhóm)
  - [9.1. Các bước](#91-các-bước)
  - [9.2. Các kiểm tra thêm](#92-các-kiểm-tra-thêm)
- [10. Kết quả chi tiết và nhận xét](#10-kết-quả-chi-tiết-và-nhận-xét)
  - [10.1. GLiNER-S từng bộ](#101-gliner-s-từng-bộ)
  - [10.2. Nhận xét](#102-nhận-xét)
  - [10.3. Các cỡ khác (M và L)](#103-các-cỡ-khác-m-và-l)
- [11. Lỗi thường gặp](#11-lỗi-thường-gặp)
  - [11.1. Bảng lỗi](#111-bảng-lỗi)
  - [11.2. Tự chẩn đoán nhanh](#112-tự-chẩn-đoán-nhanh)
- [12. Câu hỏi thường gặp](#12-câu-hỏi-thường-gặp)
- [13. Hạn chế](#13-hạn-chế)
- [14. Thực nghiệm mở rộng: so sánh với phương pháp khác](#14-thực-nghiệm-mở-rộng-so-sánh-với-phương-pháp-khác)
  - [14.1. Các notebook](#141-các-notebook)
  - [14.2. Cách chạy](#142-cách-chạy)
  - [14.3. Kết quả](#143-kết-quả)
  - [14.4. Lưu ý khi so sánh](#144-lưu-ý-khi-so-sánh)
- [15. Ghi nhận nguồn và thành viên](#15-ghi-nhận-nguồn-và-thành-viên)
  - [15.1. Nguồn](#151-nguồn)
  - [15.2. Thành viên nhóm](#152-thành-viên-nhóm)

---

## 1. Cách đọc README này

| Bạn muốn                                        | Đọc mục  |
| ----------------------------------------------- | -------- |
| Chạy lại ngay                                   | 2        |
| Hiểu từng bước cài đặt và dữ liệu               | 4, 5, 6  |
| Hiểu code chạy thế nào và điểm được tính ra sao | 7.1 và 8 |
| Xem kết quả chi tiết và so sánh với paper       | 10       |
| Gặp lỗi                                         | 11 và 12 |

---

## 2. Tóm tắt nhanh

### 2.1. Toàn bộ lệnh theo thứ tự

Dùng **PowerShell**. Mỗi lệnh gõ **một dòng**, nhấn Enter rồi mới gõ lệnh sau. Chi tiết và cách kiểm tra từng bước ở các mục 5, 6, 7.

```powershell
# 0. Thư mục làm việc
mkdir C:\gliner-work
cd C:\gliner-work

# 1. Lấy repo này và code gốc của tác giả
git clone https://github.com/Huynhki/nlp-gliner-project.git
git clone https://github.com/urchade/GLiNER.git GLiNER-official

# 2. Môi trường ảo
python -m venv .venv
.venv\Scripts\activate

# 3. PyTorch bản GPU (lấy lệnh đúng cho máy bạn ở pytorch.org), rồi các thư viện còn lại
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -r nlp-gliner-project\requirements.txt

# 4. Dữ liệu: tải IE_INSTRUCTIONS, chép 7 bộ vào GLiNER-official\data\ie_data\NER\  (xem mục 6)

# 5. Vá code gốc, tạo thư mục log, chạy đánh giá
python nlp-gliner-project\original_gliner\apply_patch.py GLiNER-official
cd GLiNER-official
mkdir logs
python eval.py --model urchade/gliner_small-v1 --log_dir logs
```

### 2.2. Kết quả mong đợi

- Thanh tiến độ cuối ghi `7/7`, chạy khoảng 1 phút trên máy nhóm (chưa tính thời gian tải model lần đầu).
- `logs\tables.txt` có bảng "Table for zero-shot benchmark" với `Average` xấp xỉ **53.3**.
- Nếu chỉ đặt `mit-movie` để chạy thử (mục 7.3): F1 xấp xỉ **43.05**.
- Chạy trên máy khác hoặc phiên bản thư viện khác, kết quả có thể lệch đôi chút so với số của nhóm ở trên (nhóm mới chạy trên một máy nên chưa đo được mức lệch này).

---

## 3. Bài toán và phương pháp

### 3.1. Bài toán NER và NER zero-shot

**Named Entity Recognition (NER)** là tìm trong câu các đoạn văn chỉ thực thể (người, tổ chức, địa điểm, tên phim...). NER truyền thống chỉ nhận diện được tập nhãn cố định lúc huấn luyện. **NER zero-shot** nhận diện được cả những nhãn **chưa từng thấy lúc huấn luyện**, do người dùng đưa vào lúc dự đoán.

### 3.2. Ý tưởng của GLiNER

GLiNER dùng một mô hình nhỏ (encoder hai chiều như DeBERTa-v3) thay vì LLM lớn. Theo paper:

1. Ghép các tên nhãn và câu cần xử lý thành một chuỗi duy nhất:
   `[ENT] person [ENT] location [ENT] organization [SEP] Alain Farley works at McGill University`
2. Encoder cho ra vector từng token. Vector của mỗi nhãn (tại token `[ENT]`) đi qua một mạng FFN. Vector của mỗi **đoạn (span)** trong câu được tính từ vector hai đầu mút của nó (độ dài span tối đa 12).
3. Điểm khớp giữa nhãn *t* và span (*i*, *j*) là **sigmoid của tích vô hướng** hai vector, hiểu như xác suất span đó thuộc nhãn *t*.
4. Khi dự đoán, chỉ xét các span có điểm **> 0.5**, rồi chọn tham lam các span điểm cao nhất không chồng lấn (với NER phẳng).

```
Nhãn + Câu ──► Encoder (DeBERTa-v3) ──► vector nhãn  ┐
                                    └─► vector span  ┴─► sigmoid(tích vô hướng) ──► lọc > 0.5 ──► thực thể
```

### 3.3. Dữ liệu huấn luyện và các cấu hình trong paper

- Tác giả huấn luyện GLiNER trên bộ **Pile-NER** (44.889 đoạn văn sau khi lọc, khoảng 240 nghìn thực thể, 13 nghìn loại thực thể), tối đa 30.000 bước. Theo paper, cỡ L mất khoảng 5 giờ trên một GPU A100. **Nhóm không huấn luyện lại.**
- Ba cấu hình **S, M, L** dùng DeBERTa-v3 cỡ small, base, large. Paper ghi số tham số lần lượt là 50M, 90M và 0.3B (trang Hugging Face ghi 166M, 209M, 459M. Nhiều khả năng paper chỉ tính phần thân của DeBERTa-v3, không tính lớp embedding từ vựng khoảng 100M tham số).
- Nhóm chọn **S** vì phần cứng giới hạn.

---

## 4. Yêu cầu trước khi bắt đầu

### 4.1. Phần cứng và phần mềm

| Cần có                         | Ghi chú                                                                                            |
| ------------------------------ | -------------------------------------------------------------------------------------------------- |
| Windows (nhóm dùng Windows 11) | Lệnh trong README là PowerShell. Xem ghi chú Linux ở mục 13                                        |
| **GPU NVIDIA** và driver mới   | **Bắt buộc**: `eval.py` của code gốc gọi `.to("cuda:0")`. Nhóm chạy được trên RTX 3050 Laptop 6 GB |
| Python 3.11                    | Tải ở python.org, khi cài **tích "Add python.exe to PATH"**                                        |
| Git                            | Tải ở git-scm.com, cài với tuỳ chọn mặc định                                                       |
| Kết nối Internet               | Tải PyTorch (~2 GB), model (~600 MB), dữ liệu                                                      |
| Thời gian                      | Cài đặt và tải: tuỳ mạng. Chạy đánh giá 7 bộ: khoảng 1 phút trên máy nhóm                          |

### 4.2. Kiểm tra GPU và driver

Trước khi cài PyTorch, gõ:

```powershell
nvidia-smi
```

Phải hiện bảng có tên card và dòng `CUDA Version: xx.x` (góc trên bên phải). Số này là phiên bản CUDA **cao nhất** driver hỗ trợ. Bản PyTorch bạn cài phải dùng CUDA **không cao hơn** số này, nếu không `torch.cuda.is_available()` sẽ ra `False`. Nếu driver cũ, cập nhật ở nvidia.com/drivers và khởi động lại máy.

---

## 5. Cài đặt môi trường và thư viện

### 5.1. Cấu trúc thư mục

Thư mục làm việc (tạo ở mục 5.2 và 5.3):

```
C:\gliner-work\
├── .venv\                  # môi trường ảo Python
├── nlp-gliner-project\     # repo này
└── GLiNER-official\        # code gốc của tác giả
```

Cấu trúc của **repo này** (`nlp-gliner-project`):

```
nlp-gliner-project\
├── README.md
├── requirements.txt              # thư viện và phiên bản nhóm đã dùng (không gồm torch)
├── .gitignore
├── notebooks\                    # thực nghiệm mở rộng trên Colab (mục 14)
│   ├── 01_baselines_UTC-DeBERTa_PromptNER.ipynb
│   └── 02_GNER-T5_zero-shot.ipynb
└── original_gliner\
    ├── apply_patch.py            # tự động sửa 2 chỗ trong evaluate_ner.py của code gốc
    ├── evaluate_ner_patched.py   # bản evaluate_ner.py đã sửa (để tham khảo)
    ├── count_test.py             # đếm số câu test từng bộ, đối chiếu với paper
    ├── show_sample.py            # in một mẫu thật của bộ dữ liệu
    ├── results_small_v1\
    │   ├── results.txt           # Precision / Recall / F1 từng bộ
    │   └── tables.txt            # bảng tổng hợp có dòng Average
    ├── results_medium_v1\        # log cỡ M
    └── results_large_v1\         # log cỡ L
```

### 5.2. Lấy code

```powershell
mkdir C:\gliner-work
cd C:\gliner-work
git clone https://github.com/Huynhki/nlp-gliner-project.git
git clone https://github.com/urchade/GLiNER.git GLiNER-official
```

Kiểm tra: `dir` phải thấy hai thư mục `nlp-gliner-project` và `GLiNER-official`. Trong `GLiNER-official` có `eval.py`, `train.py`, `README.md`.

### 5.3. Tạo và bật môi trường ảo

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Thành công khi đầu dòng lệnh có chữ `(.venv)`. Nếu PowerShell báo `running scripts is disabled`, chạy một lần lệnh sau rồi `activate` lại:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 5.4. Cài PyTorch bản GPU

Vào https://pytorch.org/get-started/locally, chọn **Stable → Windows → Pip → Python → CUDA** (bản CUDA phù hợp driver, xem mục 4.2) rồi chạy lệnh trang đó đưa ra. Nhóm đã dùng:

```powershell
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

Kiểm tra (kết quả phải kết thúc bằng `True`, số phiên bản **không** có đuôi `+cpu`):

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Kết quả của nhóm: `2.15.0+cu132 True`.

### 5.5. Cài các thư viện còn lại

```powershell
pip install -r nlp-gliner-project\requirements.txt
```

`requirements.txt` ghi phiên bản chính xác các thư viện nhóm đã dùng (không gồm `torch`/`torchvision`, vì phải cài riêng ở mục 5.4). Các phiên bản chính: `gliner` 0.2.30, `transformers` 5.22.2, `huggingface_hub` 2.6.0, `tokenizers` 0.23.3, `numpy` 2.4.6, `sentencepiece` 0.2.3, `protobuf` 7.36.2, `tiktoken` 0.14.0. Các thư viện chính và nơi tải:

| Thư viện                                | Nguồn                                   | Vai trò                                                                |
| --------------------------------------- | --------------------------------------- | ---------------------------------------------------------------------- |
| PyTorch                                 | https://pytorch.org/get-started/locally | Tính toán, chạy trên GPU                                               |
| `gliner`                                | https://pypi.org/project/gliner/        | Thư viện và model GLiNER                                               |
| `transformers`, `huggingface_hub`       | PyPI (được `gliner` kéo theo)           | Nạp DeBERTa-v3 và tải model từ Hugging Face                            |
| `sentencepiece`, `protobuf`, `tiktoken` | PyPI                                    | Đọc từ điển (tokenizer) của DeBERTa-v3. Thiếu sẽ báo lỗi khi nạp model |

Model `urchade/gliner_small-v1` được **tự tải từ Hugging Face** (https://huggingface.co/urchade/gliner_small-v1) vào lần chạy đầu tiên (~600 MB), không cần tải tay.

### 5.6. (Tuỳ chọn) Thử cài đặt bằng một câu ví dụ

Tạo file `demo.py`:

```python
from gliner import GLiNER

model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
text = "Cristiano Ronaldo plays for Al Nassr in Saudi Arabia."
labels = ["person", "organization", "country"]

for e in model.predict_entities(text, labels):
    print(e["text"], "=>", e["label"])
```

Chạy `python demo.py`. Kết quả nhóm thu được:

```
Cristiano Ronaldo => person
Al Nassr => organization
Saudi Arabia => country
```

Đây chỉ là phép thử cài đặt (dùng model `gliner_small-v2.1`, khác với model dùng để đánh giá ở mục 7). Input là **câu** và **danh sách nhãn tự chọn**; output là các đoạn thực thể kèm nhãn.

---

## 6. Thiết lập dữ liệu

### 6.1. Nguồn dữ liệu

Bộ **IE INSTRUCTIONS** của [InstructUIE](https://github.com/BeyonderXX/InstructUIE) (Wang et al., 2023), chứa nhiều bộ NER đã chuẩn hoá về cùng một định dạng.

Link tải (Google Drive) nhóm đã dùng ngày 06/12/2026:

```
https://drive.google.com/file/d/1T-5IbocGka35I7X3CE6yKe5N_Xg2lVKT/view?usp=share_link
```

Nếu link không còn dùng được, vào README của repo InstructUIE (phần dữ liệu) để lấy link mới.

### 6.2. Tải và giải nén

1. Mở link trên bằng trình duyệt, bấm nút **Download** (nếu Google báo không quét được virus vì file lớn, bấm **Download anyway**).
2. Giải nén file vừa tải (chuột phải → **Extract All...**). Sẽ có thư mục `IE_INSTRUCTIONS`, bên trong có thư mục `NER` chứa khoảng 31 thư mục con, mỗi thư mục là một bộ dữ liệu.

### 6.3. Chọn 7 bộ cần dùng

Paper đánh giá zero-shot trên **7 bộ** của Bảng 1 (OOD NER Benchmark). Các bộ còn lại trong `NER` **không cần**.

| Bộ dữ liệu            | Số câu test | Đối chiếu với paper |
| --------------------- | ----------- | ------------------- |
| `CrossNER_AI`         | 431         | khớp Bảng 6         |
| `CrossNER_literature` | 416         | khớp Bảng 6         |
| `CrossNER_music`      | 465         | khớp Bảng 6         |
| `CrossNER_politics`   | 650         | khớp Bảng 6         |
| `CrossNER_science`    | 543         | khớp Bảng 6         |
| `mit-movie`           | 2442        | paper không ghi     |
| `mit-restaurant`      | 1520        | paper không ghi     |

### 6.4. Chép 7 bộ vào đúng chỗ

`eval.py` mặc định đọc dữ liệu ở `data\ie_data\NER\` **bên trong** thư mục `GLiNER-official`, và chạy **tất cả** thư mục trong đó (trừ thư mục có chữ `sample_` trong tên). Vì vậy chỉ đặt đúng 7 bộ này. Sửa hai dòng đầu cho đúng đường dẫn máy bạn (`$src` là thư mục `NER` vừa giải nén), rồi chạy từ `C:\gliner-work`:

```powershell
$src = "$env:USERPROFILE\Downloads\IE_INSTRUCTIONS\NER"
$dst = "C:\gliner-work\GLiNER-official\data\ie_data\NER"
New-Item -ItemType Directory -Force $dst | Out-Null
foreach ($n in "mit-movie","mit-restaurant","CrossNER_AI","CrossNER_literature","CrossNER_music","CrossNER_politics","CrossNER_science") { Copy-Item "$src\$n" "$dst\$n" -Recurse }
```

Kiểm tra: `dir GLiNER-official\data\ie_data\NER` phải hiện đúng 7 thư mục. Cấu trúc cuối cùng:

```
GLiNER-official\data\ie_data\NER\
├── CrossNER_AI\          ├── CrossNER_politics\
├── CrossNER_literature\  ├── CrossNER_science\
├── CrossNER_music\       ├── mit-movie\
                          └── mit-restaurant\
```

### 6.5. Đối chiếu dữ liệu với paper (tuỳ chọn)

```powershell
python nlp-gliner-project\original_gliner\count_test.py
```

Output: mỗi dòng là tên bộ và số câu test. Số của 5 bộ CrossNER phải khớp bảng ở mục 6.3 (431, 416, 465, 650, 543).

### 6.6. Định dạng dữ liệu

Mỗi bộ là một thư mục gồm 4 file JSON (UTF-8):

```
mit-movie\
├── train.json    # không dùng khi đánh giá
├── dev.json      # không dùng khi đánh giá
├── test.json     # dùng để đánh giá
└── labels.json   # danh sách tên nhãn thực thể của bộ đó
```

- **`labels.json`**: danh sách chuỗi (tên nhãn). Code tự chuyển về chữ thường. Bộ `mit-movie` có 12 nhãn: `genre`, `year`, `plot`, `average ratings`, `actor`, `title`, `song`, `character`, `rating`, `review`, `director`, `trailer`.
- **`test.json`**: danh sách các câu. Mỗi câu có `sentence` (chuỗi) và `entities` (danh sách thực thể). Mỗi thực thể có `name` (đoạn chữ), `type` (nhãn) và `pos` (cặp vị trí **ký tự** `[bắt đầu, kết thúc)` trong câu).

**Ví dụ thật:** câu test đầu tiên của `mit-movie` (đã trình bày gọn lại, file gốc xuống dòng nhiều hơn):

```json
{
  "sentence": "are there any good romantic comedies out right now",
  "entities": [
    {"name": "romantic comedies", "type": "genre", "pos": [19, 36]},
    {"name": "right now",         "type": "year",  "pos": [41, 50]}
  ]
}
```

Trước khi đưa vào model, hàm `process()` của code gốc tách câu theo khoảng trắng và đổi vị trí ký tự thành **chỉ số từ**:

```python
{"tokenized_text": ["are", "there", "any", "good", "romantic", "comedies", "out", "right", "now"],
 "ner": [(4, 5, "genre"), (7, 8, "year")]}   # (từ bắt đầu, từ kết thúc, nhãn)
```

Đọc kết quả: `(4, 5, "genre")` nghĩa là từ thứ 4 đến từ thứ 5 ("romantic comedies") là một thực thể loại `genre`; `(7, 8, "year")` là "right now", loại `year`. Chỉ số bắt đầu từ 0.

### 6.7. Xem một mẫu thật trong dữ liệu

```powershell
python nlp-gliner-project\original_gliner\show_sample.py mit-movie
```

Lệnh in ra số câu test, số nhãn, danh sách nhãn, câu test đầu tiên (nguyên bản) và dạng sau khi `process()` xử lý. Đổi `mit-movie` thành tên bộ khác để xem bộ khác. Kết quả của nhóm với `mit-movie`:

```
Bộ dữ liệu     : mit-movie
Số câu test    : 2442
Số nhãn        : 12
Các nhãn       : ['genre', 'year', 'plot', 'average ratings', 'actor', 'title', 'song', 'character', 'rating', 'review', 'director', 'trailer']

Câu test đầu tiên (nguyên bản trong test.json):
{
  "sentence": "are there any good romantic comedies out right now",
  "entities": [
    {
      "name": "romantic comedies",
      "type": "genre",
      "pos": [19, 36]
    },
    {
      "name": "right now",
      "type": "year",
      "pos": [41, 50]
    }
  ]
}

Sau khi xử lý bởi process() của code gốc:
{'tokenized_text': ['are', 'there', 'any', 'good', 'romantic', 'comedies', 'out', 'right', 'now'], 'ner': [(4, 5, 'genre'), (7, 8, 'year')]}
```

(Có thể thêm vài dòng cảnh báo `FutureWarning` của PyTorch, bỏ qua được. Trong file gốc, `pos` được in mỗi số một dòng; ở đây gộp lại cho gọn.)

---

## 7. Chạy thực nghiệm

### 7.1. Luồng chạy của `eval.py`

```
python eval.py --model urchade/gliner_small-v1 --log_dir logs
   │
   ▼
eval.py ──► nạp model lên GPU ──► get_for_all_path()   [evaluate_ner.py]
                                        │ lặp qua từng bộ dữ liệu
                                        ▼
                                  get_for_one_path()   [evaluate_ner.py]
                                        │ đọc dữ liệu → process() → model.evaluate()   [model.py]
                                        ▼
                                  BaseNEREvaluator     [evaluator.py] → Precision, Recall, F1
                                        │
                                        ▼
                              ghi results.txt và tables.txt
```

**Giải thích từng bước:**

1. **`eval.py`** (file ngắn, 20 dòng). Đọc 3 tham số `--model`, `--log_dir`, `--data`. Dòng `GLiNER.from_pretrained(...).to("cuda:0")` tải model (lần đầu từ Hugging Face), nạp trọng số và bộ tách từ rồi chuyển lên GPU. Dòng `get_for_all_path(model, -1, ...)` giao việc cho hàm đánh giá; số `-1` chỉ là nhãn "step" ghi vào log (không huấn luyện nên là -1).
2. **`get_for_all_path`** (`gliner\evaluation\evaluate_ner.py`).
   - Liệt kê mọi thư mục con của `--data` (mỗi thư mục là một bộ dữ liệu), bỏ qua thư mục có chữ `sample_` trong tên.
   - Ghi dòng `####...` và `step: -1` vào `results.txt` (ghi nối tiếp).
   - Với từng bộ: gọi `get_for_one_path`, ghi kết quả vào `results.txt`.
   - **Phân nhóm theo tên:** tên nằm trong danh sách 7 bộ zero-shot (`mit-movie`, `mit-restaurant`, 5 bộ `CrossNER_*`) thì vào nhóm zero-shot, còn lại vào nhóm "các bộ khác".
   - Cuối cùng tính trung bình mỗi nhóm và ghi `tables.txt`.
3. **`get_for_one_path`** (cùng file).
   - Đọc `test.json` và `labels.json`.
   - Gọi `process()` để đổi đáp án từ vị trí ký tự sang vị trí từ (xem mục 6.6).
   - Chọn kiểu NER: `flat_ner=True` (thực thể không chồng lên nhau), trừ bộ có chữ `ACE`, `GENIA`, `Corpus` trong tên (không liên quan tới 7 bộ này).
   - Gọi `model.evaluate(..., threshold=0.5, batch_size=12, entity_types=nhãn của bộ)`.
4. **`model.evaluate`** (`gliner\model.py`). Chia các câu test thành lô 12 câu. Với mỗi câu, model nhận câu cùng **toàn bộ nhãn** của bộ đó, tính điểm cho mọi đoạn × mọi nhãn, giữ các đoạn điểm trên 0.5 rồi chọn các đoạn không chồng nhau. Kết quả là danh sách dự đoán dạng `(từ bắt đầu, từ kết thúc, nhãn)`.
5. **Bộ tính điểm** (`gliner\evaluation\evaluator.py`). So dự đoán với đáp án và tính Precision, Recall, F1 (cách tính ở mục 8.3).
6. **Ghi kết quả**: `results.txt` (từng bộ) và `tables.txt` (bảng tổng hợp).

**Hai lỗi của code gốc nằm ở bước 2:** phân nhóm theo tên (lỗi nhận sai tên trên Windows) và tính trung bình nhóm trống (lỗi chia cho 0). Xem mục 7.2.

Khi chạy `eval.py` từ trong `GLiNER-official`, Python dùng **mã nguồn trong thư mục đó** (không phải bản `gliner` cài bằng pip).

### 7.2. Vá hai lỗi của code gốc

Code gốc gặp hai lỗi trong trường hợp của nhóm:

1. **Nhận sai tên bộ dữ liệu trên Windows.** Code lấy tên bộ bằng cách cắt đường dẫn theo dấu `/`, nhưng Windows dùng `\`, nên tên bị dính chữ `NER\` và không khớp danh sách zero-shot. Đã đổi thành `os.path.basename(...)`.
2. **Chia cho 0 khi tính trung bình** của nhóm "các bộ dữ liệu khác" (trống vì chỉ chạy 7 bộ zero-shot). Đã đổi thành `/ max(len(...), 1)`. Hệ quả: dòng `Average : 0.0%` của bảng *"all datasets except crossNER"* trong `tables.txt` **không có ý nghĩa**, bỏ qua.

Chạy script tự động vá (từ `C:\gliner-work`):

```powershell
python nlp-gliner-project\original_gliner\apply_patch.py GLiNER-official
```

Script in ra từng chỗ `ĐÃ VÁ`. Chạy lại lần nữa vẫn an toàn (báo `ĐÃ VÁ TRƯỚC ĐÓ`). Nếu báo `KHÔNG TÌM THẤY`, repo gốc có thể đã đổi code, hãy sửa tay theo mô tả ở trên. File `original_gliner\evaluate_ner_patched.py` là bản đã vá mà nhóm dùng (lấy từ code gốc ngày 06/12/2026) để tham khảo.

### 7.3. Chạy thử nhanh trên một bộ (khuyên làm trước)

Tạm đặt **chỉ `mit-movie`** trong `data\ie_data\NER\` (cất các bộ khác ra chỗ khác), rồi chạy lệnh ở mục 7.4. Kết quả của nhóm: `mit-movie` **P 50.80%, R 37.35%, F1 43.05%**. Chạy đúng và ra gần số này thì cả môi trường, dữ liệu, bản vá đều ổn. Sau đó đặt đủ 7 bộ để chạy chính thức.

### 7.4. Chạy đánh giá đầy đủ

**Tạo thư mục log trước**, nếu không sẽ báo `FileNotFoundError ... results.txt`. Gõ lệnh thứ hai trên **một dòng duy nhất**:

```powershell
cd C:\gliner-work\GLiNER-official
mkdir logs
python eval.py --model urchade/gliner_small-v1 --log_dir logs
```

- Tham số `--model` mặc định trỏ tới một thư mục không có sẵn (`logs/model_12000`) nên **luôn phải truyền `--model`**. Tham số `--data` có mặc định `data/ie_data/NER/` (đúng nơi mục 6.4 đặt dữ liệu), không cần truyền.
- Lần đầu máy tải model (~600 MB). Chạy xong 7 bộ khoảng 1 phút trên máy nhóm. Thanh tiến độ cuối phải ghi `7/7`.
- File log được **ghi nối tiếp**. Muốn chạy lại, dùng thư mục log mới (nhớ `mkdir` trước) hoặc xoá log cũ.

### 7.5. (Tuỳ chọn) Chạy các cỡ khác

Nhóm cũng chạy thử cỡ M và L. Nhớ `mkdir` thư mục log trước mỗi lần:

```powershell
mkdir logs_medium
python eval.py --model urchade/gliner_medium-v1 --log_dir logs_medium
mkdir logs_large
python eval.py --model urchade/gliner_large-v1 --log_dir logs_large
```

Cỡ L tải model lớn hơn nhiều. Trên máy nhóm, phần đánh giá 7 bộ (chưa tính tải model) mất khoảng 1 phút với M và khoảng 2 phút 20 giây với L. Kết quả ở mục 10.3.

---

## 8. Input, output và cách tính điểm

### 8.1. Input

Tên model (`urchade/gliner_small-v1`) và 7 thư mục dữ liệu (mục 6). Với mỗi câu test, model nhận **câu** cùng **toàn bộ nhãn** trong `labels.json` của bộ đó.

### 8.2. Output

Hai file trong thư mục `--log_dir`.

`results.txt` ghi từng bộ với Precision, Recall, F1. Trích từ log của nhóm:

```
CrossNER_AI
P: 49.06%	R: 50.50%	F1: 49.77%

mit-movie
P: 50.80%	R: 37.35%	F1: 43.05%
```

`tables.txt` có bảng F1 từng bộ và dòng `Average`. **Chỉ dùng phần "Table for zero-shot benchmark"**:

```
Table for zero-shot benchmark
CrossNER_AI         : 49.8%
CrossNER_literature : 62.8%
CrossNER_music      : 66.2%
CrossNER_politics   : 64.0%
CrossNER_science    : 57.0%
mit-movie           : 43.1%
mit-restaurant      : 30.6%
Average             : 53.3%
```

### 8.3. Cách tính điểm

Một dự đoán chỉ được tính là **đúng** khi **nhãn, vị trí bắt đầu và vị trí kết thúc đều trùng đáp án** (khớp chính xác, theo cách đánh giá của paper). Trên **toàn bộ câu test của một bộ**, đếm:

- **TP**: số dự đoán đúng
- **Precision** = TP ÷ số dự đoán
- **Recall** = TP ÷ số đáp án thật
- **F1** = 2 · P · R ÷ (P + R)

(Gộp mọi thực thể của bộ rồi mới chia, gọi là micro-average.)

**Ví dụ nhỏ:** có 10 đáp án thật, model đoán 8 thực thể, trong đó 6 đúng thì P = 6/8 = 75%, R = 6/10 = 60%, F1 = 66.7%.

**Ví dụ với số thật** (`mit-movie`): P = 50.80%, R = 37.35% thì F1 = 2 · 0.508 · 0.3735 ÷ 0.8815 = **43.05%**. Vì P lớn hơn R nên số dự đoán ít hơn số đáp án: model chỉ đoán ra khoảng 73% số thực thể thật (R ÷ P = 0.735).

**Đoán gần đúng vẫn bị tính sai:** đáp án là `McGill University` mà model đoán `McGill` thì ranh giới khác, tính là sai.

Dòng `Average` trong `tables.txt` là **trung bình cộng F1 của 7 bộ**. (Trung bình 7 số F1 trong Bảng 1 của paper cho GLiNER-S cũng ra đúng 52.7.)

### 8.4. Cách đọc kết quả

- Chỉ xem phần "Table for zero-shot benchmark". Dòng `Average : 0.0%` ở bảng "all datasets except crossNER" không có ý nghĩa (mục 7.2).
- Muốn biết model bỏ sót hay đoán nhầm, so Precision và Recall trong `results.txt`: P cao hơn R nghĩa là model **bỏ sót** nhiều hơn là đoán nhầm.

---

## 9. Quá trình thực nghiệm của nhóm

### 9.1. Các bước

1. **Chọn cấu hình.** Paper có ba cỡ (S, M, L). Nhóm chọn **S** theo hướng dẫn của giảng viên (chọn cấu hình đơn giản nhất do giới hạn phần cứng).
2. **Chọn dữ liệu.** Dùng 7 bộ OOD ở Bảng 1 của paper, là bộ nhẹ nhất trong các benchmark của paper.
3. **Cài đặt** trên laptop RTX 3050 6 GB. Chạy thử `demo.py` để kiểm tra model nạp được.
4. **Chạy `eval.py`.** Gặp và xử lý các lỗi ở mục 11 (PyTorch bản CPU, thiếu thư viện tokenizer, thiếu thư mục log, hai lỗi trong `evaluate_ner.py`).
5. **Đối chiếu dữ liệu:** số câu test CrossNER khớp Bảng 6 của paper.
6. **Thu kết quả** và so với Bảng 1 (mục 10).
7. **Chạy thêm** cỡ M, L và các kiểm tra ở mục 9.2.

### 9.2. Các kiểm tra thêm

- Chạy với tên model `urchade/gliner_small`: kết quả **giống hệt** `gliner_small-v1`.
- Chạy với một phiên bản cũ hơn của `gliner_small-v1` (revision `c2f291f`, file 664 MB): F1 trung bình **50.7**, chênh 2.6 điểm so với bản hiện tại (revision `0f0f4e7`, file 610 MB). Hai bản khác nhau cả về cấu hình: bản cũ ghi `hidden_size: 768` và `"name": "large"`, bản hiện tại ghi `hidden_size: 512` và `"name": "correct"`. Bản cũ có thể không nạp đúng kiến trúc của code mới, nên nhóm không dùng nó làm kết quả chính.
- Đối chiếu số câu test của dữ liệu với Bảng 6 của paper (mục 6.3).
- Kiểm tra dữ liệu MIT: trong `mit-movie/test.json` có **95/5338 thực thể bị sai vị trí ký tự** (ví dụ câu `"whats a rated r movie with jessica alba"`, thực thể `r` loại `rating` có `pos` trỏ vào chữ "r" bên trong "rated"). `process()` không đổi được các thực thể này sang chỉ số từ, nên model không bao giờ khớp được chúng. Ngoài ra, ở cả hai bộ MIT, `test.json` trùng hoàn toàn với `dev.json`.

---

## 10. Kết quả chi tiết và nhận xét

### 10.1. GLiNER-S từng bộ

Model `urchade/gliner_small-v1`, ngưỡng 0.5, khớp chính xác. Log gốc: [`original_gliner/results_small_v1/`](original_gliner/results_small_v1/).

| Dataset             | Precision | Recall | F1 (nhóm) | F1 (paper) | Lệch |
| ------------------- | --------- | ------ | --------- | ---------- | ---- |
| MIT Movie           | 50.80     | 37.35  | 43.05     | 46.9       | −3.8 |
| MIT Restaurant      | 36.23     | 26.51  | 30.61     | 33.3       | −2.7 |
| CrossNER AI         | 49.06     | 50.50  | 49.77     | 50.7       | −0.9 |
| CrossNER Literature | 65.56     | 60.23  | 62.78     | 60.0       | +2.8 |
| CrossNER Music      | 66.45     | 65.90  | 66.17     | 60.9       | +5.3 |
| CrossNER Politics   | 63.75     | 64.31  | 64.03     | 61.5       | +2.5 |
| CrossNER Science    | 57.23     | 56.77  | 57.00     | 55.6       | +1.4 |
| **Trung bình**      |           |        | **53.3**  | **52.7**   | +0.6 |

Model ở revision `0f0f4e7`. Trung bình **độ lệch tuyệt đối** giữa từng bộ và paper là **2.8 điểm**. Trung bình chỉ chênh +0.6 vì các bộ lệch dương và lệch âm bù trừ nhau.

### 10.2. Nhận xét

- Trung bình F1 sát paper (chênh +0.6). Từng bộ chênh từ −3.8 đến +5.3 điểm: ba bộ thấp hơn paper (Movie, Restaurant, AI), bốn bộ cao hơn (Literature, Music, Politics, Science).
- Ở hai bộ MIT, Recall thấp hơn Precision rõ rệt: model **bỏ sót** nhiều thực thể hơn là đoán nhầm.
- **Nguyên nhân các chênh lệch chưa xác định chắc chắn.** Các điều nhóm đã kiểm tra: số câu test CrossNER khớp Bảng 6 của paper; tên model khác (`gliner_small`) cho kết quả giống hệt; hai phiên bản công khai của cùng checkpoint chênh nhau 2.6 điểm, cùng cỡ với độ chênh so với paper; dữ liệu `mit-movie` có 95 thực thể sai vị trí (mục 9.2). Nhóm cho rằng khác biệt có thể đến từ **checkpoint**, **dữ liệu MIT** hoặc **phiên bản thư viện**. Hiện mới có số đo cho nguyên nhân checkpoint.

### 10.3. Các cỡ khác (M và L)

F1 từng bộ, nhóm chạy cục bộ so với Bảng 1 của paper:

| Dataset             | Paper M  | Nhóm M   | Paper L  | Nhóm L   |
| ------------------- | -------- | -------- | -------- | -------- |
| MIT Movie           | 42.9     | 46.8     | 57.2     | 48.6     |
| MIT Restaurant      | 37.3     | 31.7     | 42.9     | 39.3     |
| CrossNER AI         | 51.8     | 51.9     | 57.2     | 57.2     |
| CrossNER Literature | 59.7     | 59.5     | 64.4     | 63.7     |
| CrossNER Music      | 69.4     | 66.4     | 69.6     | 69.6     |
| CrossNER Politics   | 68.6     | 67.3     | 72.6     | 72.5     |
| CrossNER Science    | 58.1     | 55.9     | 62.6     | 65.3     |
| **Trung bình**      | **55.4** | **54.2** | **60.9** | **59.5** |

- Thứ tự S (53.3) < M (54.2) < L (59.5) giống paper (52.7 < 55.4 < 60.9).
- Cỡ L: năm bộ CrossNER rất sát paper (AI và Music trùng, Politics lệch 0.1). Lệch lớn nhất là **MIT Movie** (thấp hơn paper 8.6 điểm) và MIT Restaurant (thấp hơn 3.6 điểm). MIT Restaurant thấp hơn paper ở cả ba cỡ, nên có thể là hiện tượng có hệ thống liên quan tới bộ MIT, nhưng nhóm chưa kiểm chứng. Lỗi vị trí thực thể trong `mit-movie` (mục 9.2) là một nguyên nhân khả dĩ.
- Log: [`original_gliner/results_medium_v1/`](original_gliner/results_medium_v1/) và [`original_gliner/results_large_v1/`](original_gliner/results_large_v1/).

---

## 11. Lỗi thường gặp

### 11.1. Bảng lỗi

Đây là các lỗi nhóm đã gặp thật khi chạy trên Windows.

| Triệu chứng                                                                    | Nguyên nhân                          | Cách xử lý                                                                                              |
| ------------------------------------------------------------------------------ | ------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| `running scripts is disabled` khi `activate`                                   | PowerShell chặn script               | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, rồi `activate` lại                               |
| `torch.cuda.is_available()` ra `False`, phiên bản có `+cpu`                    | Cài nhầm PyTorch bản CPU             | Gỡ `torch`, cài lại bản CUDA theo pytorch.org; cập nhật driver NVIDIA nếu driver quá cũ so với bản CUDA |
| `ValueError: tiktoken is required ...` hoặc báo thiếu `protobuf` khi nạp model | Thiếu thư viện đọc tokenizer         | `pip install sentencepiece protobuf tiktoken`                                                           |
| `FileNotFoundError: ... results.txt`                                           | Thư mục `--log_dir` chưa tồn tại     | `mkdir <tên-thư-mục-log>` trước khi chạy                                                                |
| `eval.py: error: argument --data: expected one argument`                       | Dòng lệnh bị ngắt xuống dòng khi dán | Gõ cả lệnh trên **một dòng**, hoặc bỏ `--data` vì đã có mặc định                                        |
| `ZeroDivisionError` trong `evaluate_ner.py`                                    | Hai lỗi của code gốc (mục 7.2)       | Chạy `apply_patch.py`                                                                                   |
| `'python' is not recognized` hoặc thiếu module                                 | Chưa bật môi trường ảo               | Chạy lại `.venv\Scripts\activate` (đầu dòng phải có `(.venv)`)                                          |
| `Repository Not Found` khi tải model                                           | Sai tên model                        | Dùng đúng `urchade/gliner_small-v1`                                                                     |

### 11.2. Tự chẩn đoán nhanh

Nếu chạy không ra kết quả, kiểm tra lần lượt:

1. Đầu dòng lệnh có `(.venv)` chưa?
2. `python -c "import torch; print(torch.cuda.is_available())"` ra `True` chưa?
3. `dir GLiNER-official\data\ie_data\NER` hiện đúng 7 thư mục chưa?
4. Đã chạy `apply_patch.py` chưa?
5. Đã `mkdir` thư mục log chưa, và lệnh `python eval.py ...` có nằm trên **một dòng** không?

---

## 12. Câu hỏi thường gặp

**Vì sao bắt buộc dùng GPU NVIDIA?** Vì `eval.py` của code gốc có dòng `.to("cuda:0")`. Muốn thử trên CPU, đổi thành `.to("cpu")` (nhóm chưa thử, và sẽ chậm hơn nhiều; nhớ ghi chú chỉnh sửa này).

**Vì sao dòng `Average : 0.0%` trong `tables.txt`?** Đó là nhóm "các bộ dữ liệu khác" bị trống vì ta chỉ chạy 7 bộ zero-shot. Không có ý nghĩa, bỏ qua (mục 7.2).

**Vì sao số của tôi lệch paper vài điểm?** Các kiểm tra của nhóm ở mục 9.2 và 10.2; nguyên nhân chưa xác định chắc chắn (mục 10.2). Checkpoint trên Hugging Face đã có ít nhất hai phiên bản cho kết quả khác nhau, nên chạy ở thời điểm khác có thể thu được số khác.

**Nhóm có huấn luyện lại model không?** Không. Chỉ đánh giá checkpoint tác giả đã công bố (mục 3.3).

**Có thể dùng bộ dữ liệu khác không?** Được, miễn là thư mục có `test.json` và `labels.json` đúng định dạng ở mục 6.6, và đặt trong `data\ie_data\NER\`.

---

## 13. Hạn chế

- Từng bộ chênh nhẹ so với paper, nguyên nhân chưa xác định (mục 10.2).
- Checkpoint trên Hugging Face đã có ít nhất hai phiên bản (mục 9.2). Không rõ paper dùng bản nào, nên chạy lại ở thời điểm khác có thể thu được số khác.
- Dữ liệu MIT lấy từ IE INSTRUCTIONS có lỗi vị trí thực thể và tập test trùng tập dev (mục 9.2). Nhóm không sửa dữ liệu để giữ đúng thiết lập gốc.
- `eval.py` bắt buộc dùng GPU NVIDIA.
- **Linux/macOS:** nhóm chưa chạy. Theo đọc code, trên Linux lỗi nhận sai tên bộ (mục 7.2, lỗi 1) không xảy ra nhưng lỗi chia cho 0 (lỗi 2) vẫn xảy ra, nên vẫn cần chạy `apply_patch.py`. Lệnh kích hoạt môi trường ảo là `source .venv/bin/activate`, và dấu `\` trong đường dẫn đổi thành `/`.
- Chỉ đánh giá checkpoint có sẵn.
- Các lệnh trong README được viết từ quá trình chạy thật của nhóm.

---

## 14. Thực nghiệm mở rộng: so sánh với phương pháp khác

Phần này chạy **hai phương pháp NER zero-shot khác** trên cùng 7 miền OOD (MIT Movie, MIT Restaurant, 5 miền CrossNER) để đặt cạnh GLiNER. Thực hiện: Nguyễn Chí Khanh.

### 14.1. Các notebook

**Hai phương pháp mở rộng chính:**

| Phương pháp | Ý tưởng | Notebook |
| ----------- | ------- | -------- |
| **UTC-DeBERTa-v2** (`knowledgator/UTC-DeBERTa-base-v2`) | Encoder kiểu đọc hiểu (MRC / TARS): hỏi lần lượt từng nhãn trên câu và gán nhãn từng token | [`notebooks/01_baselines_UTC-DeBERTa_PromptNER.ipynb`](notebooks/01_baselines_UTC-DeBERTa_PromptNER.ipynb) |
| **GNER** (`dyyyyyyyy/GNER-T5-base`, Ding et al., ACL 2024 Findings) | Mô hình sinh chuỗi (Flan-T5) được huấn luyện cho NER mở: sinh nhãn BIO cho từng từ theo câu lệnh | [`notebooks/02_GNER-T5_zero-shot.ipynb`](notebooks/02_GNER-T5_zero-shot.ipynb) |

**Tham khảo thêm** (trong notebook 01): Char-CNN + BiLSTM-CRF và BERT-base token classification (có giám sát, fine-tune với ít câu train), PromptNER với `Qwen/Qwen2.5-1.5B-Instruct` (zero-shot bằng LLM nhỏ).

Cả hai notebook đều tính F1 theo **khớp chính xác** (exact match, micro) giống cách đánh giá của paper (mục 8.3), có thêm khoảng tin cậy bootstrap 95% và F1 theo độ dài thực thể.

### 14.2. Cách chạy

1. Mở notebook trên Google Colab, chọn **Runtime → Change runtime type → T4 GPU**.
2. Chọn **Runtime → Run all**. Notebook tự cài thư viện và tự tải dữ liệu (MIT từ trang MIT CSAIL, CrossNER từ GitHub `zliucr/CrossNER`), không cần làm bước ở mục 6.
3. Kết quả (bảng CSV, biểu đồ PNG) được ghi vào thư mục `results` và nén thành file `.zip` ở ô cuối.

### 14.3. Kết quả

F1 (%) zero-shot, đo trong notebook 01:

| Phương pháp                     | Movie | Restaurant | AI   | Literature | Music | Politics | Science | Trung bình |
| ------------------------------- | ----- | ---------- | ---- | ---------- | ----- | -------- | ------- | ---------- |
| UTC-DeBERTa-base-v2             | 58.8  | 67.6       | 51.6 | 58.4       | 63.4  | 63.8     | 59.9    | 60.5       |
| PromptNER Qwen2.5-1.5B-Instruct (tham khảo) | 26.2  | 19.6       | 31.9 | 33.3       | 43.7  | 36.5     | 26.6    | 31.1       |

### 14.4. Lưu ý khi so sánh

- **Dữ liệu MIT Movie khác bản của paper.** Notebook tải bản `trivia10k13`, còn paper GLiNER (và phần chạy lại ở mục 7) dùng bản trong IE INSTRUCTIONS với 12 nhãn `genre`, `year`, `plot`... (mục 6.6). Vì vậy điểm MIT Movie ở mục 14.3 **không so trực tiếp** được với điểm GLiNER ở mục 10.
- Muốn so sánh công bằng, cần chạy GLiNER trên đúng dữ liệu của notebook (hoặc chạy các phương pháp trên dữ liệu IE INSTRUCTIONS).
- Số tham số trong paper GLiNER (50M, 90M, 300M) chỉ tính phần thân DeBERTa-v3 (mục 3.3), còn số tham số của các model khác trong notebook là số đếm đầy đủ.

---

## 15. Ghi nhận nguồn và thành viên

### 15.1. Nguồn

- **Code đánh giá và model:** [urchade/GLiNER](https://github.com/urchade/GLiNER). Thư mục `original_gliner/` chỉ chứa các script phụ trợ và bản vá nhỏ của nhóm.
- **Checkpoint** `urchade/gliner_small-v1` (Hugging Face): giấy phép **CC BY-NC 4.0**, chỉ dùng phi thương mại.
- **Dữ liệu:** IE INSTRUCTIONS (InstructUIE, Wang et al., 2023); các bộ gốc: CrossNER, MIT Movie, MIT Restaurant. Repo này **không** chứa dữ liệu.

### 15.2. Thành viên nhóm

| Thành viên             | MSSV     |
| ---------------------- | -------- |
| Huỳnh Tấn Kiệt         | 24520900 |
| Nguyễn Chí Khanh       | 24520789 |
| Nguyễn Thanh Hoàng Lâm | 24520935 |
| Nguyễn Nhật Linh       | 24520964 |
