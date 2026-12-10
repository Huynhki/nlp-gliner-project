# Chạy lại thực nghiệm GLiNER (zero-shot NER)

Đồ án môn **Xử lý ngôn ngữ tự nhiên** – Trường ĐH Công nghệ Thông tin (UIT), ĐHQG TP.HCM.

Repo này hướng dẫn và lưu kết quả của phần **chạy lại thực nghiệm bài báo gốc**:

> Zaratiana et al. *GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer.* NAACL 2024. [arXiv:2311.08526](https://arxiv.org/abs/2311.08526) · [Code gốc](https://github.com/urchade/GLiNER)

**Phạm vi:** cấu hình **GLiNER-S** (nhỏ nhất, phù hợp phần cứng sinh viên), đánh giá zero-shot trên **7 bộ dữ liệu OOD NER** của Bảng 1 trong paper. Nhóm **đánh giá lại** checkpoint đã huấn luyện sẵn, **không huấn luyện lại**.

Đọc xong README này, bạn tự làm lại được toàn bộ thực nghiệm trên một máy Windows có GPU NVIDIA.

## Mục lục

1. [Kết quả](#1-kết-quả)
2. [Tóm tắt nhanh: toàn bộ lệnh theo thứ tự](#2-tóm-tắt-nhanh-toàn-bộ-lệnh-theo-thứ-tự)
3. [Bài toán và phương pháp](#3-bài-toán-và-phương-pháp)
4. [Yêu cầu trước khi bắt đầu](#4-yêu-cầu-trước-khi-bắt-đầu)
5. [Cài đặt môi trường và thư viện](#5-cài-đặt-môi-trường-và-thư-viện)
6. [Thiết lập dữ liệu](#6-thiết-lập-dữ-liệu)
7. [Chạy thực nghiệm](#7-chạy-thực-nghiệm)
8. [Input, output và cách đọc kết quả](#8-input-output-và-cách-đọc-kết-quả)
9. [Quá trình thực nghiệm của nhóm](#9-quá-trình-thực-nghiệm-của-nhóm)
10. [Kết quả chi tiết và nhận xét](#10-kết-quả-chi-tiết-và-nhận-xét)
11. [Lỗi thường gặp](#11-lỗi-thường-gặp)
12. [Hạn chế](#12-hạn-chế)
13. [Ghi nhận nguồn và thành viên](#13-ghi-nhận-nguồn-và-thành-viên)

---

## 1. Kết quả

| | Paper (Bảng 1) | Nhóm chạy lại | Lệch |
|---|---|---|---|
| **GLiNER-S**, F1 trung bình 7 bộ OOD | 52.7 | **53.3** | +0.6 |

Model `urchade/gliner_small-v1` · ngưỡng 0.5 · F1 theo khớp chính xác (exact match) · chạy ngày 06/12/2026. Bảng từng bộ ở [mục 10](#10-kết-quả-chi-tiết-và-nhận-xét).

---

## 2. Tóm tắt nhanh: toàn bộ lệnh theo thứ tự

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

Kết quả nằm ở `logs\tables.txt` và `logs\results.txt`. F1 trung bình phải xấp xỉ **53.3**.

---

## 3. Bài toán và phương pháp

**Named Entity Recognition (NER)** là tìm trong câu các đoạn văn chỉ thực thể (người, tổ chức, địa điểm...). NER truyền thống chỉ nhận diện được tập nhãn cố định lúc huấn luyện. **GLiNER** nhận diện được **nhãn bất kỳ do người dùng đưa vào lúc dự đoán** (zero-shot), bằng một mô hình nhỏ (encoder hai chiều như DeBERTa-v3), thay vì dùng LLM lớn.

**Cách hoạt động (theo paper):**

1. Ghép các tên nhãn và câu cần xử lý thành một chuỗi duy nhất:
   `[ENT] person [ENT] location [ENT] organization [SEP] Alain Farley works at McGill University`
2. Encoder cho ra vector từng token. Vector của mỗi nhãn (tại token `[ENT]`) đi qua một mạng FFN. Vector của mỗi **đoạn (span)** trong câu được tính từ vector hai đầu mút của nó (độ dài span tối đa 12).
3. Điểm khớp giữa nhãn *t* và span (*i*, *j*) là **sigmoid của tích vô hướng** hai vector, hiểu như xác suất span đó thuộc nhãn *t*.
4. Khi dự đoán, chỉ xét các span có điểm **> 0.5**, rồi chọn tham lam các span điểm cao nhất không chồng lấn (với NER phẳng).

```
Nhãn + Câu ──► Encoder (DeBERTa-v3) ──► vector nhãn  ┐
                                    └─► vector span  ┴─► sigmoid(tích vô hướng) ──► lọc > 0.5 ──► thực thể
```

**Ba cấu hình trong paper:** GLiNER-S, -M, -L (DeBERTa-v3 cỡ small, base, large). Nhóm chọn **S** vì phần cứng giới hạn.

---

## 4. Yêu cầu trước khi bắt đầu

| Cần có | Ghi chú |
|---|---|
| Windows (nhóm dùng Windows 11) | Lệnh trong README là PowerShell. Xem ghi chú Linux ở mục 12 |
| **GPU NVIDIA** và driver mới | **Bắt buộc**: `eval.py` của code gốc gọi `.to("cuda:0")`. Nhóm chạy được trên RTX 3050 Laptop 6 GB |
| Python 3.11 | Tải ở python.org, khi cài **tích "Add python.exe to PATH"** |
| Git | Tải ở git-scm.com, cài với tuỳ chọn mặc định |
| Kết nối Internet | Tải PyTorch (~2 GB), model (~600 MB), dữ liệu |
| Thời gian | Cài đặt và tải: tuỳ mạng. Chạy đánh giá 7 bộ: khoảng 1 phút trên máy nhóm |

Kiểm tra GPU và driver trước khi cài PyTorch:

```powershell
nvidia-smi
```

Phải hiện bảng có tên card và dòng `CUDA Version: xx.x` (ở góc trên bên phải). Số này là phiên bản CUDA **cao nhất** driver hỗ trợ. Bản PyTorch bạn cài phải dùng CUDA **không cao hơn** số này, nếu không `torch.cuda.is_available()` sẽ ra `False`. Nếu thấp, cập nhật driver ở nvidia.com/drivers.

---

## 5. Cài đặt môi trường và thư viện

### 5.1. Cấu trúc thư mục làm việc

```
C:\gliner-work\
├── .venv\                  # môi trường ảo Python (tạo ở bước 5.3)
├── nlp-gliner-project\     # repo này
└── GLiNER-official\        # code gốc của tác giả
```

Cấu trúc của **repo này** (`nlp-gliner-project`):

```
nlp-gliner-project\
├── README.md
├── requirements.txt              # thư viện và phiên bản nhóm đã dùng (không gồm torch)
├── .gitignore
└── original_gliner\
    ├── apply_patch.py            # tự động sửa 2 chỗ trong evaluate_ner.py của code gốc
    ├── evaluate_ner_patched.py   # bản evaluate_ner.py đã sửa (để tham khảo)
    ├── count_test.py             # đếm số câu test từng bộ, đối chiếu với paper
    ├── show_sample.py            # in một mẫu thật của bộ dữ liệu
    └── results_small_v1\
        ├── results.txt           # Precision / Recall / F1 từng bộ
        └── tables.txt            # bảng tổng hợp có dòng Average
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

Vào https://pytorch.org/get-started/locally, chọn **Stable → Windows → Pip → Python → CUDA** (chọn bản CUDA phù hợp driver, xem mục 4) rồi chạy lệnh trang đó đưa ra. Nhóm đã dùng:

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

`requirements.txt` ghi phiên bản chính xác các thư viện nhóm đã dùng (không gồm `torch`/`torchvision`, vì phải cài riêng ở bước 5.4). Các phiên bản chính: `gliner` 0.2.30, `transformers` 5.22.2, `huggingface_hub` 2.6.0, `tokenizers` 0.23.3, `numpy` 2.4.6, `sentencepiece` 0.2.3, `protobuf` 7.36.2, `tiktoken` 0.14.0. Các thư viện chính và nơi tải:

| Thư viện | Nguồn | Vai trò |
|---|---|---|
| PyTorch | https://pytorch.org/get-started/locally | Tính toán, chạy trên GPU |
| `gliner` | https://pypi.org/project/gliner/ | Thư viện và model GLiNER |
| `transformers`, `huggingface_hub` | PyPI (được `gliner` kéo theo) | Nạp DeBERTa-v3 và tải model từ Hugging Face |
| `sentencepiece`, `protobuf`, `tiktoken` | PyPI | Đọc từ điển (tokenizer) của DeBERTa-v3. Thiếu sẽ báo lỗi khi nạp model |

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

| Bộ dữ liệu | Số câu test | Đối chiếu với paper |
|---|---|---|
| `CrossNER_AI` | 431 | khớp Bảng 6 |
| `CrossNER_literature` | 416 | khớp Bảng 6 |
| `CrossNER_music` | 465 | khớp Bảng 6 |
| `CrossNER_politics` | 650 | khớp Bảng 6 |
| `CrossNER_science` | 543 | khớp Bảng 6 |
| `mit-movie` | 2442 | paper không ghi |
| `mit-restaurant` | 1520 | paper không ghi |

### 6.4. Chép 7 bộ vào đúng chỗ

`eval.py` mặc định đọc dữ liệu ở `data\ie_data\NER\` **bên trong** thư mục `GLiNER-official`, và chạy **tất cả** thư mục trong đó. Vì vậy chỉ đặt đúng 7 bộ này. Sửa hai dòng đầu cho đúng đường dẫn máy bạn (`$src` là thư mục `NER` vừa giải nén), rồi chạy từ `C:\gliner-work`:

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

Output: mỗi dòng là tên bộ và số câu test. Số của 5 bộ CrossNER phải khớp bảng ở 6.3 (431, 416, 465, 650, 543).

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
eval.py --model <tên model> --log_dir <thư mục log> --data <thư mục dữ liệu>
  │
  ├─ nạp model GLiNER và chuyển lên GPU (cuda:0)
  └─ get_for_all_path(...)  — lặp qua từng thư mục bộ dữ liệu trong --data:
        ├─ đọc test.json và labels.json, đổi sang chỉ số từ bằng process()
        ├─ model.evaluate(câu test, các nhãn trong labels.json, threshold=0.5, batch_size=12)
        └─ ghi P / R / F1 vào results.txt; cuối cùng ghi bảng tổng hợp vào tables.txt
```

Tham số: `--model` mặc định là thư mục `logs/model_12000` (không có sẵn) nên **luôn truyền `--model`**; `--log_dir` là thư mục ghi kết quả; `--data` mặc định `data/ie_data/NER/` (đúng nơi mục 6.4 đặt dữ liệu, nên không cần truyền). Khi chạy `eval.py` từ trong `GLiNER-official`, Python dùng **mã nguồn trong thư mục đó** (không phải bản `gliner` cài bằng pip).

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

Tạm đặt **chỉ `mit-movie`** trong `data\ie_data\NER\` (cất các bộ khác ra chỗ khác), rồi chạy lệnh ở 7.4. Kết quả của nhóm: `mit-movie` **P 50.80%, R 37.35%, F1 43.05%**. Chạy đúng và ra gần số này thì cả môi trường, dữ liệu, bản vá đều ổn. Sau đó đặt đủ 7 bộ để chạy chính thức.

### 7.4. Chạy đánh giá đầy đủ

**Tạo thư mục log trước**, nếu không sẽ báo `FileNotFoundError ... results.txt`. Gõ lệnh thứ hai trên **một dòng duy nhất**:

```powershell
cd C:\gliner-work\GLiNER-official
mkdir logs
python eval.py --model urchade/gliner_small-v1 --log_dir logs
```

- Lần đầu máy tải model (~600 MB). Chạy xong 7 bộ khoảng 1 phút trên máy nhóm.
- Thanh tiến độ cuối phải ghi `7/7`.
- File log được **ghi nối tiếp**. Muốn chạy lại, dùng thư mục log mới (nhớ `mkdir` trước) hoặc xoá log cũ.

---

## 8. Input, output và cách đọc kết quả

**Input:** tên model (`urchade/gliner_small-v1`) và 7 thư mục dữ liệu (mục 6). Với mỗi câu test, model nhận câu cùng toàn bộ nhãn trong `labels.json` của bộ đó và trả về các đoạn thực thể kèm nhãn.

**Output:** hai file trong thư mục `--log_dir`.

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

**Chỉ số:** F1 tính theo **khớp chính xác** (cả ranh giới lẫn loại thực thể phải đúng), theo cách đánh giá của paper. Chạy ở máy khác có thể lệch nhẹ vài phần mười điểm do khác phiên bản thư viện, đó là bình thường.

---

## 9. Quá trình thực nghiệm của nhóm

1. **Chọn cấu hình.** Paper có ba cỡ (S, M, L). Nhóm chọn **S** theo hướng dẫn của giảng viên (chọn cấu hình đơn giản nhất do giới hạn phần cứng).
2. **Chọn dữ liệu.** Dùng 7 bộ OOD ở Bảng 1 của paper, là bộ nhẹ nhất trong các benchmark của paper.
3. **Cài đặt** trên laptop RTX 3050 6 GB. Chạy thử `demo.py` để kiểm tra model nạp được.
4. **Chạy `eval.py`.** Gặp và xử lý các lỗi ở mục 11 (PyTorch bản CPU, thiếu thư viện tokenizer, thiếu thư mục log, hai lỗi trong `evaluate_ner.py`).
5. **Đối chiếu dữ liệu:** số câu test CrossNER khớp Bảng 6 của paper.
6. **Thu kết quả** và so với Bảng 1 (mục 10).
7. **Kiểm tra thêm nguyên nhân lệch** (mục 10): thử tên model khác và bản trọng số cũ hơn của cùng repo.

---

## 10. Kết quả chi tiết và nhận xét

Model `urchade/gliner_small-v1`, ngưỡng 0.5, khớp chính xác. Log gốc: [`original_gliner/results_small_v1/`](original_gliner/results_small_v1/).

| Dataset | Precision | Recall | F1 (nhóm) | F1 (paper) | Lệch |
|---|---|---|---|---|---|
| MIT Movie | 50.80 | 37.35 | 43.05 | 46.9 | −3.8 |
| MIT Restaurant | 36.23 | 26.51 | 30.61 | 33.3 | −2.7 |
| CrossNER AI | 49.06 | 50.50 | 49.77 | 50.7 | −0.9 |
| CrossNER Literature | 65.56 | 60.23 | 62.78 | 60.0 | +2.8 |
| CrossNER Music | 66.45 | 65.90 | 66.17 | 60.9 | +5.3 |
| CrossNER Politics | 63.75 | 64.31 | 64.03 | 61.5 | +2.5 |
| CrossNER Science | 57.23 | 56.77 | 57.00 | 55.6 | +1.4 |
| **Trung bình** | | | **53.3** | **52.7** | **+0.6** |

**Nhận xét**

- Trung bình F1 sát paper. Từng bộ lệch từ −3.8 đến +5.3 điểm, có bộ cao hơn, có bộ thấp hơn.
- Ở hai bộ MIT, Recall thấp hơn Precision rõ rệt: model **bỏ sót** nhiều thực thể hơn là đoán nhầm.
- **Nguyên nhân độ lệch chưa được kiểm chứng.** Nhóm đã thử:
  - tên model `urchade/gliner_small`: kết quả **giống hệt**;
  - bản trọng số cũ hơn của `gliner_small-v1` (664 MB): trung bình **50.7**. Hai checkpoint công khai chênh nhau 2.6 điểm, cùng cỡ với độ lệch so với paper. Nhóm cho rằng khác biệt có thể đến từ checkpoint hoặc phiên bản thư viện, nhưng **chưa xác nhận được**.
- Nhóm cũng chạy thử GLiNER-M và GLiNER-L cục bộ (F1 trung bình 54.2 và 59.5; paper: 55.4 và 60.9). Thứ tự S < M < L giống paper. Log của hai cỡ này không đưa vào repo.

---

## 11. Lỗi thường gặp

Đây là các lỗi nhóm đã gặp thật khi chạy trên Windows.

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `running scripts is disabled` khi `activate` | PowerShell chặn script | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, rồi `activate` lại |
| `torch.cuda.is_available()` ra `False`, phiên bản có `+cpu` | Cài nhầm PyTorch bản CPU | Gỡ `torch`, cài lại bản CUDA theo pytorch.org; cập nhật driver NVIDIA nếu driver quá cũ so với bản CUDA |
| `ValueError: tiktoken is required ...` hoặc báo thiếu `protobuf` khi nạp model | Thiếu thư viện đọc tokenizer | `pip install sentencepiece protobuf tiktoken` |
| `FileNotFoundError: ... results.txt` | Thư mục `--log_dir` chưa tồn tại | `mkdir <tên-thư-mục-log>` trước khi chạy |
| `eval.py: error: argument --data: expected one argument` | Dòng lệnh bị ngắt xuống dòng khi dán | Gõ cả lệnh trên **một dòng**, hoặc bỏ `--data` vì đã có mặc định |
| `ZeroDivisionError` trong `evaluate_ner.py` | Hai lỗi của code gốc (mục 7.2) | Chạy `apply_patch.py` |
| `'python' is not recognized` hoặc thiếu module | Chưa bật môi trường ảo | Chạy lại `.venv\Scripts\activate` (đầu dòng phải có `(.venv)`) |
| `Repository Not Found` khi tải model | Sai tên model | Dùng đúng `urchade/gliner_small-v1` |

---

## 12. Hạn chế

- Từng bộ lệch nhẹ so với paper, nguyên nhân chưa xác định (mục 10).
- Repo gốc đã cập nhật checkpoint trên Hugging Face sau khi paper công bố, nên chạy lại ở thời điểm khác có thể thu được số hơi khác.
- `eval.py` bắt buộc dùng GPU NVIDIA.
- **Linux/macOS:** nhóm chưa chạy. Theo đọc code, trên Linux lỗi nhận sai tên bộ (7.2, mục 1) không xảy ra nhưng lỗi chia cho 0 (mục 2) vẫn xảy ra, nên vẫn cần chạy `apply_patch.py`. Lệnh kích hoạt môi trường ảo là `source .venv/bin/activate`, và dấu `\` trong đường dẫn đổi thành `/`.
- Chưa có notebook (Colab/Kaggle). Kaggle cần xác minh số điện thoại để bật GPU và Internet.
- Chỉ đánh giá checkpoint có sẵn, **chưa huấn luyện lại**.
- Các lệnh trong README được viết từ quá trình chạy thật của nhóm nhưng **chưa được kiểm tra lại từ đầu trên một máy sạch**.

---

## 13. Ghi nhận nguồn và thành viên

- **Code đánh giá và model:** [urchade/GLiNER](https://github.com/urchade/GLiNER). Thư mục `original_gliner/` chỉ chứa các script phụ trợ và bản vá nhỏ của nhóm.
- **Checkpoint** `urchade/gliner_small-v1` (Hugging Face): giấy phép **CC BY-NC 4.0**, chỉ dùng phi thương mại.
- **Dữ liệu:** IE INSTRUCTIONS (InstructUIE, Wang et al., 2023); các bộ gốc: CrossNER, MIT Movie, MIT Restaurant. Repo này **không** chứa dữ liệu.

**Thành viên nhóm**

| Thành viên | MSSV |
|---|---|
| Huỳnh Tấn Kiệt | 24520900 |
| Nguyễn Chí Khanh | 24520789 |
| Nguyễn Thanh Hoàng Lâm | 24520935 |
| Nguyễn Nhật Linh | 24520964 |
