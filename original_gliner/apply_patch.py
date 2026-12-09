"""Áp dụng 2 chỉnh sửa vào gliner/evaluation/evaluate_ner.py của repo gốc urchade/GLiNER.

Cách dùng (chạy từ thư mục làm việc, có môi trường ảo hoặc không đều được):
    python nlp-gliner-project/original_gliner/apply_patch.py GLiNER-official

Hai chỉnh sửa:
  1. Lấy tên bộ dữ liệu bằng os.path.basename(...) thay vì cắt chuỗi theo dấu "/"
     (trên Windows đường dẫn dùng "\\" nên tên bộ bị sai và không khớp danh sách zero-shot).
  2. Tránh ZeroDivisionError khi tính trung bình của nhóm bộ dữ liệu bị trống
     (nhóm chỉ chạy 7 bộ zero-shot nên nhóm "các bộ khác" trống).
Script chạy lại nhiều lần vẫn an toàn (không vá chồng).
"""
import pathlib
import sys

repo = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "GLiNER-official")
target = repo / "gliner" / "evaluation" / "evaluate_ner.py"
if not target.is_file():
    sys.exit(f"Không tìm thấy {target}. Kiểm tra lại đường dẫn tới thư mục GLiNER-official.")

text = target.read_text(encoding="utf-8")

PATCHES = [
    ('data_name = path.split("/")[-1]',
     'data_name = os.path.basename(os.path.normpath(path))'),
    ('/ len(all_results)',
     '/ max(len(all_results), 1)'),
    ('/ len(zero_shot_benc_results)',
     '/ max(len(zero_shot_benc_results), 1)'),
]

changed = False
for old, new in PATCHES:
    if old in text:
        text = text.replace(old, new)
        changed = True
        print("ĐÃ VÁ         :", old, "->", new)
    elif new in text:
        print("ĐÃ VÁ TRƯỚC ĐÓ:", new)
    else:
        print("KHÔNG TÌM THẤY:", old, "(repo gốc có thể đã đổi code, hãy sửa tay)")

if changed:
    target.write_text(text, encoding="utf-8")
    print("Đã ghi", target)
