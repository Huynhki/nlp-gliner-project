"""Đếm số câu test của từng bộ dữ liệu để đối chiếu với Bảng 6 của paper.

Cách dùng:
    python count_test.py                       # mặc định GLiNER-official\\data\\ie_data\\NER
    python count_test.py D:\\duong\\dan\\NER
Paper (Bảng 6): CrossNER_AI 431, literature 416, music 465, politics 650, science 543.
"""
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join("GLiNER-official", "data", "ie_data", "NER")
for name in sorted(os.listdir(root)):
    p = os.path.join(root, name, "test.json")
    if not os.path.isfile(p):
        continue
    with open(p, encoding="utf-8") as f:
        try:
            n = len(json.load(f))
        except Exception:
            f.seek(0)
            n = sum(1 for _ in f)
    print(name, n)
