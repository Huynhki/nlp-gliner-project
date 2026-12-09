"""In thông tin và một mẫu thật của một bộ dữ liệu để người đọc hiểu định dạng.

Cách dùng:
    python show_sample.py                      # mặc định bộ mit-movie
    python show_sample.py CrossNER_AI          # bộ khác
    python show_sample.py mit-movie D:\\duong\\dan\\NER   # thư mục NER ở chỗ khác
"""
import json
import os
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "mit-movie"
root = sys.argv[2] if len(sys.argv) > 2 else os.path.join("GLiNER-official", "data", "ie_data", "NER")
folder = os.path.join(root, name)

with open(os.path.join(folder, "test.json"), encoding="utf-8") as f:
    test = json.load(f)
with open(os.path.join(folder, "labels.json"), encoding="utf-8") as f:
    labels = json.load(f)

print("Bộ dữ liệu     :", name)
print("Số câu test    :", len(test))
print("Số nhãn        :", len(labels))
print("Các nhãn       :", labels)
print("\nCâu test đầu tiên (nguyên bản trong test.json):")
print(json.dumps(test[0], ensure_ascii=False, indent=2))

# (tuỳ chọn) dạng sau khi code gốc xử lý. Cần chạy từ thư mục GLiNER-official với môi trường đã cài torch.
try:
    sys.path.insert(0, os.path.join(root, "..", "..", ".."))
    from gliner.evaluation.evaluate_ner import process
    print("\nSau khi xử lý bởi process() của code gốc:")
    print(process(test[0]))
except Exception as e:
    print("\n(Bỏ qua phần process():", type(e).__name__, ")")
