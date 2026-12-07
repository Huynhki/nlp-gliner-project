import json, os
root = r"C:\GLiNER-official\data\ie_data\NER"
for name in sorted(os.listdir(root)):
    p = os.path.join(root, name, "test.json")
    with open(p, encoding="utf-8") as f:
        try:
            n = len(json.load(f))
        except Exception:
            f.seek(0)
            n = sum(1 for _ in f)
    print(name, n)