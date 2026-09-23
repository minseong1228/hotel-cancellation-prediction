import json

notebook_path = r"c:\Users\dlals\OneDrive\바탕 화면\AI_project\프로젝트2\hotel_eda.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        source = "".join(cell.get("source", []))
        if "cat_cols = [col for col in df.select_dtypes" in source:
            print(f"Cell {i}: Encoding cell FIXED OK")
            print(source[:300])
            print("---")
        if "X_train, X_test, y_train, y_test" in source and "if target in df.columns" not in source:
            print(f"Cell {i}: Splitting cell FIXED OK")
            print(source[:300])
            print("---")
        if "Error: Target variable" in source:
            print(f"Cell {i}: NOT YET FIXED - old splitting cell still present")
