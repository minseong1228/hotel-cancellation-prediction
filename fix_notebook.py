import json

# 노트북 파일 읽기
notebook_path = r"c:\Users\dlals\OneDrive\바탕 화면\AI_project\프로젝트2\hotel_eda.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# 셀 내용 확인 및 수정
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        source = "".join(cell.get("source", []))
        
        # 셀 9 (인코딩 셀) 수정
        if "cat_cols = df.select_dtypes(exclude=[np.number]).columns" in source and "pd.get_dummies(df, columns=cat_cols" in source:
            print(f"셀 {i}: 인코딩 셀 발견 - 수정 중...")
            new_source = [
                "# 3. 데이터 인코딩 (Encoding)\n",
                "# 타겟 변수(booking_status)는 0과 1로 변환하고, 나머지 범주형 변수는 One-Hot Encoding을 적용합니다.\n",
                "\n",
                "# Booking_ID 컬럼 삭제 (식별자로 모델링에 불필요)\n",
                "if 'Booking_ID' in df.columns:\n",
                "    df.drop('Booking_ID', axis=1, inplace=True)\n",
                "    print(\"### 'Booking_ID' 컬럼 삭제 완료\")\n",
                "\n",
                "# 타겟 변수 매핑 (Canceled -> 1, Not_Canceled -> 0)\n",
                "# booking_status를 먼저 분리하여 get_dummies 대상에서 제외\n",
                "if 'booking_status' in df.columns and not pd.api.types.is_numeric_dtype(df['booking_status']):\n",
                "    df['booking_status'] = df['booking_status'].map({'Canceled': 1, 'Not_Canceled': 0})\n",
                "\n",
                "# 나머지 범주형 변수 One-Hot Encoding (타겟 변수 booking_status는 제외)\n",
                "cat_cols = [col for col in df.select_dtypes(exclude=[np.number]).columns if col != 'booking_status']\n",
                "df = pd.get_dummies(df, columns=cat_cols, drop_first=True)\n",
                "\n",
                "print(\"### 인코딩 완료\")\n",
                "display(df.head())"
            ]
            cell["source"] = new_source
            # 이전 출력 초기화
            cell["outputs"] = []
            cell["execution_count"] = None
            print("  -> 인코딩 셀 수정 완료")

        # 셀 10 (스케일링/분할 셀) 수정
        elif "Error: Target variable 'booking_status' not found" in source or \
             ("target = 'booking_status'" in source and "if target in df.columns" in source):
            print(f"셀 {i}: 스케일링/분할 셀 발견 - 수정 중...")
            new_source = [
                "# 4. 데이터 스케일링 (Scaling) 및 분할 (Splitting)\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.model_selection import train_test_split\n",
                "\n",
                "# X, y 분리\n",
                "target = 'booking_status'\n",
                "X = df.drop(target, axis=1)\n",
                "y = df[target]\n",
                "\n",
                "# 스케일링 (StandardScaler)\n",
                "scaler = StandardScaler()\n",
                "X_scaled = scaler.fit_transform(X)\n",
                "X_df = pd.DataFrame(X_scaled, columns=X.columns)\n",
                "\n",
                "# 학습/테스트 데이터 분할 (8:2)\n",
                "X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)\n",
                "\n",
                "print(\"### 데이터 스케일링 및 분할 완료\")\n",
                "print(f\"Train set shape: {X_train.shape}\")\n",
                "print(f\"Test set shape: {X_test.shape}\")\n",
                "print(\"\\n### 전처리된 데이터 상위 5개 행\")\n",
                "display(X_train.head())"
            ]
            cell["source"] = new_source
            # 이전 출력 초기화
            cell["outputs"] = []
            cell["execution_count"] = None
            print("  -> 스케일링/분할 셀 수정 완료")

# 수정된 노트북 저장
with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=4)

print("\n✅ 노트북 수정 완료!")
print("노트북을 다시 열고 셀 9와 10을 순서대로 실행하세요.")
