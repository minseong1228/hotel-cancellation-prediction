import pickle
import pandas as pd
import numpy as np

# 모델 로드
with open("hotel_model.pkl", "rb") as f:
    model = pickle.load(f)

# 스케일러 로드
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

print("=== 모델 정보 ===")
print(type(model))
print()

# 모델에서 feature 이름 추출 시도
if hasattr(model, 'feature_names_in_'):
    print("Feature names:", list(model.feature_names_in_))
elif hasattr(model, 'feature_importances_'):
    print("Feature importances shape:", model.feature_importances_.shape)
    print("Number of features:", len(model.feature_importances_))

print()
print("=== 스케일러 정보 ===")
print(type(scaler))
if hasattr(scaler, 'feature_names_in_'):
    print("Scaler feature names:", list(scaler.feature_names_in_))
if hasattr(scaler, 'mean_'):
    print("Mean values:", scaler.mean_)
    print("Number of features:", len(scaler.mean_))
if hasattr(scaler, 'n_features_in_'):
    print("n_features_in_:", scaler.n_features_in_)

print()
print("=== CSV 데이터 확인 ===")
df = pd.read_csv("hotel_reservation.csv")
print("Columns:", list(df.columns))
print("Shape:", df.shape)
print(df.dtypes)
print()
print("Numeric stats:")
print(df.describe())
