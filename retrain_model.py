import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("1. 데이터 로드...")
df = pd.read_csv('hotel_reservation.csv')

# 2. 계절(season) 파생 변수 생성 함수
def get_season(month):
    if month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    elif month in [9, 10, 11]:
        return 'Fall'
    else:
        return 'Winter'

if 'arrival_month' in df.columns and 'season' not in df.columns:
    df['season'] = df['arrival_month'].apply(get_season)
    print("계절 파생변수 생성 완료")

# 3. Booking_ID 삭제
if 'Booking_ID' in df.columns:
    df.drop('Booking_ID', axis=1, inplace=True)
    print("'Booking_ID' 삭제 완료")

# 4. 타겟 변수 매핑
if 'booking_status' in df.columns and not pd.api.types.is_numeric_dtype(df['booking_status']):
    df['booking_status'] = df['booking_status'].map({'Canceled': 1, 'Not_Canceled': 0})
    print("타겟 변수 매핑 완료")

# 5. One-Hot Encoding
cat_cols = [col for col in df.select_dtypes(exclude=[np.number]).columns if col != 'booking_status']
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
print("원핫 인코딩 완료. Total columns:", len(df.columns))

# 6. X, y 분리
target = 'booking_status'
X = df.drop(target, axis=1)
y = df[target]

# 7. StandardScaler 피팅
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_df = pd.DataFrame(X_scaled, columns=X.columns)

# 8. Train/Test 분할
X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)

# 9. RandomForest 모델 학습
print("RandomForestClassifier 학습 시작...")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

score = rf_model.score(X_test, y_test)
print(f"모델 테스트 정확도: {score:.4f}")

# 10. pickle 파일로 저장
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("scaler.pkl 저장 완료")

with open('hotel_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("hotel_model.pkl 저장 완료")
