import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(file_path='data/insurance.csv'):
    """Muat dataset asuransi."""
    df = pd.read_csv(file_path, on_bad_lines='skip')
    return df

def check_missing_values(df):
    """Periksa nilai hilang dalam dataset."""
    print("Nilai hilang per kolom:")
    print(df.isnull().sum())
    return df

def handle_missing_values(df):
    """Tangani nilai hilang: hapus atau imputasi."""
    # Untuk dataset ini, asumsikan tidak ada nilai hilang berdasarkan pemeriksaan awal, tetapi tambahkan logika jika diperlukan
    # Jika ada nilai hilang, kita bisa imputasi dengan mean untuk numerik, mode untuk kategorikal
    # Contoh: df['bmi'].fillna(df['bmi'].mean(), inplace=True)
    return df

def encode_categorical(df):
    """Encode variabel kategorikal."""
    le = LabelEncoder()
    df['sex'] = le.fit_transform(df['sex'])  # male=1, female=0
    df['smoker'] = le.fit_transform(df['smoker'])  # yes=1, no=0
    df['region'] = le.fit_transform(df['region'])  # encode regions
    return df

def scale_numerical(df):
    """Skalakan fitur numerik."""
    scaler = StandardScaler()
    numerical_cols = ['age', 'bmi', 'children', 'charges']
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    return df

def clean_data(file_path='data/insurance.csv'):
    """Pipeline pembersihan data lengkap."""
    df = load_data(file_path)
    df = check_missing_values(df)
    df = handle_missing_values(df)
    df = encode_categorical(df)
    df = scale_numerical(df)
    print("Pembersihan data selesai.")
    return df

if __name__ == "__main__":
    cleaned_df = clean_data()
    print(cleaned_df.head())
