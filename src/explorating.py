import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.cleaning import load_data

def load_and_explore(file_path='data/insurance.csv'):
    """Muat data dan lakukan analisis eksplorasi data."""
    df = load_data(file_path)
    print("Bentuk dataset:", df.shape)
    print("\nTipe data:")
    print(df.dtypes)
    print("\nStatistik ringkasan:")
    print(df.describe())
    return df

def visualize_distributions(df):
    """Visualisasikan distribusi fitur numerik."""
    numerical_cols = ['age', 'bmi', 'children', 'charges']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for i, col in enumerate(numerical_cols):
        ax = axes[i//2, i%2]
        sns.histplot(df[col], ax=ax, kde=True)
        ax.set_title(f'Distribusi {col}')
    plt.tight_layout()
    plt.show()

def visualize_correlations(df):
    """Visualisasikan korelasi antara fitur."""
    # Encode kategorikal untuk korelasi
    df_encoded = df.copy()
    df_encoded['sex'] = df_encoded['sex'].map({'male': 1, 'female': 0})
    df_encoded['smoker'] = df_encoded['smoker'].map({'yes': 1, 'no': 0})
    df_encoded['region'] = pd.Categorical(df_encoded['region']).codes

    plt.figure(figsize=(10, 8))
    sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm')
    plt.title('Matriks Korelasi')
    plt.show()

def visualize_categorical(df):
    """Visualisasikan fitur kategorikal."""
    categorical_cols = ['sex', 'smoker', 'region']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, col in enumerate(categorical_cols):
        ax = axes[i]
        sns.countplot(x=col, data=df, ax=ax)
        ax.set_title(f'Jumlah {col}')
    plt.tight_layout()
    plt.show()

def explore_relationships(df):
    """Jelajahi hubungan antara fitur dan target."""
    # Charges vs Age
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='age', y='charges', data=df, hue='smoker')
    plt.title('Charges vs Age (diberi warna oleh smoker)')
    plt.show()

    # Charges vs BMI
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='bmi', y='charges', data=df, hue='smoker')
    plt.title('Charges vs BMI (diberi warna oleh smoker)')
    plt.show()

    # Boxplot of charges by region
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='region', y='charges', data=df)
    plt.title('Charges berdasarkan Region')
    plt.show()

def perform_eda(file_path='data/insurance.csv'):
    """Analisis eksplorasi data lengkap."""
    df = load_and_explore(file_path)
    visualize_distributions(df)
    visualize_correlations(df)
    visualize_categorical(df)
    explore_relationships(df)
    print("Analisis Eksplorasi Data selesai.")

if __name__ == "__main__":
    perform_eda()
