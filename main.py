from src.cleaning import clean_data
from src.explorating import perform_eda
from src.mining import perform_data_mining

def main():
    """Fungsi utama untuk menjalankan seluruh pipeline analisis data."""
    print("Memulai Pipeline Analisis Data...")

    # Langkah 1: Pembersihan Data
    print("\n1. Pembersihan Data")
    cleaned_df = clean_data()

    # Langkah 2: Analisis Eksplorasi Data
    print("\n2. Analisis Eksplorasi Data")
    perform_eda()

    # Langkah 3: Data Mining
    print("\n3. Data Mining")
    perform_data_mining()

    print("\nPipeline Analisis Data Selesai!")

if __name__ == "__main__":
    main()
