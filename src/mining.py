import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from src.cleaning import clean_data

def prepare_data(df):
    """Persiapkan data untuk pemodelan."""
    X = df.drop('charges', axis=1)
    y = df['charges']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def train_linear_regression(X_train, y_train):
    """Latih model Regresi Linear."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train):
    """Latih model Random Forest."""
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluasi model."""
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Mean Squared Error: {mse}")
    print(f"R-squared: {r2}")
    return mse, r2

def feature_importance(model, X_train):
    """Dapatkan pentingnya fitur untuk Random Forest."""
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        features = X_train.columns
        feat_importance = pd.DataFrame({'feature': features, 'importance': importance})
        feat_importance = feat_importance.sort_values('importance', ascending=False)
        print("\nPentingnya Fitur:")
        print(feat_importance)
        return feat_importance

def perform_data_mining():
    """Pipeline data mining lengkap."""
    df = clean_data()
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Linear Regression
    print("Melatih Regresi Linear...")
    lr_model = train_linear_regression(X_train, y_train)
    print("Hasil Regresi Linear:")
    evaluate_model(lr_model, X_test, y_test)

    # Random Forest
    print("\nMelatih Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    print("Hasil Random Forest:")
    evaluate_model(rf_model, X_test, y_test)

    # Feature Importance
    feature_importance(rf_model, X_train)

    print("Data Mining selesai.")

if __name__ == "__main__":
    perform_data_mining()
