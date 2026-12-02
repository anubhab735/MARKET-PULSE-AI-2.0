
from modules.stock_data import get_stock_data, get_company_options
from modules.train_models import train_and_compare_models


def prepare_dataset(stock_data):

    df = stock_data[["Close"]].copy()

    for i in range(1, 6):
        df[f"Lag_{i}"] = df["Close"].shift(i)

    df = df.dropna()

    if len(df) < 50:
        raise ValueError("Not enough historical data.")

    X = df.drop(columns=["Close"])
    y = df["Close"]

    split = int(len(df) * 0.80)

    return {
        "X_train": X.iloc[:split],
        "X_test": X.iloc[split:],
        "y_train": y.iloc[:split],
        "y_test": y.iloc[split:]
    }


def main():

    print("\nMARKETPULSE AI - FOUR MODEL COMPARISON")

    market = input("Enter market (India/USA): ").strip()

    if market.lower() not in ["india", "usa"]:
        print("Please enter India or USA.")
        return

    market = "India" if market.lower() == "india" else "USA"

    companies = get_company_options(market)

    company = input("Enter exact company name: ").strip()

    if company not in companies:
        print("Company not found. Check the exact company name.")
        return

    period = input("Enter period (1y/2y/5y): ").strip()

    if period not in ["1y", "2y", "5y"]:
        period = "5y"

    print("\nDownloading stock data...")

    stock_data = get_stock_data(company, period, market)

    print("Preparing training and testing data...")

    dataset = prepare_dataset(stock_data)

    print("\nTraining four algorithms. Please wait...")

    result = train_and_compare_models(dataset)

    print("\n========== MODEL PERFORMANCE ==========")
    print(result["comparison"].to_string(index=False))

    print("\nBEST MODEL:", result["best_model"])

    result["comparison"].to_csv(
        "model_comparison_results.csv",
        index=False
    )

    result["predictions"].to_csv(
        "model_predictions.csv"
    )

    print("\nComparison saved successfully!")
    print("Created: model_comparison_results.csv")
    print("Created: model_predictions.csv")


if __name__ == "__main__":
    main()
