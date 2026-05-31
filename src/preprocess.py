def clean_data(df):
    # Forward fill → then fill remaining with 0
    df = df.ffill().fillna(0)
    return df