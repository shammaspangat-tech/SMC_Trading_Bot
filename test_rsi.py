import pandas as pd
from ta_replacement import RSIIndicator

df = pd.read_csv("xauusd_60d_5m.csv")

df["close"] = pd.to_numeric(df["close"])

rsi_indicator = RSIIndicator(
    close=df["close"],
    window=14
)

df["rsi"] = rsi_indicator.rsi()

print(df[["close", "rsi"]].tail())