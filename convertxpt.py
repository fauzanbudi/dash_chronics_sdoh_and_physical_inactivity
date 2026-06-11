from pathlib import Path
import pandas as pd

# Input XPT file
xpt_file = Path("/Users/fauzan/ucla_mdsh/dash_chronics_sdoh_and_physical_inactivity/LLCP2024.XPT")

# Read SAS Transport (XPT) file
df = pd.read_sas(xpt_file, format="xport")

# Output Parquet file with same name in same directory
parquet_file = xpt_file.with_suffix(".parquet")

# Save as Parquet
df.to_parquet(parquet_file, index=False)

print(f"Successfully converted:")
print(f"Input : {xpt_file}")
print(f"Output: {parquet_file}")
print(f"Rows  : {len(df):,}")
print(f"Cols  : {len(df.columns):,}")