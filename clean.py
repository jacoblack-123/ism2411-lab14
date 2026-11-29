import pandas as pd

# SELF-ASSESSMENT

# 1. The most ambiguous cleaning decision is whether to drop missing data or fill it. I would want to know how important the missing information is.

# 2. My comments explain why I made each cleaning decision. I used the mean to fill missing number values because it allows me to keep useful records. I dropped rows missing essential identifiers because those records cannot be identified.

# 3. After running describe(), I noticed that the dataset contains unusual values, including negative revenues and extremely high quantities. Negative revenue can represent customer returns, while unusually high quantities may represent incorrect placeholder entries.



# EXERCISE 1: INSPECT DATA

df = pd.read_csv("data/messy_sales.csv")

print("\n--- EXERCISE 1: ORIGINAL DATA ---")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nOriginal shape:")
print(df.shape)

# Data quality issues to investigate:
# 1. Some columns have missing values.
# 2. Some columns may have incorrect data types.
# 3. Date and price columns may contain inconsistent formats.


# EXERCISE 2: STANDARDIZE COLUMN NAMES

df.columns = df.columns.str.lower().str.replace(" ", "_")

print("\n--- EXERCISE 2: UPDATED COLUMN NAMES ---")
print(df.columns.tolist())


# EXERCISE 3: HANDLE MISSING VALUES

print("\n--- EXERCISE 3: HANDLE MISSING VALUES ---")

print("Shape before cleaning:", df.shape)

# Drop rows missing essential identifiers because orders
# cannot be properly identified without an order ID or date.
df = df.dropna(subset=["order_id", "order_date"])

# Remove dollar signs and commas before converting prices.
# This allows prices to be treated as numerical values.
df["unit_price"] = (
    df["unit_price"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")

# Convert quantity to numeric so missing values can be filled.
df["quantity_sold"] = pd.to_numeric(
    df["quantity_sold"], errors="coerce"
)

# Fill missing numerical values with their column means.
# This preserves otherwise useful records.
for column in ["unit_price", "quantity_sold"]:
    df[column] = df[column].fillna(df[column].mean())

print("Shape after dropping missing identifiers:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# EXERCISE 4: FIX DATA TYPES

print("\n--- EXERCISE 4: FIX DATA TYPES ---")

# Convert order dates to datetime.
# format="mixed" allows pandas to recognize different
# date formats in the same column.
df["order_date"] = pd.to_datetime(
    df["order_date"], errors="coerce", format="mixed"
)

# Count invalid dates that became NaT.
print("Dates converted to NaT:", df["order_date"].isna().sum())

# Remove rows with invalid dates because order_date
# is an essential identifier for this assignment.
df = df.dropna(subset=["order_date"])

# Convert unit_price to float.
df["unit_price"] = df["unit_price"].astype(float)

# Convert quantity_sold to integer.
df["quantity_sold"] = df["quantity_sold"].astype(int)

# Calculate revenue for each order.
df["revenue"] = (
    df["unit_price"] * df["quantity_sold"]
).round(2)

print("\nUpdated data types:")
print(df.dtypes)


# EXERCISE 5: CHECK DUPLICATES

print("\n--- EXERCISE 5: CHECK DUPLICATES ---")

print("Duplicate rows:", df.duplicated().sum())

# Remove duplicate rows to prevent counting the same
# sales transaction more than once.
df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)


# EXERCISE 6: DESCRIBE DATA

print("\n--- EXERCISE 6: DESCRIBE DATA ---")

print(df.describe())

# Suspicious statistics to investigate:
# 1. Negative revenue can represent customer returns.
#    These values are legitimate and should be kept.
#
# 2. A quantity_sold value of 9,999 is an unrealistic
#    placeholder rather than a legitimate sales quantity.
#    These rows should be removed.

# Remove incorrect placeholder quantities.
df = df[df["quantity_sold"] != 9999]

print("\nShape after removing placeholder quantities:")
print(df.shape)

# Keep negative revenues because they represent real returns.


# EXERCISE 7: SAVE CLEANED DATA

print("\n--- EXERCISE 7: SAVE CLEANED DATA ---")

# Export the cleaned dataset without the index.
df.to_csv("data/clean_sales.csv", index=False)

print("Cleaned CSV successfully saved!")

# Reload the CSV and inspect the data.
df_check = pd.read_csv("data/clean_sales.csv")

print("\nReloaded CSV information:")
df_check.info()

# Reload the CSV with order_date parsed as datetime.
df_check = pd.read_csv(
    "data/clean_sales.csv",
    parse_dates=["order_date"]
)

print("\nReloaded CSV with corrected date type:")
df_check.info()

print("\nFinal cleaned dataset shape:")
print(df_check.shape)