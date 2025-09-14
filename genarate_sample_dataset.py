import pandas as pd
import random

# Define the number of records you want to generate
num_records = 100

# Generate data for each column
customer_ids = [f"C{str(i).zfill(4)}" for i in range(1, num_records + 1)]
ages = [random.randint(18, 70) for _ in range(num_records)]
incomes = [random.randint(25000, 120000) for _ in range(num_records)]
shopping_habits = [random.choice(["Frequent", "Occasional"]) for _ in range(num_records)]

# Create a DataFrame
data = {
    "CustomerID": customer_ids,
    "Age": ages,
    "Income": incomes,
    "Shopping_Habits": shopping_habits
}

df = pd.DataFrame(data)

# Save to CSV
csv_file = "retail_dataset.csv"
df.to_csv(csv_file, index=False)

# Show the first few rows of the dataset to verify
print(df.head())