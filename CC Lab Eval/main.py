import pandas as pd
import numpy as np

# First part: Read CSV and display basic statistics
df = pd.read_csv('employee.csv')

print(df)
print(df.shape)
print(df.describe())

# Second part: Calculate average salary
avg_sal = np.mean(df['salary'])
print("Average Salary:", avg_sal)

# Third part: Calculate 10% bonus
df['bonus'] = df['salary'] * 0.10
print(df)

# Fourth part: Display employees with experience greater than 5 years
experienced_employees = df[df['experience'] > 5]
print(experienced_employees)

# Fifth part: Find third highest distinct salary
third_highest_sal = df['salary'].drop_duplicates().nlargest(3).iloc[-1]
print("Third Highest Salary:", third_highest_sal)