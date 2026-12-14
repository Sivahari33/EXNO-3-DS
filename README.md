## EXNO-3-DS

# AIM:
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

# ALGORITHM:
STEP 1:Read the given Data.
STEP 2:Clean the Data Set using Data Cleaning Process.
STEP 3:Apply Feature Encoding for the feature in the data set.
STEP 4:Apply Feature Transformation for the feature in the data set.
STEP 5:Save the data to the file.

# FEATURE ENCODING:
1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.
2. Label Encoding
Label encoding is a simple and straight forward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called Label.
3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in the only log(base 2)ⁿ features.
4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

# Methods Used for Data Transformation:
  # 1. FUNCTION TRANSFORMATION
• Log Transformation
• Reciprocal Transformation
• Square Root Transformation
• Square Transformation
  # 2. POWER TRANSFORMATION
• Boxcox method
• Yeojohnson method

# CODING AND OUTPUT:
```

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from google.colab import files
import io
import zipfile

print("UPLOAD 1: Encoding Data.csv")
f1 = files.upload()
df1 = pd.read_csv(io.BytesIO(next(iter(f1.values()))))

print("UPLOAD 2: data.csv")
f2 = files.upload()
df2 = pd.read_csv(io.BytesIO(next(iter(f2.values()))))

print("UPLOAD 3: Data_to_Transform.csv")
f3 = files.upload()
df3 = pd.read_csv(io.BytesIO(next(iter(f3.values()))))

print("\nALL THREE DATASETS LOADED SUCCESSFULLY")

def fill_missing(df):
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode = df[col].mode()
                df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    return df

def encode_dataset(df, preserve=None):
    df = fill_missing(df)
    preserve = preserve or []

    for col in df.columns:
        if col in preserve:
            continue

        if df[col].dtype == "object" or str(df[col].dtype) == "category":
            values = df[col].dropna().unique()

            if len(values) <= 2:
                categories = sorted(values, key=lambda x: str(x))
                mapping = {value: i for i, value in enumerate(categories)}
                df[col] = df[col].map(mapping)

            elif "ord" in col.lower():
                categories = sorted(values, key=lambda x: str(x))
                df[col] = pd.Categorical(
                    df[col], categories=categories, ordered=True
                ).codes

            else:
                df = pd.get_dummies(
                    df, columns=[col], prefix=col, dtype=int
                )

    return df

# DATASET 1: FEATURE ENCODING
print("\nDATASET 1: ENCODING DATA")
print("Original shape:", df1.shape)

encoded1 = encode_dataset(df1)

print("\nEncoded Dataset:")
display(encoded1.head())

# DATASET 2: FEATURE ENCODING
print("\nDATASET 2: DATA.CSV")
print("Original shape:", df2.shape)

encoded2 = encode_dataset(df2, preserve=["id", "Target"])

print("\nEncoded Dataset:")
display(encoded2.head())

# DATASET 3: FEATURE TRANSFORMATION
print("\nDATASET 3: DATA TO TRANSFORM")

df3 = fill_missing(df3)
transformed = df3.copy()

for col in transformed.select_dtypes(include=np.number).columns:
    values = transformed[col].astype(float)
    skewness = values.skew()

    if skewness > 0.5:
        if skewness > 1:
            transformed[col] = np.log1p(values - values.min())
        else:
            transformed[col] = np.sqrt(values - values.min())

    elif skewness < -0.5:
        reflected = values.max() - values
        if skewness < -1:
            transformed[col] = np.log1p(reflected)
        else:
            transformed[col] = np.sqrt(reflected)

print("\nTransformed Dataset:")
display(transformed.head())

# SKEWNESS COMPARISON
before_skew = df3.select_dtypes(include=np.number).skew()
after_skew = transformed.select_dtypes(include=np.number).skew()

skew_comparison = pd.DataFrame({
    "Before Transformation": before_skew,
    "After Transformation": after_skew
})

print("\nSKEWNESS COMPARISON:")
display(skew_comparison)

# COMBINED VISUALIZATION
numeric_cols = df3.select_dtypes(include=np.number).columns

fig, axes = plt.subplots(
    len(numeric_cols), 2,
    figsize=(12, 4 * len(numeric_cols))
)

if len(numeric_cols) == 1:
    axes = np.array([axes])

for i, col in enumerate(numeric_cols):
    sns.histplot(df3[col], kde=True, ax=axes[i, 0])
    axes[i, 0].set_title("Before: " + col)

    sns.histplot(transformed[col], kde=True, ax=axes[i, 1])
    axes[i, 1].set_title("After: " + col)

plt.tight_layout()
plt.show()

# SKEWNESS GRAPH
skew_comparison.plot(kind="bar", figsize=(12, 5))
plt.title("Skewness Before and After Transformation")
plt.ylabel("Skewness")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# SAVE ALL OUTPUT FILES
encoded1.to_csv("Encoding_Data_Processed.csv", index=False)
encoded2.to_csv("Data_Processed.csv", index=False)
transformed.to_csv("Transformed_Data.csv", index=False)
skew_comparison.to_csv("Skewness_Comparison.csv")

with zipfile.ZipFile("Feature_Encoding_Transformation_Results.zip", "w") as z:
    z.write("Encoding_Data_Processed.csv")
    z.write("Data_Processed.csv")
    z.write("Transformed_Data.csv")
    z.write("Skewness_Comparison.csv")

print("\nALL PROCESSING COMPLETED SUCCESSFULLY!")
print("Downloading all output files...")

files.download("Feature_Encoding_Transformation_Results.zip")
```
DATASET 1: ENCODING DATA

<img width="626" height="401" alt="image" src="https://github.com/user-attachments/assets/f84c31f6-7dec-4163-bcfb-20024ed10da3" />

DATASET 2: DATA.CSV
<img width="945" height="365" alt="image" src="https://github.com/user-attachments/assets/fc8d9edf-3e58-4c3f-b2fb-13b61b93c627" />

DATASET 3: DATA TO TRANSFORM
<img width="985" height="545" alt="image" src="https://github.com/user-attachments/assets/33fbbec1-0d8d-4c9a-955c-4f130184e1e1" />

<img width="998" height="675" alt="image" src="https://github.com/user-attachments/assets/b223b753-d541-4d49-a232-d1124a79ff27" />
<img width="980" height="668" alt="image" src="https://github.com/user-attachments/assets/62314db6-042e-408e-83c8-b19d4dc5a35e" />
<img width="980" height="410" alt="image" src="https://github.com/user-attachments/assets/e0bc5542-7fae-44dc-a346-bbfae02f40bf" />

# RESULT:
The three datasets were successfully processed using Binary, One-Hot and Ordinal Encoding techniques, along with Square Root, Log and Reflection-based transformations.

The original and transformed distributions were compared using histograms and skewness analysis to evaluate the effectiveness of the selected methods.

       
## SUMMARY

## COMPARISON OF LIBRARIES AND METHODS

### 1. Library Comparison

| Selected Library | Alternative | Reason for Selection |
|---|---|---|
| Pandas | Polars, Dask | Easy handling of tabular data. |
| NumPy | SciPy | Suitable for numerical operations. |
| Matplotlib | Plotly, Bokeh | Flexible graph customization. |
| Seaborn | Plotly | Simple statistical visualizations. |

### 2. EDA Method Comparison

| Selected Method | Alternative | Reason for Selection |
|---|---|---|
| isnull() | dropna() | Identifies missing values without deleting rows. |
| duplicated() | SQL DISTINCT | Easily detects duplicate records. |
| describe() | Manual calculations | Provides statistical summaries in one step. |
| Countplot | Pie Chart | Makes category comparisons easier. |
| Histogram | KDE Plot | Shows numerical frequency distribution. |
| Heatmap | Correlation Table | Displays relationships between numerical features. |
| Boxplot | Z-Score | Visually identifies potential outliers. |

### 3. Machine Learning Model Comparison

Machine learning models were not used because this project focuses on understanding and analysing data rather than making predictions.

| Alternative Model | Purpose |
|---|---|
| Logistic Regression | Survival prediction. |
| Decision Tree | Classification. |
| Random Forest | Prediction using multiple decision trees. |
| KNN | Classification based on nearest neighbours. |

### 4. Reason for Selection

The selected libraries and methods were chosen because they are simple, efficient, beginner-friendly and suitable for the Titanic dataset. They provide clear statistical results and visualizations without unnecessary complexity.
