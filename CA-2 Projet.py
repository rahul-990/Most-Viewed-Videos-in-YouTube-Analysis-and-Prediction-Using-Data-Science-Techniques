
import sys
print("Python Path:", sys.executable)
print("Python Version:", sys.version)

import pandas as pd
import numpy as np

# Safe import for visualization
HAS_PLOT = True
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except:
    HAS_PLOT = False
    print("matplotlib / seaborn not available. Graphs will be skipped.")

from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report

# ==========================================================
# LOAD DATASET
# ==========================================================
# Change file name if needed
df = pd.read_csv("most_viewed_videos_1000.csv")

print("\nFIRST 5 ROWS")
print(df.head())

print("\nCOLUMNS")
print(df.columns.tolist())

print("\nSHAPE")
print(df.shape)

# ==========================================================
# CLEANING / CONVERSION
# ==========================================================
def convert_number(x):
    x = str(x).replace(",", "").strip()

    if x.endswith("B"):
        return float(x[:-1]) * 1e9
    elif x.endswith("M"):
        return float(x[:-1]) * 1e6
    elif x.endswith("K"):
        return float(x[:-1]) * 1e3
    else:
        return pd.to_numeric(x, errors="coerce")

# Convert if columns exist
if "views" in df.columns:
    df["views_num"] = df["views"].apply(convert_number)

if "likes" in df.columns:
    df["likes_num"] = df["likes"].apply(convert_number)

# Fill missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

df.fillna(0, inplace=True)

# ==========================================================
# UNIT II - NUMPY & PANDAS
# ==========================================================
if "views_num" in df.columns:
    arr = np.array(df["views_num"])

    print("\nNUMPY OPERATIONS")
    print("Mean:", np.mean(arr))
    print("Max :", np.max(arr))
    print("Min :", np.min(arr))

print("\nPANDAS SUMMARY")
print(df.describe(include="all"))

# ==========================================================
# UNIT III - VISUALIZATION
# ==========================================================
if HAS_PLOT:

    if "views_num" in df.columns:
        plt.figure(figsize=(8,5))
        plt.hist(df["views_num"], bins=20)
        plt.title("Distribution of Views")
        plt.xlabel("Views")
        plt.ylabel("Frequency")
        plt.show()

    if "views_num" in df.columns and "likes_num" in df.columns:
        plt.figure(figsize=(8,5))
        plt.scatter(df["views_num"], df["likes_num"])
        plt.title("Views vs Likes")
        plt.xlabel("Views")
        plt.ylabel("Likes")
        plt.show()

    if "content_type" in df.columns:
        plt.figure(figsize=(8,5))
        sns.countplot(x=df["content_type"])
        plt.title("Content Type Count")
        plt.xticks(rotation=45)
        plt.show()

    if "views_num" in df.columns:
        plt.figure(figsize=(8,5))
        sns.boxplot(x=df["views_num"])
        plt.title("Boxplot of Views")
        plt.show()

# ==========================================================
# UNIT IV - EDA
# ==========================================================
cols = []
for c in ["views_num", "likes_num", "title_length"]:
    if c in df.columns:
        cols.append(c)

if len(cols) >= 2:
    corr = df[cols].corr()

    print("\nCORRELATION MATRIX")
    print(corr)

    if HAS_PLOT:
        plt.figure(figsize=(6,4))
        sns.heatmap(corr, annot=True, cmap="coolwarm")
        plt.title("Correlation Heatmap")
        plt.show()

# Outlier Detection
if "views_num" in df.columns:
    Q1 = df["views_num"].quantile(0.25)
    Q3 = df["views_num"].quantile(0.75)
    IQR = Q3 - Q1

    outliers = df[
        (df["views_num"] < Q1 - 1.5 * IQR) |
        (df["views_num"] > Q3 + 1.5 * IQR)
    ]

    print("\nOUTLIERS FOUND:", outliers.shape[0])

# ==========================================================
# UNIT V - STATISTICAL ANALYSIS
# ==========================================================
if "views_num" in df.columns:
    print("\nMEAN:", df["views_num"].mean())
    print("MEDIAN:", df["views_num"].median())

if "content_type" in df.columns:
    print("MODE:")
    print(df["content_type"].mode())

# Z Test Example
if "views_num" in df.columns:
    z = (df["views_num"].mean() - 1e9) / (df["views_num"].std() / np.sqrt(len(df)))
    print("\nZ SCORE:", z)

# T Test
if "views_num" in df.columns and "likes_num" in df.columns:
    s1 = df["views_num"].sample(min(50, len(df)), random_state=1)
    s2 = df["likes_num"].sample(min(50, len(df)), random_state=1)

    t_stat, p_val = stats.ttest_ind(s1, s2)
    print("T TEST p-value:", p_val)

# Chi Square
if "content_type" in df.columns and "is_short" in df.columns:
    table = pd.crosstab(df["content_type"], df["is_short"])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    print("CHI SQUARE p-value:", p)

# Shapiro Test
if "title_length" in df.columns:
    sample_size = min(100, len(df))
    stat, p = stats.shapiro(df["title_length"].sample(sample_size, random_state=1))
    print("SHAPIRO p-value:", p)

# ==========================================================
# UNIT VI - MACHINE LEARNING
# ==========================================================

# LINEAR REGRESSION
if "views_num" in df.columns and "likes_num" in df.columns:
    X = df[["views_num"]]
    y = df["likes_num"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print("\nLINEAR REGRESSION RMSE:", rmse)

# LOGISTIC REGRESSION
required_cols = ["views_num", "likes_num", "title_length", "content_type", "is_short"]

if all(col in df.columns for col in required_cols):
    le = LabelEncoder()
    df["content_type_encoded"] = le.fit_transform(df["content_type"])

    X = df[["views_num", "likes_num", "title_length", "content_type_encoded"]]
    y = df["is_short"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)

    print("\nCLASSIFICATION ACCURACY:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

print("\nPROJECT COMPLETED SUCCESSFULLY")
