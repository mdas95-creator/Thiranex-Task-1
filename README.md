# 📊 Data Cleaning & Visualization Project
### Internship Task #1 — Data Science

---

## 📁 Project Structure
```
data_project/
├── data_cleaning_analysis.py   # Main script (complete pipeline)
├── cleaned_data.csv            # Output: cleaned dataset
├── dashboard.png               # Output: 12-panel visual dashboard
└── README.md                   # This file
```

---

## 🎯 Objective
Work on a raw dataset to **clean**, **process**, and **visualize** insights using Python.

---

## 🛠️ Tools & Libraries
- **Pandas** — data manipulation & cleaning
- **NumPy** — numerical operations
- **Matplotlib** — charting & subplots
- **Seaborn** — heatmaps & statistical plots

---

## 🔄 Pipeline Overview

### Step 1: Raw Dataset Creation
- 300 customers, 10 features (Age, Income, Spending Score, etc.)
- **Intentionally messy**: nulls, duplicates, outliers, inconsistent casing

### Step 2: Data Cleaning
| Issue | Solution |
|-------|----------|
| 15 duplicate rows | `drop_duplicates()` |
| Mixed-case gender/region ('male', 'SOUTH') | `str.title()` + replace mapping |
| Invalid ages (-5, 999, 200) | Range filter `[18–90]` |
| Extreme income outliers | Percentile clipping |
| Missing values (29 Age, 14 Income, 61 Satisfaction) | Median/mode imputation |

### Step 3: Feature Engineering
- `Age_Group` — binned age brackets
- `Income_Bracket` — Low → High income tiers
- `CLV_Score` — Customer Lifetime Value proxy score

### Step 4: Visualizations (12 charts)
1. Missing values Before vs After
2. Age distribution (histogram)
3. Gender split (pie chart)
4. Regional customer count (bar chart)
5. Income vs Spending Score (scatter + satisfaction color)
6. Purchases by category (horizontal bar)
7. Avg spending by age group
8. Satisfaction by region (boxplot)
9. Feature correlation heatmap
10. CLV by income bracket
11. Purchase count distribution
12. KPI summary panel

---

## 📈 Key Insights
- Mean age: **43 years**, median income: **$55,182**
- **Electronics** is the most purchased category
- Higher income customers show higher CLV scores (expected)
- Satisfaction is fairly uniform across regions (~3.1/5 avg)
- Spending score is weakly correlated with income — preferences vary

---

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn
python data_cleaning_analysis.py
```

Output files: `cleaned_data.csv` and `dashboard.png`
