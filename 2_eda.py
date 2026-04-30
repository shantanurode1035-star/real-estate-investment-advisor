# ============================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA) - 20 Charts
# Real Estate Investment Advisor
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ── Setup ─────────────────────────────────────────────────────
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
os.makedirs('eda_plots', exist_ok=True)

df = pd.read_csv('cleaned_data.csv')
print("Loaded cleaned data:", df.shape)

# ══════════════════════════════════════════════════════════════
# SECTION 1: PRICE AND SIZE ANALYSIS (Q1 - Q5)
# ══════════════════════════════════════════════════════════════

# Q1: Distribution of Property Prices
plt.figure()
sns.histplot(df['Price_in_Lakhs'], bins=50, kde=True, color='steelblue')
plt.title('Q1: Distribution of Property Prices')
plt.xlabel('Price in Lakhs')
plt.ylabel('Count')
plt.savefig('eda_plots/q1_price_distribution.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q1 done. Avg:", round(df['Price_in_Lakhs'].mean(), 2))

# Q2: Distribution of Property Sizes
plt.figure()
sns.histplot(df['Size_in_SqFt'], bins=50, kde=True, color='coral')
plt.title('Q2: Distribution of Property Sizes')
plt.xlabel('Size in SqFt')
plt.ylabel('Count')
plt.savefig('eda_plots/q2_size_distribution.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q2 done. Avg size:", round(df['Size_in_SqFt'].mean()))

# Q3: Price per SqFt by Property Type
plt.figure()
sns.boxplot(data=df, x='Property_Type', y='Price_per_SqFt', palette='Set2')
plt.xticks(rotation=30)
plt.title('Q3: Price per SqFt by Property Type')
plt.savefig('eda_plots/q3_price_per_sqft_by_type.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q3 done.")

# Q4: Size vs Price (Scatter)
plt.figure()
sample = df.sample(3000, random_state=42)
sns.scatterplot(data=sample, x='Size_in_SqFt', y='Price_in_Lakhs',
                hue='Property_Type', alpha=0.5, palette='Set1')
plt.title('Q4: Size vs Price')
plt.savefig('eda_plots/q4_size_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q4 done.")

# Q5: Outlier Detection - Boxplot for Price
plt.figure()
sns.boxplot(data=df, y='Price_in_Lakhs', color='lightblue')
plt.title('Q5: Outlier Detection - Property Price')
plt.savefig('eda_plots/q5_price_outliers.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q5 done.")

# ══════════════════════════════════════════════════════════════
# SECTION 2: LOCATION ANALYSIS (Q6 - Q10)
# ══════════════════════════════════════════════════════════════

# Q6: Average Price per SqFt by State
plt.figure(figsize=(12, 6))
state_price = df.groupby('State')['Price_per_SqFt'].mean().sort_values(ascending=False).head(15)
sns.barplot(x=state_price.values, y=state_price.index, palette='Blues_r')
plt.title('Q6: Avg Price per SqFt by State (Top 15)')
plt.xlabel('Avg Price per SqFt')
plt.savefig('eda_plots/q6_price_by_state.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q6 done.")

# Q7: Average Property Price by City (Top 15)
plt.figure(figsize=(12, 6))
city_price = df.groupby('City')['Price_in_Lakhs'].mean().sort_values(ascending=False).head(15)
sns.barplot(x=city_price.values, y=city_price.index, palette='Oranges_r')
plt.title('Q7: Avg Property Price by City (Top 15)')
plt.xlabel('Avg Price (Lakhs)')
plt.savefig('eda_plots/q7_price_by_city.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q7 done.")

# Q8: Average Property Age by Locality (Top 15)
plt.figure(figsize=(12, 6))
locality_age = df.groupby('Locality')['Age_of_Property'].mean().sort_values(ascending=False).head(15)
sns.barplot(x=locality_age.values, y=locality_age.index, palette='Purples_r')
plt.title('Q8: Avg Property Age by Locality (Top 15)')
plt.xlabel('Avg Age (Years)')
plt.savefig('eda_plots/q8_age_by_locality.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q8 done.")

# Q9: BHK Distribution by Top 5 Cities
plt.figure(figsize=(12, 6))
top5_cities = df['City'].value_counts().head(5).index
df_top5 = df[df['City'].isin(top5_cities)]
bhk_city = df_top5.groupby(['City', 'BHK']).size().reset_index(name='Count')
sns.barplot(data=bhk_city, x='City', y='Count', hue='BHK', palette='tab10')
plt.title('Q9: BHK Distribution in Top 5 Cities')
plt.xticks(rotation=20)
plt.savefig('eda_plots/q9_bhk_by_city.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q9 done.")

# Q10: Top 5 Most Expensive Localities - Avg Price
plt.figure(figsize=(10, 5))
top_locality = df.groupby('Locality')['Price_in_Lakhs'].mean().sort_values(ascending=False).head(5)
sns.barplot(x=top_locality.values, y=top_locality.index, palette='Reds_r')
plt.title('Q10: Top 5 Most Expensive Localities')
plt.xlabel('Avg Price (Lakhs)')
plt.savefig('eda_plots/q10_top_expensive_localities.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q10 done.")

# ══════════════════════════════════════════════════════════════
# SECTION 3: FEATURE CORRELATION (Q11 - Q15)
# ══════════════════════════════════════════════════════════════

# Q11: Correlation Heatmap
plt.figure(figsize=(12, 8))
num_cols = ['Price_in_Lakhs', 'Size_in_SqFt', 'BHK', 'Price_per_SqFt',
            'Nearby_Schools', 'Nearby_Hospitals', 'Floor_No', 'Age_of_Property']
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Q11: Correlation Heatmap of Numeric Features')
plt.savefig('eda_plots/q11_correlation_heatmap.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q11 done.")

# Q12: Nearby Schools vs Price per SqFt
plt.figure()
schools_price = df.groupby('Nearby_Schools')['Price_per_SqFt'].mean().reset_index()
sns.lineplot(data=schools_price, x='Nearby_Schools', y='Price_per_SqFt',
             marker='o', color='steelblue')
plt.title('Q12: Nearby Schools vs Price per SqFt')
plt.xlabel('Number of Nearby Schools')
plt.ylabel('Avg Price per SqFt')
plt.savefig('eda_plots/q12_schools_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q12 done.")

# Q13: Nearby Hospitals vs Price per SqFt
plt.figure()
hospital_price = df.groupby('Nearby_Hospitals')['Price_per_SqFt'].mean().reset_index()
sns.lineplot(data=hospital_price, x='Nearby_Hospitals', y='Price_per_SqFt',
             marker='o', color='coral')
plt.title('Q13: Nearby Hospitals vs Price per SqFt')
plt.xlabel('Number of Nearby Hospitals')
plt.ylabel('Avg Price per SqFt')
plt.savefig('eda_plots/q13_hospitals_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q13 done.")

# Q14: Furnished Status vs Avg Price
plt.figure()
furn_price = df.groupby('Furnished_Status')['Price_in_Lakhs'].mean().sort_values(ascending=False)
sns.barplot(x=furn_price.index, y=furn_price.values, palette='Set2')
plt.title('Q14: Furnished Status vs Avg Price')
plt.xlabel('Furnished Status')
plt.ylabel('Avg Price (Lakhs)')
plt.savefig('eda_plots/q14_furnished_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q14 done.")

# Q15: Property Facing Direction vs Avg Price
plt.figure(figsize=(10, 5))
facing_price = df.groupby('Facing')['Price_in_Lakhs'].mean().sort_values(ascending=False)
sns.barplot(x=facing_price.index, y=facing_price.values, palette='coolwarm')
plt.title('Q15: Facing Direction vs Avg Price')
plt.xlabel('Facing')
plt.ylabel('Avg Price (Lakhs)')
plt.xticks(rotation=30)
plt.savefig('eda_plots/q15_facing_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q15 done.")

# ══════════════════════════════════════════════════════════════
# SECTION 4: INVESTMENT & AMENITIES (Q16 - Q20)
# ══════════════════════════════════════════════════════════════

# Q16: Owner Type Distribution
plt.figure()
owner_counts = df['Owner_Type'].value_counts()
plt.pie(owner_counts.values, labels=owner_counts.index,
        autopct='%1.1f%%', colors=['steelblue', 'coral', 'seagreen'])
plt.title('Q16: Owner Type Distribution')
plt.savefig('eda_plots/q16_owner_type_distribution.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q16 done.")

# Q17: Availability Status Breakdown
plt.figure()
avail_counts = df['Availability_Status'].value_counts()
plt.pie(avail_counts.values, labels=avail_counts.index,
        autopct='%1.1f%%', colors=['lightblue', 'lightyellow'])
plt.title('Q17: Availability Status Breakdown')
plt.savefig('eda_plots/q17_availability_status.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q17 done.")

# Q18: Parking Space vs Avg Price
plt.figure()
parking_price = df.groupby('Parking_Space')['Price_in_Lakhs'].mean()
sns.barplot(x=parking_price.index, y=parking_price.values,
            palette=['coral', 'steelblue'])
plt.title('Q18: Parking Space vs Avg Price')
plt.xlabel('Has Parking')
plt.ylabel('Avg Price (Lakhs)')
plt.savefig('eda_plots/q18_parking_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q18 done.")

# Q19: Amenities Count vs Avg Price per SqFt
plt.figure()
df['Amenities_Count'] = df['Amenities'].apply(lambda x: len(str(x).split(',')))
amenity_price = df.groupby('Amenities_Count')['Price_per_SqFt'].mean().reset_index()
sns.barplot(data=amenity_price, x='Amenities_Count', y='Price_per_SqFt', palette='viridis')
plt.title('Q19: Amenities Count vs Avg Price per SqFt')
plt.xlabel('Number of Amenities')
plt.ylabel('Avg Price per SqFt')
plt.savefig('eda_plots/q19_amenities_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q19 done.")

# Q20: Public Transport Accessibility vs Avg Price
plt.figure()
transport_price = df.groupby('Public_Transport_Accessibility')['Price_in_Lakhs'].mean()
order = ['Low', 'Medium', 'High']
transport_price = transport_price.reindex(order)
sns.barplot(x=transport_price.index, y=transport_price.values, palette='Blues')
plt.title('Q20: Public Transport Accessibility vs Avg Price')
plt.xlabel('Transport Accessibility')
plt.ylabel('Avg Price (Lakhs)')
plt.savefig('eda_plots/q20_transport_vs_price.png', dpi=100, bbox_inches='tight')
plt.close()
print("Q20 done.")

print(" ALL 20 EDA CHARTS SAVED in 'eda_plots' folder!")