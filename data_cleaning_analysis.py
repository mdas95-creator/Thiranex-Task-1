import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
n = 300

def pad(arr, total, fill=np.nan):
    return list(arr) + [fill]*(total-len(arr))

ages       = pad(np.random.randint(18,70,270).astype(float), n, np.nan) # 270 real + 30 nan
genders    = list(np.random.choice(['Male','Female','male','FEMALE','M','F','Unknown'], n))
incomes    = pad(np.random.normal(55000,15000,285).astype(float), n, np.nan)
spending   = pad(np.random.randint(1,100,285).astype(float), n, np.nan)
purchases  = pad(np.random.poisson(12,285).astype(float), n, np.nan)
regions    = list(np.random.choice(['North','South','East','West','north','SOUTH','Unknown','N/A'], n))
satisfact  = list(np.random.choice([1.0,2.0,3.0,4.0,5.0,np.nan], n))
categories = list(np.random.choice(['Electronics','Clothing','Food','Books','Sports','electronics','CLOTHING'], n))
dates      = list(pd.date_range('2020-01-01', periods=n, freq='3D').strftime('%Y-%m-%d'))

# inject some outliers manually
ages[290]=999; ages[291]=-5; ages[292]=200
incomes[295]=-1000; incomes[296]=9999999
spending[297]=150; spending[298]=-10
purchases[299]=500

df_raw = pd.DataFrame({
    'CustomerID': range(1001,1001+n),
    'Age': ages, 'Gender': genders, 'Annual_Income': incomes,
    'Spending_Score': spending, 'Purchase_Count': purchases,
    'Region': regions, 'Satisfaction': satisfact,
    'Product_Category': categories, 'Join_Date': dates
})
# Add 15 duplicate rows
dupes = df_raw.sample(15, random_state=1)
df_raw = pd.concat([df_raw, dupes], ignore_index=True)

print(f"RAW: {df_raw.shape}, dups: {df_raw.duplicated().sum()}")
print("Missing:\n", df_raw.isnull().sum())

# ---- CLEANING ----
df = df_raw.copy()
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before-len(df)} duplicates")

df['Gender'] = df['Gender'].str.strip().str.title().replace({'M':'Male','F':'Female','Unknown':np.nan})
df['Gender'] = df['Gender'].where(df['Gender'].isin(['Male','Female']))

df['Region'] = df['Region'].str.strip().str.title().replace({'N/A':np.nan,'Unknown':np.nan})
df['Region'] = df['Region'].where(df['Region'].isin(['North','South','East','West']))

df['Product_Category'] = df['Product_Category'].str.strip().str.title()

df['Age'] = df['Age'].where((df['Age']>=18)&(df['Age']<=90))
df['Annual_Income'] = df['Annual_Income'].where((df['Annual_Income']>5000)&(df['Annual_Income']<300000))
df['Spending_Score'] = df['Spending_Score'].where((df['Spending_Score']>=1)&(df['Spending_Score']<=100))
df['Purchase_Count'] = df['Purchase_Count'].where((df['Purchase_Count']>=0)&(df['Purchase_Count']<=100))

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Annual_Income'] = df['Annual_Income'].fillna(df['Annual_Income'].median())
df['Spending_Score'] = df['Spending_Score'].fillna(df['Spending_Score'].median())
df['Purchase_Count'] = df['Purchase_Count'].fillna(df['Purchase_Count'].median())
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Region'] = df['Region'].fillna(df['Region'].mode()[0])
df['Product_Category'] = df['Product_Category'].fillna(df['Product_Category'].mode()[0])
df['Satisfaction'] = df['Satisfaction'].fillna(df['Satisfaction'].median())

df['Age_Group'] = pd.cut(df['Age'], bins=[17,25,35,50,65,100], labels=['18-25','26-35','36-50','51-65','65+'])
df['Income_Bracket'] = pd.cut(df['Annual_Income'], bins=[0,30000,50000,75000,120000,float('inf')],
                               labels=['Low','Lower-Mid','Mid','Upper-Mid','High'])
df['CLV_Score'] = (df['Annual_Income']*0.001 + df['Spending_Score']*2 + df['Purchase_Count']*3).round(2)

print(f"CLEAN: {df.shape}, nulls: {df.isnull().sum().sum()}")

# ---- VISUALIZATION ----
C = {'p':'#2D6A4F','s':'#40916C','a':'#74C69D','l':'#B7E4C7','bg':'#F4FAF6',
     'dk':'#1B4332','r':'#E63946','o':'#F4A261','b':'#457B9D','pu':'#6A4C93'}

plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
fig = plt.figure(figsize=(20,26))
fig.patch.set_facecolor(C['bg'])
fig.text(0.5,0.99,'Customer Data: Cleaning & Insights Dashboard',fontsize=26,fontweight='bold',ha='center',va='top',color=C['dk'])
fig.text(0.5,0.975,f'Raw: {len(df_raw)} rows  →  Cleaned: {len(df)} rows  |  15 duplicates removed  |  Outliers clipped  |  Nulls imputed',fontsize=12,ha='center',va='top',color=C['s'])

gs = GridSpec(4,3,figure=fig,hspace=0.44,wspace=0.33,top=0.965,bottom=0.03,left=0.07,right=0.97)

# 1 - Missing Before/After
ax=fig.add_subplot(gs[0,0])
cols=['Age','Gender','Annual_Income','Spending_Score','Purchase_Count','Region']
mb=[df_raw[c].isnull().sum()/len(df_raw)*100 for c in cols]
ma=[df[c].isnull().sum()/len(df)*100 for c in cols]
x=np.arange(len(cols))
ax.bar(x-0.2,mb,0.35,label='Before',color=C['r'],alpha=0.8)
ax.bar(x+0.2,ma,0.35,label='After',color=C['a'],alpha=0.9)
ax.set_title('Missing Values: Before vs After',fontsize=11,fontweight='bold',color=C['dk'])
ax.set_xticks(x); ax.set_xticklabels([c.replace('_','\n') for c in cols],fontsize=7.5)
ax.set_ylabel('Missing %'); ax.legend(fontsize=8); ax.set_facecolor('#fff')

# 2 - Age Distribution
ax=fig.add_subplot(gs[0,1])
ax.hist(df['Age'],bins=22,color=C['s'],edgecolor='white',linewidth=0.5,alpha=0.9)
ax.axvline(df['Age'].mean(),color=C['r'],ls='--',lw=2,label=f"Mean: {df['Age'].mean():.1f}")
ax.axvline(df['Age'].median(),color=C['o'],ls='--',lw=2,label=f"Median: {df['Age'].median():.1f}")
ax.set_title('Age Distribution',fontsize=11,fontweight='bold',color=C['dk'])
ax.set_xlabel('Age'); ax.set_ylabel('Count'); ax.legend(fontsize=8); ax.set_facecolor('#fff')

# 3 - Gender Pie
ax=fig.add_subplot(gs[0,2])
gc=df['Gender'].value_counts()
ax.pie(gc,labels=gc.index,autopct='%1.1f%%',colors=[C['b'],C['o']],startangle=90,pctdistance=0.75,wedgeprops={'edgecolor':'white','linewidth':2})
ax.set_title('Gender Distribution',fontsize=11,fontweight='bold',color=C['dk'])

# 4 - Region Bar
ax=fig.add_subplot(gs[1,0])
rc=df['Region'].value_counts()
bars=ax.bar(rc.index,rc.values,color=[C['p'],C['s'],C['a'],C['b']],edgecolor='white')
for b,v in zip(bars,rc.values): ax.text(b.get_x()+b.get_width()/2.,b.get_height()+1,str(v),ha='center',fontsize=9,fontweight='bold')
ax.set_title('Customers by Region',fontsize=11,fontweight='bold',color=C['dk']); ax.set_ylabel('Count'); ax.set_facecolor('#fff')

# 5 - Income vs Spending scatter
ax=fig.add_subplot(gs[1,1])
sc=ax.scatter(df['Annual_Income'],df['Spending_Score'],c=df['Satisfaction'],cmap='RdYlGn',alpha=0.6,s=40,edgecolors='none')
plt.colorbar(sc,ax=ax,label='Satisfaction',shrink=0.85)
ax.set_title('Income vs Spending Score\n(color = Satisfaction)',fontsize=11,fontweight='bold',color=C['dk'])
ax.set_xlabel('Annual Income ($)'); ax.set_ylabel('Spending Score')
from matplotlib.ticker import FuncFormatter
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f'${x/1000:.0f}K'))
ax.set_facecolor('#fff')

# 6 - Category Bar
ax=fig.add_subplot(gs[1,2])
cc=df['Product_Category'].value_counts()
p6=[C['p'],C['s'],C['a'],C['b'],C['o'],C['pu'],C['r']]
bars6=ax.barh(cc.index,cc.values,color=p6[:len(cc)],edgecolor='white')
for b,v in zip(bars6,cc.values): ax.text(b.get_width()+1,b.get_y()+b.get_height()/2,str(v),va='center',fontsize=9)
ax.set_title('Purchases by Category',fontsize=11,fontweight='bold',color=C['dk']); ax.set_xlabel('Count'); ax.set_facecolor('#fff')

# 7 - Spending by Age Group
ax=fig.add_subplot(gs[2,0])
ag=df.groupby('Age_Group',observed=True)['Spending_Score'].mean()
bars7=ax.bar(ag.index,ag.values,color=C['b'],alpha=0.85,edgecolor='white')
for b,v in zip(bars7,ag.values): ax.text(b.get_x()+b.get_width()/2.,b.get_height()+0.5,f'{v:.1f}',ha='center',fontsize=9,fontweight='bold')
ax.set_title('Avg Spending Score by Age Group',fontsize=11,fontweight='bold',color=C['dk']); ax.set_ylabel('Avg Spending'); ax.set_facecolor('#fff')

# 8 - Satisfaction Boxplot
ax=fig.add_subplot(gs[2,1])
rlist=['North','South','East','West']
dbox=[df[df['Region']==r]['Satisfaction'].dropna().values for r in rlist]
ax.boxplot(dbox,labels=rlist,patch_artist=True,boxprops=dict(facecolor=C['a'],alpha=0.75),
           medianprops=dict(color=C['dk'],linewidth=2),whiskerprops=dict(color=C['s']),capprops=dict(color=C['s']))
ax.set_title('Satisfaction by Region',fontsize=11,fontweight='bold',color=C['dk']); ax.set_ylabel('Satisfaction (1–5)'); ax.set_facecolor('#fff')

# 9 - Correlation Heatmap
ax=fig.add_subplot(gs[2,2])
corr_cols=['Age','Annual_Income','Spending_Score','Purchase_Count','Satisfaction','CLV_Score']
cm=df[corr_cols].corr()
sns.heatmap(cm,ax=ax,annot=True,fmt='.2f',cmap='RdYlGn',center=0,linewidths=0.5,linecolor='white',
            annot_kws={'size':8},xticklabels=[c.replace('_','\n') for c in corr_cols],
            yticklabels=[c.replace('_','\n') for c in corr_cols])
ax.set_title('Correlation Heatmap',fontsize=11,fontweight='bold',color=C['dk']); ax.tick_params(labelsize=7)

# 10 - CLV by Income Bracket
ax=fig.add_subplot(gs[3,0])
cb=df.groupby('Income_Bracket',observed=True)['CLV_Score'].mean().reset_index()
bars10=ax.bar(cb['Income_Bracket'],cb['CLV_Score'],color=[C['l'],C['a'],C['s'],C['p'],C['dk']][:len(cb)],edgecolor='white')
for b,v in zip(bars10,cb['CLV_Score']): ax.text(b.get_x()+b.get_width()/2.,b.get_height()+1,f'{v:.0f}',ha='center',fontsize=9,fontweight='bold')
ax.set_title('Avg CLV by Income Bracket',fontsize=11,fontweight='bold',color=C['dk']); ax.set_ylabel('CLV Score'); ax.set_facecolor('#fff')

# 11 - Purchase Count
ax=fig.add_subplot(gs[3,1])
ax.hist(df['Purchase_Count'],bins=25,color=C['pu'],edgecolor='white',linewidth=0.5,alpha=0.85)
ax.axvline(df['Purchase_Count'].mean(),color=C['r'],ls='--',lw=2,label=f"Mean: {df['Purchase_Count'].mean():.1f}")
ax.set_title('Purchase Count Distribution',fontsize=11,fontweight='bold',color=C['dk'])
ax.set_xlabel('Purchase Count'); ax.set_ylabel('Frequency'); ax.legend(fontsize=8); ax.set_facecolor('#fff')

# 12 - KPI Box
ax=fig.add_subplot(gs[3,2])
ax.axis('off')
ax.add_patch(plt.Rectangle((0,0),1,1,transform=ax.transAxes,fill=True,facecolor='#E8F5EE',edgecolor=C['a'],linewidth=2))
ax.set_title('Key Metrics Summary',fontsize=11,fontweight='bold',color=C['dk'],pad=10)
kpis=[('Total Customers',f"{len(df):,}"),('Avg Age',f"{df['Age'].mean():.1f} yrs"),
      ('Avg Income',f"${df['Annual_Income'].mean():,.0f}"),('Avg Spending',f"{df['Spending_Score'].mean():.1f}/100"),
      ('Avg Satisfaction',f"{df['Satisfaction'].mean():.2f}/5"),('Avg CLV',f"{df['CLV_Score'].mean():.1f}"),
      ('Top Category',df['Product_Category'].mode()[0]),('Top Region',df['Region'].mode()[0])]
for i,(lbl,val) in enumerate(kpis):
    y=0.91-i*0.115
    ax.text(0.04,y,f"▸ {lbl}:",transform=ax.transAxes,fontsize=9,color=C['s'],fontweight='bold')
    ax.text(0.97,y,str(val),transform=ax.transAxes,fontsize=9.5,color=C['dk'],ha='right',fontweight='bold')

plt.savefig('/home/claude/data_project/dashboard.png',dpi=150,bbox_inches='tight',facecolor=C['bg'])
df.to_csv('/home/claude/data_project/cleaned_data.csv',index=False)
print("ALL DONE!")
print(df.describe().to_string())
