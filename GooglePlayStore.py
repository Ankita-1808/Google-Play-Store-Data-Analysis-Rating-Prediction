#!/usr/bin/env python
# coding: utf-8

# In[73]:


get_ipython().system('pip install textblob')


# In[74]:


pip install textblob


# In[75]:


get_ipython().system('python -m textblob.download_corpora')


# In[76]:


from textblob import TextBlob

text = TextBlob("This project is amazing")
print(text.sentiment)


# In[77]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# NLP
from textblob import TextBlob

# Ignore warnings
import warnings
warnings.filterwarnings('ignore')


# In[78]:


apps = pd.read_csv('googleplaystore.csv')
reviews = pd.read_csv('googleplaystore_user_reviews.csv')

print(apps.head())
print(reviews.head())


# In[80]:


# Remove duplicates
apps.drop_duplicates(inplace=True)

# Handle missing values
apps.dropna(subset=['Rating'], inplace=True)

# Fix Size column
apps['Size'] = apps['Size'].str.replace('M', '')
apps['Size'] = apps['Size'].str.replace('k', '')
apps['Size'] = pd.to_numeric(apps['Size'], errors='coerce')


# In[81]:


#Rating Distribution
plt.figure(figsize=(8,5))
sns.histplot(apps['Rating'], bins=20)
plt.title("App Rating Distribution")
plt.show()


# In[10]:


#Top Categories
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
apps = pd.read_csv('googleplaystore.csv')
apps.columns = apps.columns.str.strip()
print(apps.columns)
top_categories = apps['Category'].value_counts().head(10)
plt.figure(figsize=(10,5))
sns.barplot(x=top_categories.values, y=top_categories.index)
plt.title('Top 10 App Categories')
plt.xlabel('Number of Apps')
plt.ylabel('Category')
plt.show()


# In[11]:


#Free vs Paid Apps
sns.countplot(x='Type', data=apps)
plt.title("Free vs Paid Apps")
plt.show()


# In[16]:


#Installs vs Rating
plt.figure(figsize=(8,5))
sns.scatterplot(x='Rating', y='Installs', data=apps)
plt.title("Rating vs Installs")
plt.show()


# In[21]:


import pandas as pd
from textblob import TextBlob
reviews = pd.read_csv('googleplaystore_user_reviews.csv')
print(reviews.columns)
def get_sentiment(text):
    if pd.isnull(text) or text.strip() == "":
        return "Neutral"
    
    polarity = TextBlob(text).sentiment.polarity
    
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"
reviews['Sentiment'] = reviews['Translated_Review'].apply(get_sentiment)
print(reviews[['Translated_Review', 'Sentiment']].head())

sns.countplot(x='Sentiment', data=reviews)
plt.title("Sentiment Distribution")
plt.show()


# In[23]:


#Sentiment vs Rating
merged = pd.merge(apps, reviews, on='App', how='inner')
sns.boxplot(x='Sentiment', y='Rating', data=merged)
plt.title("Sentiment vs Rating")
plt.show()


# In[28]:


# Save cleaned dataset
apps.to_csv('cleaned_googleplaystore.csv', index=False)

# Ensure numeric columns are properly converted
apps['Rating'] = pd.to_numeric(apps['Rating'], errors='coerce')
apps['Reviews'] = pd.to_numeric(apps['Reviews'], errors='coerce')

# Recalculate top categories (in case not defined)
top_categories = apps['Category'].value_counts().head(10)

# Show summary
summary = {
    "Total Apps": len(apps),
    "Average Rating": round(apps['Rating'].mean(), 2),
    "Top Category": top_categories.index[0],
    "Total Reviews": int(apps['Reviews'].sum())
}

print(summary)


# In[43]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load cleaned dataset
apps = pd.read_csv('cleaned_googleplaystore.csv')

# Remove commas and '+' from Installs, convert to numeric
apps['Installs'] = apps['Installs'].astype(str).str.replace(',', '').str.replace('+', '')
apps['Installs'] = pd.to_numeric(apps['Installs'], errors='coerce')

# Convert Reviews to numeric
apps['Reviews'] = pd.to_numeric(apps['Reviews'], errors='coerce')

apps = apps[['Rating', 'Reviews', 'Installs', 'Price']].dropna()

apps['Reviews_log'] = np.log1p(apps['Reviews'])
apps['Installs_log'] = np.log1p(apps['Installs'])

print(apps.dtypes)

sns.histplot(apps['Reviews_log'], kde=True)
plt.title("Log Transformed Reviews Distribution")
plt.show()



# In[52]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load dataset
apps = pd.read_csv('cleaned_googleplaystore.csv')
# DATA CLEANING 

# Convert Reviews to numeric
apps['Reviews'] = pd.to_numeric(apps['Reviews'], errors='coerce')

# Clean Installs (remove , and +)
apps['Installs'] = apps['Installs'].astype(str).str.replace(',', '').str.replace('+', '')
apps['Installs'] = pd.to_numeric(apps['Installs'], errors='coerce')

# Clean Price (remove $ if present)
apps['Price'] = apps['Price'].astype(str).str.replace('$', '')
apps['Price'] = pd.to_numeric(apps['Price'], errors='coerce')

# Convert Rating
apps['Rating'] = pd.to_numeric(apps['Rating'], errors='coerce')

# Drop missing values
apps = apps[['Rating', 'Reviews', 'Installs', 'Price']].dropna()

# LOG TRANSFORMATION (NOW WORKS)
apps['Reviews_log'] = np.log1p(apps['Reviews'])
apps['Installs_log'] = np.log1p(apps['Installs'])

# MODEL BUILDING

X = apps[['Reviews_log', 'Installs_log', 'Price']]
y = apps['Rating']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# FEATURE IMPORTANCE

importances = model.feature_importances_
feature_names = X.columns

plt.figure()
plt.bar(feature_names, importances)
plt.title("Feature Importance for Rating Prediction")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# CORRELATION MATRIX
corr = apps[['Rating','Reviews','Installs','Price']].corr()

plt.figure()
plt.imshow(corr)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Correlation Matrix")
plt.colorbar()
plt.tight_layout()
plt.savefig('correlation_matrix.png')
plt.show()

# OUTPUT RESULTS

results = {
    "RMSE": round(rmse, 3),
    "R2 Score": round(r2, 3),
    "Feature Importance": dict(zip(feature_names, importances))
}

print(results)

