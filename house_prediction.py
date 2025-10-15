import pandas as pd
import seaborn as sns 
import matplotlib.pyplot as plt 

data=pd.read_csv("house_data.csv")

sns.heatmap(data[['price', 'bedrooms']].corr(),annot=True,cmap='coolwarm',linewidth=0.5)
plt.title('price vs bedrooms')
plt.show()

sns.heatmap(data[['price', 'bathrooms']].corr(),annot=True,cmap='coolwarm',linewidth=0.5)
plt.title('price vs bedrooms')
plt.show()

sns.heatmap(data[['price', 'sqft_living']].corr(),annot=True,cmap='coolwarm',linewidth=0.5)
plt.title('price vs sqft_living')
plt.show()

sns.heatmap(data[['price', 'sqft_above']].corr(),annot=True,cmap='coolwarm',linewidth=0.5)
plt.title('price vs height')
plt.show()