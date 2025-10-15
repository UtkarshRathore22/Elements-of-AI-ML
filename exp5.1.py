import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns

data=pd.read_csv("workers_data.csv")

sns.countplot(x='Age', data=data)
plt.title("Age Distribution")
plt.show()

sns.countplot(x='Salary',data=data)
plt.title('Salary Distribution')
plt.show()
    
sns.countplot(x='Department',data=data)
plt.title("Department Distribution")
plt.show()

sns.heatmap(data[['Age','Salary']].corr(),annot=False,cmap='coolwarm',linewidth=0.5)
plt.title("Correlational Heatmap")
plt.show()