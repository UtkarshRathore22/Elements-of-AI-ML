import pandas as pd 

data={
    "Name":["Alice","Bob","Charlie","David","Ethan"],
    "Age":["19","21","34","20","45"],
    "Department":["Engineering","Finance","Engineering","Sales","Sales"],
    "Salary":["50000","52000","90000","55000","120000"]
}

df=pd.DataFrame(data)

df.to_csv("workers_data.csv",index=False)

print("CSV file created")