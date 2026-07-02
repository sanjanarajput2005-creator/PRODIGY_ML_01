import pandas as pd

#datasheet load karo
data = pd.read_csv("train.csv")

print("Dataset Shape:",data.shape)
print("\nFirst 5 Rows:")
print(data.head())

#missing values
print("\nmissing values:")
print(data.isnull().sum().sort_values(ascending=False).head(10))

#Statistics
print("\nStatistics:")
print(data.describe())

print("\nmissing values:")
print(data.isnull().sum().sort_values(ascending=False).head(10))

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression


#Features(Input)
X = data[['GrLivArea','BedroomAbvGr','FullBath']]

#Target(Output)
y = data['SalePrice']

#Split data
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

#Create and train model
model = LinearRegression()
model.fit(X_train,y_train)

print("\nModel trained successfully!")