import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,classification_report)
from sklearn.ensemble import RandomForestClassifier
df =pd.read_csv("train_u6lujuX_CVtuZ9i.csv")

print(df.isnull().sum())
print(df["Loan_Status"].value_counts())
#handle missing values
df["Gender"]=df["Gender"].fillna(df["Gender"].mode()[0])
df["Married"]=df["Married"].fillna(df["Married"].mode()[0])
df["Dependents"]=df["Dependents"].fillna(df["Dependents"].mode()[0])
df["Self_Employed"]=df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])

df["LoanAmount"]=df["LoanAmount"].fillna(df["LoanAmount"].median())
df["Loan_Amount_Term"]=df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())
df["Credit_History"]=df["Credit_History"].fillna(df["Credit_History"].median())
print(df.isnull().sum())

#removing load ID
df.drop("Loan_ID",axis=1,inplace=True)

#Adding feature and target
X=df.drop("Loan_Status",axis=1)
y=df["Loan_Status"]

#mapping values to target
y=y.map({"N":0,"Y":1})

X=pd.get_dummies(X,drop_first=True)
print(X.shape)

#train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print(X_train.shape)
print(X_test.shape)

#Scaling
scaler=StandardScaler()
num_cols=["ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term"]
X_train[num_cols]=scaler.fit_transform(X_train[num_cols])
X_test[num_cols]=scaler.transform(X_test[num_cols])

model=LogisticRegression(max_iter=2000)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

#accuracy
print("Accuracy:",accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

rf=RandomForestClassifier(n_estimators=200,random_state=42)
rf.fit(X_train,y_train)
rf_pred =rf.predict(X_test)
print("RF Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

#importance
importance=pd.Series(rf.feature_importances_,index=X.columns)
importance=importance.sort_values(ascending=False)
print(importance)