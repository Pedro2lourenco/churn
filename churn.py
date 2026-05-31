import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report)
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 12,
    "axes.linewidth": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "legend.frameon": False
})

df = pd.read_csv(r'C:\Users\Pedro\Documents\churn\telecom_churn.csv')

y = df['Churn']

X = df[['AccountWeeks','ContractRenewal','DataPlan','CustServCalls','DayMins','DayCalls','MonthlyCharge','OverageFee','RoamMins']]

sns.heatmap(X.corr(),annot=True,cmap='coolwarm')
path = 'telecom_corrmatrix.png'
plt.savefig(path, dpi=300, bbox_inches='tight')

plt.show()

xtrain,xtest,ytrain,ytest = train_test_split(X,y,test_size=0.33,random_state=42,stratify=y)

rf = RandomForestClassifier(n_estimators=100,random_state=42)
rf.fit(xtrain,ytrain)

ypred = rf.predict(xtest)
prob = rf.predict_proba(xtest)

prob_churn = prob[:,1]

print(prob_churn)

acc = accuracy_score(ytest,ypred)
print(acc)

cm = confusion_matrix(ytest,ypred)
sns.heatmap(cm,annot=True,cmap='coolwarm',xticklabels=['Positive', 'Negative'],yticklabels=['Positive', 'Negative'])
plt.xlabel('Predict')
plt.ylabel('Actual')

path2 = 'telecom_confmatrix.png'
plt.savefig(path2, dpi=300, bbox_inches='tight')
plt.show()

print(classification_report(ytest,ypred))

auc = roc_auc_score(ytest, prob_churn)
print(f"ROC-AUC = {auc}")

fpr,tpr,thrs = roc_curve(ytest,prob_churn)

plt.plot(fpr,tpr,linestyle='--')
plt.xlabel('False Positive')
plt.ylabel('True Positive')

path3 = r'C:\Users\Pedro\Documents\churn\telecom_roccurve.png'
plt.savefig(path3, dpi=300, bbox_inches='tight')
plt.show()