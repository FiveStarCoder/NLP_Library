from app import Classifier, SupportVectorClassifier, DTC,NeigbhorClassifier, SGD, GBC,GaussianProcess
import pandas as pd

data=pd.read_csv("data.csv")
x=data.iloc[:,0]
y=data.iloc[:,1]


a=GaussianProcess(embeding='tfidf')
a.fit(x,y)
print("Prediction :\t",a.predict('I am Khan'))
# print("Proba:\t",a.predict_proba())
print("Score:\t",round(a.score(),2))
a.export_model(model_name='mymodel',path='model')
# print(a.getCoefficients())
# print(a.getIntercept())
print(a.getConfusionMatrix())
print(a.getClassificationReport())
print(a.getPrecisionScore())


# 1- Irrelevant
# 2- Negative
# 3- Neutral
# 4- Positive

##########################
