from app import Classifier, SupportVectorClassifier, DTC,NeigbhorClassifier, SGD, GBC,GaussianProcess, NMeans
import pandas as pd

data=pd.read_csv("data.csv")
x=data.iloc[:,0]
y=data.iloc[:,1]


a=NMeans(embeding='tfidf')
a.fit(x,y)
print("Prediction :\t",a.predict('I am Khan'))
print("Inertia:\t",a.get_inertia())
print("Labels:\t",a.get_labels())
print("Centroids:\t",a.get_centroids())
print("N_Iterations:\t",a.get_n_iterations())
print("N Features:\t",a.get_n_features())
a.export_model(model_name='mymodel',path='model')

# 1- Irrelevant
# 2- Negative
# 3- Neutral
# 4- Positive

##########################
