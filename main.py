'''**Echipa**: 31-E1  
**Studenti**: IOSA ROXANA-ELENA, VARGA ELORA  
**Tema proiect**: D7-T2 | Detectia anomaliilor
'''
#TODO1 : bibliotecile necesare si incarcarea datelor
import pandas as pd #pentru datele tabelare si citirea lor din csv
import numpy as np #pentru calcule matematice
from scipy import stats #pentru calcule statistice (z-score)
from sklearn.ensemble import IsolationForest #pentru izolarea anomaliilor folosind arbori 
from sklearn.metrics import classification_report, confusion_matrix #pentru evaluarea performantei
#citirea datelor din fisierul csv
try:
    df = pd.read_csv('dataset.csv')
    print('Setul de date a fost incarcat cu succes')
    print(f' Dimensiunea setului de date: {df.shape[0]} linii, {df.shape[1]} coloane')
except FileNotFoundError:
    print('Fisierul de date nu a fost gasit')
    exit()
#eliminam coloana id
if 'id' in df.columns:
    df = df.drop(columns=['id']) 
#pentru valorile lipsa din coloana smoking_status
if 'smoking_status' in df.columns:
    df['smoking_status'] = df['smoking_status'].fillna(df['smoking_status'].mode()[0]) 
#separam coloanele numerice de restul
coloane=['age','avg_glucose_level','bmi']

#TODO2 : Z-score (outlier=valori mai mari decat un anumit nivel) pentru coloanele numerice selectate
threshold = 3 #valoarea considerata anomalie
outliers_z_scores = {}
all_z_outliers = set()
for col in coloane:
    z_scores = np.abs(stats.zscore(df[col])) #z-score absolut pentru fiecare valoare din coloana 
    outlier_indices=np.where(z_scores>threshold)[0] #indexii valorilor care depasesc pragul
    outliers_z_scores[col] = outlier_indices
    print(f'Coloana {col} : Am gasit {len(outlier_indices)} outliers ')
all_z_outliers = set([index for indices in outliers_z_scores.values() for index in indices])
print(f'Total randuri identificate ca outliers prin Z-score : {len(all_z_outliers)}')

#TODO3:Isolation Forest 
X=df.drop(columns=['stroke'])
X=pd.get_dummies(X , drop_first=True) #coloane text --> coloane numerice dummy(0/1)
Y_true=df['stroke']
#estimez procentul de anomalii din setul de date 
iso_forest=IsolationForest(contamination=0.05, random_state=42)
predictions=iso_forest.fit_predict(X)
#predictii --> valori binare: -1 pentru anomalii, 1 pentru normal 
Y_pred=np.where(predictions==-1,1,0) 
#evalaorea performantei 
print('Matricea de confuzie pentru detectia anomaliilor folosind Isolation Forest:')
print(confusion_matrix(Y_true,Y_pred))
print('Raport de clasificare pentru detectia anomaliilor folosind Isolation Forest:')
print(classification_report(Y_true,Y_pred,target_names=['Normal(0)','Anomalie(1)']))

'''Bibliografie:
1.Pandas : https://pandas.pydata.org/docs/
2.Scipy : https://docs.scipy.org/doc/scipy/
3.Scikit-learn : https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
4.Numpy : https://numpy.org/doc/
5.https://medium.com/@corymaklin/isolation-forest-799fceacdda4
6.https://www.kaggle.com/code
Mentionam ca in cadrul acestui proiect am folosit si generative AI pentru a ne ajuta mai bine la intelegerea conceptelor in urmatoarele secvente de cod :
-la completarea valorilor lipsa din coloana smoking_status pentru a nu sterge linii din setul de date. 
Solutie sugerata : sintaxa df.mode()[0] .
-la maparea predictiilor - stim ca Isolation Forest returneaza -1 pentru anomalii si 1 pentru normal iar pentru matricea de confuzie avem nevoie de valori binare 0 si 1 . 
Solutie generata : numpy.where in loc de o bucla for.
-la clasificarea raportului se afisau valori de 0 si 1. 
Solutie sugerata : utilizarea parametrului target_names pentru a putea eticheta rezultatele.
'''



