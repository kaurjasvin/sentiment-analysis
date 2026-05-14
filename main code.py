import pandas as pd
import re
import nltk
nltk.download("punkt_tab")
nltk.download("stopwords")
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score,recall_score,f1_score,accuracy_score,confusion_matrix
#step 1 data collection read the dataset
df=pd.read_csv("IMDB Dataset.csv")
print(df)
print(df.head())
print(df["review"][2])
#step 2 data preprocessing
#convert text to lowercase
df["review"]=df["review"].str.lower()
print("-------all data convert into lower case-------\n",df["review"])

#convert the numeric values into string like int,float values are converted into string
df["review"]=df["review"].astype(str)
print("-------data after converting all into string datatypes:---------\n",df["review"])

#remove html tags using regex
df["review"]=df["review"].apply(lambda x: re.sub(r"<.*?>"," ",x))
print("---------data after removing html tags:--------\n",df["review"])

#tokenization means sentence is divided into words
df["tokens"]=df["review"].apply(nltk.word_tokenize)
print("-------data after tokenization--------\n",df["tokens"])

#remove stopwords
stopwords=nltk.corpus.stopwords.words("english")
df["tokens"]=df["tokens"].apply(lambda x:[word for word in x if word not in stopwords])
print("-------data after remove stopwords--------\n",df["tokens"])

#remove symbols and punctuation(e.g.,.,!,?,etc)
df["tokens"]=df["tokens"].apply(lambda x: [word for word in x if word.isalpha()])
print("--------Data after removing symbols and punctuation:---------\n",df["tokens"])

#then converted to string'
df["cleaned review"]=df["tokens"].apply(lambda x: " ".join(x))

#sentiment labels to binary values
df["sentiment"]=df["sentiment"].map({"positive":1,"negative" : 0})
print("----------binary labels-------------",df["sentiment"])

#remove missing values
df=df.dropna(subset=["sentiment"])

#step 3 ; SPLIT DATASET INTO Trining and testing
X=df["cleaned review"]
y=df["sentiment"]

x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#step4 feature extraction
vectorizer=TfidfVectorizer()
x_train_vectors=vectorizer.fit_transform(x_train)
x_test_vectors=vectorizer.transform(x_test)
print(x_train_vectors)
print(x_train_vectors.shape)

features_names=vectorizer.get_feature_names_out()
print("Featture names",features_names)
print("feature length",len(features_names))

#step 5 : implement naive bayes algorithm
from sklearn.naive_bayes import MultinomialNB

model=MultinomialNB()
model.fit(x_train_vectors,y_train)
y_pred=model.predict(x_test_vectors)
print('prediction of naive bayres algorithm',y_pred)

dt=DecisionTreeClassifier(criterion="entropy",random_state=False)
dt.fit(x_train_vectors,y_train)
y_pred_dt=dt.predict(x_test_vectors)
print(y_pred_dt)

#model evaluation
accurcy_nb=accuracy_score(y_test,y_pred)
print(accurcy_nb)

accuarcy_dt=accuracy_score(y_test,y_pred_dt)
print(accuarcy_dt)

