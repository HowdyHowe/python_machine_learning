import pandas as pd
from sklearn import preprocessing
from sklearn.cluster import KMeans

# membaca data
data = pd.read_csv("diabetes.csv")

# membersihkan data
for i in data:
    data.rename(columns={i : i.strip()}, inplace=True)
df_records_dropped = data.dropna(axis=0, how='any')

# normalisasi data
diabetes_data = preprocessing.normalize(data, axis=0)
diabetes_data_df = pd.DataFrame(diabetes_data, columns=[data.columns])

# jumlah cluster
inp_clus = 5

# clustering
feature = diabetes_data_df
km = KMeans(n_clusters=inp_clus)
km.fit(feature)
diabetes_data_df["result_cluster"] = km.labels_

print(diabetes_data_df)