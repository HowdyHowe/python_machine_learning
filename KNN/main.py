import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Membaca dataset
print("1.")
dataset = pd.read_csv("Iris.csv")
print(dataset)

# 2. Memisahkan fitur X dan label Y dengan mengecualikan kolom "id"
print("\n2.")
data = []
for i in dataset:
    if i == "Species":
        y = dataset[i]
    else:
        if i == "Id":
            pass
        else:
            data.append(i)

x = dataset[data]
print(f"fitur: \n{x}")
print(f"\nLabel: \n{y}")

# 3. Membagi dataset menjadi data latih dan data uji dengan rasio 70:30 dan random_state = 1
print("\n3.")
data_latih = x.sample(frac=0.3, random_state=1)
data_uji = x.drop(data_latih.index)

print(f"Data latih: {data_latih.shape[0]}")
print(f"Data uji: {data_uji.shape[0]}")

# 4. lakukan proses untuk menormalisasi fitur
print("\n4.")
skala_mms = MinMaxScaler()
x_latih = skala_mms.fit_transform(data_latih)
x_uji = skala_mms.transform(data_uji)
print(x_latih)
print(x_uji)

# 5. Lakukan proses untuk melatih model KNN dengan nilai k = 5
print("\n5.")
x_train, x_test, y_train, y_test = train_test_split(x.values, y, test_size=0.3, random_state = 0)
knn = KNeighborsClassifier(n_neighbors = 5)

# 6. Lakukan proses memprediksi data uji
print("\n6.")
knn.fit(x_train, y_train)
prediksi = knn.predict(x_test)

# 7.Hitung akurasi model
print("\n7.")
print(f"Akurasi model dengan k=5 adalah: {accuracy_score(y_test, prediksi)*100}")
