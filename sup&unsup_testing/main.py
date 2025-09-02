import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans

# ========================KNN==================================

# def knn(main, data1=None, inp_trains1=None, inp_tests1=None, inp_k1=None, inp_ranstate1=None, error=None):
#     match main:
#         case "benar":
#             x_fitur = data1.iloc[:, 2:5]
#             y_label = data1.iloc[:, -1]

#             x_training, x_testing, y_training, y_testing = train_test_split(
#                 x_fitur, y_label, test_size=inp_tests1, train_size=inp_trains1, random_state=inp_ranstate1
#                 )
#             skala = StandardScaler()
#             x_training_x = skala.fit_transform(x_training)
#             x_testing_x = skala.transform(x_testing)

#             knn = KNeighborsClassifier
#             classifier = knn(n_neighbors=inp_k1)
#             classifier.fit(x_training_x, y_training)

#             y_prediksi = classifier.predict(x_testing_x)

#             akurasi = accuracy_score(y_testing, y_prediksi)

#             return akurasi
#         case "salah":
#             return error

# if __name__ == "__main__":
#     while True:
#         inp_data = input("\nMasukkan nama file: ")
#         try:
#             data = pd.read_csv(inp_data)
#             print("File ditemukan dan sudah terinput.")
#             try:
#                 inp_k = int(input("\nMasukkan nilai K: "))
#                 print("Nilai sudah terinput.")
#                 inp_ranstate = int(input("\nMasukkan random State: "))
#                 print("Nilai sudah terinput.")
#                 inp_trains = int(input("\nMasukkan data latih: "))
#                 inp_tests = int(input("Masukkan data uji: "))
#                 if inp_trains + inp_tests <= 100:
#                     print("Data terinput.")
#                     print("\nAkurasi nya adalah", int(knn("benar", data, inp_trains, inp_tests, inp_k, inp_ranstate)*100), "%")
#                     break
#                 else:
#                     print(knn("salah", error="\nJumlah data train dan test lebih dari 100."))
#                     break
#             except:
#                 print(knn("salah", error="\nData yang anda masukkan kosong atau tidak sesuai format."))
#                 break
#         except:
#             print(knn("salah", error="\nFile tidak ada."))
#             break

# ========================K-means==================================

# def kmeans(main, data1=None, inp_k1=None, error=None):
#     match main:
#         case "benar":
#             feature = data1[["Age", "EstimatedSalary", "Purchased"]]
#             km = KMeans(n_clusters=inp_k1)
#             km.fit(feature)
#             data1["result_cluster"] = km.labels_
#             return data1
#         case "salah":
#             return error

# if __name__ == "__main__":
#     while True:
#         inp_data = input("\nMasukkan nama file: ")
#         try:
#             data = pd.read_csv(inp_data)
#             print("File ditemukan dan sudah terinput.")
#             try:
#                 inp_k = int(input("\nMasukkan nilai K: "))
#                 print("Nilai sudah terinput.")
#                 print("\n", kmeans("benar", data, inp_k))
#                 break
#             except:
#                 print(kmeans("salah", error="\nData yang anda masukkan kosong atau tidak sesuai format."))
#                 break
#         except:
#             print(kmeans("salah", error="\nFile tidak ada."))
#             break

# =======================Naive Bayes==================================

# def nb(main, data1=None, inp_trains1=None, inp_tests1=None, inp_ranstate1=None, error=None):
#     match main:
#         case "benar":
#             x_fitur = data1.iloc[:, 2:5]
#             y_label = data1.iloc[:, -1]

#             x_training, x_testing, y_training, y_testing = train_test_split(x_fitur, y_label, test_size=inp_tests1, train_size=inp_trains1, random_state=inp_ranstate1)

#             model = GaussianNB()

#             model.fit(x_training, y_training)

#             prediksi = model.predict(x_testing)

#             akurasi = accuracy_score(y_testing, prediksi)

#             return akurasi
#         case "salah":
#             return error

# if __name__ == "__main__":
#     while True:
#         inp_data = input("\nMasukkan nama file: ")
#         try:
#             data = pd.read_csv(inp_data)
#             print("File ditemukan dan sudah terinput.")
#             try:
#                 inp_ranstate = int(input("\nMasukkan random State: "))
#                 print("Nilai sudah terinput.")
#                 inp_trains = int(input("\nMasukkan data latih: "))
#                 inp_tests = int(input("Masukkan data uji: "))
#                 if inp_trains + inp_tests <= 100:
#                     print("Data terinput.")
#                     print("\nAkurasi nya adalah", int(nb("benar", data, inp_trains, inp_tests, inp_ranstate)*100), "%")
#                     break
#                 else:
#                     print(nb("salah", error="\nJumlah data test lebih dari 100."))
#                     break
#             except:
#                 print(nb("salah", error="\nData yang anda masukkan kosong atau tidak sesuai format."))
#                 break
#         except:
#             print(nb("salah", error="\nFile tidak ada."))
#             break
