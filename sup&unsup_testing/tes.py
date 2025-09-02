x_fitur = data.iloc[:, :]
y_label = data.iloc[:, :]

x_training, x_testing, y_training, y_testing = train_test_split(x_fitur, y_label, train_size=0, test_size=0, random_state=0)

skala = standardscaler()

x_training_x = skala.fit_transform(x_training)
x_testing_x = skala.transform(x_testing)

knn = Kneirestneigbours

classifier = knn(n_neighbours=0)
classifier.fit(x_training_x, y_training)

prediksi = classifier.predict(x_testing_x)

akurasi = accuracy_score(x_testing, prediksi)
