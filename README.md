CNN Clothes Classification – Fashion MNIST

1. Opis projekta

Cilj ovog projekta je razvoj konvolucione neuronske mreže (CNN) za automatsku klasifikaciju slika odeće korišćenjem Fashion MNIST skupa podataka.

Model će na osnovu ulazne slike dimenzija 28 × 28 piksela prepoznavati kojoj od deset kategorija odeće pripada prikazani predmet.

Projekat obuhvata analizu i pripremu podataka, razvoj i treniranje CNN modela, optimizaciju hiperparametara, evaluaciju rezultata i poređenje različitih konfiguracija modela.

2. Skup podataka

Korišćen je Fashion MNIST skup podataka, koji sadrži 70.000 sivih slika odeće i obuće:

- 60.000 slika za treniranje.
- 10.000 slika za testiranje.
- 10 različitih kategorija.
- Dimenzije svake slike: 28 × 28 piksela.

Izvor podataka: [Fashion MNIST – Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist)

3. Korišćene tehnologije

- Python 3.12
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- MLflow
- Git i GitHub

4. Struktura projekta

fashion-mnist-cnn/
│
├── .venv/
├── data/
│   └── raw/
├── experiments/
├── notebooks/
│   └── 01_data_exploration.ipynb
├── results/
├── src/
├── .gitignore
├── README.md
└── requirements.txt


5. Dosadašnji rad

- Preuzimanje i učitavanje Fashion MNIST skupa podataka.
- Analiza strukture i dimenzija podataka.
- Provera nedostajućih i dupliranih vrednosti.
- Analiza raspodele kategorija.
- Vizuelni prikaz pojedinačnih i prosečnih slika.
- Analiza vrednosti piksela i korelacije između karakteristika slika.

6. Status projekta

Projekat je trenutno u fazi pripreme podataka i razvoja CNN modela. Rezultati eksperimenata i konačna evaluacija biće dodati nakon završetka treniranja i testiranja modela.