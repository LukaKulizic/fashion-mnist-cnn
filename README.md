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


5. Analiza i priprema podataka

5.1. Analiza podataka

U početnoj fazi projekta izvršena je analiza Fashion MNIST skupa podataka u Jupyter Notebook okruženju. Analiza je obuhvatila:
- Učitavanje i pregled strukture podataka.
- Proveru nedostajućih i dupliranih vrednosti.
- Analizu raspodele slika po kategorijama.
- Vizuelni prikaz primera slika iz svih deset kategorija.
- Prikaz prosečnih slika za svaku kategoriju.
- Analizu vrednosti piksela (minimum, maksimum, prosek i standardna devijacija).
- Analizu korelacije između osnovnih karakteristika slika.

5.2. Priprema podataka

Za pripremu podataka napravljen je poseban Python modul src/data_preprocessing.py, koji omogućava ponovljivu obradu podataka.
Postupak pripreme obuhvata:
- Učitavanje trening i test podataka iz CSV fajlova.
- Normalizaciju vrednosti piksela sa opsega 0–255 na opseg 0–1.
- Podelu početnog trening skupa na trening i validacioni skup, u odnosu 80:20.
- Korišćenje stratifikovane podele kako bi zastupljenost svih deset kategorija ostala očuvana.
- Promenu dimenzija slika u format 1 × 28 × 28, prilagođen CNN arhitekturi.
- Konverziju podataka u PyTorch tenzore.
- Kreiranje DataLoader objekata za učitavanje podataka tokom treniranja.

Nakon podele, skupovi sadrže:
Skup            Broj primera
Trening         48.000
Validacioni     12.000
Test            10.000
Ukupno          70.000

Test skup se čuva odvojeno i koristiće se za završnu evaluaciju modela, nakon završetka treniranja i podešavanja hiperparametara.

6. Status projekta

Završena je početna analiza Fashion MNIST skupa podataka i implementirana je Python skripta za njihovu pripremu i obradu. Podaci su učitani, normalizovani i podeljeni na trening, validacioni i test skup.
Trenutna faza projekta obuhvata razvoj konvolucione neuronske mreže (CNN), nakon čega će uslediti treniranje, optimizacija hiperparametara, eksperimenti i evaluacija različitih konfiguracija modela.