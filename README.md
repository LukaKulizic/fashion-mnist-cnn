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
├── data/
│   └── raw/
│
├── experiments/
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── results/
│   ├── training_history.csv
│   └── learning_curves.png
│
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   └── train.py
│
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

6. MLflow praćenje eksperimenata i početni rezultati

Za praćenje eksperimenata korišćen je MLflow. Implementirano je automatsko beleženje parametara modela, metrika tokom treniranja i rezultata validacije.

Prvi eksperiment, pod nazivom `CNN_Baseline`, koristio je:
- Arhitekturu: FashionCNN
- Optimizator: Adam
- Learning rate: 0.001
- Broj epoha: 10
- Batch size: 64
- Funkciju gubitka: CrossEntropyLoss

Tokom početnog treniranja ostvarena je najbolja validaciona tačnost od **92,07%**, u devetoj epohi.

MLflow automatski beleži parametre, metrike i artefakte svakog pokrenutog eksperimenta, čime omogućava pregled i poređenje rezultata različitih konfiguracija modela:
- `training_history.csv` – istorija treniranja i validacije.
- `learning_curves.png` – grafikoni promene loss i accuracy vrednosti.
- `best_model.pth` – sačuvani najbolji model.

Ovi rezultati predstavljaju početnu osnovu za dalje eksperimente i poređenje različitih konfiguracija CNN modela.

7. Trenutni status projekta

- Analiza i vizuelizacija Fashion MNIST skupa podataka – završeno.
- Priprema i normalizacija podataka – završeno.
- Implementacija početne CNN arhitekture – završeno.
- Početno treniranje modela – završeno.
- Integracija MLflow praćenja eksperimenata – završeno.
- Cross-validation i optimizacija hiperparametara – u planu.
- Poređenje najmanje pet konfiguracija modela – u planu.
- Konačna evaluacija na test skupu – u planu.