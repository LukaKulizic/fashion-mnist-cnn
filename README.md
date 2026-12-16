# CNN Clothes Classification – Fashion MNIST

1. Opis projekta

Cilj ovog projekta je razvoj konvolucione neuronske mreže (CNN) za automatsku klasifikaciju slika odeće korišćenjem Fashion MNIST skupa podataka.

Model na osnovu ulazne slike dimenzija 28 × 28 piksela prepoznaje kojoj od deset kategorija odeće i obuće pripada prikazani predmet.

Projekat obuhvata analizu i pripremu podataka, razvoj i treniranje CNN modela, optimizaciju hiperparametara, evaluaciju rezultata i poređenje različitih konfiguracija modela.

2. Skup podataka

Korišćen je Fashion MNIST skup podataka, koji sadrži 70.000 sivih slika odeće i obuće.

Osnovne karakteristike skupa:

- Ukupan broj slika: 70.000
- Trening skup: 60.000 slika
- Test skup: 10.000 slika
- Broj kategorija: 10
- Dimenzije slike: 28 × 28 piksela
- Format: slike u nijansama sive boje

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
- psutil
- Git i GitHub

4. Struktura projekta

```text
fashion-mnist-cnn/
├── data/
│   └── raw/
├── notebooks/
│   └── 01_data_exploration.ipynb
├── results/
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   ├── cv_comparison.png
│   ├── cv_results.csv
│   ├── final_learning_curves.png
│   ├── final_metrics.csv
│   ├── final_training_history.csv
│   ├── hyperparameter_search_comparison.png
│   ├── hyperparameter_search_results.csv
│   ├── learning_curves.png
│   ├── mlflow_metrics_history.csv
│   ├── mlflow_run_parameters.csv
│   ├── precision_recall_curves.png
│   ├── resource_metrics.csv
│   ├── roc_curves.png
│   └── training_history.csv
├── src/
│   ├── cross_validation.py
│   ├── data_preprocessing.py
│   ├── export_mlflow_logs.py
│   ├── final_evaluation.py
│   ├── hyperparameter_search.py
│   ├── model.py
│   ├── resource_monitor.py
│   ├── roc_pr_curves.py
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

Napomena: Trenirani modeli, sirovi podaci i MLflow lokalna baza nisu deo Git repozitorijuma jer su obuhvaćeni pravilima u `.gitignore`.

5. Analiza i priprema podataka

5.1. Analiza podataka

U početnoj fazi projekta izvršena je analiza Fashion MNIST skupa podataka u Jupyter Notebook okruženju.

Analiza je obuhvatila:

- Učitavanje i pregled strukture podataka.
- Proveru nedostajućih i dupliranih vrednosti.
- Analizu raspodele slika po kategorijama.
- Vizuelni prikaz primera slika iz svih deset kategorija.
- Prikaz prosečnih slika za svaku kategoriju.
- Analizu vrednosti piksela (minimum, maksimum, prosek i standardna devijacija).
- Analizu korelacije između osnovnih karakteristika slika.

Analizom su pronađena 43 duplirana reda u trening skupu i jedan duplirani red u test skupu. Duplikati su identifikovani i evidentirani, ali nisu automatski uklonjeni iz podataka.

5.2. Priprema podataka

Za pripremu podataka napravljen je poseban Python modul `src/data_preprocessing.py`, koji omogućava ponovljivu obradu podataka.

Postupak pripreme obuhvata:

- Učitavanje trening i test podataka iz CSV fajlova.
- Proveru ispravnosti ulaznih podataka: postojanje potrebnih fajlova i kolona, očekivani broj piksela, nedostajuće vrednosti i numerička ispravnost podataka.
- Proveru da su vrednosti piksela u opsegu 0–255 i da su oznake klasa celobrojne vrednosti od 0 do 9.
- Proveru podudarnosti kolona piksela između trening i test skupa.
- Normalizaciju vrednosti piksela sa opsega 0–255 na opseg 0–1.
- Stratifikovanu podelu trening skupa na trening i validacioni skup u odnosu 80:20.
- Promenu dimenzija slika u format 1 × 28 × 28, prilagođen CNN arhitekturi.
- Konverziju podataka u PyTorch tenzore.
- Kreiranje DataLoader objekata za učitavanje podataka tokom treniranja.

Nakon početne podele, skupovi sadrže:

- Trening skup: 48.000 primera
- Validacioni skup: 12.000 primera
- Test skup: 10.000 primera

Test skup je sačuvan odvojeno i nije korišćen tokom izbora konfiguracije modela.

Za cross-validation eksperimente korišćen je kompletan trening skup od 60.000 primera.

6. MLflow praćenje eksperimenata i početni rezultati

Za praćenje eksperimenata korišćen je MLflow. Implementirano je automatsko beleženje parametara modela, metrika tokom treniranja i rezultata validacije.

Prvi eksperiment, pod nazivom `CNN_Baseline`, koristio je sledeće parametre:

- Arhitektura: FashionCNN
- Optimizator: Adam
- Learning rate: 0.001
- Broj epoha: 10
- Batch size: 64
- Funkcija gubitka: CrossEntropyLoss

Tokom početnog treniranja ostvarena je najbolja validaciona tačnost od 92,07%, u devetoj epohi.

MLflow beleži parametre, metrike i artefakte eksperimenata, čime omogućava pregled i poređenje rezultata različitih konfiguracija modela.

7. Cross-validation i poređenje modela

Za poređenje različitih CNN konfiguracija primenjena je metoda Stratified 3-Fold Cross-Validation, uz fiksno seme slučajnosti (`random_state=42`).

Testirano je pet različitih konfiguracija modela.

7.1. Testirane konfiguracije

CNN_Baseline

- Konvolucioni kanali: 32, 64
- Broj potpuno povezanih jedinica: 128
- Dropout: 0.25
- Learning rate: 0.001

CNN_Small

- Konvolucioni kanali: 16, 32
- Broj potpuno povezanih jedinica: 64
- Dropout: 0.25
- Learning rate: 0.001

CNN_Large_FC

- Konvolucioni kanali: 32, 64
- Broj potpuno povezanih jedinica: 256
- Dropout: 0.25
- Learning rate: 0.001

CNN_Deep

- Konvolucioni kanali: 32, 64, 128
- Broj potpuno povezanih jedinica: 128
- Dropout: 0.30
- Learning rate: 0.001

CNN_High_Dropout

- Konvolucioni kanali: 32, 64
- Broj potpuno povezanih jedinica: 128
- Dropout: 0.50
- Learning rate: 0.0005

Svaka konfiguracija trenirana je tokom 10 epoha na svakom od tri fold-a. Za sve konfiguracije korišćene su iste podele podataka radi objektivnijeg poređenja.

7.2. Rezultati cross-validation eksperimenta

Rezultati predstavljaju srednju vrednost najboljih validacionih tačnosti ostvarenih na tri fold-a.

CNN_Baseline

- Srednja tačnost: 91,67%
- Standardna devijacija: 0,10%
- Srednji validacioni loss: 0,2322

CNN_Small

- Srednja tačnost: 90,51%
- Standardna devijacija: 0,22%
- Srednji validacioni loss: 0,2633

CNN_Large_FC

- Srednja tačnost: 92,15%
- Standardna devijacija: 0,23%
- Srednji validacioni loss: 0,2249

CNN_Deep

- Srednja tačnost: 91,61%
- Standardna devijacija: 0,17%
- Srednji validacioni loss: 0,2334

CNN_High_Dropout

- Srednja tačnost: 90,57%
- Standardna devijacija: 0,13%
- Srednji validacioni loss: 0,2609

7.3. Izbor najbolje konfiguracije

Konfiguracija `CNN_Large_FC` ostvarila je najbolju srednju validacionu tačnost od 92,15%, kao i najnižu srednju validacionu vrednost funkcije gubitka.

Zbog toga je izabrana za završno treniranje i evaluaciju.

Rezultati poređenja sačuvani su u:

- `results/cv_results.csv` – rezultati svih konfiguracija i fold-ova.
- `results/cv_comparison.png` – grafičko poređenje konfiguracija.

Detaljna istorija metrika tokom treniranja po epohama i foldovima dostupna je u MLflow-u, dok CSV izveštaj sadrži najbolje validacione rezultate za svaku konfiguraciju i fold.

7.4. Optimizacija hiperparametara pomoću Random Search metode

Pored poređenja različitih arhitektura modela, izvršena je i automatska optimizacija hiperparametara pomoću Random Search metode.

Ispitivani hiperparametri obuhvatali su:
- Broj potpuno povezanih jedinica: 128 i 256.
- Dropout: 0.25 i 0.50.
- Learning rate: 0.0005 i 0.001.

Od ukupno osam mogućih kombinacija slučajnim izborom ispitane su tri kombinacije. Svaka je evaluirana pomoću Stratified 3-Fold Cross-Validation metode, uz 10 epoha treniranja po foldu.

Ostvareni rezultati:

- CNN_HPO_1: srednja tačnost 91,67%.
- CNN_HPO_2: srednja tačnost 91,31%.
- CNN_HPO_3: srednja tačnost 91,10%.

Najbolji rezultat ostvarila je konfiguracija CNN_HPO_1, sa srednjom tačnošću od 91,67%.

Ova konfiguracija nije nadmašila prethodno izabranu konfiguraciju CNN_Large_FC, koja je ostvarila 92,15% srednje validacione tačnosti.

Rezultati optimizacije sačuvani su u:
- `results/hyperparameter_search_results.csv`
- `results/hyperparameter_search_comparison.png`

Svi eksperimenti i njihovi parametri i metrike evidentirani su u MLflow-u.

8. Konačna evaluacija modela

Nakon izbora najbolje konfiguracije, model `CNN_Large_FC` ponovo je treniran na kompletnom trening skupu od 60.000 slika, tokom 10 epoha.

Konačna evaluacija izvršena je na odvojenom test skupu od 10.000 slika.

8.1. Parametri završnog modela

- Konvolucioni kanali: 32 i 64
- Broj potpuno povezanih jedinica: 256
- Dropout: 0.25
- Optimizator: Adam
- Learning rate: 0.001
- Broj epoha: 10
- Batch size: 64
- Funkcija gubitka: CrossEntropyLoss

8.2. Konačni rezultati

Rezultati na test skupu:

- Test accuracy: 92,71%
- Test loss: 0,2012
- Macro precision: 0,9274
- Macro recall: 0,9271
- Macro F1-score: 0,9270

Model je uspešno klasifikovao 9.271 od ukupno 10.000 test slika.

Performanse modela:

- Broj parametara: 824.458
- Veličina modela: 3,15 MB
- Vreme treniranja: 3,85 minuta
- Vreme testiranja: 1,74 sekunde

8.3. Rezultati po kategorijama

Najbolji F1 rezultati ostvareni su za sledeće kategorije:

- Trouser: 0,99
- Bag: 0,99
- Sandal: 0,98
- Ankle boot: 0,97

Najveće poteškoće model je imao pri klasifikaciji kategorije Shirt, za koju je ostvario F1-score od 0,79.

Detaljni rezultati za svaku kategoriju sačuvani su u `results/classification_report.csv`.

Matrica konfuzije dostupna je u `results/confusion_matrix.png`, dok su grafikoni završnog treniranja sačuvani u `results/final_learning_curves.png`.

8.4. ROC i Precision-Recall evaluacija

Za dodatnu procenu performansi završnog modela izračunate su ROC i Precision-Recall krive za svih deset kategorija.

Korišćena je One-vs-Rest metoda, pri kojoj se svaka kategorija posmatra kao posebna binarna klasifikacija u odnosu na ostale kategorije.

Ostvareni rezultati:

- Macro ROC-AUC: 0,9962
- Macro Average Precision: 0,9730

Rezultati ukazuju na veoma dobru sposobnost modela da razlikuje različite kategorije odeće i obuće.

Grafikoni su sačuvani u:

- `results/roc_curves.png` – ROC krive za svih deset kategorija.
- `results/precision_recall_curves.png` – Precision-Recall krive za svih deset kategorija.

Evaluacija je implementirana u posebnoj skripti `src/roc_pr_curves.py`, a rezultati su evidentirani u posebnom MLflow run-u `CNN_Large_FC_ROC_PR` u okviru eksperimenta `Fashion-MNIST-CNN`.

8.5. MLflow završni eksperiment

Završni eksperiment evidentiran je u MLflow-u pod nazivom `CNN_Large_FC_Final`.

Sačuvani su parametri, metrike treniranja i testiranja, istorija treniranja, klasifikacioni izveštaj, matrica konfuzije i model.

Dodatni ROC i Precision-Recall rezultati evidentirani su u posebnom MLflow run-u u okviru istog eksperimenta.

8.6. Hardverski resursi i okruženje

Projekat je razvijan i treniran u sledećem okruženju:

- Procesor: AMD Ryzen 3 4100 4-Core Processor
- RAM memorija: 15,89 GB
- Python: 3.12
- PyTorch: 2.15.0+cpu
- Uređaj za treniranje: CPU
- CUDA: nije dostupna u korišćenom PyTorch okruženju

Treniranje završnog modela trajalo je 3,85 minuta, dok je evaluacija na test skupu trajala 1,74 sekunde.

Veličina sačuvanog modela iznosi 3,15 MB, uz ukupno 824.458 parametara.

8.7. Merenje potrošnje memorije

Za dodatnu procenu upotrebljenih resursa izvršeno je merenje zauzeća RAM memorije tokom inferencije, korišćenjem biblioteke `psutil`.

Rezultati merenja:

- Početna zauzetost RAM-a: 800,97 MB
- Maksimalna zabeležena zauzetost RAM-a: 814,77 MB
- Razlika u zauzeću memorije tokom merenja: 13,80 MB
- Vreme inferencije: 2,438 sekundi
- Test accuracy: 92,71%

Merenje predstavlja ukupnu zauzetost memorije Python procesa, uključujući učitani model i podatke, a ne isključivo memoriju neuronske mreže.

Vreme inferencije dobijeno ovom skriptom razlikuje se od vremena testiranja navedenog u završnoj evaluaciji zbog zasebnog merenja i uslova izvršavanja.

Rezultati su sačuvani u `results/resource_metrics.csv`, dok je skripta za merenje resursa implementirana u `src/resource_monitor.py`.

9. Pokretanje projekta

9.1. Preuzimanje repozitorijuma

Repozitorijum se preuzima komandom:

`git clone https://github.com/LukaKulizic/fashion-mnist-cnn.git`

Nakon preuzimanja potrebno je ući u glavni folder projekta:

`cd fashion-mnist-cnn`

9.2. Kreiranje virtuelnog okruženja

Virtuelno okruženje kreira se komandom:

`python -m venv .venv`

Aktivacija virtuelnog okruženja u Windows PowerShell-u:

`.venv\Scripts\Activate.ps1`

9.3. Instalacija zavisnosti

Sve potrebne biblioteke instaliraju se pomoću fajla `requirements.txt`:

`pip install -r requirements.txt`

9.4. Priprema podataka

Potrebno je preuzeti Fashion MNIST skup podataka sa Kaggle-a i smestiti CSV fajlove u folder `data/raw/`.

Potrebni su fajlovi:

- `fashion-mnist_train.csv`
- `fashion-mnist_test.csv`

9.5. Pokretanje analize podataka

Notebook za analizu podataka pokreće se komandom:

`jupyter notebook notebooks/01_data_exploration.ipynb`

9.6. Pokretanje početnog treniranja

Početno treniranje CNN modela i MLflow praćenje pokreću se komandom:

`python src/train.py`

9.7. Pokretanje cross-validation eksperimenata

Poređenje pet različitih konfiguracija modela pomoću Stratified 3-Fold Cross-Validation metode pokreće se komandom:

`python src/cross_validation.py`

9.8. Pokretanje završne evaluacije

Završno treniranje izabrane konfiguracije i evaluacija na test skupu pokreću se komandom:

`python src/final_evaluation.py`

9.9. Pokretanje ROC i Precision-Recall evaluacije

Nakon završnog treniranja, ROC i Precision-Recall evaluacija pokreće se komandom:

`python src/roc_pr_curves.py`

Ova skripta koristi već sačuvani završni model i ne zahteva ponovno treniranje.

9.10. Merenje upotrebljenih resursa

Nakon završnog treniranja i čuvanja modela, merenje potrošnje RAM memorije i vremena inferencije pokreće se komandom:

`python src/resource_monitor.py`

Rezultati merenja automatski se čuvaju u `results/resource_metrics.csv`.

9.11. Pokretanje MLflow interfejsa

MLflow interfejs pokreće se komandom:

`mlflow ui`

Nakon pokretanja, rezultati eksperimenata mogu se pregledati u internet pregledaču na adresi:

`http://127.0.0.1:5000`

9.12. Optimizacija hiperparametara

Automatska optimizacija hiperparametara pomoću Random Search metode pokreće se komandom:

`python src/hyperparameter_search.py`

U okviru eksperimenta ispitane su tri kombinacije hiperparametara, uz Stratified 3-Fold Cross-Validation metodu i 10 epoha treniranja po foldu.

Rezultati optimizacije čuvaju se u:
- `results/hyperparameter_search_results.csv`
- `results/hyperparameter_search_comparison.png`

9.13. Izvoz MLflow rezultata

Izvoz istorije metrika i hiperparametara iz MLflow eksperimenata u CSV format pokreće se komandom:

`python src/export_mlflow_logs.py`

Rezultati se čuvaju u:
- `results/mlflow_metrics_history.csv` – istorija metrika po epohama i foldovima.
- `results/mlflow_run_parameters.csv` – hiperparametri svih zabeleženih eksperimenata.

10. Status projekta

- Analiza i vizuelizacija Fashion MNIST skupa podataka – završeno.
- Priprema i normalizacija podataka – završeno.
- Implementacija CNN arhitekture – završeno.
- Početno treniranje modela – završeno.
- Integracija MLflow praćenja eksperimenata – završeno.
- Implementacija Stratified 3-Fold Cross-Validation metode – završeno.
- Poređenje pet različitih konfiguracija modela – završeno.
- Izbor najbolje konfiguracije – završeno.
- Završno treniranje na kompletnom trening skupu – završeno.
- Konačna evaluacija na test skupu – završeno.
- ROC i Precision-Recall evaluacija – završeno.
- Merenje upotrebljenih resursa – završeno.
- Evidentiranje rezultata u MLflow-u – završeno.
- Dokumentacija i Git verzionisanje projekta – završeno.
- Implementacija Random Search optimizacije hiperparametara – završeno.
- Poređenje tri kombinacije hiperparametara – završeno.
- Izvoz istorije MLflow metrika i hiperparametara u CSV format – završeno.