import json # kniznica na citanie .jsonl suborov
import numpy as np # kniznica na efektivnu pracu s ciselnymi polami a maticami

cesta = "C:\\BP\\data\\ember_dataset_2018_2\\ember2018\\train_features_1.jsonl" # cesta k trenovaciemu datasetu s vlastnostami suborov

# vybrane vlastnosti ako zoznam dvojic tuple(sekcia v .jsonl riadku, nazov vlastnosti)
vlastnosti = [
    ("general", "size"),
    ("general", "imports"),
    ("general", "exports"),
    ("general", "has_signature"),
    ("general", "has_debug"),
    ("general", "has_resources"),
    ("general", "has_tls"),
    ("general", "symbols"),
    ("strings", "entropy"),
    ("strings", "urls"),
    ("strings", "registry"),
    ("strings", "MZ"),
]

riadky = [] # hodnoty vlastností pre kazdy subor ako matica kde pre kazdy subor (riadok matice) je zoznam (hodnoty v stlpcoch matice) hodnot jeho vlastností
oznacenia = [] # hodnoty oznaceni pre kazdy subor
nazvy_vlastnosti = [vlastnost for _, vlastnost in vlastnosti]

# otvor subor s vlastnostami o suboroch
with open(cesta, "r", encoding="utf-8") as f:

    # pocitadla
    pocet_malverov = 0
    pocet_neskodnych = 0

    # pre kazdy riadok otvoreneho suboru
    for riadok in f:

        slovnik = json.loads(riadok) # konvertuj nacitany riadok z textu na slovnik (str -> dict)
        label = slovnik["label"] # vyber jeho oznacenie (malver = 1, neskodny = 0)

        # ak je neoznaceny alebo dane oznacenie bolo vybrane dostatocny pocet krat -> pokracuj citanim dalsieho riadku suboru
        if label == -1 or (label == 1 and pocet_malverov == 10000) or (label == 0 and pocet_neskodnych == 10000):
            continue

        # zvys pocitadlo pre dane oznacenie
        if label == 1:
            pocet_malverov += 1
        else: 
            pocet_neskodnych += 1

        oznacenia.append(label) # pridaj oznacenie pre dany riadok (subor)

        # pridaj hodnoty vlastností suboru do pomocneho zoznamu
        hodnoty = []
        for sekcia, vlastnost in vlastnosti:
            hodnoty.append(slovnik[sekcia][vlastnost])

        riadky.append(hodnoty) # pridaj zoznam (riadok matice) vlastností do zoznamu zoznamov (matice) "riadky"

        # ak uz bol vybrany dostatocny pocet suborov pre obe oznacenia -> skonci nacitavanie riadkov (vlastností suborov) nacitaneho suboru
        if pocet_malverov == 10000 and pocet_neskodnych == 10000:
            break


# konvertovanie python zoznamov na numpy polia kvoli efektivite a zrychleniu vypoctov
X = np.array(riadky, dtype=np.float64)
y = np.array(oznacenia, dtype=np.int8)
nazvy_vlastnosti = np.array(nazvy_vlastnosti, dtype=str)

# ulozenie potrebnych dat na disk aby nebolo potrebne opakovane nacitavat data zo suborov pri ladeni genetickeho algoritmu
np.save("C:\\BP\\data\\spracovane\\X", X)
np.save("C:\\BP\\data\\spracovane\\y", y)
np.save("C:\\BP\\data\\spracovane\\nazvy_vlastnosti", nazvy_vlastnosti)

# kontrolne vypisy
print(X.shape, y.shape)
print(nazvy_vlastnosti)
