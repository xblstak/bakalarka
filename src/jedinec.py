import numpy as np # kniznica na efektivnu pracu s ciselnymi polami a maticami
import random # kniznica na generovanie pseudonahodnych cisel

X = np.load("C:\\BP\\data\\spracovane\\X.npy") # nacitanie suborov (riadkov matice) s vlastnostami (stlpce matice)
y = np.load("C:\\BP\\data\\spracovane\\y.npy") # nacitanie oznaceni suborov (riadkov matice X)
nazvy_vlastnosti = np.load("C:\\BP\\data\\spracovane\\nazvy_vlastnosti.npy") # nacitanie nazvov vlastností (nazvy stlpcov matice X)

hodnoty_od_do = np.linspace(0, 1, 101) # 101 hodnot od 0 po 1 (0.00, 0.01, ...., 1.00) pre kvantily
kvantily = np.quantile(X, hodnoty_od_do, axis=0) # matica kvantilov, pre kazdu vlastnost obsahuje kazdy i-ty kvantil (i = [0.00 , 0.01, ...., 1])

# funkcia vrati prah (hodnotu vlastnosti) pre danu vlastnost a dane q
# vlastnost = index stlpca v X
def prah(vlastnost, q):

    # vrati hodnotu prahu danej vlastnosti pre dany q-kvantil
    # ak q nie je presne jedna z hodnot z hodnoty_od_do, np.interp() prah linearne dopocita zo susednych kvantilov
    return np.interp(q, hodnoty_od_do, kvantily[:, vlastnost])

pocet_genov = 8 # pevny pocet genov

# funkcia nahodne vygeneruje gen (stvoricu: aktivna, vlastnost, znamienko, q)
def nahodny_gen():

    gen = []

    gen.append(random.randint(0, 1))
    gen.append(random.randint(0, len(nazvy_vlastnosti) - 1))
    gen.append(random.randint(0, 1))
    gen.append(random.uniform(0, 1))

    return gen

# funkcia vrati nahodne vygenerovaneho jedinca ako zoznam zoznamov (zoznam nasich stvoric/genov)
def nahodny_jedinec():

    jedinec = [nahodny_gen() for _ in range(pocet_genov)]

    return jedinec

# funkcia vrati jedinca v citatelnej podobe ako retazec
def dekoduj_jedinca(jedinec):

    text = "AK ("
    podmienky = []

    for gen in jedinec:

        aktivna, vlastnost, znamienko, q = gen # vlastnost = index stlpca v X

        if aktivna == 0:
            continue

        podmienka = nazvy_vlastnosti[vlastnost] + (" >= " if znamienko == 1 else " < ") + str(round(prah(vlastnost, q), 2))
        podmienky.append(podmienka)

    if len(podmienky) == 0:
        return "neplatne pravidlo"
    
    text += " A ".join(podmienky) + ") POTOM malver"

    return text

# funkcia vrati predikciu pre kazdy subor (riadok z X) ako numpy pole boolovskych hodnot, teda predpoveda ci je malver alebo nie (malver=True alebo neskodny=False)
def predikcie_jedinca(jedinec):

    # numpy pole True hodnot
    maska = np.ones(len(X), dtype=bool)

    # pre kazdy aktivny gen (podmienku) zúž masku na subory ktore ju splnaju
    for gen in jedinec:
        
        aktivna, vlastnost, znamienko, q = gen

        # ak je gen neaktivny, neries tuto vlastnost a pokracuj dalsou
        if aktivna == 0:
            continue

        hodnoty_vlastnosti = X[:, vlastnost] # hodnoty vlastnosti pre vsetky riadky X (subory)
        prah_vlastnosti = prah(vlastnost, q) # hodnota prahu pre danu vlastnost

        # zisti pre ktore subory (riadky X) podmienka plati
        if znamienko == 1:
            podmienka = hodnoty_vlastnosti >= prah_vlastnosti
        else:
            podmienka = hodnoty_vlastnosti < prah_vlastnosti

        # aktualizuj masku (predikcie), subor bude predikovany ako malver len ak bude splnat vsetky podmienky z cyklu sucasne
        maska &= podmienka

    # vrat numpy pole hodnot (True/False) predikcii pre kazdy subor (riadok X)
    return maska

# funkcia vrati senzitivitu a specificitu jedinca
def senzitivita_specificita(jedinec):

    predikcie = predikcie_jedinca(jedinec) # numpy pole predikcii (v tvare True/False) pre kazdy subor
    skutocne_hodnoty = (y == 1) # numpy pole skutocnych hodnot (True/False) suborov

    tp = np.sum(skutocne_hodnoty & predikcie) # malver a pravidlo povie malver
    fn = np.sum(skutocne_hodnoty & (~predikcie)) # malver ale pravidlo povie neskodny
    tn = np.sum((~skutocne_hodnoty) & (~predikcie)) # neskodny a pravidlo povie neskodny
    fp = np.sum((~skutocne_hodnoty) & predikcie) # neskodny ale pravidlo povie malver

    # vypocet podla vzorcov
    senzitivita = tp / (tp + fn)
    specificita = tn / (tn + fp)

    return senzitivita, specificita

# funkcia vrati fitness (ohodnotenie) jedinca ako n-ticu s jednym prvkom (float cislom), fitness = senzitivita*specificita
def fitness(jedinec):

    # ak ziaden gen nie je aktivny, vrat 0.0 ako hodnotu fitness
    if (dekoduj_jedinca(jedinec) == "neplatne pravidlo"):
        return (0.0,)

    senzitivita, specificita = senzitivita_specificita(jedinec)

    return (senzitivita * specificita,)
