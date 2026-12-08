import numpy as np # kniznica na efektivnu pracu s ciselnymi polami a maticami
import random # kniznica na generovanie pseudonahodnych cisel
import jedinec # obsahuje nase implementovane funkcie na pracu s jedincami (pravidlami)
from deap import base # obsahuje zakladne triedy (Fitness, Toolbox)
from deap import creator # vyraba nove triedy
from deap import tools # obsahuje operatory (krizenie, mutacie a selekcie) a statistiky
from deap import algorithms # obsahuje hotove algoritmy
import matplotlib.pyplot as plt # kniznica na grafy

creator.create("FitnessMax", base.Fitness, weights=(1.0,)) # fitness budeme maximalizovat
creator.create("Individual", list, fitness=creator.FitnessMax) # jedinec bude zoznam, ktory bude u seba uchovavat aj svoju hodnotu fitness

toolbox = base.Toolbox() # objekt do ktoreho zaregistrujeme nase funkcie/operatory ktore budeme pouzivat

toolbox.register("individual", tools.initIterate, creator.Individual, jedinec.nahodny_jedinec) # jedinec vznikne volanim toolbox.individual, teda volanim jedinec.nahodny_jedinec,
                                                                                               # ktoreho vysledok sa zabali do creator.Individual (zoznam (jedinec) spolu s fitness)
toolbox.register("population", tools.initRepeat, list, toolbox.individual) # populacia sa bude vytvarat opakovanym volanim toolbox.individual

toolbox.register("evaluate", jedinec.fitness) # fitness sa vypocita cez toolbox.evaluate, teda nasou funkciou jedinec.fitness
toolbox.register("mate", tools.cxUniform, indpb=0.5) # jedinci sa krizia pomocou toolbox.mate, uniformnym krizenim po celych stvoriciach (aby sa stvorice nerozbili)

# nas operator mutacie, ktory v sebe vola mutacne operatory z tools, kazdy operator na svoj typ prvku stvorice 
def zmutuj(pravidlo): # pravidlo = jedinec

    # pomocne zoznamy na vytiahnutie prvkov stvoric, kazdy pre svoj typ
    aktivity = []
    vlastnosti = []
    znamienka = []
    qs = []

    # povytahuj vsetky prvky z kazdej stvorice do zoznamu pre svoj typ prvku stvorice
    for gen in pravidlo:
        aktivity.append(gen[0])
        vlastnosti.append(gen[1])
        znamienka.append(gen[2])
        qs.append(gen[3])

    # na vsetky prvky z kazdej stvorice zavolaj operator mutacie s urcitou pravdepodobnostou (teda bud sa prvok zmutuje alebo nie, v priemere sa zmutuje 1 hodnota jedinca)
    tools.mutFlipBit(aktivity, indpb=1/(len(pravidlo) * 4)) # preklopenie bitu
    tools.mutFlipBit(znamienka, indpb=1/(len(pravidlo) * 4))
    tools.mutUniformInt(vlastnosti, low=0, up=len(jedinec.nazvy_vlastnosti) - 1, indpb=1/(len(pravidlo) * 4)) # nahodna zmena prvku na cislo z rozsahu low-up
    tools.mutGaussian(qs, mu=0, sigma=0.1, indpb=1/(len(pravidlo) * 4)) # nahodne zvacsenie/zmensenie prvku o malu hodnotu z normalneho rozdelenia (gaussova mutacia)

    # aktualizuj hodnoty prvkov jedinca v stvoriciach po aplikovani mutacii, pretoze mutacie sme aplikovali na kopie hodnot prvkov jedinca
    for i in range(len(pravidlo)):

        pravidlo[i][0] = aktivity[i]
        pravidlo[i][1] = vlastnosti[i]
        pravidlo[i][2] = znamienka[i]

        # orez q do rozsahu [0.0, 1.0], lebo gaussova mutacia moze q posunut mimo rozsah
        if qs[i] > 1.0:
            pravidlo[i][3] = 1.0
        elif qs[i] < 0.0:
            pravidlo[i][3] = 0.0
        else:
            pravidlo[i][3] = qs[i]

    return (pravidlo,)

toolbox.register("mutate", zmutuj) # jedinci sa mutuju pomocou toolbox.mutate, teda nasej funkcie zmutuj
toolbox.register("select", tools.selTournament, tournsize=3) # jedinci sa vyberaju pomocou toolbox.select (nastavene na turnajovy vyber)

# funkcia celeho behu GA
def ga():

    random.seed(82) # nastavenie semienka pre opakovatelnost vysledkov

    populacia = toolbox.population(n=100) # vygenerovanie nahodnej populacie velkosti 100 jedincov

    # ohodnotenie kazdeho jedinca populacie -> vypocet jeho fitness
    for pravidlo in populacia:
        pravidlo.fitness.values = toolbox.evaluate(pravidlo)

    statistiky = tools.Statistics(key=lambda pravidlo: pravidlo.fitness.values[0]) # objekt na vypocet statistik o populacii
    statistiky.register("max", np.max) # objekt statistiky bude mat funkciu na zistenie fitness najlepsieho jedinca v populacii (ten s najvyssou)
    statistiky.register("avg", np.mean) # objekt statistiky bude mat funkciu na vypocet priemernej hodnoty fitness v populacii

    logbook = tools.Logbook() # objekt na ukladanie statistik populacie po generaciach
    logbook.header = ["gen", "nevals", "max", "avg"]

    zaznam = statistiky.compile(populacia) # vypocitaj statistiky aktualnej generacie populacie
    logbook.record(gen=0, nevals=len(populacia), **zaznam) # pridaj vypocitane statistiky generacie populacie do zoznamu statistik
    print(logbook.stream) # vypise riadky zaznamu zoznamu statistik ktore este neboli vypisane

    # cyklus GA po generaciach
    for generacia in range(1, 101):

        elita = [toolbox.clone(pravidlo) for pravidlo in tools.selBest(populacia, 2)] # elitizmus -> vyber najlepsich jedincov ktori pojdu do dalsej generacie
        vybrani = toolbox.select(populacia, len(populacia) - 2) # vyber rodicov na krizenie a mutacie (turnajovym vyberom)
        potomkovia = algorithms.varAnd(vybrani, toolbox, cxpb=0.8, mutpb=1.0) # krizenim a mutaciami vzniknu potomkovia

        neplatni = [pravidlo for pravidlo in potomkovia if not pravidlo.fitness.valid] # vyber jedincov ktori boli pokrizeni/zmutovani

        # vypocita sa ich nova fitness
        for pravidlo in neplatni:
            pravidlo.fitness.values = toolbox.evaluate(pravidlo)

        populacia = elita + potomkovia # nova populacia ktora pojde do dalsej generacie vznikne spojenim elity a potomkov

        zaznam = statistiky.compile(populacia) # vypocitaj statistiky aktualnej generacie populacie
        logbook.record(gen=generacia, nevals=len(neplatni), **zaznam) # pridaj vypocitane statistiky generacie populacie do zoznamu statistik
        print(logbook.stream) # vypise riadky zaznamu zoznamu statistik ktore este neboli vypisane

    return populacia, logbook


populacia, logbook = ga() # prebehne beh celeho GA, vrati poslednu ohodnotenu populaciu a statistiky vsetkych generacii

najlepsi = tools.selBest(populacia, 1)[0] # nas najlepsi jedinec (pravidlo) spolu s jeho fitness
senzitivita, specificita = jedinec.senzitivita_specificita(najlepsi) # vypocitanie senzitivity a specificity z najlepsieho jedinca
print(jedinec.dekoduj_jedinca(najlepsi)) # vypis citatelne najlepsieho jedinca
print(f"senzitivita = {senzitivita:.4f}, specificita = {specificita:.4f}, fitness = {najlepsi.fitness.values[0]:.4f}") # vypis jeho senzitivitu, specificitu a fitness

generacie, maxima, priemery = logbook.select("gen", "max", "avg") # vytiahni maxima a priemery fitness z kazdej generacie GA

plt.plot(generacie, maxima, label="najlepsia fitness") # nakresli do grafu krivku generacie vs maxima fitness za generacie
plt.plot(generacie, priemery, label="priemerna fitness") # nakresli do grafu krivku generacie vs priemery fitness za generacie
plt.xlabel("generacia")
plt.ylabel("fitness (senzitivita x specificita)")
plt.legend() # zobrazi legendu z labelov
plt.grid(True) # zobrazi mriezku
plt.savefig("C:\\BP\\bakalarka\\src\\grafy\\graf1.png", dpi=200) # ulozi na disk do suboru
plt.show() # otvori okno so zobrazenym grafom
