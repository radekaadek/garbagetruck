# Garbage Truck: uczenie ze wzmocnieniem w Orienteering Problem

Śmieciarka porusza się po planszy 2D (siatka `N x M`). Zbiera śmieci, które pojawiają się losowo,
i musi wrócić na pole końcowe (domyślnie baza = start) przed wyczerpaniem budżetu kroków.
Projekt na przedmiot *Zaawansowane Metody Uczenia Maszynowego* (2026/2027).

## Uruchomienie

```bash
uv sync                      # albo: pip install -r requirements.txt
uv run pytest                # testy środowiska
uv run python train.py --algo ppo --size 20 --budget 80 --seed 0
uv run python evaluate.py --size 20 --budget 80      # tabela dla wszystkich modeli
uv run python plot_results.py --size 20 --budget 80  # krzywe uczenia
uv run python run_experiments.py --stage base        # cała siatka eksperymentów (5 ziaren)
```

Sprzęt użyty w eksperymentach: AMD Ryzen 5 5600H (12 wątków), 27 GB RAM, bez GPU. Cały trening
działa na CPU, a jeden agent uczy się od 1 do 8 minut (10 procesów naraz, każdy na 1 wątku).
Wszystkie parametry są w `config.py`. Wyniki (logi, modele, wykresy, tabele) trafiają do `results/`.

Uwaga: `uv.lock` i domyślny indeks pochodzą z konfiguracji `uv` na tym komputerze.
`requirements.txt` używa publicznego PyPI i wersji CPU PyTorch.

## Wizualizacja w pygame

```bash
uv run python train.py --algo dqn --size 10 --budget 40 --tag _viz --snapshots 3000 20000 50000 90000 150000 400000
uv run python visualize.py --algo dqn --size 10 --budget 40
```

Okno pokazuje obok siebie punkty kontrolne z różnych etapów treningu na tym samym epizodzie.
Klawisze: spacja (pauza), strzałki góra/dół (szybkość), `N` (następny epizod), `R` (restart).
Używamy `pygame-ce`, bo `pygame` 2.6.1 nie buduje się na Pythonie 3.15.

## Środowisko (`env/garbage_env.py`)

- API Gymnasium: `reset`, `step`, `observation_space`, `action_space`. `check_env` przechodzi.
- Akcje: góra, dół, lewo, prawo. Każda przesuwa o 1 pole. Nie ma ulic.
- `action_mask()` zwraca akcje legalne. Ruch poza planszę jest nielegalny.
  Nielegalna akcja w `step()` rzuca `IllegalActionError`.
- `safe_return=True`: maska wyłącza też ruchy, po których dystans Manhattan do `end` byłby większy
  niż pozostały budżet. Wtedy powrót jest zawsze możliwy.
- Śmieci: `init_garbage` na starcie, nowe z prawdopodobieństwem `spawn_prob` w każdym kroku
  (jedna sztuka), najwyżej `max_garbage` na planszy. Każde daje taką samą nagrodę.
- `start` i `end` to osobne parametry. Domyślnie `start` to środek planszy, a `end = start`.
  Walidacja sprawdza, że oba pola leżą na planszy i że budżet pokrywa drogę `start -> end`.
- Koniec epizodu: dotarcie na `end` (po wykonaniu co najmniej jednego kroku) albo budżet równy 0.
  Po dotarciu na `end` nie ma powrotu do zbierania. Brak powrotu nie ma osobnej kary.
  Wyczerpany budżet jest stanem terminalnym (`terminated`), bo budżet jest w obserwacji.

### Nagrody (`RewardConfig`)

| parametr | domyślnie | znaczenie |
|---|---|---|
| `collect` | 1.0 | za każde śmiecie |
| `return_bonus` | 10.0 | za dotarcie na `end` w budżecie |
| `step_penalty` | 0.0 | opcjonalna kara za krok |
| `shaping` | 0.0 | opcjonalne kształtowanie (potencjał: odległość do najbliższych osiągalnych śmieci, a gdy takich nie ma, do `end`) |

W eksperymentach kształtowanie i kara za krok są wyłączone.

### Obserwacja

Wektor `float32` o stałej długości (142 dla okna 11x11). Długość nie zależy od rozmiaru planszy.

1. Wektor do `end`, podzielony przez `B` (2).
2. Pozostały budżet / `B`, dystans do `end` / `B`, luz `(budżet - dystans) / B` (3).
3. Flaga "musi wracać" (budżet <= dystans do `end`) (1).
4. Maska akcji (4).
5. Zapełnienie planszy: liczba śmieci / `max_garbage` (1).
6. Wektory do 3 najbliższych śmieci, podzielone przez `B` (6).
7. Lokalne okno 11x11 wokół śmieciarki: 1 śmieć, 0 puste, -1 poza planszą (121).

Uzasadnienie: tablica całej planszy (100x100) dałaby 10 tys. wejść i wymagałaby sieci splotowej,
a nasz budżet to 30 minut na CPU. Okno daje informację lokalną (w tym o ścianach).
Wektory do najbliższych śmieci dają informację dalekiego zasięgu. Flaga i luz pokazują,
kiedy trzeba wracać. Wszystkie cechy są względne (nie ma bezwzględnej pozycji), więc ta sama sieć
działa na planszach o różnym rozmiarze. Dzięki temu możliwe jest uczenie krokowe. Pozycja `end`
jest zakodowana jako wektor względny. Bezwzględnej pozycji śmieciarki celowo nie podajemy.

## Algorytmy

| grupa | algorytmy | implementacja |
|---|---|---|
| baseline | losowy, zachłanny, heurystyka orienteering | własne (`agents/baselines.py`) |
| tablicowe | Q-learning, SARSA | własne (`agents/tabular.py`), plansza 5x5 |
| value-based | DQN, Double DQN, Dueling (+Double) DQN | własne (`agents/dqn.py`) |
| policy gradient | REINFORCE bez baseline'u i z baseline'em | własne (`agents/pg.py`) |
| actor-critic | A2C (własny), PPO | A2C: `agents/pg.py`; PPO: `MaskablePPO` z `sb3-contrib` (`agents/ppo.py`) |

Wszystkie algorytmy uczone wybierają tylko akcje legalne (maska).

- **Zachłanny**: idzie do najbliższych śmieci, które jeszcze pozwalają wrócić
  (`dystans do śmieci + dystans ze śmieci do end <= budżet`). Gdy takich nie ma, wraca.
- **Orienteering**: wybiera śmieci o najlepszym stosunku `(1 + 0.5 * liczba śmieci w promieniu 3) / dystans`
  spośród osiągalnych i planuje od nowa w każdym kroku.
- **Tablicowe**: pełny stan (mapa śmieci) jest za duży. Stan to
  `(x, y, budżet, wektor do najbliższych osiągalnych śmieci przycięty do +-3)`. Metody tablicowe
  nie skalują się na 10x10 i większe, więc uczymy je tylko na 5x5.
- **MCTS** (opcjonalny): nie zaimplementowany. Środowisko jest znane i tanie w symulacji,
  więc planowanie miałoby sens, ale zachłanna heurystyka z pełną wiedzą o modelu jest już
  silnym punktem odniesienia.

Hiperparametry są w kodzie (np. DQN: lr 5e-4, bufor 100k, cel co 1000 kroków, eps 1.0 -> 0.05;
PPO: 8 środowisk, 256 kroków, sieć 128x128). Nie były strojone.

## Eksperymenty

Scenariusze (`config.py`): 5x5/B=14, 10x10/B=40, 20x20/B=80, 100x100/B=400. Gęstość śmieci jest
podobna w każdym. Protokół ewaluacji: 100 epizodów na każdym scenariuszu (także 100x100) na
ziarnach 10000+, takich samych dla wszystkich algorytmów. Uczymy 5 ziaren (0-4) na algorytm.
Wyniki 100x100 zapisane w tym README pochodzą z 20 epizodów na ziarno; to mała próba i przed
raportem końcowym trzeba je powtórzyć z pełnymi 100 epizodami. Tabele podają średnią ±
odchylenie standardowe po ziarnach (dla baseline'ów po epizodach, więc std = 0). "Kroki do
zbieżności": pierwszy krok, w którym średnia krocząca (50 epizodów) osiąga 90% końcowego
przyrostu nagrody. Kroki treningu: DQN 400k, pozostałe sieciowe 600k, tablicowe 300k
(5x5: 150k dla sieciowych).

### Główne porównanie: DQN vs PPO

Główne porównanie w raporcie to DQN (value-based) i PPO (actor-critic) na planszy 20x20,
B=80, z `safe_return=True` przy treningu i ewaluacji. Trening: 5 ziaren (0-4), 100 epizodów
ewaluacji na model. Pozostałe tabele są ablacjami i porównaniami pomocniczymi.

```bash
uv run python run_experiments.py --stage safe
uv run python evaluate.py --size 20 --budget 80 --train-safe --safe-return --algos dqn ppo
```

Wyniki bez `safe_return` pokazują problem powrotu (tabela 20x20 „bez maski”), a nie są głównym
protokołem porównania.

### Plansza 5x5, B=14 (wszystkie rodziny)

| algorytm | zebrane | powroty | nagroda | czas [s] |
|:--|:--|:--|:--|:--|
| random | 1.09 | 0.56 | 6.69 | - |
| greedy | 3.68 | 1.00 | 13.68 | - |
| orienteering | 3.50 | 1.00 | 13.50 | - |
| Q-learning | 0.62 ± 0.05 | 1.00 | 10.62 ± 0.05 | 77 |
| SARSA | 0.53 ± 0.10 | 1.00 | 10.53 ± 0.10 | 75 |
| DQN | 4.02 ± 0.09 | 1.00 | 14.02 ± 0.09 | 129 |
| Double DQN | 3.98 ± 0.03 | 1.00 | 13.98 ± 0.03 | 133 |
| Dueling DQN | 4.02 ± 0.06 | 1.00 | 14.02 ± 0.06 | 154 |
| REINFORCE | 0.19 ± 0.00 | 1.00 | 10.19 ± 0.00 | 92 |
| REINFORCE + baseline | 3.09 ± 0.16 | 0.99 | 12.97 ± 0.19 | 79 |
| A2C | 3.12 ± 0.14 | 0.98 | 12.92 ± 0.06 | 33 |
| PPO | 2.65 ± 0.15 | 0.99 | 12.51 ± 0.20 | 63 |

### Plansza 10x10, B=40

| algorytm | zebrane | powroty | nagroda | czas [s] | kroki do zbieżności |
|:--|:--|:--|:--|:--|:--|
| random | 1.19 | 0.51 | 6.29 | - | - |
| greedy | 8.69 | 1.00 | 18.69 | - | - |
| orienteering | 8.40 | 1.00 | 18.40 | - | - |
| DQN | 8.52 ± 0.25 | 1.00 | 18.52 ± 0.25 | 389 | 155k |
| Double DQN | 8.57 ± 0.30 | 1.00 | 18.57 ± 0.30 | 417 | 154k |
| Dueling DQN | 8.49 ± 0.41 | 1.00 | 18.49 ± 0.41 | 447 | 153k |
| REINFORCE | 0.22 ± 0.27 | 0.80 ± 0.40 | 8.22 ± 3.73 | 380 | - |
| REINFORCE + baseline | 5.32 ± 0.27 | 0.97 ± 0.06 | 14.98 ± 0.49 | 296 | 143k |
| A2C | 5.02 ± 0.30 | 0.98 ± 0.02 | 14.82 ± 0.23 | 130 | 168k |
| PPO | 6.97 ± 0.24 | 0.96 ± 0.02 | 16.59 ± 0.14 | 235 | 207k |

### Plansza 20x20, B=80: bez i z `safe_return`

Kolumny "bez maski" to modele uczone bez `safe_return` i testowane bez niej.
Kolumny "z maską" to te same modele testowane z `safe_return`. DQN i PPO uczone z `safe_return`
(kolumna "uczone z maską") testujemy z maską.

| algorytm | zebrane / powroty, bez maski | zebrane / powroty, z maską | zebrane, uczone z maską |
|:--|:--|:--|:--|
| random | 0.94 / 0.63 | 1.62 / 1.00 | - |
| greedy | 16.74 / 1.00 | 16.74 / 1.00 | - |
| orienteering | 17.00 / 1.00 | 17.00 / 1.00 | - |
| DQN | 16.26 ± 0.22 / **0.11** | 14.84 ± 0.19 / 1.00 | 14.53 ± 0.50 |
| Double DQN | 16.30 ± 0.67 / 0.14 | 14.76 ± 0.60 / 1.00 | - |
| Dueling DQN | 15.94 ± 0.95 / 0.15 | 14.51 ± 0.89 / 1.00 | - |
| REINFORCE | 0.28 ± 0.35 / 0.80 | 0.27 ± 0.34 / 1.00 | - |
| REINFORCE + baseline | 1.39 ± 1.81 / 0.78 | 1.34 ± 1.70 / 1.00 | - |
| A2C | 6.92 ± 5.70 / 0.56 | 6.48 ± 5.29 / 1.00 | - |
| PPO | 8.84 ± 3.27 / 0.68 | 8.50 ± 2.98 / 1.00 | 14.31 ± 0.59 |

Pełne tabele (z czasem treningu i krokami do zbieżności) są w `results/tables/*.csv`.
Krzywe uczenia: `results/plots/curves_s5_b14.png`, `curves_s10_b40.png`, `curves_s20_b80.png`,
`curves_s20_b80_safe.png`. Trajektorie: `results/plots/episode_greedy.png`, `episode_ppo.png`.
Katalog `results/` jest generowany lokalnie; struktura i polecenia są w `results/README.md`.

Uwaga o niepewności: część wierszy w tabelach (baseline'y, wiersze 100x100 „bez uczenia” oraz
sekcja budżetu) podaje same średnie, bez ±. Przed oddaniem raportu trzeba dla nich podać `n`
oraz odchylenie standardowe lub przedział ufności.

### Arena 30x30 ze startem w rogu i skupiskami śmieci ("da się lepiej niż zachłannie")

Scenariusz `s30` (`config.py`): plansza 30x30, start i meta w prawym dolnym rogu `(29, 29)`,
budżet 110, `safe_return` włączony. 85% śmieci pojawia się wokół 3 losowych centrów
(`hotspot_sigma = 1.5`, centra losowane w każdym epizodzie), reszta to rozproszone "przynęty".
Zachłanny idzie do najbliższych śmieci, więc łapie przynęty i traci budżet. Lepszy plan to
dojazd do dużego skupiska. Do obserwacji dodaliśmy (`coarse_grid = 5`) pozycję śmieciarki
i grubą mapę 5x5 z liczbą śmieci na całej planszy. Bez niej agent nie widzi dalekich skupisk.
Rozmiar wektora nadal nie zależy od planszy (158). 100 epizodów ewaluacji, 5 ziaren:

| algorytm | zebrane | powroty |
|:--|:--|:--|
| random | 0.72 | 1.00 |
| **greedy** | 32.24 | 1.00 |
| orienteering | 37.27 | 1.00 |
| orienteering_wide (promień 8, waga 3) | **38.03** | 1.00 |
| DQN (600k kroków) | 31.84 ± 3.13 | 1.00 |
| **PPO (1M kroków)** | **34.08 ± 0.73** | 1.00 |
| A2C (1M) | 24.76 ± 11.70 | 1.00 |
| REINFORCE + baseline (1M) | 28.57 ± 0.88 | 1.00 |

Heurystyki ze świadomością skupisk biją zachłanny o 16-18%, więc na tej arenie jest co poprawiać.
PPO bije zachłanny we wszystkich 5 ziarnach (32.9-35.0 wobec 32.24), a DQN w 4 z 5
(jedno ziarno 25.8). Do heurystyk orienteering żaden agent uczony nie dochodzi. Wizualizacja:
`uv run python visualize.py --algo ppo --size 30` (dane z `--tag _viz --snapshots ...`).

### Uczenie krokowe i skalowanie (PPO i DQN)

Model z 10x10 jest dalej uczony na 20x20 (300k kroków), a potem na 100x100 (300k kroków).
To samo wejście działa na każdej planszy, bo obserwacja ma stały rozmiar.

| scenariusz | PPO zebrane / powroty | DQN zebrane / powroty |
|:--|:--|:--|
| 20x20 od zera (600k / 400k kroków) | 8.84 / 0.68 | 16.26 / 0.11 |
| 20x20 po kroku 10x10 -> 20x20 | **17.17 ± 0.39** / 0.09 | 15.93 ± 0.89 / 0.14 |
| 100x100 bez uczenia, model z 20x20 | 3.34 / 0.60 | 14.84 / 0.16 |
| 100x100 po kroku 20x20 -> 100x100 | 34.05 ± 3.12 / 0.04 | 26.63 ± 4.10 / 0.07 |
| 100x100: greedy / orienteering | 45.50 / 1.00 | 45.85 / 1.00 |

Budżet: modele z `safe_return` uczone przy B=80 i testowane na 20x20 przy B=40 / B=160 zbierają
PPO 7.4 / 21.6 i DQN 7.4 / 21.0 (greedy 7.8 / 28.7, orienteering 8.3 / 28.3), zawsze z powrotem.
Skala wyników rośnie z budżetem, a agent traci względem heurystyk przy budżecie większym niż w treningu.

## Wnioski

1. **Najlepsze są heurystyki.** Na 10x10, 20x20 i 100x100 zachłanny i orienteering zbierają
   najwięcej i zawsze wracają. Mają pełną wiedzę o stanie i znają dokładny warunek powrotu.
   Najlepsze modele uczone (DQN na 10x10 i 5x5) dorównują zachłannemu, ale go nie pokonują.
   Heurystyka orienteering nie jest wyraźnie lepsza od zachłannej w tym ustawieniu
   (różnice są rzędu 0.3 śmiecia, w obu kierunkach).
2. **Problem powrotu.** Bez maski `safe_return` agenci na 20x20 uczą się zbierać (DQN: 16 śmieci),
   ale w 85-90% epizodów nie wracają. Nagroda za powrót (10) jest odległa w czasie,
   a przyrost z dalszego zbierania jest natychmiastowy. Maska `safe_return` usuwa ten problem
   z definicji (100% powrotów). Zebrane śmieci spadają przy tym o ok. 1.5 (DQN), czyli koszt maski jest mały.
   Dla PPO maska pomaga bardzo:
   uczony z maską zbiera 14.3 ± 0.6 zamiast 8.8 ± 3.3 przy 100% powrotów.
   Wniosek: w tym problemie maska bezpieczeństwa jest tańsza i skuteczniejsza niż nauka powrotu
   z nagrody.
3. **Rodziny algorytmów.** DQN (i Double/Dueling, bez istotnej różnicy) uczy się najlepiej
   i najstabilniej (std po ziarnach 0.2-0.4), ale potrzebuje 2-3 razy więcej czasu zegarowego
   niż A2C. PPO i A2C są szybsze w czasie zegarowym, ale w naszym budżecie 600k kroków wolniej
   dochodzą do wyniku, a wyniki na 20x20 mają duży rozrzut (std 3-6). REINFORCE bez baseline'u
   zawodzi: zwija się do polityki "wróć od razu" (nagroda 10.2, prawie zero śmieci), a średnia
   z ziaren pogarsza się po ok. 270k krokach (20% epizodów bez powrotu na 10x10). Baseline znacząco poprawia
   wynik (5.3 vs 0.2 śmieci na 10x10). Metody tablicowe działają tylko na 5x5 i tam wypadają
   słabo (0.5-0.6 śmieci). Ich uproszczony stan nie widzi dalszych śmieci,
   więc uczą się głównie bezpiecznego powrotu.
4. **Skalowanie.** Uczenie krokowe pomaga PPO bardzo (8.8 -> 17.2 śmieci na 20x20 (po 600k kroków na 10x10 i
   300k na 20x20, wobec 600k kroków od zera), a DQN prawie wcale. Na 100x100 agenci po
   dotrenowaniu zbierają 27-34 śmieci wobec 45 u heurystyk, ale w 93-96% epizodów nie wracają.
   Bez `safe_return` nie ma sensu porównywać ich z heurystykami. **Nie uruchomiłem
   curriculum z maską `safe_return`**, więc nie wiem, jak wypada na 100x100.
5. **Ograniczenia.** Hiperparametry nie były strojone. Liczba kroków była ograniczona
   do kilku minut na agenta. Baseline'y są deterministyczne, więc mają jedno "ziarno".
   Protokół ewaluacji ma 100 epizodów na scenariusz; zapisane wyniki 100x100 użyły 20 epizodów
   na ziarno. Uczenie z `safe_return` sprawdziłem tylko dla PPO i DQN na 20x20.

## Różnice względem opisu zadania

- PDF wymaga 2 modeli RL różnych klas, a projekt porównuje ich więcej. Główną parą do raportu
  są DQN (value-based) i PPO (actor-critic).
- PDF wymaga raportu i obrony. To README jest bazą do raportu (opis środowiska, algorytmów,
  porównanie). Termin wpisu do arkusza to 23.12.2026, a raportu 22.01.2027.

## Struktura

```
config.py           parametry (środowisko, nagrody, scenariusze, długości treningu)
env/garbage_env.py  środowisko Gymnasium
agents/             baselines, tabular, dqn, pg (REINFORCE, A2C), ppo, common, __init__ (rejestr)
train.py            --algo --size --budget --seed [--steps --safe-return --init --tag]
evaluate.py         ewaluacja, tabele, rysunek epizodu (--render ALGO)
plot_results.py     krzywe uczenia, tabela w markdown
run_experiments.py  siatka eksperymentów (base, safe, curriculum)
tests/              testy środowiska
results/            logi, modele, wykresy, tabele (w .gitignore)
```
