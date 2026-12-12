# Testy statystyczne

Moduł `ts_forecasting_benchmark.evaluation.statistical_tests` porównuje jakość
prognoz. Funkcje są też eksportowane z `ts_forecasting_benchmark.evaluation`.
Nie są automatycznie uruchamiane przez pilota: jeden wynik MSE na model nie
wystarcza do tych analiz. Pełny benchmark (issue #4) ma dostarczyć predykcje i reszty.

## Porównanie dwóch modeli

`diebold_mariano_test(y_true, y_pred1, y_pred2, h=1, power=2)` zwraca słownik
`statistic`, `pvalue`. Wejścia muszą mieć te same daty i kolejność.
Każda obserwacja oznacza prognozę o tym samym wyprzedzeniu `h`, wykonaną z kolejnego
punktu startowego. Nie należy podawać 96 kolejnych kroków jednej prognozy jako
96 niezależnych prognoz o horyzoncie 96. Implementacja zakłada kolejne punkty
startowe oddalone o jeden krok czasu.

`power=2` porównuje kwadraty błędów, `power=1` błędy bezwzględne. Ujemna statystyka
oznacza mniejszą średnią stratę modelu 1. Test jest dwustronny, uwzględnia
autokowariancje do opóźnienia `h-1` z wagami Bartletta i poprawkę
Harveya–Leybourne’a–Newbolda. Obliczenia wykonuje pakiet
[dieboldmariano](https://pypi.org/project/dieboldmariano/); nasza funkcja sprawdza
dane wejściowe i zwraca wynik w formacie zgodnym z pozostałymi testami.
Wymaga więcej obserwacji niż wynosi `h`; stała niezerowa różnica strat daje wyjątek,
bo nie da się oszacować jej wariancji. Identyczne straty zwracają `(0, 1)`.

`wilcoxon_test(losses_model1, losses_model2)` przyjmuje **straty**, np. `abs(y - pred)`
albo `(y - pred) ** 2`, a nie reszty ze znakiem. Zwraca `statistic`, `pvalue`.
Porównywane jednostki muszą być sparowane i niezależne, a rozkład ich różnic
symetryczny pod hipotezą zerową. Nakładające się okna nie zapewniają niezależności.
Nie stosujemy automatycznego zaokrąglania różnic; precyzję trzeba ustalić zgodnie
z danymi, jeśli błędy numeryczne tworzą pozorne różnice rang.

## Porównanie wielu modeli i diagram CD

`friedman_nemenyi_test(scores)` przyjmuje DataFrame:

- wiersze: niezależne zadania ewaluacyjne, np. zbiory danych;
- kolumny: unikalne nazwy modeli;
- wartości: porównywalna miara straty, np. MSE; mniej oznacza lepiej.

Zwraca `statistic`, `pvalue` testu Friedmana, `mean_ranks` oraz macierz
`nemenyi_pvalues` z nazwami modeli. Remisy dostają średnią rangę. Przy całkowitym
remisie wynik to statystyka 0 i p-value 1. Przy małej liczbie zadań/modeli
przybliżenie chi-kwadrat Friedmana jest niedokładne. Horyzonty tego samego zbioru
mogą być zależne — nie należy traktować ich jako niezależnych powtórzeń bez uzasadnienia.

`plot_critical_difference(scores, alpha=0.05, ax=None)` przyjmuje tę samą macierz
strat, oblicza rangi i zwraca obiekt osi Matplotlib. Jeśli Friedman nie odrzuca
hipotezy zerowej, wszystkie modele są połączone. W przeciwnym razie połączenia
wynikają z testu Nemenyi. Połączenie oznacza brak wykrytej różnicy, nie dowód równoważności.

```python
from ts_forecasting_benchmark.evaluation import (
    friedman_nemenyi_test,
    plot_critical_difference,
)

# scores: DataFrame ze stratami wszystkich modeli na tych samych zadaniach.
result = friedman_nemenyi_test(scores)
print(result["pvalue"])
print(result["nemenyi_pvalues"])
ax = plot_critical_difference(scores)
ax.figure.savefig("results/figures/critical_difference.png", bbox_inches="tight")
```

Wszystkie testy odrzucają brakujące i nieskończone wartości zamiast usuwać je
po cichu. Niskie p-value jest przesłanką przeciw hipotezie zerowej przy spełnionych
założeniach; nie jest prawdopodobieństwem, że model jest najlepszy. Przy wielu
oddzielnych porównaniach par należy uwzględnić problem wielokrotnego testowania.

## Wyniki rozszerzonego benchmarku

ETS oraz **HAMSTAR** (NeurIPS 2026 — hamiltonowskie rafinowanie międzyokresowe z aktualizacjami Störmera–Verleta bez klasycznego mechanizmu uwagi, okno wejściowe `L=720`, długość okresu dopasowana do zbioru: `24` / `96` / `144`, trening na `train` z early stopping na `val`) porównano z ośmioma poprzednimi modelami na tych samych 656 oknach w 16 kombinacjach zbiór–horyzont. Dla ETS na walidacji wybierano jeden z trzech wariantów addytywnych (wygładzanie proste, z tłumionym trendem lub sezonowe) i w każdym oknie dopasowywano wybrany model do historii sprzed prognozy.

| Model | Średnie MSE | Średnie MAE | Średni czas na zadanie (s) |
|---|---:|---:|---:|
| Chronos-Bolt | 0,1289 | 0,2224 | 0,67 |
| DLinear | 0,1294 | 0,2312 | 1,75 |
| HAMSTAR | 0,1359 | 0,2279 | 41,85 |
| PatchTST | 0,1362 | 0,2332 | 5,76 |
| N-BEATS | 0,1460 | 0,2458 | 2,84 |
| iTransformer | 0,1530 | 0,2445 | 5,34 |
| N-HiTS | 0,1593 | 0,2558 | 3,33 |
| ETS | 0,2198 | 0,2924 | 1,28 |
| SeasonalNaive | 0,2574 | 0,3049 | 24,37 |
| AutoARIMA | 0,7107 | 0,3672 | 25,45 |

Każda z 16 kombinacji ma tę samą wagę w średniej. **HAMSTAR** uzyskał drugi najniższy średni błąd MAE (`0,2279`) oraz trzecie najniższe średnie MSE (`0,1359` — wyprzedzając `PatchTST` z wynikiem `0,1362`), zdobywając 1. miejsce w średnich rangach Friedmana dla horyzontów `H=96` (`3,00`) i `H=336` (`2,25`) oraz 2. miejsce ogółem (`3,938` vs `PatchTST` `3,812`). Czas `HAMSTAR` na CPU (`41,85 s` średnio na zadanie) obejmuje do 30 epok treningu dla `L=720`, podczas gdy sama inferencja na oknach testowych jest niemal natychmiastowa (`~0,004 s` na zadanie). ETS uzyskał najniższe MSE dla ETTm1 przy H=720 (`0,1302`). Czasy ETS i HAMSTAR pochodzą z nowych lokalnych przebiegów na CPU; pozostałe czasy pochodzą z archiwalnego przebiegu, więc zestawienie ma charakter orientacyjny. Dobór wariantu ETS na walidacji jest poza pomiarem.
[Wyniki HAMSTAR](../results/metrics/hamstar/full_benchmark_results.csv) · [Wyniki ETS](../results/metrics/ets/full_benchmark_results.csv) · [Wyniki archiwalne](../results/metrics/full_benchmark_results.csv)

### Porównania parami

Porównaliśmy każdą z 45 par modeli osobno dla każdego zbioru i horyzontu (720 porównań). Modele sparowaliśmy po indeksie i dacie odcięcia okna, a do obu testów użyliśmy MSE z całego bloku prognozy. Test DM porównuje średnie straty i uwzględnia zależność między kolejnymi blokami przez estymator Bartletta z maksymalnie pięcioma opóźnieniami (lub ćwiercią liczby okien dla krótszych szeregów). Wilcoxon porównuje rangi różnic strat. Poprawkę Holma zastosowaliśmy osobno do wszystkich p-value DM i wszystkich p-value Wilcoxona. Ujemna różnica MSE oznacza niższą średnią stratę modelu 1.

| Porównanie DLinear z PatchTST | Różnica MSE (DLinear − PatchTST) | DM po Holmie | Wilcoxon po Holmie |
|---|---:|---:|---:|
| ETTm1, H=96 | +0,005262 | 0,0191 | 0,000030 |
| Weather, H=96 | +0,001036 | 0,8634 | 0,001766 |
| Weather, H=192 | +0,001804 | 1,0000 | 0,000966 |
| Electricity, H=720 | −0,045118 | 1,0000 | 1,0000 |

Po korekcie DM wykrył różnicę w 64 porównaniach, a Wilcoxon w 101. Dla ETTm1 przy H=96 oba testy wskazały przewagę PatchTST nad DLinear, a dla dwóch pokazanych horyzontów Weather przesłankę dał tylko Wilcoxon. W porównaniach bezpośrednich na 16 zadaniach `HAMSTAR` wygrywa pod względem MSE z `SeasonalNaive` (`15/16`; 4 istotne DM po Holmie, 5 Wilcoxon po Holmie), `DLinear` (`13/16`), `AutoARIMA` (`12/16`; 3 DM po Holmie, 4 Wilcoxon po Holmie), `ETS` (`11/16`; 4 DM po Holmie, 3 Wilcoxon po Holmie), `iTransformer` (`10/16`, w tym istotna przewaga Wilcoxona po Holmie `p = 0,000141` na `Electricity, H=192`) oraz po `9/16` z `PatchTST`, `N-BEATS`, `N-HiTS` i `Chronos-Bolt`, nie ponosząc ani jednej statystycznie istotnej porażki w teście DM po korekcie Holma. W tabeli CSV są też statystyki testowe, surowe p-value i diagnostyka różnic strat. [Wszystkie porównania parami](../results/metrics/statistical_analysis/pairwise.csv)

### Diagnostyka założeń

Odstępy między zapisanymi punktami odcięcia są regularne i co najmniej tak długie jak horyzont prognozy. W 73 porównaniach (z 720) test Ljunga–Boxa dla różnic strat dał surowe p < 0,05. To sygnał możliwej zależności między oknami. Wyniki Wilcoxona traktujemy jako eksploracyjne, zwłaszcza gdy ta diagnostyka wskazuje zależność, różnice strat są silnie skośne lub okien jest mało. Brak sygnału w diagnostyce nie potwierdza niezależności.

Autokorelację reszt sprawdziliśmy osobno na ostatnim kroku każdej prognozy, zachowując stałe wyprzedzenie w każdym szeregu. Lokalne pliki z resztami podczas analizy były dostępne dla `HAMSTAR`, więc diagnostyka reszt obejmuje 16 ze 160 kombinacji model–zbiór–horyzont. Dla 5 kombinacji `HAMSTAR` surowe p testu Ljunga–Boxa było poniżej 0,05. W pozostałych modelach mogliśmy sprawdzić zależność różnic strat na podstawie zapisanych MSE okien. [Diagnostyka okien i reszt](../results/metrics/statistical_analysis/window_diagnostics.csv)

### Friedman i Nemenyi

Dla każdego horyzontu osobno porównaliśmy dziesięć modeli w czterech blokach odpowiadających zbiorom. Horyzonty z jednego zbioru nie zwiększają liczby bloków. Ze względu na małą liczbę zbiorów i pokrewieństwo ETTh1 oraz ETTm1 wynik ma charakter eksploracyjny.

| Horyzont | Friedman p | Friedman p po Holmie |
|---:|---:|---:|
| 96 | 0,0413 | 0,0826 |
| 192 | 0,0223 | 0,0668 |
| 336 | 0,0153 | 0,0612 |
| 720 | 0,2708 | 0,2708 |

Surowe p-value testu Friedmana jest poniżej 0,05 dla horyzontów `96`, `192` i `336`, natomiast po korekcie Holma dla 4 horyzontów przy zaledwie czterech blokach zbiorów mieści się w przedziale `0,061–0,083`. Średnie rangi ze wszystkich czterech horyzontów wynoszą: `PatchTST` `3,81`, `HAMSTAR` `3,94`, `N-HiTS` `4,13`, `Chronos-Bolt` `4,38`, `N-BEATS` `4,38`, `iTransformer` `5,31`, `DLinear` `5,44`, `ETS` `6,69`, `AutoARIMA` `8,44`, `SeasonalNaive` `8,50`. Opisowo test Nemenyiego dla `H=336` wykazał istotną różnicę między `HAMSTAR` (średnia ranga `2,25`) i `AutoARIMA` (`p = 0,0247`).
[Friedman](../results/metrics/statistical_analysis/friedman.csv) · [Nemenyi](../results/metrics/statistical_analysis/nemenyi.csv) · [Rangi](../results/metrics/statistical_analysis/ranks.csv)

### Odtworzenie wyników

```bash
uv run python scripts/tune_optuna.py --models ETS --dataset ETTh1 --output configs/ets_etth1.yaml
uv run python scripts/run_full_benchmark.py --models ETS --accelerator cpu --output-dir results/metrics/ets
uv run python scripts/run_full_benchmark.py --models HAMSTAR --accelerator cpu --output-dir results/metrics/hamstar
uv run python scripts/analyze_benchmark_statistics.py --additional-metrics-dir results/metrics/ets results/metrics/hamstar
```

Pierwsze polecenie zapisuje wybór i MSE walidacyjne dla przykładowego zadania ETS. Benchmark sam powtarza ten sam dobór ETS oraz uruchamia trening i ewaluację HAMSTAR dla każdej kombinacji zbioru i horyzontu. Analiza wczytuje reszty, gdy są dostępne obok metryk w katalogu `residuals/`.

