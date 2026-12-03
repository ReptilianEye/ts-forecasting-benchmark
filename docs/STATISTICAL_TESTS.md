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

ETS porównano z ośmioma poprzednimi modelami na tych samych 656 oknach
w 16 kombinacjach zbiór–horyzont. Dla każdej kombinacji wybieraliśmy
na walidacji jeden z trzech wariantów addytywnych: wygładzanie proste,
wygładzanie z tłumionym trendem lub wariant sezonowy. W każdym oknie
testowym wybrany model dopasowywano do historii sprzed prognozy.

| Model | Średnie MSE | Średnie MAE | Średni czas na zadanie (s) |
|---|---:|---:|---:|
| Chronos-Bolt | 0,1289 | 0,2224 | 0,67 |
| DLinear | 0,1294 | 0,2312 | 1,75 |
| PatchTST | 0,1362 | 0,2332 | 5,76 |
| N-BEATS | 0,1460 | 0,2458 | 2,84 |
| iTransformer | 0,1530 | 0,2445 | 5,34 |
| N-HiTS | 0,1593 | 0,2558 | 3,33 |
| ETS | 0,2198 | 0,2924 | 1,28 |
| SeasonalNaive | 0,2574 | 0,3049 | 24,37 |
| AutoARIMA | 0,7107 | 0,3672 | 25,45 |

Każda z 16 kombinacji ma tę samą wagę w średniej. ETS uzyskał najniższe MSE
dla ETTm1 przy H=720 (0,1302). Czas ETS pochodzi z nowego lokalnego przebiegu
na CPU i obejmuje dopasowanie na oknach testowych oraz prognozowanie.
Pozostałe czasy pochodzą z archiwalnego przebiegu, więc zestawienie
ma charakter orientacyjny. Dobór wariantu ETS na walidacji jest poza pomiarem.
[Wyniki ETS](../results/metrics/ets/full_benchmark_results.csv) · [Wyniki archiwalne](../results/metrics/full_benchmark_results.csv)

### Porównania parami

Porównaliśmy każdą z 36 par modeli osobno dla każdego zbioru i horyzontu
(576 porównań). Modele sparowaliśmy po indeksie i dacie odcięcia okna,
a do obu testów użyliśmy MSE z całego bloku prognozy. Test DM porównuje
średnie straty i uwzględnia zależność między kolejnymi blokami przez
estymator Bartletta z maksymalnie pięcioma opóźnieniami (lub ćwiercią liczby
okien dla krótszych szeregów). Wilcoxon porównuje rangi różnic strat.
Poprawkę Holma zastosowaliśmy osobno do wszystkich p-value DM i wszystkich
p-value Wilcoxona. Ujemna różnica MSE oznacza niższą średnią stratę modelu 1.

| Porównanie DLinear z PatchTST | Różnica MSE (DLinear − PatchTST) | DM po Holmie | Wilcoxon po Holmie |
|---|---:|---:|---:|
| ETTm1, H=96 | +0,005262 | 0,0153 | 0,000024 |
| Weather, H=96 | +0,001036 | 0,6859 | 0,001407 |
| Weather, H=192 | +0,001804 | 1,0000 | 0,000769 |
| Electricity, H=720 | −0,045118 | 1,0000 | 1,0000 |

Po korekcie DM wykrył różnicę w 55 porównaniach, a Wilcoxon w 86.
Dla ETTm1 przy H=96 oba testy wskazały przewagę PatchTST nad DLinear.
Dla dwóch pokazanych horyzontów Weather przesłankę dał tylko Wilcoxon.
W tabeli CSV są też statystyki testowe, surowe p-value i diagnostyka
różnic strat. [Wszystkie porównania parami](../results/metrics/statistical_analysis/pairwise.csv)

### Diagnostyka założeń

Odstępy między zapisanymi punktami odcięcia są regularne i co najmniej tak
długie jak horyzont prognozy. W 57 porównaniach test Ljunga–Boxa dla różnic
strat dał surowe p < 0,05. To sygnał możliwej zależności między oknami.
Wyniki Wilcoxona traktujemy jako eksploracyjne, zwłaszcza gdy ta diagnostyka
wskazuje zależność, różnice strat są silnie skośne lub okien jest mało.
Brak sygnału w diagnostyce nie potwierdza niezależności.

Autokorelację reszt sprawdziliśmy osobno na ostatnim kroku każdej prognozy,
zachowując stałe wyprzedzenie w każdym szeregu. Pliki z resztami były dostępne
dla ETS, więc diagnostyka reszt obejmuje 16 z 144 kombinacji model–zbiór–horyzont.
Dla 9 kombinacji ETS surowe p testu Ljunga–Boxa było poniżej 0,05. W pozostałych
modelach mogliśmy sprawdzić zależność różnic strat na podstawie zapisanych MSE
okien. [Diagnostyka okien i reszt](../results/metrics/statistical_analysis/window_diagnostics.csv)

### Friedman i Nemenyi

Dla każdego horyzontu osobno porównaliśmy dziewięć modeli w czterech blokach
odpowiadających zbiorom. Horyzonty z jednego zbioru nie zwiększają liczby
bloków. Ze względu na małą liczbę zbiorów i pokrewieństwo ETTh1 oraz ETTm1
wynik ma charakter eksploracyjny.

| Horyzont | Friedman p | Friedman p po Holmie |
|---:|---:|---:|
| 96 | 0,0346 | 0,0863 |
| 192 | 0,0117 | 0,0467 |
| 336 | 0,0288 | 0,0863 |
| 720 | 0,1766 | 0,1766 |

Po korekcie p-value było poniżej 0,05 tylko dla horyzontu 192.
Dla tego horyzontu Nemenyi wskazał różnicę między PatchTST i AutoARIMA
(p = 0,0340). Wyniki Nemenyiego dla pozostałych horyzontów podano opisowo.
[Friedman](../results/metrics/statistical_analysis/friedman.csv) · [Nemenyi](../results/metrics/statistical_analysis/nemenyi.csv) · [Rangi](../results/metrics/statistical_analysis/ranks.csv)

### Odtworzenie wyników

```bash
uv run python scripts/tune_optuna.py --models ETS --dataset ETTh1 --output configs/ets_etth1.yaml
uv run python scripts/run_full_benchmark.py --models ETS --accelerator cpu --output-dir results/metrics/ets
uv run python scripts/analyze_benchmark_statistics.py --additional-metrics-dir results/metrics/ets
```

Pierwsze polecenie zapisuje wybór i MSE walidacyjne dla przykładowego zadania.
Benchmark sam powtarza ten sam dobór dla każdej kombinacji zbioru i horyzontu.
Analiza wczytuje reszty, gdy są dostępne obok metryk w katalogu `residuals/`.

