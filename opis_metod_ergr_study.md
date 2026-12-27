# Opis metod granulacji i klasyfikacji w `ERGR Study`

Ten dokument w prosty sposób wyjaśnia wszystkie metody używane w zakładce **`ERGR Study`**.  
**Wspólna zasada:** wszystkie metody pracują na danych treningowych przeskalowanych do przedziału `[0, 1]`. Dwa obiekty uznaje się za nierozróżnialne na danym atrybucie, jeśli ich różnica nie przekracza progu tolerancji `ε = 0.15`.

Z każdego zbioru obiektów należących do jednej **granuli** tworzony jest **reprezentant** (prototyp), który zastępuje wiele oryginalnych obiektów w uproszczonym systemie decyzyjnym (tzw. *granular reflection*).

---

## 1. Metody bazowe (nieinteraktywne)

Te trzy metody tworzą granule wyłącznie na podstawie sąsiedztwa obiektów, bez wymiany informacji między granulami i bez reagowania na stan pokrycia.

- **`STD` (Standard Fixed-Radius Granulation)** — *nieinteraktywna*  
  Dla wybranego obiektu (centrum) zbiera wszystkich sąsiadów, którzy zgadzają się na co najmniej `ceil(r · d)` atrybutach (gdzie `r` to ustalony promień, w `ERGR Study` `r = 0.7`, a `d` to liczba atrybutów) — **niezależnie od ich klasy decyzyjnej**. Decyzją granuli zostaje klasa większościowa.

- **`CD` (Concept-Dependent Fixed-Radius Granulation)** — *nieinteraktywna*  
  Działa jak `STD` (ten sam stały promień `r`), ale do granuli trafiają wyłącznie sąsiedzi z **tej samej klasy decyzyjnej**, co centrum. Dzięki temu każda granula jest w 100% czysta decyzyjnie.

- **`HOM` (Homogeneous Adaptive-Radius Granulation)** — *nieinteraktywna*  
  Nie wymaga podawania promienia `r`. Dla każdego obiektu szuka najbliższego obiektu z **przeciwnej klasy** (mierząc liczbę zgodnych atrybutów `kc`), a następnie włącza do granuli tylko te obiekty, które są ściśle bliżej (`m > kc`). Zapewnia 100% czystości decyzyjnej i automatycznie dopasowuje rozmiar granuli do trudności regionu.

---

## 2. Mechanizmy interaktywne (dla `HOM`, a także w hybrydach `STD` i `CD`)

W granulacji interaktywnej granula nie jest „ślepym” zbiorem obiektów — bierze pod uwagę **stan pokrycia systemu**, **obecność przeciwnych klas** lub **informacje z innych granul**.

- **`I-NOV` (Novelty Weighting)** — **✅ INTERAKTYWNA**  
  *Na czym polega interakcja:* granula reaguje na **aktualny stan pokrycia systemu treningowego** (pamięć o tym, które obiekty zostały już wcześniej przykryte przez inne granule).  
  *Działanie:* skład granul i kolejność ich tworzenia są identyczne jak w `HOM`, ale obiekty, które były już wcześniej pokryte, dostają znacznie mniejszą wagę (`γ = 0.20`) przy wyliczaniu reprezentanta. W efekcie reprezentant przesuwa się w stronę **nowych, jeszcze nieopisanych obszarów**.

- **`I-REL` (Shell Expansion)** — **✅ INTERAKTYWNA**  
  *Na czym polega interakcja:* granula sprawdza **czystość otoczenia oraz liczbę nowych obiektów**, jakie zyska po rozszerzeniu.  
  *Działanie:* rozszerza granulę `HOM` do największego otoczenia zachowującego minimum **85% czystości decyzyjnej**, o ile przynosi ono wystarczający przyrost nowo pokrytych obiektów. Daje bardzo dużą redukcję liczby obiektów — najlepiej sprawdza się w **komitecie ERGR**, natomiast w pojedynczym modelu dla klasyfikatorów zewnętrznych (SVM/KNN/RF) może obniżać skuteczność.

- **`I-GUARD` (Conflict Guard)** — **✅ INTERAKTYWNA**  
  *Na czym polega interakcja:* granula monitoruje **ryzyko konfliktu z najbliższymi obiektami przeciwnych klas** (tzw. świadkami konfliktu) i w razie potrzeby koryguje swojego reprezentanta.  
  *Działanie:* startuje od reprezentanta z `I-NOV`, a następnie ocenia 4 kandydatów na nowego reprezentanta względem 5 najbliższych obiektów z przeciwnych klas. Jeśli korekta wyraźnie poprawia bezpieczeństwo (oddala reprezentanta od obcej klasy bez utraty zgodności z własnymi obiektami), reprezentant jest podmieniany.

- **`I-ADAPT` (Local Threshold Adaptation)** — **✅ INTERAKTYWNA**  
  *Na czym polega interakcja:* granula lokalnie dostosowuje **próg liczby zgodnych atrybutów** do jakości swojego otoczenia.  
  *Działanie:* sprawdza, czy obniżenie progu `HOM` o 1 (`hk - 1`) nadal utrzymuje czystość na poziomie co najmniej **85%**, przynosi wystarczającą liczbę nowych obiektów i nie powiększa granuli więcej niż 3-krotnie. Jeśli tak — rozluźnia warunek lokalnie dla tej granuli.

- **`I-CM` (Synchronous Conflict Messages)** — **✅ INTERAKTYWNA**  
  *Na czym polega interakcja:* **bezpośrednia wymiana informacji (komunikatów) między granulami** po zbudowaniu wstępnej granularnej refleksji.  
  *Działanie:* każda granula odczytuje położenie 3 najbliższych reprezentantów granul z **przeciwnych klas** i sprawdza tzw. *margines konfliktu* (`own - opp`). Jeśli margines jest zbyt mały (`< 0.025`), koryguje swojego reprezentanta. Wynik nie zależy od kolejności przetwarzania komunikatów (aktualizacja synchroniczna).

- **`I-LISTEN` (Minority Conflict Split)** — **✅ INTERAKTYWNA**  
  *Na czym polega interakcja:* granula **odbiera komunikaty od granul przeciwnych klas**, wykrywa obiekty konfliktowe i w razie potrzeby **dzieli się na dwie osobne granule**.  
  *Działanie:* analizuje 3 najbliższe reprezentanty granul przeciwnych klas oraz 5 najbliższych obiektów treningowych przeciwnych klas. Dla **mniejszościowych klas decyzyjnych** (gdy `|fresh| ≥ 3`) sprawdza margines konfliktu każdego nowego obiektu (próg `0.025`). Jeśli w granuli są zarówno obiekty konfliktowe, jak i bezpieczne, dzieli ją na dwie rozłączne części (*konfliktową* i *niekonfliktową*), wyznaczając dla każdej osobnego reprezentanta jako średnią arytmetyczną.

---

## 3. Warianty łączone dla `STD` i `CD` *(tylko w aplikacji — nieujęte w publikacji)*

Mechanizmy interaktywne można stosować również w granulacji o stałym promieniu (`r = 0.7`). **Uwaga:** poniższe warianty łączone oraz stały promień `r = 0.7` są dostępne wyłącznie jako rozszerzenie w aplikacji (`ERGR Study`) i **nie są uwzględnione w publikacji** `ERGR_revised.tex` (w pracy `STD` i `CD` mają promień `r` dostrajany w walidacji wewnętrznej):
- **`STD+NOV`**, **`CD+NOV`** — ważenie nowości (`γ = 0.20`) zastosowane do granul `STD` / `CD`.
- **`STD+GUARD`**, **`CD+GUARD`** — ochrona reprezentanta przed konfliktami zastosowana do `STD` / `CD`.
- **`STD+CM`**, **`CD+CM`** — wymiana komunikatów o konfliktach po zbudowaniu refleksji `STD` / `CD`.
- **`CD+LISTEN`**, **`CD+LISTEN-B`** — podział granul w mniejszościowych klasach konfliktowych zastosowany do czystych granul `CD`.

---

## 4. Warianty klasyfikatora `CSG` (stosowane w `ERGR Study`)

Granule klasyfikowane są przez rodzinę klasyfikatorów **`CSG`** (*Classifier based on Simple Granules of Knowledge*), które porównują nowy obiekt z `k = min(9, liczba prototypów)` najbliższymi reprezentantami granul:

- **`CSG-EPS`** — podobieństwo binarne (czy różnica na atrybucie mieści się w `ε = 0.15`).
- **`CSG`** — podobieństwo stopniowane (łączy warunek `ε` z odległością L1).
- **`CSG-M`** — podobieństwo stopniowane ważone lokalną **stabilnością atrybutów** (domyślny wariant w `ERGR Study`).
- **`CSG-B`** (oznaczenie **`-B`**, np. `HOM-B`, `I-NOV-B`, `I-LISTEN-B`, `CD+LISTEN-B`) — dodaje **korektę wsparcia dla niezbalansowanych klas**: dzieli wsparcie klasy `c` przez `√liczba_prototypów_klasy_c`, a następnie normalizuje wyniki. Zapobiega to dominacji dużych klas nad małymi.

---

## 5. Szybkie podsumowanie

| Metoda | Interaktywna? | Na czym polega główna idea / interakcja | Promień `r` |
|---|---|---|---|
| `STD` | Nie | Stałe sąsiedztwo niezależne od klasy | Stały (`0.7`) |
| `CD` | Nie | Stałe sąsiedztwo tylko w obrębie tej samej klasy | Stały (`0.7`) |
| `HOM` | Nie | Adaptacyjne sąsiedztwo gwarantujące 100% czystości | Adaptacyjny |
| `I-NOV` | **Tak** | Obniża wagę już pokrytych obiektów (`γ = 0.20`) | Adaptacyjny |
| `I-REL` | **Tak** | Rozszerza granulę przy zachowaniu ≥ 85% czystości | Adaptacyjny |
| `I-GUARD` | **Tak** | Koryguje reprezentanta względem przeciwnych klas | Adaptacyjny |
| `I-ADAPT` | **Tak** | Lokalnie obniża próg zgodnych atrybutów (≥ 85% czystości) | Adaptacyjny |
| `I-CM` | **Tak** | Synchroniczne komunikaty od 3 najbliższych obcych granul | Adaptacyjny |
| `I-LISTEN` | **Tak** | Wykrywa konflikty i dzieli granulię w klasach mniejszościowych | Adaptacyjny |
| `STD+...` / `CD+...` *(tylko w aplikacji)* | **Tak** | Przenosi mechanizmy `NOV`, `GUARD`, `CM`, `LISTEN` na stałe granule (nieujęte w publikacji) | Stały (`0.7`) |
| `-B` (`HOM-B`, `I-LISTEN-B`, ...) | Korekta klasyfikatora | Balansuje wsparcie klas przez `1 / √count_c` w `CSG-B` | Jak metoda bazowa |
