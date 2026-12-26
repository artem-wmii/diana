# Granula — aplikacja desktopowa i webowa

## Wymagania
- Python 3.8+ (zainstalowane zależności z `requirements.txt`)
- Dla wersji webowej dodatkowo `fastapi` i `uvicorn`
- *(Opcjonalnie)* klucz `OPENAI_API_KEY` w pliku `.env` — wymagany do działania czatu **Granula AI**

### Instalacja zależności
```powershell
pip install -r requirements.txt
pip install fastapi uvicorn
```

---

## Uruchamianie wersji webowej (zalecane)
W katalogu projektu uruchom:
```powershell
python -m web.server
```
Następnie otwórz w przeglądarce:
```
http://127.0.0.1:8000
```

### Co znajdziesz w wersji webowej
- **Canvas** — przeciągane węzły zbiorów i połączone ikonki modeli (strzałki SVG), zaznaczanie wielu węzłów prostokątem, zoom, `Auto-układ`, usuwanie klawiszem `Delete`.
- **Menu kontekstowe (PPM)** — `Classify (wybierz zbiór treningowy)`, `Train/Test`, `Cross-Validation`, `Benchmark`, `Feature Importance`, granulacja, preprocessing, outliery, `Split 70/30`, balansowanie klas, analiza RST, eksport CSV.
- **Katalog danych `DATA/`** — dostępny pod przyciskiem **`📂 Wczytaj dane (DATA/)`** (z wyszukiwarką na żywo) oraz w lewym panelu.
- **Wyniki w oknach popup** — metryki KPI, macierz pomyłek, wykres słupkowy foldów CV, tabela benchmarku z medalami, analiza RST (`γ`, `Core`, `Redukt`, `σ`).
- **Czat Granula AI** — boczny panel po prawej stronie (wymaga `OPENAI_API_KEY` w `.env`).

---

## Uruchamianie wersji desktopowej
W katalogu projektu uruchom:
```powershell
python main.py
```

---

## Konfiguracja AI (`.env`)
Jeśli chcesz korzystać z asystenta AI, utwórz/uzupełnij plik `.env` w katalogu głównym projektu:
```env
OPENAI_API_KEY=twoj_klucz_api
```

## Dane
Domyślny katalog na zbiory danych (`.dat`, `.csv`, `.txt`) to `DATA/`.
