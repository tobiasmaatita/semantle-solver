# Semantle solver

Een kleine web-app die helpt bij het oplossen van Nederlandse
[Semantle](https://semantle.com)-puzzels. Je voert je beste gok in samen met de
feedback van de puzzel (de **similarity score** en/of de **positie/rang**), en de
app toont de dichtstbijzijnde buren van dat woord in een Nederlands word2vec-model
als kandidaten voor het gezochte woord.

De app is bedoeld om lokaal op je eigen machine te draaien; je telefoon opent hem
via het thuisnetwerk.

## Hoe het werkt

1. Je geeft het woord op met de hoogste similarity tot nu toe, plus de similarity
   score en/of de positie die de puzzel teruggaf.
2. De backend zoekt de embedding van dat woord op en berekent de **top 1000
   meest gerelateerde woorden** (op cosine-similarity), gesorteerd op similarity.
3. - Heb je een **positie** ingevuld? Dan toont de app een kleine range van buren
     rond die rang.
   - Alleen een **similarity score**? Dan zoekt de app de buur wiens similarity het
     dichtst bij die score ligt en toont daar 10 buren omheen.
   - Geen van beide? Dan toont de app simpelweg de top-buren.
4. Tik op een resultaat om het als volgende gok in te vullen.

> De puzzel gebruikt zijn eigen word2vec-model; deze app gebruikt een eigen NL-model
> (zie hieronder). De ranks/similarities zijn daarom een **heuristische hint**, geen
> exacte reproductie van de puzzel. In de praktijk liggen semantische buren bij beide
> modellen dicht bij elkaar, dus de suggesties zijn nuttig om kandidaten te vinden.

## Het model

- Bron: het spaCy-model **`nl_core_news_lg`** (300-dim Nederlandse woordvectoren,
  gehost op GitHub releases).
- We trimmen dit tot de **150.000 meest frequente** schone Nederlandse woorden,
  L2-genormaliseerd en opgeslagen als `float16` → **~90 MB**
  (`model/vectors.f16.npy` + `model/vocab.txt`).
- Het `.npy`-bestand staat in **Git LFS** (zie `.gitattributes`).

### Model opnieuw bouwen

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m spacy download nl_core_news_lg
python tools/extract_model.py 150000        # aantal woorden is instelbaar
```

## Draaien

```bash
git clone <repo> && cd semantle-solver
git lfs pull                 # haalt model/vectors.f16.npy op
./run.sh                     # maakt .venv aan, installeert deps, start de server
```

Open daarna op je telefoon (zelfde wifi): `http://<ip-van-deze-pc>:8000`
(bijv. `http://192.168.1.23:8000`). Je vindt het IP met `hostname -I` (Linux),
`ipconfig getifaddr en0` (macOS) of `ipconfig` (Windows).

Handmatig starten kan ook:

```bash
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

## API

`POST /api/solve`

```jsonc
{
  "word": "koning",        // verplicht — het ingevoerde woord (moet in het vocab zitten)
  "similarity": 0.42,      // optioneel — similarity tot het gezochte woord
  "position": 120,         // optioneel — rang; heeft voorrang op similarity
  "position_window": 7,    // optioneel — half-breedte van de rang-range (default 7)
  "similarity_window": 10  // optioneel — aantal rijen rond de similarity (default 10)
}
```

`GET /api/health` geeft vocab-grootte en dimensie terug.

## Deployment: model-grootte als beperking

Het model (~90 MB) staat in Git LFS. Dat is bewust klein gehouden zodat het binnen
de gratis limieten van GitHub LFS past (1 GB opslag + 1 GB bandbreedte per maand).
Voor lokaal thuisgebruik door 1–2 apparaten is dit ruim voldoende.

Zaken om rekening mee te houden en oplossingen:

- **GitHub LFS-bandbreedte.** Elke `git lfs pull` telt mee. Bij lokaal gebruik kloon
  je zelden, dus geen probleem. Loop je er ooit tegenaan: kopieer het `model/`-mapje
  handmatig tussen machines, of host het bestand ergens anders en pas `run.sh` aan om
  het te downloaden.
- **Kleiner of groter model.** Pas het aantal woorden aan bij het bouwen
  (`python tools/extract_model.py 100000`). Minder woorden = kleiner bestand, maar
  minder invoerwoorden worden herkend.
- **RAM.** De server houdt de matrix als `float32` in geheugen (~180 MB bij 150k
  woorden). Elke moderne laptop/mini-PC trekt dit moeiteloos.
- **Wil je het toch in de cloud zetten?** Kies een host die persistente bestanden of
  Docker-images ondersteunt (het model in de image bakken of via LFS pullen bij de
  build). Puur statische hosting werkt niet, omdat er een backend nodig is voor de
  nearest-neighbour-berekening.
