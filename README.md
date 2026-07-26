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
- Deze bestanden staan **niet in de repo** maar bouw je lokaal in één stap (zie
  hieronder). De `.gitattributes` bevat wel een Git LFS-regel, mocht je het model
  zelf aan LFS willen toevoegen — zie *Deployment* onderaan waarom het hier niet
  is meegeleverd.

### Model bouwen (eenmalig, ~570 MB download)

```bash
./build_model.sh            # maakt .venv, installeert deps, download + trimt model
# of handmatig, met instelbaar aantal woorden:
#   pip install -r requirements-dev.txt
#   python -m spacy download nl_core_news_lg
#   python tools/extract_model.py 150000
```

## Draaien

```bash
git clone <repo> && cd semantle-solver
./build_model.sh             # eenmalig: bouwt model/vectors.f16.npy (~90 MB)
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

**Ja, de model-grootte is een beperking, en die kwam al bij het opzetten naar boven.**
De bedoeling was het getrimde model (~90 MB) via **Git LFS** in de repo te zetten.
De omgeving waarin deze repo is opgebouwd staat echter alleen uitgaand verkeer naar
een beperkte lijst hosts toe, en **`lfs.github.com` is daar geblokkeerd** — de gewone
git-push lukt, maar de LFS-upload werd geweigerd (`Forbidden`). Datzelfde soort
egress-/opslaglimiet kom je tegen bij veel (gratis) hostingplatforms.

Gekozen oplossing: **het model niet in de repo, maar lokaal reproduceerbaar** met
`./build_model.sh`. Dat is bewust klein en herbouwbaar gehouden. Voordelen: geen
LFS-bandbreedte nodig, repo blijft klein, en het model is altijd exact herbouwbaar
uit een publiek spaCy-model.

Andere opties, afhankelijk van je situatie:

- **Wél LFS gebruiken.** Op een machine met normale internettoegang kun je het model
  alsnog aan LFS toevoegen: bouw het, dan
  `git add -f model/vectors.f16.npy && git commit && git push`. De `.gitattributes`
  is er al op ingesteld. Houd rekening met de gratis LFS-limieten (1 GB opslag +
  1 GB bandbreedte/maand) — voor 1–2 apparaten ruim voldoende.
- **Handmatig kopiëren.** Bouw het model op één machine en kopieer het `model/`-mapje
  naar het tweede apparaat (USB/scp). Geen download of LFS nodig.
- **Kleiner of groter model.** Pas het aantal woorden aan: `./build_model.sh 100000`.
  Minder woorden = kleiner bestand, maar minder invoerwoorden worden herkend.
- **RAM.** De server houdt de matrix als `float32` in geheugen (~180 MB bij 150k
  woorden). Elke moderne laptop/mini-PC trekt dit moeiteloos.
- **Cloud i.p.v. thuisnetwerk?** Kies een host die persistente bestanden of
  Docker-images ondersteunt (bak het model in de image, of bouw het bij de deploy).
  Puur statische hosting werkt niet: er is een backend nodig voor de
  nearest-neighbour-berekening.
