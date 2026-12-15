"""Football : cotes du jour, coupons prudents, résultats et bilan.

Les probabilités viennent de Pinnacle (marge retirée) : le test sur le passé a montré
que notre modèle n'apportait rien de plus que le marché.
"""
import difflib
import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import coupons

RACINE = Path(__file__).resolve().parent.parent
JOURNAL = RACINE / "data" / "journal_foot.csv"
CARNET = RACINE / "data" / "coupons_foot.csv"
ETAT = RACINE / "data" / "foot_etat.json"
# clé The Odds API : (nom affiché, identifiant ESPN pour les résultats)
LIGUES = {
    "soccer_epl": ("Premier League", "eng.1"),
    "soccer_france_ligue_one": ("Ligue 1", "fra.1"),
    "soccer_spain_la_liga": ("La Liga", "esp.1"),
    "soccer_italy_serie_a": ("Serie A", "ita.1"),
    "soccer_germany_bundesliga": ("Bundesliga", "ger.1"),
    "soccer_uefa_champs_league": ("Ligue des champions", "uefa.champions"),
}
SEUILS_FOOT = {2: 0.42, 3: 0.30, 4: 0.22}   # chance minimale de passer (les favoris sûrs sont rares)
HORIZON_HEURES = 48
COL_JOURNAL = ["debut", "ligue", "slug", "domicile", "exterieur", "p_dom", "p_nul", "p_ext", "resultat"]
COL_CARNET = ["jour", "taille", "cote", "proba", "legs", "resultat"]


def cle(m):
    return f"{m['debut']}|{m['domicile']}|{m['exterieur']}"


def doit_rafraichir():
    """Cotes consultées une fois par jour (6 crédits) : à la mise à jour de midi ou à la demande."""
    return (os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            or datetime.now(timezone.utc).hour < 18 or not ETAT.exists())


def lire_cotes():
    maintenant = pd.Timestamp.now(tz="UTC")
    matchs, credits = [], None
    for cle_api, (nom, slug) in LIGUES.items():
        reponse = requests.get(
            f"https://api.the-odds-api.com/v4/sports/{cle_api}/odds",
            params={"apiKey": os.environ["ODDS_API_KEY"], "regions": "eu",
                    "markets": "h2h", "oddsFormat": "decimal"}, timeout=30)
        if reponse.status_code != 200:  # on n'affiche jamais l'adresse : elle contient la clé
            print(f"{nom} : erreur {reponse.status_code}")
            continue
        credits = reponse.headers.get("x-requests-remaining", credits)
        for m in reponse.json():
            debut = pd.Timestamp(m["commence_time"])
            if not maintenant < debut < maintenant + pd.Timedelta(hours=HORIZON_HEURES):
                continue
            prix = {}
            for b in m["bookmakers"]:
                if b["key"] in ("pinnacle", "onexbet") and b["markets"]:
                    issues = {o["name"]: o["price"] for o in b["markets"][0]["outcomes"]}
                    prix[b["key"]] = [issues.get(m["home_team"]), issues.get("Draw"),
                                      issues.get(m["away_team"])]
            pinnacle = prix.get("pinnacle")
            if not pinnacle or None in pinnacle:
                continue  # sans Pinnacle, pas de probabilité fiable
            inverses = [1 / x for x in pinnacle]
            total = sum(inverses)
            matchs.append({
                "ligue": nom, "slug": slug, "debut": debut.isoformat(),
                "domicile": m["home_team"], "exterieur": m["away_team"],
                "p": [round(i / total, 4) for i in inverses],
                "cotes": prix.get("onexbet") or [None, None, None]})
    print("Crédits restants :", credits)
    return sorted(matchs, key=lambda m: m["debut"])


def proposer(matchs):
    retenues = []
    for i, m in enumerate(matchs):
        for k, equipe, adversaire, issue in [(0, m["domicile"], m["exterieur"], "H"),
                                             (2, m["exterieur"], m["domicile"], "A")]:
            proba, cote = m["p"][k], m["cotes"][k]
            if cote and cote >= coupons.COTE_MIN and proba >= coupons.PROBA_MIN:
                retenues.append({"match": i, "equipe": equipe, "adversaire": adversaire,
                                 "issue": issue, "proba": proba, "cote": cote, "cle": cle(m)})
    return coupons.combiner(retenues, SEUILS_FOOT)


# --- Résultats (ESPN) : rapprochement des noms d'équipes entre les deux sources ---
def normaliser(nom):
    nom = unicodedata.normalize("NFKD", nom).encode("ascii", "ignore").decode().lower()
    nom = re.sub(r"[^a-z0-9 ]", " ", nom)
    inutiles = {"fc", "cf", "afc", "sc", "ac", "ssc", "fsv", "sv", "vfb", "vfl", "rc", "cd", "ud", "1"}
    return " ".join(mot for mot in nom.split() if mot not in inutiles)


def ressemblance(a, b):
    return difflib.SequenceMatcher(None, normaliser(a), normaliser(b)).ratio()


def chercher_resultat(ligne, debut, cache):
    """H, D, A, « ? » (prolongations, tirs au but) ou None si le match n'est pas fini."""
    cle_cache = (ligne.slug, debut.strftime("%Y%m%d"))
    if cle_cache not in cache:
        reponse = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{ligne.slug}/scoreboard",
            params={"dates": cle_cache[1]}, timeout=30)
        reponse.raise_for_status()
        cache[cle_cache] = reponse.json().get("events", [])
    meilleur, score_max = None, 1.2   # les deux noms doivent bien correspondre
    for e in cache[cle_cache]:
        camps = {c["homeAway"]: c for c in e["competitions"][0]["competitors"]}
        if "home" not in camps or "away" not in camps:
            continue
        score = (ressemblance(ligne.domicile, camps["home"]["team"]["displayName"])
                 + ressemblance(ligne.exterieur, camps["away"]["team"]["displayName"]))
        if score > score_max:
            meilleur, score_max = (e, camps), score
    if meilleur is None:
        return None
    e, camps = meilleur
    statut = e["status"]["type"]
    if not statut.get("completed"):
        return None
    if "AET" in statut.get("name", "") or "PEN" in statut.get("name", ""):
        return "?"  # le pari 1X2 porte sur les 90 minutes : on n'interprète pas
    dom, ext = int(camps["home"]["score"]), int(camps["away"]["score"])
    return "H" if dom > ext else "A" if ext > dom else "D"


def resoudre(journal):
    cache, maintenant, resultats = {}, pd.Timestamp.now(tz="UTC"), []
    for l in journal.itertuples():
        r = l.resultat if isinstance(l.resultat, str) else None
        if r is None:
            debut = pd.Timestamp(l.debut)
            if maintenant > debut + pd.Timedelta(hours=3):
                try:
                    r = chercher_resultat(l, debut, cache)
                except Exception as erreur:
                    print("Résultat football indisponible :", type(erreur).__name__)
                if r is None and maintenant > debut + pd.Timedelta(days=4):
                    r = "?"
        resultats.append(r)
    journal["resultat"] = resultats
    return journal


def evaluer_coupon(legs, connus):
    inconnu = False
    for leg in legs:
        r = connus.get(leg["cle"])
        if r == "?":
            return "?"
        if r is None or r != r:  # inconnu (None ou NaN)
            inconnu = True
        elif r != leg["issue"]:
            return "0"
    return "" if inconnu else "1"


def bilan(journal, carnet):
    finis = journal[journal["resultat"].isin(["H", "D", "A"])]
    sortie = {"matchs": len(finis), "coupons": {"total": 0, "passes": 0, "retour": None}}
    if len(finis):
        probas = finis[["p_dom", "p_nul", "p_ext"]].to_numpy(float)
        juste = np.array(["H", "D", "A"])[probas.argmax(axis=1)] == finis["resultat"].to_numpy()
        fort = probas.max(axis=1) >= 0.65
        sortie["precision_favori"] = round(float(juste.mean()), 4)
        sortie["fort"] = {"matchs": int(fort.sum()),
                          "taux": round(float(juste[fort].mean()), 4) if fort.any() else None}
    termines = carnet[carnet["resultat"].isin(["0", "1"])]
    if len(termines):
        gagnes = termines[termines["resultat"] == "1"]
        sortie["coupons"] = {"total": len(termines), "passes": len(gagnes),
                             "retour": round(float(gagnes["cote"].astype(float).sum()) / len(termines) * 100)}
    return sortie


def mettre_a_jour(releve):
    etat = {"maj": releve, "matchs": [], "coupons": []}
    if ETAT.exists():
        etat = json.loads(ETAT.read_text(encoding="utf-8"))
    journal = pd.read_csv(JOURNAL) if JOURNAL.exists() else pd.DataFrame(columns=COL_JOURNAL)
    carnet = (pd.read_csv(CARNET, dtype=str, keep_default_na=False) if CARNET.exists()
              else pd.DataFrame(columns=COL_CARNET))

    if doit_rafraichir():
        try:
            matchs = lire_cotes()
            propositions = proposer(matchs)
            etat = {"maj": releve, "matchs": matchs, "coupons": propositions}
            nouveaux = [{"debut": m["debut"], "ligue": m["ligue"], "slug": m["slug"],
                         "domicile": m["domicile"], "exterieur": m["exterieur"],
                         "p_dom": m["p"][0], "p_nul": m["p"][1], "p_ext": m["p"][2],
                         "resultat": None} for m in matchs]
            if nouveaux:
                journal = pd.concat([journal, pd.DataFrame(nouveaux)], ignore_index=True)
                journal = journal.drop_duplicates(["debut", "domicile", "exterieur"], keep="last")
            jour = releve[:10]
            lignes = [{"jour": jour, "taille": c["taille"], "cote": c["cote"], "proba": c["proba"],
                       "legs": json.dumps([{k: s[k] for k in ("cle", "issue", "equipe", "adversaire")}
                                           for s in c["selections"]], ensure_ascii=False),
                       "resultat": ""} for c in propositions]
            if lignes:
                carnet = pd.concat([carnet, pd.DataFrame(lignes).astype(str)], ignore_index=True)
                carnet = carnet.drop_duplicates(["jour", "legs"], keep="first")
        except Exception as erreur:  # on garde l'état précédent
            print("Cotes football indisponibles :", type(erreur).__name__)

    journal = resoudre(journal)
    connus = dict(zip(journal.apply(lambda l: f"{l['debut']}|{l['domicile']}|{l['exterieur']}", axis=1),
                      journal["resultat"]))
    carnet["resultat"] = [r if r in ("0", "1", "?") else evaluer_coupon(json.loads(legs), connus)
                          for r, legs in zip(carnet["resultat"], carnet["legs"])]
    journal[COL_JOURNAL].to_csv(JOURNAL, index=False)
    carnet[COL_CARNET].to_csv(CARNET, index=False)
    etat["bilan"] = bilan(journal, carnet)
    ETAT.write_text(json.dumps(etat, ensure_ascii=False), encoding="utf-8")
    return etat
