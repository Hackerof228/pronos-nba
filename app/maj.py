"""Mise à jour quotidienne : résultats, cotes, prédictions, journal et données du site."""
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import blessures
import coupons
import foot

RACINE = Path(__file__).resolve().parent.parent
MATCHS = RACINE / "data" / "matchs_nba.csv"
JOURNAL = RACINE / "data" / "journal.csv"
COTES = RACINE / "data" / "cotes.csv"
BLESSURES = RACINE / "data" / "blessures.csv"
SORTIE = RACINE / "site" / "data.json"
NOMS = {"Los Angeles Clippers": "LA Clippers"}
VARIABLES = ["ECART_ELO", "DIFF_TAUX_10", "DIFF_ECART_10", "DIFF_REPOS",
             "DOS_A_DOS_DOM", "DOS_A_DOS_EXT"]
CLES = ["date_us", "domicile", "exterieur"]


def date_us(instant):
    """Date américaine du match à partir de l'heure UTC."""
    return (instant - pd.Timedelta(hours=5)).tz_localize(None).normalize()


def completer_resultats(df):
    """Ajoute les matchs terminés depuis la dernière mise à jour (source : ESPN)."""
    identifiants = df.sort_values("GAME_DATE").groupby("TEAM_NAME")["TEAM_ID"].last()
    jour = df["GAME_DATE"].max() - timedelta(days=3)
    fin = pd.Timestamp(datetime.now(timezone.utc).date())
    lignes = []
    while jour <= fin:
        reponse = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            params={"dates": jour.strftime("%Y%m%d")}, timeout=30)
        reponse.raise_for_status()
        for match in reponse.json().get("events", []):
            if match["season"]["type"] != 2 or not match["status"]["type"]["completed"]:
                continue  # saison régulière terminée uniquement
            camps = {c["homeAway"]: c for c in match["competitions"][0]["competitors"]}
            date = date_us(pd.Timestamp(match["date"]))
            for cote, autre in [("home", "away"), ("away", "home")]:
                nom = camps[cote]["team"]["displayName"]
                nom = NOMS.get(nom, nom)
                if nom not in identifiants:
                    continue
                ecart = int(camps[cote]["score"]) - int(camps[autre]["score"])
                lignes.append({
                    "GAME_ID": int(match["id"]), "GAME_DATE": date,
                    "SAISON": f"{date.year - (date.month < 10)}-{str(date.year + (date.month >= 10))[-2:]}",
                    "TEAM_ID": identifiants[nom], "TEAM_NAME": nom,
                    "MATCHUP": "vs." if cote == "home" else "@",
                    "WL": "W" if ecart > 0 else "L", "PLUS_MINUS": ecart,
                })
        jour += timedelta(days=1)
    if lignes:
        df = pd.concat([df, pd.DataFrame(lignes)], ignore_index=True)
        df = df.drop_duplicates(["GAME_DATE", "TEAM_ID"], keep="first")
    return df


def lire_cotes():
    """Cotes des matchs des prochaines 36 heures."""
    reponse = requests.get(
        "https://api.the-odds-api.com/v4/sports/basketball_nba/odds",
        params={"apiKey": os.environ["ODDS_API_KEY"], "regions": "eu",
                "markets": "h2h", "oddsFormat": "decimal"}, timeout=30)
    if reponse.status_code != 200:  # ne jamais afficher l'adresse : elle contient la clé
        raise SystemExit(f"Erreur The Odds API : {reponse.status_code}")
    maintenant = pd.Timestamp.now(tz="UTC")
    matchs = []
    for m in reponse.json():
        debut = pd.Timestamp(m["commence_time"])
        if not maintenant < debut < maintenant + pd.Timedelta(hours=36):
            continue
        infos = {"debut": debut, "date_us": date_us(debut),
                 "domicile": NOMS.get(m["home_team"], m["home_team"]),
                 "exterieur": NOMS.get(m["away_team"], m["away_team"])}
        for bookmaker in m["bookmakers"]:
            if bookmaker["key"] not in ("onexbet", "pinnacle"):
                continue
            prix = {o["name"]: o["price"] for o in bookmaker["markets"][0]["outcomes"]}
            infos[f"{bookmaker['key']}_dom"] = prix.get(m["home_team"])
            infos[f"{bookmaker['key']}_ext"] = prix.get(m["away_team"])
        matchs.append(infos)
    colonnes = ["debut", "date_us", "domicile", "exterieur",
                "onexbet_dom", "onexbet_ext", "pinnacle_dom", "pinnacle_ext"]
    print("Crédits restants :", reponse.headers.get("x-requests-remaining"))
    return pd.DataFrame(matchs, columns=colonnes)


def predire(df, a_venir):
    """Entraîne le modèle sur les matchs joués et estime les matchs à venir."""
    df = df.copy()
    df["VICTOIRE"] = (df["WL"] == "W").astype(float)
    df["DOMICILE"] = df["MATCHUP"].str.contains("vs.", regex=False)
    identifiants = df.sort_values("GAME_DATE").groupby("TEAM_NAME")["TEAM_ID"].last()
    nouvelles = []
    for numero, m in enumerate(a_venir.itertuples(), start=1):
        for equipe, chez_elle in [(m.domicile, True), (m.exterieur, False)]:
            nouvelles.append({
                "GAME_ID": -numero, "GAME_DATE": m.date_us, "SAISON": df["SAISON"].max(),
                "TEAM_ID": identifiants[equipe], "DOMICILE": chez_elle})
    df = pd.concat([df, pd.DataFrame(nouvelles)], ignore_index=True)
    df = df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    groupe = df.groupby(["SAISON", "TEAM_ID"])
    for colonne, nom in [("VICTOIRE", "TAUX_10"), ("PLUS_MINUS", "ECART_10")]:
        df[nom] = groupe[colonne].transform(
            lambda s: s.shift().rolling(10, min_periods=3).mean())
    df["REPOS"] = groupe["GAME_DATE"].diff().dt.days.clip(upper=7).fillna(7)
    df["DOS_A_DOS"] = (df["REPOS"] == 1).astype(int)

    colonnes = ["GAME_ID", "GAME_DATE", "SAISON", "TEAM_ID", "VICTOIRE",
                "TAUX_10", "ECART_10", "REPOS", "DOS_A_DOS"]
    domicile = df.loc[df["DOMICILE"] == True, colonnes]
    exterieur = df.loc[df["DOMICILE"] == False, colonnes].drop(
        columns=["GAME_DATE", "SAISON", "VICTOIRE"])
    matchs = domicile.merge(exterieur, on="GAME_ID", suffixes=("_DOM", "_EXT"))
    matchs = matchs.sort_values("GAME_DATE", kind="stable").reset_index(drop=True)

    elo, saison, ecarts = {}, None, []
    for m in matchs.itertuples():
        if m.SAISON != saison:
            elo = {e: 0.75 * n + 0.25 * 1500 for e, n in elo.items()}
            saison = m.SAISON
        dom, ext = elo.get(m.TEAM_ID_DOM, 1500), elo.get(m.TEAM_ID_EXT, 1500)
        ecarts.append(dom - ext)
        if m.GAME_ID > 0:
            attendu = 1 / (1 + 10 ** (-(dom + 80 - ext) / 400))
            correction = 20 * (m.VICTOIRE - attendu)
            elo[m.TEAM_ID_DOM], elo[m.TEAM_ID_EXT] = dom + correction, ext - correction
    matchs["ECART_ELO"] = ecarts
    for nom in ["TAUX_10", "ECART_10", "REPOS"]:
        matchs[f"DIFF_{nom}"] = matchs[f"{nom}_DOM"] - matchs[f"{nom}_EXT"]
    matchs = matchs.dropna(subset=VARIABLES)

    joues = matchs[matchs["GAME_ID"] > 0]
    modele = make_pipeline(StandardScaler(), LogisticRegression())
    modele.fit(joues[VARIABLES], joues["VICTOIRE"])
    futurs = matchs[matchs["GAME_ID"] < 0]
    if futurs.empty:
        return {}
    probas = modele.predict_proba(futurs[VARIABLES])[:, 1]
    return {-int(g): float(p) for g, p in zip(futurs["GAME_ID"], probas)}


def tenir_journal(df, nouveaux):
    """Enregistre les prédictions, puis complète les résultats des matchs terminés."""
    colonnes = CLES + ["debut", "modele", "pinnacle", "cote_dom", "cote_ext", "resultat"]
    journal = pd.read_csv(JOURNAL) if JOURNAL.exists() else pd.DataFrame(columns=colonnes)
    if nouveaux:
        journal = pd.concat([journal, pd.DataFrame(nouveaux)], ignore_index=True)
        journal = journal.drop_duplicates(CLES, keep="last")
    domicile = df[df["MATCHUP"].str.contains("vs.", regex=False)]
    gagne = {(d.strftime("%Y-%m-%d"), n): int(w == "W")
             for d, n, w in zip(domicile["GAME_DATE"], domicile["TEAM_NAME"], domicile["WL"])}
    journal["resultat"] = [gagne.get((d, n), r) for d, n, r in
                           zip(journal["date_us"], journal["domicile"], journal["resultat"])]
    journal[colonnes].to_csv(JOURNAL, index=False)
    return journal


def nombre(x):
    return None if pd.isna(x) else round(float(x), 4)


def main():
    df = pd.read_csv(MATCHS, parse_dates=["GAME_DATE"])
    df = completer_resultats(df)
    df.to_csv(MATCHS, index=False)

    a_venir = lire_cotes()
    releve = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not a_venir.empty:
        a_venir.assign(releve=releve).to_csv(COTES, mode="a", header=not COTES.exists(), index=False)
    probas = predire(df, a_venir) if not a_venir.empty else {}
    infos, brut = blessures.preparer()
    if brut is not None and not brut.empty:
        brut.assign(releve=releve).to_csv(BLESSURES, mode="a", header=not BLESSURES.exists(), index=False)

    affiches, nouveaux = [], []
    for numero, m in enumerate(a_venir.itertuples(), start=1):
        if numero not in probas:
            continue
        marche = None
        if pd.notna(m.pinnacle_dom) and pd.notna(m.pinnacle_ext):
            marche = (1 / m.pinnacle_dom) / (1 / m.pinnacle_dom + 1 / m.pinnacle_ext)
        ligne = {"domicile": m.domicile, "exterieur": m.exterieur,
                 "debut": m.debut.isoformat(),
                 "modele": nombre(blessures.ajuster(probas[numero], infos, m.domicile, m.exterieur)),
                 "pinnacle": nombre(marche), "cote_dom": nombre(m.onexbet_dom),
                 "cote_ext": nombre(m.onexbet_ext)}
        nouveaux.append({**ligne, "date_us": m.date_us.strftime("%Y-%m-%d"), "resultat": None})
        if infos is not None:
            ligne["absents_dom"] = infos.get(m.domicile, {}).get("absents", [])
            ligne["absents_ext"] = infos.get(m.exterieur, {}).get("absents", [])
            ligne["incertain"] = bool(infos.get(m.domicile, {}).get("star_incertaine")
                                      or infos.get(m.exterieur, {}).get("star_incertaine"))
        affiches.append(ligne)

    journal = tenir_journal(df, nouveaux)
    finis = journal.dropna(subset=["resultat", "modele", "pinnacle"]).astype(
        {"resultat": float, "modele": float, "pinnacle": float})
    bilan = {"matchs": len(finis)}
    for qui in ["modele", "pinnacle"]:
        if len(finis):
            p, r = finis[qui], finis["resultat"]
            bilan[qui] = {"precision": nombre(((p > 0.5) == (r == 1)).mean()),
                          "brier": nombre(((p - r) ** 2).mean())}
    historique = [
        {"date": l.date_us, "domicile": l.domicile, "exterieur": l.exterieur,
         "modele": nombre(l.modele), "pinnacle": nombre(l.pinnacle), "resultat": int(float(l.resultat))}
        for l in journal.dropna(subset=["resultat"]).sort_values("date_us", ascending=False)
        .head(30).itertuples()]
    try:
        etat_foot = foot.mettre_a_jour(releve)
    except Exception as erreur:  # le football ne doit jamais bloquer la NBA
        print("Football indisponible :", type(erreur).__name__)
        etat_foot = None
    affiches.sort(key=lambda x: x["debut"])
    # Sans données de blessures, aucun coupon n'est proposé
    propositions = coupons.proposer(affiches) if infos is not None else []
    SORTIE.write_text(json.dumps(
        {"maj": releve, "matchs": affiches, "blessures_ok": infos is not None,
         "coupons": propositions, "foot": etat_foot, "bilan": bilan, "historique": historique},
        ensure_ascii=False), encoding="utf-8")
    print(f"{len(affiches)} matchs à venir, {len(historique)} résultats affichés")


if __name__ == "__main__":
    main()
