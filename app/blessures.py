"""Blessures : estime la force perdue par chaque équipe à cause de ses absents (source : ESPN)."""
import math
from datetime import datetime, timezone

import pandas as pd
import requests

URL_BLESSURES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
URL_JOUEURS = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/statistics/byathlete"

# Réglages : ce sont des HYPOTHÈSES (aucun historique de blessures pour les apprendre).
# À réajuster quand le journal contiendra assez de matchs.
POIDS = {"out": 1.0, "doubtful": 0.75, "questionable": 0.5, "day-to-day": 0.4}
ELO_REFERENCE = 120      # points Elo perdus si un joueur de 45 (pts+rebonds+passes) est absent
ECHELLE = 45.0
ELO_MAX_JOUEUR = 160
ELO_MAX_EQUIPE = 300
SEUIL_STAR = 40          # impact (en Elo) à partir duquel un joueur est une star
ANCIENNETE_JOURS = 14    # absent depuis longtemps : déjà reflété dans la forme récente


def lire_joueurs():
    """Production moyenne (points + rebonds + passes) de chaque joueur de la saison."""
    maintenant = datetime.now(timezone.utc)
    saison = maintenant.year + (maintenant.month >= 10)
    joueurs = {}
    for page in range(1, 8):
        reponse = requests.get(URL_JOUEURS, params={
            "region": "us", "lang": "en", "contentorigin": "espn", "isqualified": "false",
            "page": page, "limit": 100, "sort": "general.avgMinutes:desc",
            "season": saison, "seasontype": 2}, timeout=30)
        reponse.raise_for_status()
        data = reponse.json()
        athletes = data.get("athletes", [])
        if not athletes:
            break
        noms = {c["name"]: c["names"] for c in data["categories"]}
        derniere_minutes = 99
        for a in athletes:
            v = {}
            for c in a["categories"]:
                v.update(dict(zip(noms[c["name"]], c["values"])))
            derniere_minutes = v.get("avgMinutes", 0)
            if derniere_minutes < 10 or v.get("gamesPlayed", 0) < 5:
                continue
            joueurs[a["athlete"]["displayName"]] = (
                v.get("avgPoints", 0) + v.get("avgRebounds", 0) + v.get("avgAssists", 0))
        if derniere_minutes < 10:
            break
    return joueurs


def lire_blessures():
    reponse = requests.get(URL_BLESSURES, timeout=30)
    reponse.raise_for_status()
    lignes = []
    for equipe in reponse.json().get("injuries", []):
        for b in equipe.get("injuries", []):
            lignes.append({
                "equipe": equipe["displayName"], "joueur": b["athlete"]["displayName"],
                "statut": b.get("status", ""), "date": b.get("date"),
                "gtd": (b.get("details") or {}).get("fantasyStatus")})
    brut = pd.DataFrame(lignes, columns=["equipe", "joueur", "statut", "date", "gtd"])
    brut["date"] = pd.to_datetime(brut["date"], utc=True, errors="coerce")
    return brut


def calculer(brut, joueurs):
    """Pour chaque équipe : points Elo perdus et liste des absents notables."""
    maintenant = pd.Timestamp.now(tz="UTC")
    infos = {}
    for l in brut.itertuples():
        production = joueurs.get(l.joueur)
        if production is None:
            continue  # joueur peu utilisé : impact négligeable
        statut = str(l.statut).lower()
        poids = POIDS.get(statut, 0.4)
        if str(l.gtd).upper() == "GTD":
            poids = min(poids, 0.5)
        if pd.notna(l.date) and (maintenant - l.date).days > ANCIENNETE_JOURS:
            poids *= 0.3
        impact = min(ELO_MAX_JOUEUR, ELO_REFERENCE * (production / ECHELLE) ** 2)
        equipe = infos.setdefault(
            l.equipe, {"penalite": 0.0, "absents": [], "star_incertaine": False})
        equipe["penalite"] += poids * impact
        if impact >= SEUIL_STAR and statut != "out":
            equipe["star_incertaine"] = True
        if poids * impact >= 5:
            equipe["absents"].append(
                {"nom": l.joueur, "statut": l.statut, "impact": round(poids * impact)})
    for equipe in infos.values():
        equipe["penalite"] = min(ELO_MAX_EQUIPE, equipe["penalite"])
        equipe["absents"] = sorted(equipe["absents"], key=lambda a: -a["impact"])[:4]
    return infos


def preparer():
    """Renvoie (infos par équipe, tableau brut) ou (None, None) si ESPN ne répond pas."""
    try:
        brut = lire_blessures()
        return calculer(brut, lire_joueurs()), brut
    except Exception as erreur:
        print("Blessures indisponibles :", type(erreur).__name__)
        return None, None


def ajuster(proba, infos, domicile, exterieur):
    """Corrige la probabilité de l'équipe à domicile selon les absents de chaque camp."""
    if infos is None or not 0 < proba < 1:
        return proba
    ecart = (infos.get(domicile, {}).get("penalite", 0)
             - infos.get(exterieur, {}).get("penalite", 0))
    logit = math.log(proba / (1 - proba)) - ecart * math.log(10) / 400
    return 1 / (1 + math.exp(-logit))
