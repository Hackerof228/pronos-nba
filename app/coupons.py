"""Propose des coupons combinés prudents : 2 à 4 sélections au maximum."""
from itertools import combinations

PROBA_MIN = 0.62        # probabilité minimale par sélection (la plus basse entre modèle et Pinnacle)
ECART_MAX = 0.08        # écart maximal entre le modèle et Pinnacle
COTE_MIN = 1.25         # en dessous, le gain ne vaut pas le risque
SEUILS = {2: 0.45, 3: 0.35, 4: 0.28}   # chance minimale de passer selon la taille du coupon
ETIQUETTES = {2: "Prudent", 3: "Équilibré", 4: "Ambitieux"}
CHAMPS = ("equipe", "adversaire", "cote", "proba", "issue", "cle")


def selections(matchs):
    """Sélections éligibles : modèle et Pinnacle d'accord, cote exploitable, pas de star incertaine."""
    retenues = []
    for i, m in enumerate(matchs):
        if m["pinnacle"] is None or m.get("incertain"):
            continue
        if abs(m["modele"] - m["pinnacle"]) > ECART_MAX:
            continue
        for equipe, p_modele, p_marche, cote in [
            (m["domicile"], m["modele"], m["pinnacle"], m["cote_dom"]),
            (m["exterieur"], 1 - m["modele"], 1 - m["pinnacle"], m["cote_ext"]),
        ]:
            proba = min(p_modele, p_marche)
            if cote and cote >= COTE_MIN and proba >= PROBA_MIN:
                retenues.append({"match": i, "equipe": equipe, "proba": proba, "cote": cote,
                                 "adversaire": m["exterieur"] if equipe == m["domicile"] else m["domicile"]})
    return retenues


def combiner(retenues, seuils=SEUILS):
    """Pour chaque taille (2 à 4), le coupon au meilleur retour moyen qui passe le seuil de chance."""
    coupons = []
    for taille in (2, 3, 4):
        meilleur = None
        for groupe in combinations(retenues, taille):
            if len({s["match"] for s in groupe}) < taille:
                continue  # un seul pari par match
            proba, cote = 1.0, 1.0
            for s in groupe:
                proba *= s["proba"]
                cote *= s["cote"]
            if proba < seuils[taille]:
                continue
            if meilleur is None or proba * cote > meilleur["retour"]:
                meilleur = {"taille": taille, "etiquette": ETIQUETTES[taille],
                            "selections": [{k: s[k] for k in CHAMPS if k in s} for s in groupe],
                            "cote": round(cote, 2), "proba": round(proba, 3),
                            "retour": round(proba * cote, 3)}
        if meilleur:
            coupons.append(meilleur)
    return coupons


def proposer(matchs):
    return combiner(selections(matchs))
