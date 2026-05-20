"""
reward.py — Modulare Belohnungsfunktion für BlueROV2 AUV
=========================================================
Jede Reward-Komponente ist eine eigene Klasse die berechnen() implementiert.
Die BelohnungsFunktion kombiniert alle Komponenten additiv.
Neue Komponenten hinzufügen: einfach eine neue Klasse anlegen und der Liste übergeben.

Aktive Komponenten:
    ZielBelohnung    +100.0  dist_xy < goal_tolerance
    SchrittStrafe     -0.1   Time-Penalty (motiviert kurze Episoden)
    KollisionsStrafe -50.0   Sonar-Mindestabstand < collision_dist
    DistanzReward    +dXY*2  Dense-Signal: Annäherung an Ziel belohnen
    TimeoutStrafe    -10.0   max_steps überschritten ohne Erfolg
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


# ── Kontext-Datenklasse ────────────────────────────────────────────────────────

@dataclass
class RewardKontext:
    """
    Alle Informationen für einen einzelnen Simulationsschritt.
    Wird von AUVEnv.step() erzeugt und an BelohnungsFunktion.berechnen() übergeben.
    """
    dist_xy:       float            # Horizontale Euklidische Distanz zum Ziel (m)
    prev_dist_xy:  Optional[float]  # Distanz im Vorschritt — None im ersten Schritt
    ziel_erreicht: bool             # True wenn dist_xy < goal_tolerance
    kollision:     bool             # True wenn Sonar < collision_dist
    timeout:       bool             # True wenn max_steps überschritten
    schritt_nr:    int              # Schrittnummer innerhalb der Episode (ab 1)


@dataclass
class RewardDetails:
    """Aufschlüsselung des Gesamt-Rewards nach Komponenten — für Logging/Debugging."""
    gesamt:      float
    komponenten: dict = field(default_factory=dict)   # {KomponentenName: Wert}

    def __str__(self) -> str:
        teile = [f"{n}={v:+.3f}" for n, v in self.komponenten.items()]
        return f"Gesamt={self.gesamt:+.3f}  [{', '.join(teile)}]"


# ── Abstrakte Basisklasse ─────────────────────────────────────────────────────

class RewardKomponente(ABC):
    """Basisklasse für eine einzelne Reward-Komponente."""

    @abstractmethod
    def berechnen(self, kontext: RewardKontext) -> float:
        """Gibt den Reward-Anteil dieser Komponente für einen Schritt zurück."""
        ...

    @property
    def name(self) -> str:
        return type(self).__name__


# ── Konkrete Komponenten ──────────────────────────────────────────────────────

class ZielBelohnung(RewardKomponente):
    """Hohe positive Belohnung wenn das Ziel erreicht wird."""

    def __init__(self, betrag: float = 100.0):
        self.betrag = betrag   # deutlich größer als Summe aller negativen Beiträge

    def berechnen(self, k: RewardKontext) -> float:
        return self.betrag if k.ziel_erreicht else 0.0


class SchrittStrafe(RewardKomponente):
    """Kleine negative Belohnung pro Zeitschritt (Time Penalty)."""

    def __init__(self, betrag: float = -0.1):
        self.betrag = betrag   # negativ und klein (z.B. -0.1)

    def berechnen(self, k: RewardKontext) -> float:
        return self.betrag     # immer aktiv — jeder Zeitschritt kostet etwas


class KollisionsStrafe(RewardKomponente):
    """Strafe wenn das AUV einem Hindernis zu nahe kommt (Sonar-Schwellwert)."""

    def __init__(self, betrag: float = -50.0):
        self.betrag = betrag   # stark negativ — Kollisionen sind kritisch

    def berechnen(self, k: RewardKontext) -> float:
        return self.betrag if k.kollision else 0.0


class DistanzReward(RewardKomponente):
    """
    Dichtes Reward-Signal: belohnt Annäherung, bestraft Entfernung.
    Formel: skalierung × (prev_dist_xy − dist_xy)
    Beispiel: 1 m Annäherung bei skalierung=2.0 → +2.0 Reward.
    """

    def __init__(self, skalierung: float = 2.0):
        self.skalierung = skalierung

    def berechnen(self, k: RewardKontext) -> float:
        if k.prev_dist_xy is None:
            return 0.0   # im ersten Schritt gibt es keine Referenzdistanz
        return self.skalierung * (k.prev_dist_xy - k.dist_xy)


class TimeoutStrafe(RewardKomponente):
    """Strafe wenn max_steps überschritten wird ohne Zielerreichung."""

    def __init__(self, betrag: float = -10.0):
        self.betrag = betrag

    def berechnen(self, k: RewardKontext) -> float:
        return self.betrag if k.timeout else 0.0


# Alias für Rückwärtskompatibilität
DistanzShaping = DistanzReward


# ── Kombinierte Belohnungsfunktion ────────────────────────────────────────────

class BelohnungsFunktion:
    """
    Kombiniert mehrere RewardKomponenten additiv.

    Verwendung:
        bf = BelohnungsFunktion([
            ZielBelohnung(100.0), SchrittStrafe(-0.1),
            KollisionsStrafe(-50.0), DistanzReward(2.0), TimeoutStrafe(-10.0),
        ])
        belohnung, details = bf.berechnen(kontext)
    """

    def __init__(self, komponenten: list[RewardKomponente]):
        if not komponenten:
            raise ValueError("Mindestens eine RewardKomponente erforderlich.")
        self.komponenten = komponenten

    def berechnen(self, kontext: RewardKontext) -> tuple[float, RewardDetails]:
        """Berechnet den Gesamt-Reward und gibt eine Komponentenaufschlüsselung zurück."""
        gesamt  = 0.0
        einzeln = {}
        for k in self.komponenten:
            v = k.berechnen(kontext)
            gesamt += v
            einzeln[k.name] = v
        return gesamt, RewardDetails(gesamt=gesamt, komponenten=einzeln)

    def __repr__(self) -> str:
        return f"BelohnungsFunktion([{', '.join(k.name for k in self.komponenten)}])"
