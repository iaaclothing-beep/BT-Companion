#!/usr/bin/env python3
# ============================================================
# bt-companion-pi — Version Windows
# Compatible Windows 10/11 — Python 3.10+
#
# Installation :
#   python -m venv companion-venv
#   companion-venv\Scripts\activate
#   pip install vosk spacy sounddevice owlready2 piper-tts playsound python-dateutil
#   python -m spacy download fr_core_news_sm
#
# Utilisation :
#   python 05_pipeline_windows_mac.py --text          (saisie clavier, sans micro)
#   python 05_pipeline_windows_mac.py --text --voice  (idem + synthèse vocale Piper)
#   python 05_pipeline_windows_mac.py                 (micro Vosk, sans voix par défaut)
#   python 05_pipeline_windows_mac.py --voice         (micro + réponse vocale)
#   python 05_pipeline_windows_mac.py --debug         (trace complète)
#
# Cognition :
#   - Ontologie OWL : entrée de contexte (intent + mots-clés) pour enrichir la compréhension.
#   - Arbre de comportement : bt/behavior-tree.json si présent, sinon JSON embarqué dans bt/README.md
#     Mots-clés : liste plate « keywords », ou groupes « keyword_segments » / « keywordSegments »
#     (chaque sous-liste = segment ; similarité 0–1 par segment, agrégée par la clé optionnelle
#     « keyword_segment_aggregate » : « mean » (défaut) ou « min » pour exiger chaque segment).
#     Sélecteur de contexte : sur un nœud « selector » / « condition », mettre « context_selector »
#     (ou « contextSelector ») à true, et sur chaque enfant « context_examples » / « contextExamples »
#     (phrases de référence complètes). Le pipeline score d’abord la phrase entière (spaCy + repli
#     Jaccard sur tokens), puis ajoute le score sous-arbre (segments / mots-clés) pour affiner.
#     Par défaut ce classement NLP sur le BT est désactivé (COMPANION_BT_NLP_CONTEXT=0) : la phrase
#     est comprise via OWL + lemmes, sans similarité de phrase sur les branches. Activer : =1.
#     Continuité : après une feuille, le tour suivant tente d’abord le parent direct (souvent un
#     sélecteur) puis retombe sur root si aucune feuille ne matche — linéarité conversationnelle.
#     Action « calendar_win » ou « calendar_win:30 » (minutes) : Windows — fichier .ics temporaire
#     ouvert avec la phrase utilisateur (résumé + description). Désactiver : COMPANION_WIN_CALENDAR=0.
#     Action « shell:… » : PowerShell (Windows) ou sh -c ; exécution seulement avec --exec-bt-actions
#     ou COMPANION_EXEC_BT_ACTIONS=1 côté serveur web.
# ============================================================

import os
import re
import sys
import json
import queue
import subprocess
import tempfile
import argparse
import logging
import platform
import unicodedata
import uuid
from datetime import datetime as dt, timedelta
from pathlib import Path
from typing import Any

import sounddevice as sd
import spacy
from vosk import Model, KaldiRecognizer
from owlready2 import *

# ── DÉTECTION OS
IS_WINDOWS = platform.system() == "Windows"
IS_MAC     = platform.system() == "Darwin"
IS_LINUX   = platform.system() == "Linux"

# ── CHEMINS (répertoire du script = base du projet)
BASE_DIR    = Path(__file__).resolve().parent
VOSK_MODEL  = BASE_DIR / "models/vosk/vosk-model-small-fr-0.22"
PIPER_VOICE = BASE_DIR / "models/piper-voices/fr_FR-siwis-medium.onnx"
ONTO_PATH   = BASE_DIR / "ontology/companion.owl"
BT_JSON     = BASE_DIR / "bt/behavior-tree.json"
BT_README   = BASE_DIR / "bt/README.md"
SESSION_LOG = BASE_DIR / "logs/session.jsonl"
SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)

CONFIRM_WORDS = frozenset({
    "oui", "ok", "okay", "daccord", "d'accord", "exact", "exactement", "volontiers",
    "yes", "yep", "yeah", "sure", "confirm", "confirme", "bien", "dac", "vazy", "vasy",
})

parser = argparse.ArgumentParser(
    description="Pipeline companion : ASR → NLP → OWL (contexte) → BT (cognition) → TTS (optionnel)."
)
parser.add_argument("--debug", action="store_true")
parser.add_argument("--text", action="store_true", help="Entrée texte au lieu du micro")
parser.add_argument(
    "--voice",
    action="store_true",
    help="Active la synthèse vocale (Piper) en plus du texte. Sans ce flag, réponses affichées seulement.",
)
parser.add_argument(
    "--exec-bt-actions",
    action="store_true",
    help=(
        "Exécute les actions BT dont la chaîne commence par « shell: » (PowerShell sous Windows, "
        "/bin/sh -c ailleurs). Sans ce flag, ces actions sont seulement journalisées."
    ),
)
args = parser.parse_args()

logging.basicConfig(
    level=logging.DEBUG if args.debug else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("pipeline")


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def normalize_phrase_words(phrase: str) -> list[str]:
    t = phrase.lower()
    t = strip_accents(t)
    t = re.sub(r"[?!.,;]", " ", t)
    return [w for w in t.split() if w]


# Apostrophes / guillemets typographiques (ASR, clavier, copier-coller)
_APOSTROPHE_LIKE = re.compile(
    "['\u2019\u2018\u201a\u201b\u2032\u2035\u02bc\u0060\u00b4\u02b9]+"
)


def bt_utterance_flat(phrase: str) -> str:
    """Phrase utilisateur normalisée pour tester les expressions multi-mots (apostrophes → espaces)."""
    t = strip_accents(phrase.lower())
    t = _APOSTROPHE_LIKE.sub(" ", t)
    t = re.sub(r"[?!.,;:]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _j_oublie_variants(s: str) -> set[str]:
    """
    Aligner j'oublie / j oublie / joublie (Vosk colle souvent sans espace).
    """
    out = {s}
    if not s:
        return out
    v = re.sub(r"\bj\s+oublie\b", "joublie", s)
    out.add(v)
    v2 = re.sub(r"\bjoublie\b", "j oublie", s)
    out.add(v2)
    return out


def bt_phrase_contains(needle_flat: str, utterance_flat: str) -> bool:
    """True si l'expression needle (déjà flatten) apparaît dans la phrase, avec variantes j'oublie."""
    if not needle_flat or not utterance_flat:
        return False
    if needle_flat in utterance_flat:
        return True
    for n in _j_oublie_variants(needle_flat):
        for u in _j_oublie_variants(utterance_flat):
            if n in u:
                return True
    return False


# Motifs souples : mots insérés entre faut→pas ou pas→que (sans avaler « pas » / « que »)
_AGENDA_TRIGGER_RES = (
    re.compile(
        r"il\s+ne\s+faut\s+(?:\w+\s+){0,2}pas\s+(?:\w+\s+){0,2}que\s+j\s*oublie"
    ),
    re.compile(
        r"il\s+faut\s+(?:\w+\s+){0,2}pas\s+(?:\w+\s+){0,2}que\s+j\s*oublie"
    ),
    re.compile(
        r"faut\s+(?:\w+\s+){0,2}pas\s+(?:\w+\s+){0,2}que\s+j\s*oublie"
    ),
    re.compile(r"je\s+ne\s+dois\s+(?:\w+\s+){0,2}pas\s+oublier"),
)


def bt_agenda_loose_trigger(utterance_flat: str) -> bool:
    """Détecte l'intention agenda même si la phrase n'est pas mot à mot celle du BT."""
    if not utterance_flat:
        return False
    return any(p.search(utterance_flat) for p in _AGENDA_TRIGGER_RES)


def bt_norm_token(s: str) -> str:
    """Un seul mot-clé / token, sans accents ni ponctuation (égalité stricte ou fuzzy long)."""
    t = strip_accents(str(s).lower())
    t = re.sub(r"[''`´]", "", t)
    t = re.sub(r"[^\w]", "", t)
    return t


def kw_match_score(kw: str, words: list[str], utterance_flat: str) -> int:
    """
    Compte les correspondances d'un mot-clé BT.

    - Expression avec espace (ou clé longue) : la sous-chaîne doit apparaître dans la phrase
      entière. Évite que le token « pas » déclenche « je ne sais pas », « pas envie », etc.
    - Mot seul : égalité sur le token normalisé, ou fuzzy seulement si mot-clé et token ≥ 4 car.
    """
    raw = (kw or "").strip()
    if not raw:
        return 0
    kflat = bt_utterance_flat(raw)
    if not kflat:
        return 0
    if " " in kflat or len(kflat) >= 10:
        return 1 if bt_phrase_contains(kflat, utterance_flat) else 0
    kt = bt_norm_token(raw)
    if not kt:
        return 0
    n = 0
    for w in words:
        wt = bt_norm_token(w)
        if not wt:
            continue
        if wt == kt:
            n += 1
            continue
        if len(wt) >= 4 and len(kt) >= 4 and (wt in kt or kt in wt):
            n += 1
    return n


def bt_kw_hit(kw: str, words: list[str], utterance_flat: str) -> bool:
    """True si le mot-clé matche au moins une fois (voir kw_match_score)."""
    return kw_match_score(kw, words, utterance_flat) > 0


def bt_segment_similarity(
    segment: list[str],
    words: list[str],
    utterance_flat: str,
) -> float:
    """
    Similarité 0..1 entre un groupe de mots-clés (segment de phrase attendu) et l'énoncé.

    - Si la chaîne obtenue en joignant les morceaux (après flatten BT) apparaît dans
      l'énoncé → 1.0 (le segment est reconnu comme bloc).
    - Sinon : moyenne des présences 0/1 par mot-clé (même logique que kw_match_score).
    """
    cleaned = [str(x).strip() for x in segment if str(x).strip()]
    if not cleaned:
        return 0.0
    joined = bt_utterance_flat(" ".join(cleaned))
    if len(joined) >= 4 and bt_phrase_contains(joined, utterance_flat):
        return 1.0
    hits = [1.0 if bt_kw_hit(kw, words, utterance_flat) else 0.0 for kw in cleaned]
    return sum(hits) / len(hits)


def _normalize_keyword_segments(raw: object) -> list[list[str]]:
    """Accepte list[list] ou list de chaînes JSON ; ignore les entrées invalides."""
    if not raw or not isinstance(raw, list):
        return []
    out: list[list[str]] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append([item.strip()])
        elif isinstance(item, (list, tuple)):
            seg = [str(x).strip() for x in item if str(x).strip()]
            if seg:
                out.append(seg)
    return out


def _aggregate_segment_scores(scores: list[float], mode: str) -> float:
    if not scores:
        return 0.0
    m = (mode or "mean").strip().lower()
    if m == "min":
        return min(scores)
    return sum(scores) / len(scores)


def _node_keyword_segment_config(node: dict) -> tuple[list[list[str]], str]:
    segs = _normalize_keyword_segments(
        node.get("keyword_segments") or node.get("keywordSegments") or []
    )
    mode = str(
        node.get("keyword_segment_aggregate")
        or node.get("keywordSegmentAggregate")
        or "mean"
    )
    return segs, mode


def _normalize_context_examples(raw: object) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    return []


def _is_context_selector(node: dict) -> bool:
    if node.get("context_selector") or node.get("contextSelector"):
        return True
    role = str(node.get("selector_role") or node.get("selectorRole") or "").strip().lower()
    return role == "context"


def _phrase_token_jaccard(phrase_a: str, phrase_b: str) -> float:
    ta = set(bt_utterance_flat(phrase_a).split())
    tb = set(bt_utterance_flat(phrase_b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def bt_context_examples_similarity(
    nlp: Any,
    phrase: str,
    examples: list[str],
    *,
    user_doc: Any = None,
) -> float:
    """
    Similarité 0..1 entre l'énoncé utilisateur et la meilleure phrase de référence (contexte global).

    Utilise doc.similarity (vecteurs spaCy si disponibles). Repli : Jaccard sur tokens normalisés
    (robuste si similarité vectorielle faible ou phrase très courte).
    """
    examples = [e for e in examples if e]
    if not examples or not str(phrase or "").strip():
        return 0.0
    phrase_l = str(phrase).strip().lower()
    lex_best = max(_phrase_token_jaccard(phrase_l, ex) for ex in examples)
    if nlp is None:
        return float(lex_best)

    try:
        ud = user_doc if user_doc is not None else nlp(phrase_l)
        if ud is None or len(ud) == 0:
            return float(lex_best)
        sp_best = 0.0
        for ex in examples:
            ed = nlp(str(ex).strip().lower())
            if len(ed) == 0:
                continue
            s = float(ud.similarity(ed))
            if s > sp_best:
                sp_best = s
        return float(max(sp_best, lex_best * 0.85))
    except Exception as e:
        log.debug("Similarité contexte spaCy indisponible, repli lexical : %s", e)
        return float(lex_best)


def load_behavior_tree(base: Path) -> dict | None:
    """Charge le BT depuis bt/behavior-tree.json, sinon extrait le premier bloc ```json de bt/README.md."""
    if BT_JSON.exists():
        with open(BT_JSON, encoding="utf-8") as f:
            data = json.load(f)
        log.info("BT chargé depuis %s", BT_JSON.name)
        return data
    if BT_README.exists():
        text = BT_README.read_text(encoding="utf-8")
        if "```json" in text:
            try:
                block = text.split("```json", 1)[1].split("```", 1)[0].strip()
                data = json.loads(block)
                log.info("BT chargé depuis %s (bloc JSON)", BT_README.name)
                return data
            except json.JSONDecodeError as e:
                log.error("JSON invalide dans %s : %s", BT_README.name, e)
    log.warning("Aucun BT trouvé (%s ou README.md avec bloc ```json).", BT_JSON.name)
    return None


def is_confirmation_words(words: list[str]) -> bool:
    if not words:
        return False
    cancel = frozenset({"non", "no", "annule", "annuler", "stop", "pas"})
    if any(w in cancel for w in words):
        return False
    return any(w in CONFIRM_WORDS for w in words)


def fuse_nlp_owl_words(nlp_result: dict, owl_result: dict) -> list[str]:
    """Mots du tour + lemmes + mots-clés OWL (contexte) + fragments d'intent pour le score BT."""
    seen = set()
    out: list[str] = []
    for w in normalize_phrase_words(nlp_result.get("original", "")):
        if w not in seen:
            seen.add(w)
            out.append(w)
    for lem in nlp_result.get("lemmas") or []:
        lw = strip_accents(lem.lower())
        if len(lw) > 1 and lw not in seen:
            seen.add(lw)
            out.append(lw)
    for kw in owl_result.get("context_keywords") or []:
        for w in normalize_phrase_words(kw):
            if w not in seen:
                seen.add(w)
                out.append(w)
    intent = owl_result.get("intent") or ""
    if intent and intent != "inconnu":
        for part in intent.replace("-", "_").split("_"):
            p = part.lower()
            if len(p) > 1 and p not in seen:
                seen.add(p)
                out.append(p)
    return out


# ══════════════════════════════════════════════════════════
# LECTURE AUDIO — compatible Windows/Mac/Linux
# ══════════════════════════════════════════════════════════

def play_audio(wav_path: str):
    """Lecture audio multiplateforme."""
    try:
        if IS_WINDOWS:
            import winsound
            winsound.PlaySound(wav_path, winsound.SND_FILENAME)
        elif IS_MAC:
            subprocess.run(["afplay", wav_path], timeout=30)
        else:
            subprocess.run(["aplay", "-q", wav_path], timeout=30)
    except Exception as e:
        log.error(f"Erreur lecture audio : {e}")
        # Fallback — playsound
        try:
            from playsound import playsound
            playsound(wav_path)
        except Exception as e2:
            log.error(f"Fallback playsound échoué : {e2}")


# ══════════════════════════════════════════════════════════
# MODULE 1 : ASR — Vosk
# ══════════════════════════════════════════════════════════

class ASRVosk:
    def __init__(self):
        log.info("Chargement Vosk...")
        if not VOSK_MODEL.exists():
            raise FileNotFoundError(
                f"Modèle Vosk manquant : {VOSK_MODEL}\n"
                f"Télécharger : https://alphacephei.com/vosk/models/vosk-model-small-fr-0.22.zip\n"
                f"Extraire dans : {VOSK_MODEL.parent}"
            )
        self.model = Model(str(VOSK_MODEL))
        self.sample_rate = 16000
        self.q = queue.Queue()
        log.info("✓ Vosk prêt")

    def _callback(self, indata, frames, time, status):
        self.q.put(bytes(indata))

    def listen(self) -> str:
        rec = KaldiRecognizer(self.model, self.sample_rate)
        print("\n🎤 Écoute... (parlez maintenant)")
        transcript = ""
        with sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=8000,
            dtype='int16',
            channels=1,
            callback=self._callback
        ):
            while True:
                try:
                    data = self.q.get(timeout=10)
                except queue.Empty:
                    break
                if rec.AcceptWaveform(data):
                    result = json.loads(rec.Result())
                    transcript = result.get("text", "").strip()
                    if transcript:
                        break
        if not transcript:
            transcript = json.loads(rec.FinalResult()).get("text", "").strip()
        return transcript


# ══════════════════════════════════════════════════════════
# MODULE 2 : NLP — SpaCy
# ══════════════════════════════════════════════════════════

class NLPProcessor:
    def __init__(self):
        log.info("Chargement SpaCy...")
        try:
            self.nlp = spacy.load("fr_core_news_sm")
        except OSError:
            log.error("Modèle SpaCy manquant. Lancer : python -m spacy download fr_core_news_sm")
            sys.exit(1)
        log.info("✓ SpaCy prêt")

    def process(self, text: str) -> dict:
        doc = self.nlp(text.lower())
        lemmas = [t.lemma_ for t in doc if not t.is_stop and not t.is_punct and len(t.text) > 1]
        entities = [{"text": e.text, "label": e.label_} for e in doc.ents]
        return {
            "original": text,
            "lemmas": lemmas,
            "entities": entities,
            "words": [t.lower() for t in text.split()]
        }


# ══════════════════════════════════════════════════════════
# MODULE 3 : OWL + Règles Horn
# ══════════════════════════════════════════════════════════

def _norm_owl_keyword(s: str) -> str:
    """Même idée que le BT : comparer sans accents, minuscules."""
    t = strip_accents(str(s).lower().strip())
    t = re.sub(r"[^\w\s-]", "", t)
    return re.sub(r"\s+", " ", t).strip()


class OWLResolver:
    """
    Résolution d'intent via mots-clés OWL.

    Problèmes corrigés par rapport à l'ancienne version :
    - Les clés dans l'onto sont souvent sans accents (telephoner, medicament) alors que
      l'utilisateur écrit avec accents : sans normalisation, aucune correspondance.
    - La fuzzy-match exigeait len(token) > 3, donc des mots courts du onto (mal, …) ne
      matchaient jamais en approximatif.
    - token in kw avec des mots courts (ex. il ⊂ pilule) créait des faux positifs :
      on n'applique la substring qu'avec une longueur minimale des deux côtés.
    """

    def __init__(self):
        log.info("Chargement OWL...")
        if not ONTO_PATH.exists():
            raise FileNotFoundError("Ontologie manquante. Lancer : python 04_build_ontology.py")
        onto_iri = "http://companion.local/onto#"
        self.onto = get_ontology(onto_iri)
        self.onto.load(fileobj=open(str(ONTO_PATH), "rb"), format="rdfxml")
        # (mot-clé normalisé, nom individu owlready2)
        self._keyword_rows: list[tuple[str, str]] = []
        for ind in self.onto.individuals():
            kw_prop = list(ind.a_pour_mots_cles)
            if not kw_prop or not kw_prop[0]:
                continue
            iid = ind.name
            for kw in kw_prop[0].split(","):
                raw = kw.strip()
                if not raw:
                    continue
                kn = _norm_owl_keyword(raw)
                if kn:
                    self._keyword_rows.append((kn, iid))
        log.info("OWL prêt — %s entrées de mots-clés (normalisés)", len(self._keyword_rows))

    def resolve(self, nlp_result: dict) -> dict:
        original = nlp_result.get("original") or ""
        utterance = _norm_owl_keyword(original)

        tokens: list[str] = []
        seen_t = set()
        for w in nlp_result.get("words") or []:
            n = _norm_owl_keyword(w)
            if n and n not in seen_t:
                seen_t.add(n)
                tokens.append(n)
        for lem in nlp_result.get("lemmas") or []:
            n = _norm_owl_keyword(lem)
            if n and n not in seen_t and n not in ("pron", "-pron-", "fixed", "unk"):
                seen_t.add(n)
                tokens.append(n)

        scores: dict[str, float] = {}
        MIN_SUB = 3  # longueur min pour éviter « il » dans « pilule », etc.

        for kn, iid in self._keyword_rows:
            if not kn:
                continue
            # Expressions multi-mots : chercher dans la phrase entière normalisée
            if " " in kn or len(kn) >= 8:
                if kn in utterance:
                    scores[iid] = scores.get(iid, 0) + 6
                continue

            # Mot simple : égalité forte
            for tn in tokens:
                if tn == kn:
                    scores[iid] = scores.get(iid, 0) + 5
                    break
            else:
                # Approximation : sous-chaîne seulement si les deux morceaux assez longs
                for tn in tokens:
                    if len(tn) >= MIN_SUB and len(kn) >= MIN_SUB and (tn in kn or kn in tn):
                        scores[iid] = scores.get(iid, 0) + 2
                        break

        if not scores:
            best, conf = "inconnu", 0.0
        else:
            best = max(scores, key=scores.get)
            total = sum(scores.values())
            conf = (scores[best] / total) if total else 0.0
        intent_obj = self.onto.search_one(iri=f"*#{best}")
        template = ""
        context_keywords: list[str] = []
        if intent_obj:
            r = intent_obj.a_pour_reponse
            if isinstance(r, list):
                template = r[0] if r else ""
            elif isinstance(r, str):
                template = r
            else:
                template = ""
            kw_prop = list(intent_obj.a_pour_mots_cles)
            if kw_prop and kw_prop[0]:
                for piece in kw_prop[0].split(","):
                    piece = piece.strip()
                    if piece:
                        context_keywords.append(piece)
        return {
            "intent": best,
            "confidence": round(conf, 3),
            "response_template": template,
            "context_keywords": context_keywords,
        }


# ══════════════════════════════════════════════════════════
# MODULE 4 : Behavior Tree (aligné sur bt-trainer : racine → sélecteurs → feuille)
# ══════════════════════════════════════════════════════════


def _score_node_keywords(node: dict, words: list[str], utterance_flat: str) -> int:
    segs, seg_mode = _node_keyword_segment_config(node)
    if segs:
        sims = [
            bt_segment_similarity(seg, words, utterance_flat) for seg in segs
        ]
        agg = _aggregate_segment_scores(sims, seg_mode)
        s = int(round(100 * agg))
    else:
        s = sum(
            kw_match_score(kw, words, utterance_flat)
            for kw in (node.get("keywords") or [])
        )
    # Feuille Agenda : repli regex si aucune expression du JSON ne colle (Vosk, emphases, mots insérés)
    if s == 0 and (node.get("name") == "Agenda" or node.get("id") == "node_1775786405497"):
        if bt_agenda_loose_trigger(utterance_flat):
            s = 1
    return s


# Poids du score « phrase complète » (0..1 → entier) devant le score segments / mots-clés sous-jacent.
_BT_CONTEXT_BRANCH_WEIGHT = 500

# Similarité spaCy / Jaccard sur « context_examples » pour *choisir une branche* BT (désactivé par défaut).
_USE_NLP_CONTEXT_FOR_BT_RANKING = os.environ.get("COMPANION_BT_NLP_CONTEXT", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def _reentry_node_after_leaf(last_leaf: str | None, nodes: dict) -> str | None:
    """Nœud où reprendre le BT : parent de la dernière feuille (souvent un sélecteur), sinon None → root."""
    if not last_leaf:
        return None
    leaf = nodes.get(last_leaf)
    if not leaf:
        return None
    p = leaf.get("parent")
    if not p or p == "root":
        return None
    if p not in nodes:
        return None
    return p


def _merge_path_with_root_prefix(start_id: str, local_path: list[str], nodes: dict) -> list[str]:
    """Préfixe root…start si la traversée a commencé sous start_id (local_path sans ancêtres)."""
    if start_id == "root" or not local_path:
        return local_path
    anc: list[str] = []
    cur = start_id
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        anc.insert(0, cur)
        cur = (nodes.get(cur) or {}).get("parent")
    if local_path and local_path[0] == anc[-1]:
        return anc[:-1] + local_path
    return anc + local_path


def _bt_session_after_leaf(leaf_id: str | None, nodes: dict) -> dict:
    return {
        "reentry_id": _reentry_node_after_leaf(leaf_id, nodes),
        "last_leaf": leaf_id,
    }


def _score_subtree(
    node_id: str,
    nodes: dict,
    words: list[str],
    utterance_flat: str,
    nlp: Any = None,
    phrase: str = "",
    user_doc: Any = None,
) -> int:
    node = nodes.get(node_id) or {}
    s = _score_node_keywords(node, words, utterance_flat)
    for c in node.get("children") or []:
        s += _score_subtree(c, nodes, words, utterance_flat, nlp, phrase, user_doc)
    return s


def _score_context_child(
    cid: str,
    nodes: dict,
    words: list[str],
    utterance_flat: str,
    nlp: Any,
    phrase: str,
    user_doc: Any,
    branch_weight: int,
) -> int:
    """
    Branche sous un sélecteur de contexte : similarité sur phrases complètes de référence
    (enfant « context_examples ») + score habituel du sous-arbre (segments / keywords).
    """
    child = nodes.get(cid) or {}
    examples = _normalize_context_examples(
        child.get("context_examples") or child.get("contextExamples")
    )
    ctx_f = 0.0
    if _USE_NLP_CONTEXT_FOR_BT_RANKING and examples and str(phrase or "").strip():
        if nlp is not None:
            ctx_f = bt_context_examples_similarity(nlp, phrase, examples, user_doc=user_doc)
        else:
            ctx_f = max(_phrase_token_jaccard(phrase, ex) for ex in examples)
    ctx_int = int(round(branch_weight * ctx_f))
    sub = _score_subtree(cid, nodes, words, utterance_flat, nlp, phrase, user_doc)
    return ctx_int + sub


def _score_root_child(
    cid: str,
    nodes: dict,
    words: list[str],
    utterance_flat: str,
    nlp: Any = None,
    phrase: str = "",
    user_doc: Any = None,
) -> int:
    """
    Sélection entre les branches du nœud « root ».

    La branche « accueil » (Thérapie) ne doit pas hériter du score de tout l'arbre
    (émotions, crise, etc.) tant que l'utilisateur n'a pas exprimé une intention
    explicite de thérapie / séance — sinon n'importe quelle phrase avec « pas » ou
    un mot émotion faisait entrer dans Thérapie.

    Tant que les mots-clés du nœud accueil sont vides, le score de cette branche est 0.
    """
    if cid != "accueil":
        return _score_subtree(cid, nodes, words, utterance_flat, nlp, phrase, user_doc)
    acc = nodes.get("accueil") or {}
    gate = _score_node_keywords(acc, words, utterance_flat)
    if gate <= 0:
        return 0
    s = gate
    for c in acc.get("children") or []:
        s += _score_subtree(c, nodes, words, utterance_flat, nlp, phrase, user_doc)
    return s


def _keyword_action_hit(ka: dict, words: list[str], utterance_flat: str) -> bool:
    """keyword_segments / keywordSegments si présents, sinon liste keywords (OU)."""
    segs = _normalize_keyword_segments(
        ka.get("keyword_segments") or ka.get("keywordSegments") or []
    )
    if segs:
        mode = str(
            ka.get("keyword_segment_aggregate")
            or ka.get("keywordSegmentAggregate")
            or "mean"
        )
        sims = [bt_segment_similarity(seg, words, utterance_flat) for seg in segs]
        agg = _aggregate_segment_scores(sims, mode)
        return int(round(100 * agg)) > 0
    kws = ka.get("keywords") or []
    return any(kw_match_score(kw, words, utterance_flat) > 0 for kw in kws)


def _collect_leaf_actions(node: dict, words: list[str], utterance_flat: str) -> list[str]:
    acts: list[str] = list(node.get("actions") or [])
    for ka in node.get("keywordActions") or []:
        pipe = ka.get("pipeline") or []
        if _keyword_action_hit(ka, words, utterance_flat):
            acts.extend(pipe)
    return acts


_SHELL_PREFIX = "shell:"
_SHELL_ACTION_TIMEOUT_SEC = 120.0
_CALENDAR_WIN_PREFIX = "calendar_win:"


def _ics_text_escape(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\\", "\\\\").replace("\r\n", "\n").replace("\r", "\n")
    return s.replace("\n", "\\n").replace(";", "\\;").replace(",", "\\,")


def _windows_open_calendar_ics(
    phrase: str,
    *,
    minutes_until_start: int = 15,
    duration_minutes: int = 45,
) -> None:
    """
    Écrit un fichier .ics temporaire et l’ouvre avec l’application par défaut
    (Calendrier Windows / Outlook selon l’association). L’utilisateur peut
    confirmer l’ajout si l’UI le demande.
    """
    phrase = (phrase or "").strip()
    if not phrase:
        return
    start = dt.now() + timedelta(minutes=max(1, min(24 * 60, int(minutes_until_start))))
    end = start + timedelta(minutes=max(5, min(24 * 60, int(duration_minutes))))
    summary = _ics_text_escape(phrase.replace("\n", " ")[:200])
    desc = _ics_text_escape(phrase[:8000])
    stamp = dt.utcnow().strftime("%Y%m%dT%H%M%SZ")
    dts = start.strftime("%Y%m%dT%H%M%S")
    dte = end.strftime("%Y%m%dT%H%M%S")
    uid = f"{uuid.uuid4()}@companion-local"
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Companion//FR//CALENDAR_WIN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{stamp}",
        f"DTSTART:{dts}",
        f"DTEND:{dte}",
        f"SUMMARY:{summary}",
        f"DESCRIPTION:{desc}",
        "BEGIN:VALARM",
        "TRIGGER:-PT5M",
        "ACTION:DISPLAY",
        "DESCRIPTION:Rappel Companion",
        "END:VALARM",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    content = "\r\n".join(lines) + "\r\n"
    path = Path(tempfile.gettempdir()) / f"companion_reminder_{uuid.uuid4().hex[:12]}.ics"
    path.write_bytes(content.encode("utf-8-sig"))
    log.info("Calendrier Windows : proposition d’événement (.ics) — %s", path)
    os.startfile(str(path))  # type: ignore[attr-defined]


def execute_calendar_win_actions(actions: list[str] | None, phrase: str | None) -> None:
    """
    Actions « calendar_win » ou « calendar_win:30 » (minutes avant le début, défaut 15).
    Windows uniquement : ouvre un .ics avec la phrase utilisateur comme titre / description.
    Désactiver : variable d’environnement COMPANION_WIN_CALENDAR=0 (false / no / off).
    """
    raw = os.environ.get("COMPANION_WIN_CALENDAR", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return
    if not IS_WINDOWS:
        if actions and any(
            isinstance(a, str) and a.strip().lower().startswith(_CALENDAR_WIN_PREFIX)
            for a in actions
        ):
            log.warning("Action calendar_win ignorée (réservée à Windows).")
        return
    if not actions or not phrase or not str(phrase).strip():
        return
    done = False
    last_minutes = 15
    for raw_a in actions:
        if not isinstance(raw_a, str):
            continue
        s = raw_a.strip()
        if len(s) < len(_CALENDAR_WIN_PREFIX) or not s.lower().startswith(_CALENDAR_WIN_PREFIX):
            continue
        spec = s[len(_CALENDAR_WIN_PREFIX) :].strip()
        last_minutes = max(1, min(24 * 60, int(spec))) if spec.isdigit() else 15
        try:
            _windows_open_calendar_ics(phrase, minutes_until_start=last_minutes)
        except OSError as e:
            log.error("calendar_win : impossible d’ouvrir le .ics (%s)", e)
        done = True
        break
    if done:
        log.info("Action calendar_win exécutée (début dans %s min).", last_minutes)


def _run_shell_action(command: str, timeout_sec: float = _SHELL_ACTION_TIMEOUT_SEC) -> tuple[int, str, str]:
    """
    Exécute une ligne shell issue du BT (chaîne après le préfixe shell:).
    Windows : PowerShell non interactif. macOS / Linux : /bin/sh -c.
    """
    if IS_WINDOWS:
        argv = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            command,
        ]
        kw: dict = {"capture_output": True, "text": True, "timeout": timeout_sec}
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(argv, **kw)
    else:
        proc = subprocess.run(
            ["/bin/sh", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    return proc.returncode, out, err


def execute_bt_actions(actions: list[str] | None, *, enabled: bool) -> None:
    """
    Parcourt les actions symboliques du BT. Seules les chaînes « shell:… » peuvent
    lancer une commande (opt-in via --exec-bt-actions). Le reste est ignoré ici
    (déjà logué ailleurs comme action symbolique).
    """
    if not actions:
        return
    for raw in actions:
        if not isinstance(raw, str):
            continue
        s = raw.strip()
        if s.lower().startswith(_CALENDAR_WIN_PREFIX):
            continue
        if len(s) <= len(_SHELL_PREFIX) or not s.lower().startswith(_SHELL_PREFIX):
            continue
        command = s[len(_SHELL_PREFIX) :].strip()
        if not command:
            log.warning("Action shell: vide — ignorée.")
            continue
        if not enabled:
            log.warning(
                "Action shell ignorée (ajoutez --exec-bt-actions pour l'exécuter) : %s",
                command[:120] + ("…" if len(command) > 120 else ""),
            )
            continue
        log.info("Exécution action BT shell: %s", command[:200] + ("…" if len(command) > 200 else ""))
        try:
            code, out, err = _run_shell_action(command)
        except subprocess.TimeoutExpired:
            log.error(
                "Action shell: timeout après %.0fs — %s",
                _SHELL_ACTION_TIMEOUT_SEC,
                command[:80],
            )
            continue
        except OSError as e:
            log.error("Action shell: échec lancement (%s) — %s", e, command[:80])
            continue
        if code != 0:
            log.error("Action shell: code %s — stderr: %s", code, err or "(vide)")
        else:
            log.info("Action shell: terminée (code 0).")
        if out:
            log.debug("Action shell stdout: %s", out[:500] + ("…" if len(out) > 500 else ""))
        if err and code == 0:
            log.debug("Action shell stderr: %s", err[:500] + ("…" if len(err) > 500 else ""))


def _context_branch_weight(selector_node: dict) -> int:
    raw = selector_node.get("context_branch_weight") or selector_node.get("contextBranchWeight")
    if raw is None:
        return _BT_CONTEXT_BRANCH_WEIGHT
    try:
        w = int(raw)
        return max(0, min(5000, w))
    except (TypeError, ValueError):
        return _BT_CONTEXT_BRANCH_WEIGHT


def _traverse_bt(
    node_id: str,
    nodes: dict,
    words: list[str],
    utterance_flat: str,
    nlp: Any = None,
    phrase: str = "",
    user_doc: Any = None,
    trace: list | None = None,
) -> tuple[str | None, list[str]]:
    """Retourne (id feuille atteinte, chemin de nœuds). Si trace est une liste, y ajoute des événements."""
    node = nodes.get(node_id)
    if not node:
        if trace is not None:
            trace.append({"event": "missing_node", "node_id": node_id})
        return None, []
    ntype = (node.get("type") or "leaf").lower()
    if trace is not None:
        trace.append(
            {
                "event": "enter",
                "node_id": node_id,
                "node_name": node.get("name"),
                "type": ntype,
            }
        )

    if ntype == "leaf":
        ks = _score_node_keywords(node, words, utterance_flat)
        if ks <= 0:
            if trace is not None:
                trace.append(
                    {
                        "event": "leaf_skip",
                        "node_id": node_id,
                        "node_name": node.get("name"),
                        "keyword_score": ks,
                    }
                )
            return None, []
        if trace is not None:
            trace.append(
                {
                    "event": "leaf_hit",
                    "node_id": node_id,
                    "node_name": node.get("name"),
                    "keyword_score": ks,
                }
            )
        return node_id, [node_id]

    if ntype in ("selector", "condition"):
        children = node.get("children") or []
        ctx_sel = _is_context_selector(node)
        w_ctx = _context_branch_weight(node) if ctx_sel else 0
        best_c, best_sc = None, 0
        score_rows: list[dict] = []
        for cid in children:
            ch = nodes.get(cid) or {}
            if node_id == "root":
                sc = _score_root_child(
                    cid, nodes, words, utterance_flat, nlp, phrase, user_doc
                )
            elif ctx_sel:
                sc = _score_context_child(
                    cid, nodes, words, utterance_flat, nlp, phrase, user_doc, w_ctx
                )
            else:
                sc = _score_subtree(cid, nodes, words, utterance_flat, nlp, phrase, user_doc)
            score_rows.append(
                {
                    "child_id": cid,
                    "child_name": ch.get("name"),
                    "score": sc,
                }
            )
            if sc > best_sc:
                best_sc = sc
                best_c = cid
        if trace is not None:
            trace.append(
                {
                    "event": "selector",
                    "node_id": node_id,
                    "node_name": node.get("name"),
                    "context_selector": ctx_sel,
                    "context_branch_weight": w_ctx if ctx_sel else None,
                    "child_scores": score_rows,
                    "chosen_child": best_c,
                    "chosen_score": best_sc,
                }
            )
        if best_c and best_sc > 0:
            lid, pth = _traverse_bt(
                best_c,
                nodes,
                words,
                utterance_flat,
                nlp,
                phrase,
                user_doc,
                trace,
            )
            if lid:
                return lid, [node_id] + pth
        if trace is not None:
            trace.append(
                {
                    "event": "selector_dead_end",
                    "node_id": node_id,
                    "reason": "aucun enfant avec score > 0 ou traversée vide",
                }
            )
        return None, []

    if ntype == "sequence":
        acc: list[str] = [node_id]
        last_id: str | None = None
        for cid in node.get("children") or []:
            lid, pth = _traverse_bt(
                cid, nodes, words, utterance_flat, nlp, phrase, user_doc, trace
            )
            if not lid:
                if trace is not None:
                    trace.append(
                        {
                            "event": "sequence_break",
                            "node_id": node_id,
                            "failed_at_child": cid,
                        }
                    )
                return None, []
            last_id = lid
            acc.extend(pth)
        return last_id, acc

    if trace is not None:
        trace.append({"event": "unknown_type", "node_id": node_id, "type": ntype})
    return None, []


class BehaviorTree:
    def __init__(self, base_dir: Path):
        self.data = load_behavior_tree(base_dir)
        self.nodes: dict = (self.data or {}).get("nodes") or {}
        if self.nodes:
            log.info("✓ BT cognition — %s nœuds", len(self.nodes))
        else:
            log.warning("Pas de BT — repli sur l'ontologie pour les réponses.")

    def process_turn(
        self,
        phrase: str,
        words: list[str],
        pending: dict | None,
        nlp: Any = None,
        trace: list | None = None,
        bt_session: dict | None = None,
    ) -> dict:
        """
        pending: {"from_id": str, "target_id": str} si attente de confirmation utilisateur.
        nlp: modèle spaCy (Language) pour les sélecteurs « context_selector » + context_examples.
        trace: si list, y sont ajoutés des événements BT (entrée nœud, scores sélecteur, feuille).
        bt_session: {"reentry_id": str|None, "last_leaf": str|None} — continuité depuis la feuille précédente.
        Retour: response, pending_confirm, path (ids), actions (symboliques), bt_session (dict).
        """
        nodes = self.nodes
        sess_in = dict(bt_session) if isinstance(bt_session, dict) else {}
        empty_sess = {"response": None, "pending_confirm": None, "path": [], "actions": [], "bt_session": sess_in}

        if not nodes:
            return empty_sess

        utterance_flat = bt_utterance_flat(phrase)

        if pending and is_confirmation_words(normalize_phrase_words(phrase)):
            tid = pending.get("target_id")
            fid = pending.get("from_id")
            tnode = nodes.get(tid) if tid else None
            if tnode:
                if trace is not None:
                    trace.append(
                        {
                            "event": "confirm_shortcut",
                            "from_id": fid,
                            "target_id": tid,
                            "target_name": tnode.get("name"),
                        }
                    )
                acts = _collect_leaf_actions(tnode, words, utterance_flat)
                next_p = None
                cn = tnode.get("confirmNext")
                if cn and cn in nodes:
                    next_p = {"from_id": tid, "target_id": cn}
                pth = [x for x in (fid, tid) if x]
                return {
                    "response": tnode.get("response"),
                    "pending_confirm": next_p,
                    "path": pth,
                    "actions": acts,
                    "bt_session": _bt_session_after_leaf(tid, nodes),
                }

        if "root" not in nodes:
            return empty_sess

        user_doc = None
        if nlp is not None and str(phrase or "").strip():
            try:
                user_doc = nlp(str(phrase).strip().lower())
            except Exception as e:
                log.debug("Tokenisation phrase pour contexte BT : %s", e)

        reentry = sess_in.get("reentry_id")
        if not isinstance(reentry, str) or reentry not in nodes or reentry == "root":
            reentry = None

        attempts: list[str] = []
        if reentry:
            attempts.append(reentry)
        attempts.append("root")

        leaf_id: str | None = None
        path: list[str] = []
        start_used = "root"
        for start in attempts:
            lid, pth = _traverse_bt(
                start,
                nodes,
                words,
                utterance_flat,
                nlp,
                str(phrase or ""),
                user_doc,
                trace,
            )
            if lid:
                leaf_id, path = lid, pth
                start_used = start
                if trace is not None:
                    trace.append(
                        {
                            "event": "bt_traversal_anchor",
                            "start_node": start,
                            "reentry_tried": bool(reentry),
                        }
                    )
                break

        if leaf_id:
            path = _merge_path_with_root_prefix(start_used, path, nodes)

        if not leaf_id:
            if trace is not None:
                trace.append({"event": "no_leaf", "detail": "parcours BT sans feuille valide"})
            return {
                "response": None,
                "pending_confirm": None,
                "path": [],
                "actions": [],
                "bt_session": {"reentry_id": None, "last_leaf": None},
            }

        leaf = nodes[leaf_id]
        acts = _collect_leaf_actions(leaf, words, utterance_flat)
        next_p = None
        cn = leaf.get("confirmNext")
        if cn and cn in nodes:
            next_p = {"from_id": leaf_id, "target_id": cn}

        return {
            "response": leaf.get("response"),
            "pending_confirm": next_p,
            "path": path,
            "actions": acts,
            "bt_session": _bt_session_after_leaf(leaf_id, nodes),
        }


def simulate_trainer_turn(
    phrase: str,
    bt_data: dict,
    *,
    nlp_processor: "NLPProcessor",
    owl_resolver: "OWLResolver",
    pending: dict | None = None,
    trace: list | None = None,
    bt_session: dict | None = None,
) -> dict:
    """
    Même chemin cognitif que le pipeline (NLP → OWL → fusion mots → BT) pour outils externes
    (ex. BT trainer via companion_trainer_api.py). Ne lance pas l’ASR ni le TTS.
    bt_session : état de continuité (reentry_id / last_leaf), renvoyé mis à jour dans la réponse.
    """
    nodes = (bt_data or {}).get("nodes") or {}
    if not nodes:
        return {
            "response": None,
            "pending_confirm": None,
            "path": [],
            "actions": [],
            "matched": False,
            "trace": trace or [],
            "error": "bt_data sans nodes",
            "bt_session": dict(bt_session) if isinstance(bt_session, dict) else {},
        }

    nlp_result = nlp_processor.process(phrase)
    owl_result = owl_resolver.resolve(nlp_result)
    words = fuse_nlp_owl_words(nlp_result, owl_result)
    utterance_flat = bt_utterance_flat(phrase)

    if trace is not None:
        trace.append(
            {
                "step": "nlp",
                "lemmas": nlp_result.get("lemmas") or [],
                "entities": nlp_result.get("entities") or [],
            }
        )
        trace.append(
            {
                "step": "owl",
                "intent": owl_result.get("intent"),
                "confidence": owl_result.get("confidence"),
                "context_keywords": owl_result.get("context_keywords") or [],
            }
        )
        trace.append(
            {
                "step": "bt_inputs",
                "fused_words": words,
                "utterance_flat": utterance_flat,
                "word_count": len(words),
            }
        )

    bt_inst = BehaviorTree.__new__(BehaviorTree)
    bt_inst.data = bt_data
    bt_inst.nodes = nodes

    out = bt_inst.process_turn(
        phrase,
        words,
        pending,
        nlp=nlp_processor.nlp,
        trace=trace,
        bt_session=bt_session,
    )
    out["matched"] = bool(out.get("path"))
    pth = out.get("path") or []
    if pth:
        lid = pth[-1]
        leaf = nodes.get(lid) or {}
        out["conversationMove"] = leaf.get("conversationMove") or ""
    else:
        out["conversationMove"] = ""
    if trace is not None:
        out["trace"] = trace
    return out


# ══════════════════════════════════════════════════════════
# MODULE 5 : State Machine
# ══════════════════════════════════════════════════════════

class StateMachine:
    def __init__(self):
        self.turn = 0
        self.nom_utilisateur = None

    def resolve_template(self, template, nlp_result):
        now = dt.now()
        result = template
        h = now.strftime("%H heures %M")
        d = now.strftime("le %A %d %B %Y")
        for key, val in (
            ("HEURE_SYSTEME", h),
            ("[HEURE_SYSTÈME]", h),
            ("[HEURE_SYSTEME]", h),
            ("DATE_SYSTEME", d),
            ("[DATE_SYSTÈME]", d),
            ("NOM_COMPANION", "Suzanne"),
        ):
            result = result.replace(key, val)
        text = nlp_result.get("original", "").lower()
        for phrase in ["je m appelle ", "mon nom est ", "appelle moi ", "je suis "]:
            if phrase in text:
                apres = text.split(phrase)[-1].strip()
                nom = apres.split()[0].capitalize()
                if len(nom) > 1:
                    self.nom_utilisateur = nom
        if self.nom_utilisateur:
            result = result.replace("NOM_UTILISATEUR", self.nom_utilisateur)
        else:
            result = result.replace("NOM_UTILISATEUR", "")
        return result



# ══════════════════════════════════════════════════════════
# MODULE 6 : TTS — Piper (multiplateforme)
# ══════════════════════════════════════════════════════════

class TTSPiper:
    def __init__(self, voice_requested: bool):
        self.voice_requested = voice_requested
        self.piper_available = PIPER_VOICE.exists()
        self.enabled = bool(voice_requested and self.piper_available)
        if voice_requested and not self.piper_available:
            log.warning("Piper indisponible (%s) — impossible de lire à voix haute.", PIPER_VOICE.name)
        elif self.enabled:
            log.info("Synthèse vocale Piper activée (--voice).")
        else:
            log.info("Synthèse vocale désactivée (ajoutez --voice pour l'activer).")

    def speak(self, text):
        if not text or not self.enabled:
            return
        import tempfile
        import subprocess
        import sys
        import unicodedata
        text = unicodedata.normalize("NFC", text)
        wav_path = None
        txt_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as tf:
                tf.write(text)
                txt_path = tf.name
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
                wav_path = wf.name
            result = subprocess.run(
                [sys.executable, "-m", "piper",
                 "--model", str(PIPER_VOICE),
                 "--input-file", txt_path,
                 "--output_file", wav_path],
                capture_output=True,
                timeout=15
            )
            if result.returncode == 0:
                play_audio(wav_path)
            else:
                print(f"Erreur Piper: {result.stderr.decode()}")
        except Exception as e:
            print(f"Erreur audio: {e}")
        finally:
            for p in [txt_path, wav_path]:
                try:
                    if p:
                        os.unlink(p)
                except Exception:
                    pass


# ══════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════

class CompanionPipeline:
    def __init__(self):
        print(f"\n=== Companion Pi — {platform.system()} ===\n")
        self.nlp = NLPProcessor()
        self.owl = OWLResolver()
        self.bt = BehaviorTree(BASE_DIR)
        self.sm = StateMachine()
        self.tts = TTSPiper(args.voice)
        self.asr = None if args.text else ASRVosk()
        self.pending_confirm: dict | None = None
        self.bt_session: dict = {}
        print("\n✓ Pipeline prêt")
        print("  · Contexte OWL → enrichit mots-clés / intent pour le BT.")
        print("  · Cognition BT → bt/behavior-tree.json ou JSON dans bt/README.md.")
        print(f"  · Voix : {'Piper ON (--voice)' if self.tts.enabled else 'OFF (texte uniquement; utilisez --voice)'}")
        print(
            f"  · Actions BT « shell: » : "
            f"{'exécution ON (--exec-bt-actions)' if args.exec_bt_actions else 'journal seulement (ajoutez --exec-bt-actions)'}\n"
        )
        hello = "Bonjour ! Je m'appelle Suzanne et je suis là pour vous aider."
        print(f"  {hello}\n")
        self.tts.speak(hello)

    def run_once(self, text: str | None = None):
        if text is None:
            text = self.asr.listen()
        if not text or not str(text).strip():
            return
        text = str(text).strip()
        print(f"\n📝 Entendu : \"{text}\"")
        nlp = self.nlp.process(text)
        owl = self.owl.resolve(nlp)
        log.info(
            "OWL contexte — intent=%s (%.0f%%) mots-clés=%s",
            owl["intent"],
            100 * owl.get("confidence", 0),
            owl.get("context_keywords") or [],
        )
        words = fuse_nlp_owl_words(nlp, owl)

        if self.pending_confirm and not is_confirmation_words(normalize_phrase_words(text)):
            self.pending_confirm = None

        bt_out = self.bt.process_turn(
            text,
            words,
            self.pending_confirm,
            nlp=self.nlp.nlp,
            bt_session=self.bt_session,
        )
        self.pending_confirm = bt_out.get("pending_confirm")
        self.bt_session = bt_out.get("bt_session") or {}

        raw = bt_out.get("response")
        if not raw:
            raw = owl.get("response_template") or "Je n'ai pas bien compris."
        final = self.sm.resolve_template(raw, nlp)

        if bt_out.get("path"):
            log.info("BT chemin : %s", " → ".join(bt_out["path"]))
        if bt_out.get("actions"):
            log.info("BT actions : %s", bt_out["actions"])
            execute_calendar_win_actions(bt_out["actions"], text)
            execute_bt_actions(bt_out["actions"], enabled=bool(args.exec_bt_actions))
        if self.pending_confirm:
            log.info("Attente confirmation utilisateur → nœud %s", self.pending_confirm.get("target_id"))

        print(f"\nRéponse :\n{final}\n")
        self.tts.speak(final)

        with open(SESSION_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "timestamp": dt.now().isoformat(),
                "input": text,
                "intent": owl["intent"],
                "owl_context_keywords": owl.get("context_keywords"),
                "bt_path": bt_out.get("path"),
                "bt_actions": bt_out.get("actions"),
                "pending_confirm": self.pending_confirm,
                "response": final,
            }, ensure_ascii=False) + "\n")

    def run_loop(self):
        try:
            while True:
                if args.text:
                    text = input("\n> Vous : ").strip()
                    if not text or text.lower() in ("quitter", "exit", "quit"):
                        break
                    self.run_once(text)
                else:
                    self.run_once()
        except KeyboardInterrupt:
            print("\nAu revoir !")
            bye = "Au revoir ! Bonne journée."
            print(bye)
            self.tts.speak(bye)


if __name__ == "__main__":
    try:
        CompanionPipeline().run_loop()
    except FileNotFoundError as e:
        print(f"\nERREUR : {e}")
        sys.exit(1)
