from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# Analysis window from Thesis_guidelines.txt (UTC)
WINDOW_START_UTC: Final[str] = "2026-09-01T00:00:00Z"
WINDOW_END_UTC: Final[str] = "2026-11-30T23:59:59Z"

# Reproducibility defaults
DEFAULT_SEED: Final[int] = 42
DEFAULT_MIN_TEXT_CHARS: Final[int] = 15
DEFAULT_EMBEDDING_MODEL: Final[str] = (
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
)
DEFAULT_SENTIMENT_MODEL: Final[str] = (
    "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
)

# Pinned revisions: a later upload on the model hub must not change results silently.
WHISPER_REPO: Final[str] = "Systran/faster-whisper-small"
CLIP_REPO: Final[str] = "laion/CLIP-ViT-B-32-xlm-roberta-base-laion5B-s13B-b90k"
MODEL_REVISIONS: Final[dict[str, str]] = {
    DEFAULT_EMBEDDING_MODEL: "4328cf26390c98c5e3c738b4460a05b95f4911f5",
    DEFAULT_SENTIMENT_MODEL: "82107f4ccba672c9ab1eee538e727e462cad21de",
    WHISPER_REPO: "536b0662742c02347bc0e980a01041f333bce120",
    CLIP_REPO: "506d40eb551f4801a1c27fc20a31c7b8f590deda",
}

# Deductive classification & robustness grids (Thesis_guidelines.txt)
DEFAULT_PERCENTILES: Final[list[int]] = [65, 75, 85]
DEFAULT_DELTAS: Final[list[float]] = [0.03, 0.05, 0.08]
BASELINE_PERCENTILE: Final[int] = 75
BASELINE_DELTA: Final[float] = 0.05

# PMI robustness grids
DEFAULT_PMI_TOP_K: Final[list[int]] = [30, 50, 70]

# UMAP/HDBSCAN/BERTopic ablation grid
DEFAULT_N_NEIGHBORS: Final[list[int]] = [10, 15, 30]
DEFAULT_N_COMPONENTS: Final[list[int]] = [5, 10]
DEFAULT_MIN_CLUSTER_SIZE: Final[list[int]] = [10, 20]
DEFAULT_MIN_SAMPLES: Final[list[int]] = [5, 10]

# Bootstrap defaults
DEFAULT_N_BOOTSTRAP: Final[int] = 2000
DEFAULT_CI_LEVEL: Final[float] = 0.95

# Token-based chunking under 512 subword token limit
SENTIMENT_MAX_TOKENS: Final[int] = 450
SENTIMENT_STRIDE_TOKENS: Final[int] = 64

SEED_DICTIONARY_VERSION: Final[str] = "v1.0"


@dataclass(frozen=True)
class ActorMeta:
    actor_id: str
    display_name: str
    country: str
    party: str
    match_tokens: tuple[str, ...]  # Full names, letters only, without accents (see src/common.py)
    poppa_score: float | None = None  # TODO: populate from verified POPPA dataset


ACTORS: Final[tuple[ActorMeta, ...]] = (
    ActorMeta("de_weidel", "Alice Weidel", "DE", "AfD", ("aliceweidel",)),
    ActorMeta("de_klingbeil", "Lars Klingbeil", "DE", "SPD", ("larsklingbeil",)),
    ActorMeta("de_schwerdtner", "Ines Schwerdtner", "DE", "Die Linke", ("inesschwerdtner",)),
    ActorMeta("fr_lepen", "Marine Le Pen", "FR", "RN", ("marinelepen",)),
    ActorMeta("fr_macron", "Emmanuel Macron", "FR", "RE", ("emmanuelmacron",)),
    ActorMeta("fr_melenchon", "Jean-Luc Mélenchon", "FR", "LFI", ("jeanlucmelenchon", "jlmelenchon")),
    ActorMeta("it_meloni", "Giorgia Meloni", "IT", "FdI", ("giorgiameloni",)),
    ActorMeta("it_schlein", "Elly Schlein", "IT", "PD", ("ellyschlein",)),
    ActorMeta("it_fratoianni", "Nicola Fratoianni", "IT", "AVS/SI", ("nicolafratoianni",)),
)

# Working categories for the camp-vs-nation comparison (Mantel test, stage 12).
# TODO: replace or confirm with verified POPPA positions before reporting results.
PARTY_FAMILY: Final[dict[str, str]] = {
    "de_weidel": "right",
    "de_klingbeil": "centre",
    "de_schwerdtner": "left",
    "fr_lepen": "right",
    "fr_macron": "centre",
    "fr_melenchon": "left",
    "it_meloni": "right",
    "it_schlein": "centre",
    "it_fratoianni": "left",
}

# Additional pretrained models (stages 14, 17, 19): (model ID, pinned revision).
NLI_MODEL: Final[tuple[str, str]] = ("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "8adb042d52")
EMOTION_MODEL: Final[tuple[str, str]] = ("MilaNLProc/xlm-emo-t", "a6ee7c9fad")
TOXICITY_MODEL: Final[tuple[str, str]] = ("textdetox/bert-multilingual-toxicity-classifier", "8fe5526e9c")
SECOND_EMBEDDING_MODEL: Final[tuple[str, str]] = ("intfloat/multilingual-e5-base", "d128750597")

# Multilingual seed dictionaries for the 3 democracy dimensions (DE / FR / IT).
# Theory-guided starting vocabulary; expanded via embedding similarity in Stage 04.
SEED_DICTIONARIES: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "pluralism": {
        "de": (
            "pluralismus",
            "vielfalt",
            "meinungsfreiheit",
            "zivilgesellschaft",
            "minderheiten",
            "demonstration",
            "protest",
            "pressefreiheit",
            "versammlungsfreiheit",
            "toleranz",
            "solidarität",
            "gesellschaft",
            "gegenrede",
            "menschenrechte",
            "öffentlichkeit",
        ),
        "fr": (
            "pluralisme",
            "diversité",
            "liberté d'expression",
            "société civile",
            "minorités",
            "manifestation",
            "protestation",
            "liberté de la presse",
            "liberté de réunion",
            "tolérance",
            "solidarité",
            "citoyens",
            "droits humains",
            "débat public",
            "mobilisation",
        ),
        "it": (
            "pluralismo",
            "diversità",
            "libertà di espressione",
            "società civile",
            "minoranze",
            "manifestazione",
            "protesta",
            "libertà di stampa",
            "libertà di riunione",
            "tolleranza",
            "solidarietà",
            "cittadini",
            "diritti umani",
            "dibattito pubblico",
            "mobilitazione",
        ),
    },
    "parliamentarism": {
        "de": (
            "parlament",
            "bundestag",
            "abgeordnete",
            "regierung",
            "opposition",
            "gesetzgebung",
            "koalition",
            "wahl",
            "wahlen",
            "mandat",
            "abstimmung",
            "fraktion",
            "debatte",
            "verantwortung",
            "demokratie",
        ),
        "fr": (
            "parlement",
            "assemblée nationale",
            "sénat",
            "députés",
            "gouvernement",
            "opposition",
            "législation",
            "majorité",
            "élection",
            "élections",
            "mandat",
            "vote",
            "majorité parlementaire",
            "scrutin",
            "démocratie",
        ),
        "it": (
            "parlamento",
            "camera",
            "senato",
            "deputati",
            "governo",
            "opposizione",
            "legislazione",
            "maggioranza",
            "elezione",
            "elezioni",
            "mandato",
            "voto",
            "riforma",
            "maggioranza parlamentare",
            "democrazia",
        ),
    },
    "constitutionalism": {
        "de": (
            "verfassung",
            "grundgesetz",
            "rechtsstaat",
            "gewaltenteilung",
            "gericht",
            "verfassungsgericht",
            "grundrechte",
            "gesetz",
            "rechtsprechung",
            "unabhängigkeit der justiz",
            "kontrolle",
            "checks and balances",
            "normen",
            "legalität",
            "verfassungsmäßig",
        ),
        "fr": (
            "constitution",
            "état de droit",
            "séparation des pouvoirs",
            "justice",
            "conseil constitutionnel",
            "tribunal",
            "droits fondamentaux",
            "loi",
            "indépendance judiciaire",
            "contre-pouvoirs",
            "légalité",
            "institution",
            "souveraineté",
            "république",
            "garantie constitutionnelle",
        ),
        "it": (
            "costituzione",
            "stato di diritto",
            "separazione dei poteri",
            "giustizia",
            "corte costituzionale",
            "tribunale",
            "diritti fondamentali",
            "legge",
            "indipendenza della magistratura",
            "garanzie costituzionali",
            "legalità",
            "istituzioni",
            "sovranità",
            "repubblica",
            "regole costituzionali",
        ),
    },
}

# Multilingual regex patterns for the keyword-based protest subset filter
PROTEST_REGEX_PATTERNS: Final[dict[str, str]] = {
    "gen_z": r"\bgen(?:eration)?[\s\-]?z\b",
    "protest_de": r"\b(\w*protest\w*|\w*demonstrat\w*|demo\b|\w*streik\w*|kundgebung\w*|aufstand|jugendprotest\w*|blockade\w*|marsch)\b",
    "protest_fr": r"\b(manif\w*|manifestat\w*|gr[eè]v\w*|protest\w*|mobilisat\w*|blocag\w*|cort[eè]ge\w*|col[eè]re\s+sociale|jeunesse)\b",
    "protest_it": r"\b(protest\w*|manifestaz\w*|scioper\w*|corteo|piazza|mobilitaz\w*|giovani\s+in\s+piazza|blocco)\b",
    "protest_en": r"\b(protest\w*|strike\w*|rally|march|youth\s+uprising|demonstrat\w*)\b",
}

# Compact multilingual stopword set for PMI / Jaccard vocabulary analysis
STOPWORDS_MULTI: Final[frozenset[str]] = frozenset(
    {
        # German
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "eines", "einem", "einen",
        "und", "oder", "aber", "dass", "nicht", "noch", "nur", "auch", "wie", "was", "wer", "wir",
        "ihr", "sie", "ich", "du", "es", "er", "uns", "euch", "ihnen", "für", "von", "mit", "auf",
        "bei", "aus", "nach", "über", "unter", "durch", "gegen", "vor", "ohne", "zum", "zur", "im",
        "in", "am", "an", "zu", "ist", "sind", "war", "waren", "wird", "werden", "wurde", "hat",
        "haben", "hatte", "kann", "können", "muss", "müssen", "soll", "sollen", "mehr", "sehr",
        "hier", "dort", "heute", "jetzt", "schon", "wenn", "weil", "denn", "doch", "als", "bis",
        "um", "so", "da", "mal", "alle", "alles", "jede", "jeder", "diese", "dieser", "dieses",
        "unsere", "unser", "ihre", "mein", "dein", "sein", "seine", "kein", "keine", "sich", "man",
        # French
        "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "mais", "donc", "or", "ni",
        "car", "que", "qui", "quoi", "dont", "où", "ce", "cet", "cette", "ces", "est", "sont",
        "était", "être", "avoir", "ont", "avec", "sans", "pour", "par", "sur", "sous", "dans",
        "en", "au", "aux", "ne", "pas", "plus", "moins", "nous", "vous", "ils", "elles", "je",
        "tu", "il", "elle", "on", "se", "me", "te", "leur", "leurs", "mon", "ma", "mes", "notre",
        "nos", "votre", "vos", "tout", "tous", "toute", "toutes", "comme", "très", "bien", "fait",
        "faire", "aussi", "même", "encore", "alors", "si", "y", "a", "aux", "ça", "qu", "l", "d",
        "n", "s", "c", "j", "m", "t",
        # Italian
        "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "del", "della", "dei",
        "degli", "delle", "da", "dal", "dalla", "in", "nel", "nella", "con", "su", "sul", "sulla",
        "per", "tra", "fra", "e", "ed", "o", "ma", "che", "chi", "cui", "non", "più", "meno",
        "come", "dove", "quando", "se", "sono", "è", "era", "essere", "avere", "ha", "hanno",
        "noi", "voi", "loro", "io", "tu", "lui", "lei", "ci", "vi", "si", "mi", "ti", "suo",
        "sua", "nostro", "vostro", "questo", "questa", "questi", "queste", "quello", "quella",
        "tutto", "tutti", "tutte", "anche", "solo", "sempre", "oggi", "qui", "alla", "allo",
        "agli", "alle", "al", "ai", "nel", "nei", "nelle",
        # English / web noise
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "will", "not", "but", "all", "you", "your", "our", "they", "their", "http", "https", "www",
        "com", "fb", "facebook",
    }
)
