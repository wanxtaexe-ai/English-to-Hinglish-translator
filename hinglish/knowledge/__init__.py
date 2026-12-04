"""Connected SQLite multilingual (English, Hindi, Urdu) & contextual Hinglish knowledge system."""

from hinglish.knowledge.benchmark import run_knowledge_benchmark
from hinglish.knowledge.bootstrap import (
    DEFAULT_KNOWLEDGE_DB_PATH,
    open_knowledge_store,
    populate_knowledge_store,
)
from hinglish.knowledge.coverage import generate_coverage_report
from hinglish.knowledge.lang_id import MultiLevelLanguageIdentifier, classify_char_scripts
from hinglish.knowledge.morphology import MorphologyEngine
from hinglish.knowledge.phonology import RomanizationEngine
from hinglish.knowledge.pilot_generator import run_synthetic_pilot
from hinglish.knowledge.planner import LinguisticTranslationPlanner
from hinglish.knowledge.pragmatics import PragmaticAnalyzer
from hinglish.knowledge.schema import (
    CertaintyState,
    ContextualValue,
    ContrastiveErrorType,
    GovernanceStatus,
    LanguageIdentity,
    PragmaticProfile,
    ProfanityCategory,
    ProvenanceSource,
    ReviewStatus,
    ScriptRepresentation,
    stable_id,
)
from hinglish.knowledge.store import KnowledgeStore
from hinglish.knowledge.validator import KnowledgeValidator

__all__ = [
    "CertaintyState",
    "ContextualValue",
    "ContrastiveErrorType",
    "DEFAULT_KNOWLEDGE_DB_PATH",
    "GovernanceStatus",
    "KnowledgeStore",
    "KnowledgeValidator",
    "LanguageIdentity",
    "LinguisticTranslationPlanner",
    "MorphologyEngine",
    "MultiLevelLanguageIdentifier",
    "PragmaticAnalyzer",
    "PragmaticProfile",
    "ProfanityCategory",
    "ProvenanceSource",
    "ReviewStatus",
    "RomanizationEngine",
    "ScriptRepresentation",
    "classify_char_scripts",
    "generate_coverage_report",
    "open_knowledge_store",
    "populate_knowledge_store",
    "run_knowledge_benchmark",
    "run_synthetic_pilot",
    "stable_id",
]
