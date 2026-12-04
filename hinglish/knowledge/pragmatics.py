"""Word-sense disambiguation and independent 7-axis pragmatic, emotion, intention & profanity analysis."""

from __future__ import annotations

import json
import re
from typing import Any

from hinglish.knowledge.schema import CertaintyState, ContextualValue, PragmaticProfile
from hinglish.knowledge.store import KnowledgeStore

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Context-sensitive sarcasm / playful banter / hostility signals
_PLAYFUL_SIGNALS = frozenset({"haha", "lol", "lmao", "jk", "kidding", "bro", "dude", "yaar", "bhai", "😂", "😄", "😜"})
_HOSTILE_SIGNALS = frozenset({"hate", "destroy", "kill", "pay", "regret", "traitor", "enemy", "dare", "pathetic", "worthless", "bastard", "die", "sword", "betrayed"})
_VULNERABLE_SIGNALS = frozenset({"cry", "crying", "hurt", "heartbroken", "please", "alone", "scared", "sorry", "tears", "lonely", "miss"})
_FORMAL_SIGNALS = frozenset({"sir", "madam", "ma'am", "professor", "director", "please", "kindly", "could you", "would you", "review", "report", "deadline", "client"})
_SLANG_SIGNALS = frozenset({"bro", "dude", "sick", "fire", "vibe", "chill", "lit", "awesome", "crazy", "yaar", "bhai", "faadu", "mast"})
_EXPLICIT_ADULT_SIGNALS = frozenset({"turn me on", "naked", "bed", "kiss me", "touch me", "desire", "aroused", "seductive", "want you"})


class PragmaticAnalyzer:
    """Disambiguates word senses and computes 7 independent pragmatic dimensions without collapsing them."""

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store
        self._emotions = self._load_emotions()
        self._intentions = self._load_intentions()
        self._environments = self._load_environments()
        self._situations = self._load_situations()
        self._relationships = self._load_relationships()
        self._ladders = self._load_ladders()

    def _load_emotions(self) -> list[dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM emotions")
        return [
            {
                "emotion_id": r["emotion_id"],
                "name": r["name"],
                "family": r["family"],
                "scale": json.loads(r["scale_json"] or "{}"),
                "en_cues": [c.lower() for c in json.loads(r["english_cues_json"] or "[]")],
                "hi_cues": [c.lower() for c in json.loads(r["hinglish_cues_json"] or "[]")],
            }
            for r in rows
        ]

    def _load_intentions(self) -> list[dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM intentions")
        return [
            {
                "intention_id": r["intention_id"],
                "name": r["name"],
                "family": r["family"],
                "cues": [c.lower() for c in json.loads(r["english_cues_json"] or "[]")],
                "strategies": json.loads(r["hinglish_strategies_json"] or "[]"),
            }
            for r in rows
        ]

    def _load_environments(self) -> list[dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM environments")
        return [
            {
                "env_id": r["env_id"],
                "name": r["name"],
                "env_type": r["env_type"],
                "register_bias": r["register_bias"],
                "cues": [c.lower() for c in json.loads(r["cues_json"] or "[]")],
            }
            for r in rows
        ]

    def _load_situations(self) -> list[dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM situations")
        return [
            {
                "situation_id": r["situation_id"],
                "name": r["name"],
                "description": r["description"],
                "register_guidance": r["register_guidance"],
                "cues": [c.lower() for c in json.loads(r["cues_json"] or "[]")],
                "typical_intentions": json.loads(r["typical_intentions_json"] or "[]"),
                "typical_emotions": json.loads(r["typical_emotions_json"] or "[]"),
            }
            for r in rows
        ]

    def _load_relationships(self) -> dict[str, dict[str, Any]]:
        rows = self.store.query_all("SELECT * FROM relationship_rules")
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            out[r["relation_type"].lower()] = {
                "rel_rule_id": r["rel_rule_id"],
                "relation_type": r["relation_type"],
                "familiarity": r["familiarity"],
                "hierarchy": r["hierarchy"],
                "default_pronoun": r["default_pronoun"],
                "address_terms": json.loads(r["address_terms_json"] or "[]"),
                "register_bias": r["register_bias"],
                "slang_tolerance": r["slang_tolerance"],
                "profanity_tolerance": r["profanity_tolerance"],
                "notes": r["notes"],
            }
        return out

    def _load_ladders(self) -> list[dict[str, Any]]:
        return self.store.query_all("SELECT * FROM expression_ladders")

    def disambiguate_senses(
        self,
        text: str,
        context_text: str = "",
        token_langs: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Identify known lexical items in `text` and disambiguate polysemous words using contextual cues.

        Respects token-level language identification so English homographs (e.g. 'me', 'to', 'main', 'par')
        do not falsely match Hindi/Urdu lexical entries.
        """
        combined = f"{text} {context_text}".lower()
        tokens = _WORD_RE.findall(text.lower())
        seen_lex: set[str] = set()
        results: list[dict[str, Any]] = []

        for tok in tokens:
            entries = self.store.lookup_word(tok)
            if not entries:
                continue
            tok_lang = (token_langs or {}).get(tok)
            if tok_lang == "en":
                entries = [e for e in entries if e["language_id"] == "en"]
            elif tok_lang in ("hi", "ur", "hi_ur_shared"):
                indic_entries = [e for e in entries if e["language_id"] in ("hi", "ur")]
                if indic_entries:
                    entries = indic_entries
            if not entries:
                continue
            for entry in entries:
                if entry["lex_id"] in seen_lex:
                    continue
                seen_lex.add(entry["lex_id"])
                senses = entry.get("senses", [])
                if not senses:
                    continue
                if len(senses) == 1:
                    chosen = senses[0]
                    certainty = CertaintyState.KNOWN.value
                    matched_cues = [c for c in chosen.get("contextual_cues", []) if c.lower() in combined]
                else:
                    scored: list[tuple[int, dict[str, Any], list[str]]] = []
                    for s in senses:
                        hits = [c for c in s.get("contextual_cues", []) if re.search(r"(?<!\w)" + re.escape(c.lower()) + r"(?!\w)", combined)]
                        # Prefer multi-word or exact domain cues
                        score = sum(2 if " " in h else 1 for h in hits)
                        scored.append((score, s, hits))
                    scored.sort(key=lambda x: (-x[0], x[1]["sense_number"]))
                    top_score, chosen, matched_cues = scored[0]
                    second_score = scored[1][0] if len(scored) > 1 else 0
                    if top_score == 0:
                        certainty = CertaintyState.AMBIGUOUS.value
                    elif top_score == second_score:
                        certainty = CertaintyState.AMBIGUOUS.value
                    else:
                        certainty = CertaintyState.INFERRED.value

                results.append(
                    {
                        "token": tok,
                        "lex_id": entry["lex_id"],
                        "language_id": entry["language_id"],
                        "is_shared_hi_ur": entry["is_shared_hi_ur"],
                        "historical_origin": entry["historical_origin"],
                        "keep_english_preferred": entry["keep_english_preferred"],
                        "selected_sense_id": chosen["sense_id"],
                        "selected_definition": chosen["definition"],
                        "concept_id": chosen["concept_id"],
                        "domain_id": chosen["domain_id"],
                        "sense_count": len(senses),
                        "certainty": certainty,
                        "matched_cues": matched_cues,
                        "translations": chosen.get("translations", []),
                        "alternative_sense_ids": [s["sense_id"] for s in senses if s["sense_id"] != chosen["sense_id"]],
                    }
                )
        return results

    def detect_environment_and_situation(
        self,
        text: str,
        context_text: str = "",
        explicit_environment: str | None = None,
        explicit_situation: str | None = None,
    ) -> dict[str, Any]:
        """Resolve physical/social/psychological environment and situation — returning UNKNOWN when unsupported."""
        combined = f"{text} {context_text}".lower()
        env_out: dict[str, ContextualValue] = {
            "physical": ContextualValue(None, CertaintyState.UNKNOWN, "No physical location evidence provided"),
            "social": ContextualValue(None, CertaintyState.UNKNOWN, "No social environment evidence provided"),
            "psychological": ContextualValue(None, CertaintyState.UNKNOWN, "No psychological atmosphere evidence provided"),
        }

        if explicit_environment:
            low_exp = explicit_environment.strip().lower()
            for env in self._environments:
                if low_exp in (env["name"].lower(), env["env_id"].lower()):
                    env_out[env["env_type"]] = ContextualValue(
                        env["env_id"], CertaintyState.KNOWN, f"Explicitly specified: {explicit_environment}", "explicit_user"
                    )

        for env in self._environments:
            if env_out[env["env_type"]].state == CertaintyState.KNOWN:
                continue
            hits = [c for c in env["cues"] if re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", combined)]
            if hits:
                # Only assign if better than existing inferred match
                prev = env_out[env["env_type"]]
                if prev.state == CertaintyState.UNKNOWN:
                    env_out[env["env_type"]] = ContextualValue(
                        env["env_id"], CertaintyState.INFERRED, f"Matched cues: {hits[:3]}", "text_context_cues"
                    )

        situation_val = ContextualValue(None, CertaintyState.UNKNOWN, "No specific interpersonal situation evidenced")
        if explicit_situation:
            low_sit = explicit_situation.strip().lower()
            for sit in self._situations:
                if low_sit in (sit["name"].lower(), sit["situation_id"].lower()):
                    situation_val = ContextualValue(
                        sit["situation_id"], CertaintyState.KNOWN, f"Explicitly specified: {explicit_situation}", "explicit_user"
                    )
                    break
        if situation_val.state == CertaintyState.UNKNOWN:
            best_sit = None
            best_hits: list[str] = []
            for sit in self._situations:
                hits = [c for c in sit["cues"] if re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", combined)]
                if len(hits) > len(best_hits):
                    best_hits = hits
                    best_sit = sit
            if best_sit and best_hits:
                situation_val = ContextualValue(
                    best_sit["situation_id"], CertaintyState.INFERRED, f"Matched situation cues: {best_hits[:3]}", "text_context_cues"
                )

        return {
            "environments": {k: v.to_dict() for k, v in env_out.items()},
            "situation": situation_val.to_dict(),
        }

    def analyze_pragmatics(
        self,
        text: str,
        matched_expressions: list[dict[str, Any]],
        context_text: str = "",
        emotion_hint: str = "",
        relationship_type: str | None = None,
        situation_id: str | None = None,
        disambiguated_senses: list[dict[str, Any]] | None = None,
        environment_ids: dict[str, str | None] | None = None,
    ) -> PragmaticProfile:
        """Compute independent 7-axis pragmatic profile + context-filtered emotions & simultaneous intentions."""
        low = text.lower()
        ctx_low = f"{text} {context_text} {emotion_hint}".lower()
        tokens = set(_WORD_RE.findall(low))
        ctx_tokens = set(_WORD_RE.findall(ctx_low))

        phys_env = (environment_ids or {}).get("physical")
        is_playful_ctx = (
            bool(ctx_tokens & _PLAYFUL_SIGNALS)
            or situation_id == "sit_friends_joking"
            or any(w in ctx_low for w in ("hilarious", "laughing", "teasing", "playful", "kidding", "chill", "relaxed"))
        )
        is_hostile_ctx = (
            bool(ctx_tokens & _HOSTILE_SIGNALS)
            or situation_id == "sit_confronting_enemy"
            or (relationship_type in ("enemies", "rivals"))
            or any(w in ctx_low for w in ("furious", "rage", "angry", "contempt", "reckless"))
        )
        is_romantic_ctx = (
            situation_id in ("sit_confessing_feelings", "sit_intimate_moment")
            or relationship_type == "romantic_partners"
            or any(w in ctx_low for w in ("flirt", "flirty", "romantic", "kiss", "attractive", "gorgeous", "tender", "fond"))
        )
        is_sarcastic_hurt_ctx = (
            situation_id == "sit_sarcasm_hiding_hurt"
            or any(w in ctx_low for w in ("sarcastic", "passive aggressive"))
        )
        is_urgent_danger_ctx = (
            phys_env == "env_phys_battlefield" and any(w in ctx_low for w in ("danger", "fire", "panic", "run", "warning"))
        ) or any(w in ctx_low for w in ("urgent danger", "panic fire", "evacuate"))
        is_vulnerable_ctx = (
            bool(ctx_tokens & _VULNERABLE_SIGNALS)
            or situation_id in ("sit_confessing_feelings", "sit_calming_angry")
            or is_sarcastic_hurt_ctx
        )
        is_formal_ctx = any(s in ctx_low for s in _FORMAL_SIGNALS) or relationship_type in ("subordinate_to_authority", "student_to_teacher", "strangers")

        # Sense-aware cue suppression (e.g., physical temperature/spicy 'hot' is NOT romantic attraction!)
        sense_map = {s["token"]: s["selected_sense_id"] for s in (disambiguated_senses or [])}
        non_romantic_hot = sense_map.get("hot") in ("sense_en_hot_1", "sense_en_hot_2")
        slang_positive_sick = sense_map.get("sick") == "sense_en_sick_3"

        # 1. Multi-label Emotions with calibrated 0-5 intensity
        emotions_found: dict[str, int] = {}
        for em in self._emotions:
            hits = 0
            for c in em["en_cues"] + em["hi_cues"]:
                if em["name"] == "attraction" and c == "hot" and non_romantic_hot:
                    continue
                if em["name"] in ("sadness", "disgust") and c == "sick" and slang_positive_sick:
                    continue
                if em["name"] == "anger" and c == "shut up" and is_playful_ctx and not is_hostile_ctx:
                    continue
                if re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", ctx_low):
                    hits += 1
            if emotion_hint and em["name"] in emotion_hint.lower():
                hits += 2
            if hits > 0:
                base_int = min(5, 1 + hits)
                if "!" in text:
                    base_int = min(5, base_int + 1)
                if text.isupper() and len(text) > 4:
                    base_int = min(5, base_int + 1)
                emotions_found[em["name"]] = max(emotions_found.get(em["name"], 0), base_int)

        # Context-filtered emotion contribution from matched expressions
        # (NEVER dump playful 'happiness' into hostile rage or hostile 'anger' into laughing banter!)
        _POSITIVE_EMOS = {"happiness", "excitement", "affection", "attraction", "tenderness"}
        _HOSTILE_EMOS = {"anger", "contempt", "disgust"}
        _DISTRESS_EMOS = {"sadness", "emotional_pain", "fear", "anxiety", "frustration"}

        for expr in matched_expressions:
            ctx_fns = expr.get("context_functions") or []
            for e_name in expr.get("emotions", []):
                if ctx_fns:
                    if is_hostile_ctx and not is_playful_ctx and e_name in _POSITIVE_EMOS:
                        continue
                    if is_playful_ctx and not is_hostile_ctx and e_name in (_HOSTILE_EMOS | {"emotional_pain", "fear", "sadness"}):
                        continue
                    if is_romantic_ctx and not is_hostile_ctx and e_name in _HOSTILE_EMOS:
                        continue
                    if is_urgent_danger_ctx and e_name in _POSITIVE_EMOS:
                        continue
                    if is_sarcastic_hurt_ctx and not is_playful_ctx and e_name in _POSITIVE_EMOS:
                        continue
                    if (is_formal_ctx or "calm" in ctx_low) and not is_sarcastic_hurt_ctx and not is_hostile_ctx and e_name in (_HOSTILE_EMOS | _DISTRESS_EMOS | {"sarcasm"}):
                        continue
                emotions_found[e_name] = max(emotions_found.get(e_name, 0), max(1, expr.get("emotional_intensity", 1)))

        # 2. Multi-label Simultaneous Intentions (context-filtered for dual-use expressions!)
        intentions: list[str] = []
        for it in self._intentions:
            if any(re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", low) for c in it["cues"]):
                if it["name"] not in intentions:
                    intentions.append(it["name"])

        _PLAYFUL_INTS = {"joke", "tease", "banter", "playfully_insult", "show_admiration", "flirt"}
        _HOSTILE_INTS = {"express_anger", "threaten", "insult", "accuse", "challenge", "provoke", "mock"}
        for expr in matched_expressions:
            ctx_fns = expr.get("context_functions") or []
            for iname in expr.get("intentions", []):
                if ctx_fns:
                    if is_hostile_ctx and not is_playful_ctx and iname in _PLAYFUL_INTS:
                        continue
                    if is_playful_ctx and not is_hostile_ctx and iname in (_HOSTILE_INTS | {"reject", "beg", "defend", "express_sadness", "warn"}):
                        continue
                    if is_romantic_ctx and not is_hostile_ctx and iname in (_HOSTILE_INTS | {"reject"}):
                        continue
                    if is_urgent_danger_ctx and iname in (_PLAYFUL_INTS | {"reject", "doubt", "express_anger"}):
                        continue
                    if is_sarcastic_hurt_ctx and not is_playful_ctx and iname in (_PLAYFUL_INTS | {"threaten"}):
                        continue
                    if (is_formal_ctx or "calm" in ctx_low) and not is_sarcastic_hurt_ctx and not is_hostile_ctx and iname in (_HOSTILE_INTS | {"reject"}):
                        continue
                if iname not in intentions:
                    intentions.append(iname)

        # Clean up conflicting lexical cue intentions against active context
        if is_hostile_ctx and not is_playful_ctx:
            intentions = [i for i in intentions if i not in ("banter", "joke", "flirt", "tease")]
            if "crazy" in low and "express_anger" not in intentions:
                intentions.append("express_anger")
        if is_playful_ctx and not is_hostile_ctx:
            intentions = [i for i in intentions if i not in ("express_anger", "threaten", "insult")]
            if "get out" in low and "doubt" not in intentions:
                intentions.append("doubt")
            if "crazy" in low and "show_admiration" not in intentions:
                intentions.append("show_admiration")
        if is_romantic_ctx and not is_hostile_ctx:
            intentions = [i for i in intentions if i not in ("express_anger", "threaten", "banter")]
            if "flirt" in ctx_low and "flirt" not in intentions:
                intentions.append("flirt")
            elif ("missed you" in low or "crazy" in low or "hot" in low) and "express_affection" not in intentions:
                intentions.append("express_affection")
        if is_urgent_danger_ctx:
            intentions = [i for i in intentions if i not in ("reject", "express_anger", "doubt", "banter")]
            if "warn" not in intentions:
                intentions.append("warn")
        if is_sarcastic_hurt_ctx and low.strip(" .!?") in ("fine", "whatever"):
            intentions = [i for i in intentions if i != "inform"]
            if "mock" not in intentions and ("sarcasm" in emotions_found or "passive" in ctx_low):
                intentions.append("mock")
            if "express_sadness" not in intentions and ("sad" in ctx_low or "hurt" in ctx_low):
                intentions.append("express_sadness")
            if "reject" not in intentions:
                intentions.append("reject")
        if "frustration" in emotions_found and low.strip(" .!?") == "fine" and not is_sarcastic_hurt_ctx:
            if "inform" not in intentions:
                intentions.append("inform")
            if "reject" in intentions:
                intentions = [i for i in intentions if i != "reject"]

        if "?" in text and "question" not in intentions:
            intentions.append("question")
        if is_playful_ctx and "insult" in intentions and not is_hostile_ctx:
            intentions = [i for i in intentions if i != "insult"]
            if "playfully_insult" not in intentions:
                intentions.append("playfully_insult")
            if "banter" not in intentions:
                intentions.append("banter")
        if not intentions:
            intentions.append("inform")

        # 3. Seven Independent Axes (NEVER collapsed into one scalar!)
        emo_intensity = max(emotions_found.values(), default=0)
        if "!" in text and emo_intensity == 0:
            emo_intensity = 1

        profanity_level = 0
        aggression = 0
        offensive_potential = 0
        sexual_explicitness = 0
        prof_categories: list[str] = []
        prof_function: str | None = None
        slur_warning = False
        notes: list[str] = []

        for expr in matched_expressions:
            ctx_fns = expr.get("context_functions") or []
            is_nonhostile_reading = bool(ctx_fns) and (is_playful_ctx or is_romantic_ctx or is_urgent_danger_ctx or "calm" in ctx_low) and not is_hostile_ctx
            profanity_level = max(profanity_level, int(expr.get("profanity_level", 0)))
            if not is_nonhostile_reading:
                aggression = max(aggression, int(expr.get("aggression", 0)))
                offensive_potential = max(offensive_potential, int(expr.get("offensive_potential", 0)))
            sexual_explicitness = max(sexual_explicitness, int(expr.get("sexual_explicitness", 0)))
            pcat = expr.get("profanity_category", "none")
            if pcat and pcat != "none" and pcat not in prof_categories:
                prof_categories.append(pcat)
            if expr.get("slur_harm_metadata", {}).get("is_identity_slur"):
                slur_warning = True

        # Additional lexical explicitness/aggression cues (independent of profanity!)
        if any(s in low for s in _EXPLICIT_ADULT_SIGNALS):
            sexual_explicitness = max(sexual_explicitness, 3 if "turn me on" in low or "naked" in low else 2)
        if is_hostile_ctx and not is_urgent_danger_ctx:
            aggression = max(aggression, 3)
            if "destroy" in low or "kill" in low or "sword" in low or "pay" in low:
                aggression = max(aggression, 4)
                emo_intensity = max(emo_intensity, 4)
                notes.append("High aggression/emotional intensity detected independently of profanity.")
        if is_urgent_danger_ctx:
            aggression = 0
            offensive_potential = 0
            emo_intensity = max(emo_intensity, 3)
            notes.append("Urgent danger evacuation context: high urgency/fear with zero personal hostility.")
        if is_vulnerable_ctx and not is_hostile_ctx:
            aggression = 0
            offensive_potential = 0
            notes.append("Vulnerable/grief/comfort context suppresses aggression.")

        # Context-dependent profanity function disambiguation!
        if profanity_level > 0:
            if "playful_profanity" in prof_categories or ("show_admiration" in intentions and not is_hostile_ctx):
                prof_function = "intensified_compliment"
                aggression = 0
                offensive_potential = min(offensive_potential, 1)
                notes.append("Profanity acts as a positive compliment intensifier with zero aggression.")
            elif is_playful_ctx and not is_hostile_ctx:
                prof_function = "playful_banter"
                aggression = min(aggression, 1)
                offensive_potential = min(offensive_potential, 1)
                notes.append("Playful friend context: profanity functions as non-hostile banter.")
            elif "threaten" in intentions:
                prof_function = "threat"
            elif is_hostile_ctx or "insult" in intentions:
                prof_function = "hostile_insult"
            else:
                prof_function = "surprise_or_frustration"
                aggression = min(aggression, 2)

        # Social Register
        if is_formal_ctx:
            social_register = "formal"
        elif sexual_explicitness >= 3:
            social_register = "explicit"
        elif sexual_explicitness >= 1 or (is_romantic_ctx and not non_romantic_hot):
            social_register = "romantic_intimate"
        elif is_urgent_danger_ctx:
            social_register = "urgent"
        elif profanity_level >= 3 and aggression >= 3:
            social_register = "profane_abusive"
        elif is_playful_ctx and not is_hostile_ctx:
            social_register = "casual_playful"
        elif profanity_level >= 2 or bool(tokens & _SLANG_SIGNALS):
            social_register = "slang_colloquial"
        elif is_sarcastic_hurt_ctx:
            social_register = "sarcastic_guarded"
        else:
            social_register = "conversational"

        # Directness
        if aggression >= 3 or "threaten" in intentions or "challenge" in intentions or "accuse" in intentions:
            directness = "confrontational"
        elif "sarcasm" in emotions_found or is_sarcastic_hurt_ctx or "never mind" in low or low.strip(" .!?") in ("fine", "whatever"):
            directness = "indirect" if (is_sarcastic_hurt_ctx or "sarcasm" in emotions_found or "never mind" in low or ("frustration" in emotions_found and low.strip(" .!?") == "fine")) else "neutral"
        elif "?" in text or "request" in intentions or "express_affection" in intentions or "warn" in intentions:
            directness = "direct"
        else:
            directness = "neutral"

        tone_tags: list[str] = []
        if "sarcasm" in emotions_found or is_sarcastic_hurt_ctx:
            tone_tags.append("sarcastic")
        if is_playful_ctx:
            tone_tags.append("playful")
        if is_romantic_ctx and not non_romantic_hot:
            tone_tags.append("romantic")
        if is_urgent_danger_ctx:
            tone_tags.append("urgent")
        if is_hostile_ctx and not is_urgent_danger_ctx:
            tone_tags.append("confrontational")
        if is_vulnerable_ctx:
            tone_tags.append("vulnerable")
        if is_formal_ctx:
            tone_tags.append("polite_formal")
        if not tone_tags:
            tone_tags.append("conversational")

        emo_list = [
            {"emotion": name, "intensity": level}
            for name, level in sorted(emotions_found.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        return PragmaticProfile(
            emotions=emo_list,
            intentions=intentions,
            tone=tone_tags,
            emotional_intensity=emo_intensity,
            aggression=aggression,
            profanity_level=profanity_level,
            offensive_potential=offensive_potential,
            sexual_explicitness=sexual_explicitness,
            social_register=social_register,
            directness=directness,
            profanity_categories=prof_categories,
            profanity_function=prof_function,
            slur_harm_warning=slur_warning,
            certainty=CertaintyState.INFERRED.value if (emo_list or matched_expressions or emotion_hint) else CertaintyState.UNKNOWN.value,
            notes=notes,
        )

    def lookup_relationship_rule(self, relation_type: str | None) -> dict[str, Any] | None:
        if not relation_type:
            return None
        key = relation_type.strip().lower().replace(" ", "_")
        if key in self._relationships:
            return self._relationships[key]
        for k, val in self._relationships.items():
            if key in k or k in key:
                return val
        return None

    def select_ladder_alternatives(
        self,
        pragmatics: PragmaticProfile,
        text: str,
        profanity_mode: str = "preserve",
        intensity_preference: str = "preserve",
    ) -> list[dict[str, Any]]:
        """Retrieve context-appropriate multi-level expression ladders and pick the calibrated target tier."""
        low = text.lower()
        selected: list[dict[str, Any]] = []
        is_playful = "playful" in pragmatics.tone and pragmatics.aggression <= 1
        is_urgent = pragmatics.social_register == "urgent" or ("urgent" in pragmatics.tone and pragmatics.aggression == 0)

        for ld in self._ladders:
            fn = ld["communicative_function"]
            match = False
            if fn == "telling_someone_to_stop_talking" and ("shut up" in low or "cut it out" in low or "stop talking" in low):
                match = True
            elif fn == "rejecting_nonsense_or_lies" and ("bullshit" in low or "nonsense" in low or "rubbish" in low):
                match = True
            elif fn == "reacting_to_setback_or_mistake" and ("damn" in low or "what the hell" in low or "messed up" in low):
                match = True
            elif fn == "telling_someone_to_leave_angrily" and ("fuck off" in low or "screw off" in low or ("get out" in low and not is_playful and not is_urgent)):
                match = True
            elif fn == "intensifying_admiration_or_compliment" and ("fucking awesome" in low or "sick" in low or "amazing" in low):
                match = True
            elif fn == "calling_out_a_stupid_mistake" and ("idiot" in low or "stupid" in low or ("crazy" in low and not is_playful and "romantic" not in pragmatics.tone) or "lose your mind" in low):
                match = True
            elif fn == "confronting_treachery" and ("betray" in low or "stab" in low or "how dare" in low or "cross the line" in low):
                match = True
            elif fn == "friendly_roasting_among_peers" and ("hopeless" in low or (("idiot" in low or "crazy" in low) and is_playful)):
                match = True
            if not match:
                continue

            target_lvl = pragmatics.profanity_level
            if is_playful and fn == "telling_someone_to_stop_talking":
                target_lvl = min(target_lvl, 1)
            elif pragmatics.aggression >= 3 and target_lvl < 2:
                target_lvl = 2
            elif pragmatics.emotional_intensity >= 3 and target_lvl == 0 and pragmatics.social_register != "formal":
                target_lvl = 1

            # Apply intensity_preference cleanly (softer steps down, stronger steps up within safe bounds)
            if intensity_preference == "softer":
                target_lvl = max(0, target_lvl - 1)
            elif intensity_preference == "stronger":
                target_lvl = min(4, target_lvl + 1)

            # Profanity mode hard-caps the tier so 'clean' is ALWAYS Level 0
            if profanity_mode == "clean":
                target_lvl = 0
            elif profanity_mode == "soften":
                target_lvl = max(0, min(1, target_lvl - 1))

            tier_cols = [
                ("level_0_clean", 0),
                ("level_1_mild_informal", 1),
                ("level_2_moderate_slang", 2),
                ("level_3_strong_profane", 3),
                ("level_4_harsh_explicit", 4),
                ("level_5_extreme_taboo", 5),
            ]
            chosen_col = tier_cols[min(target_lvl, len(tier_cols) - 1)][0]
            chosen_text = ld.get(chosen_col) or ld["level_2_moderate_slang"] or ld["level_0_clean"]
            selected.append(
                {
                    "ladder_id": ld["ladder_id"],
                    "communicative_function": fn,
                    "calibrated_level": target_lvl,
                    "profanity_mode": profanity_mode,
                    "intensity_preference": intensity_preference,
                    "recommended_realization": chosen_text,
                    "all_tiers": {col: ld.get(col) for col, _ in tier_cols if ld.get(col)},
                }
            )
        return selected
