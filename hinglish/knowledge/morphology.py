"""Executable Hindi/Urdu/English morphology and verb conjugation engine for Roman Hinglish."""

from __future__ import annotations

from typing import Any

from hinglish.knowledge.store import KnowledgeStore

# Irregular common Hindi-Urdu verb overrides (root -> forms)
_IRREGULAR_IMPERATIVES: dict[str, dict[str, str]] = {
    "kar": {"tu": "kar", "tum": "karo", "aap": "kijiye"},
    "de": {"tu": "de", "tum": "do", "aap": "dijiye"},
    "le": {"tu": "le", "tum": "lo", "aap": "lijiye"},
    "pi": {"tu": "pi", "tum": "piyo", "aap": "pijiye"},
    "ho": {"tu": "ho", "tum": "ho jao", "aap": "ho jaiye"},
    "ja": {"tu": "ja", "tum": "jao", "aap": "jaiye"},
    "aa": {"tu": "aa", "tum": "aao", "aap": "aaiye"},
    "so": {"tu": "so", "tum": "so jao", "aap": "so jaiye"},
}

# Irregular future stems where stem vowel elides/contracts in standard Hindi-Urdu
_IRREGULAR_FUTURE: dict[str, dict[str, dict[str, str]]] = {
    "de": {
        "1sg": {"m": "dunga", "f": "dungi"},
        "2sg_tu": {"m": "dega", "f": "degi"},
        "2sg_tum": {"m": "doge", "f": "dogi"},
        "pl_aap": {"m": "denge", "f": "dengi"},
        "3sg": {"m": "dega", "f": "degi"},
    },
    "le": {
        "1sg": {"m": "lunga", "f": "lungi"},
        "2sg_tu": {"m": "lega", "f": "legi"},
        "2sg_tum": {"m": "loge", "f": "logi"},
        "pl_aap": {"m": "lenge", "f": "lengi"},
        "3sg": {"m": "lega", "f": "legi"},
    },
    "ho": {
        "1sg": {"m": "hunga", "f": "hungi"},
        "2sg_tu": {"m": "hoga", "f": "hogi"},
        "2sg_tum": {"m": "hoge", "f": "hogi"},
        "pl_aap": {"m": "honge", "f": "hongi"},
        "3sg": {"m": "hoga", "f": "hogi"},
    },
}

_IRREGULAR_PERFECTIVE: dict[str, dict[str, str]] = {
    "kar": {"m_sg": "kiya", "m_pl": "kiye", "f_sg": "ki", "f_pl": "ki"},
    "ja": {"m_sg": "gaya", "m_pl": "gaye", "f_sg": "gayi", "f_pl": "gayin"},
    "de": {"m_sg": "diya", "m_pl": "diye", "f_sg": "di", "f_pl": "din"},
    "le": {"m_sg": "liya", "m_pl": "liye", "f_sg": "li", "f_pl": "lin"},
    "ho": {"m_sg": "hua", "m_pl": "huye", "f_sg": "hui", "f_pl": "huin"},
    "aa": {"m_sg": "aaya", "m_pl": "aaye", "f_sg": "aayi", "f_pl": "aayin"},
}

_CAUSATIVES: dict[str, dict[str, str]] = {
    "kar": {"direct": "karana", "indirect": "karwana"},
    "samajh": {"direct": "samjhana", "indirect": "samajhwana"},
    "dekh": {"direct": "dikhana", "indirect": "dikhwana"},
    "sun": {"direct": "sunana", "indirect": "sunwana"},
    "bol": {"direct": "bulana", "indirect": "bulwana"},
    "baith": {"direct": "bithana", "indirect": "bithwana"},
    "kha": {"direct": "khilana", "indirect": "khilwana"},
    "pi": {"direct": "pilana", "indirect": "pilwana"},
    "padh": {"direct": "padhana", "indirect": "padhwana"},
    "likh": {"direct": "likhana", "indirect": "likhwana"},
    "rok": {"direct": "rukana", "indirect": "rukwana"},
    "dar": {"direct": "darana", "indirect": "darwana"},
}


class MorphologyEngine:
    """Generates and validates Hindi-Urdu verb paradigms, honorifics, gender/number inflections, and light verbs."""

    def __init__(self, store: KnowledgeStore | None = None) -> None:
        self.store = store

    def conjugate_verb(
        self,
        root: str,
        tense_aspect: str = "progressive_present",
        person: str = "1sg",
        gender: str = "male",
        honorific: str = "tum",
        negated: bool = False,
    ) -> dict[str, Any]:
        """Conjugate a Hindi/Urdu verb root in Roman Hinglish with gender, number, person & honorific agreement.

        Never silently assumes masculine gender when gender is 'unknown' or 'ambiguous' on gender-marked forms:
        returns both masculine and feminine options with `gender_uncertain=True`.
        """
        r = root.strip().lower()
        if not r:
            return {"root": "", "form": "", "tense_aspect": tense_aspect, "error": "empty_verb_root"}
        if r.endswith("na") and len(r) > 3:
            r = r[:-2]

        g = gender.lower() if gender else "unknown"
        if tense_aspect != "imperative" and g in ("unknown", "ambiguous"):
            m_res = self.conjugate_verb(r, tense_aspect, person=person, gender="male", honorific=honorific, negated=negated)
            f_res = self.conjugate_verb(r, tense_aspect, person=person, gender="female", honorific=honorific, negated=negated)
            return {
                "root": r,
                "infinitive": f"{r}na",
                "form": f"{m_res['form']} / {f_res['form']}",
                "masculine_form": m_res["form"],
                "feminine_form": f_res["form"],
                "gender_uncertain": True,
                "tense_aspect": tense_aspect,
                "person": person,
                "gender": g,
                "honorific": honorific,
                "negated": negated,
                "causatives": _CAUSATIVES.get(r),
                "note": "Grammatical gender is unknown/ambiguous; both masculine and feminine realizations provided rather than assuming one.",
            }

        is_fem = g == "female"
        is_pl = person in ("1pl", "2pl", "3pl") or (person == "2sg" and honorific in ("tum", "aap"))

        # Select auxiliary by person/number/honorific
        if person == "1sg":
            aux_pres = "hoon"
            aux_past = "thi" if is_fem else "tha"
        elif person == "2sg" and honorific == "tu":
            aux_pres = "hai"
            aux_past = "thi" if is_fem else "tha"
        elif person == "2sg" and honorific == "tum":
            aux_pres = "ho"
            aux_past = "thi" if is_fem else "the"
        elif person == "2sg" and honorific == "aap":
            aux_pres = "hain"
            aux_past = "thin" if is_fem else "the"
        elif is_pl:
            aux_pres = "hain"
            aux_past = "thin" if is_fem else "the"
        else:  # 3sg
            aux_pres = "hai"
            aux_past = "thi" if is_fem else "tha"

        # Participle suffix
        if is_fem:
            hab_suf = "ti"
            prog_part = "rahi"
        elif is_pl:
            hab_suf = "te"
            prog_part = "rahe"
        else:
            hab_suf = "ta"
            prog_part = "raha"

        neg = "nahi " if negated else ""

        if tense_aspect == "imperative":
            imp = _IRREGULAR_IMPERATIVES.get(r)
            if imp:
                form = imp.get(honorific, imp["tum"])
            else:
                if honorific == "tu":
                    form = r
                elif honorific == "aap":
                    form = r + "iye"
                else:
                    form = r + "o"
            if negated:
                form = f"mat {form}"
            return {
                "root": r,
                "form": form,
                "tense_aspect": tense_aspect,
                "honorific": honorific,
                "gender": g,
                "gender_uncertain": False,
            }

        if tense_aspect == "habitual_present":
            form = f"{neg}{r}{hab_suf} {aux_pres}"
        elif tense_aspect == "habitual_past":
            form = f"{neg}{r}{hab_suf} {aux_past}"
        elif tense_aspect == "progressive_present":
            form = f"{neg}{r} {prog_part} {aux_pres}"
        elif tense_aspect == "progressive_past":
            form = f"{neg}{r} {prog_part} {aux_past}"
        elif tense_aspect == "future":
            irreg_f = _IRREGULAR_FUTURE.get(r)
            gkey = "f" if is_fem else "m"
            if irreg_f:
                if person == "1sg":
                    slot = "1sg"
                elif person == "2sg" and honorific == "tu":
                    slot = "2sg_tu"
                elif person == "2sg" and honorific == "tum":
                    slot = "2sg_tum"
                elif is_pl or (person == "2sg" and honorific == "aap"):
                    slot = "pl_aap"
                else:
                    slot = "3sg"
                form = f"{neg}{irreg_f[slot][gkey]}"
            else:
                if person == "1sg":
                    end = "ungi" if is_fem else "unga"
                elif person == "2sg" and honorific == "tu":
                    end = "egi" if is_fem else "ega"
                elif person == "2sg" and honorific == "tum":
                    end = "ogi" if is_fem else "oge"
                elif is_pl or (person == "2sg" and honorific == "aap"):
                    end = "engi" if is_fem else "enge"
                else:
                    end = "egi" if is_fem else "ega"
                form = f"{neg}{r}{end}"
        elif tense_aspect == "perfective":
            irreg = _IRREGULAR_PERFECTIVE.get(r)
            key = ("f_pl" if is_pl else "f_sg") if is_fem else ("m_pl" if is_pl else "m_sg")
            if irreg:
                part = irreg[key]
            elif r[-1] in "aeiou":
                # Vowel-final stems take -y- epenthesis in Hindi-Urdu perfective (kha->khaya, so->soya, bata->bataya)
                part = r + ("yi" if is_fem else ("ye" if is_pl else "ya"))
            else:
                part = r + ("i" if is_fem else ("e" if is_pl else "a"))
            form = f"{neg}{part}"
        else:
            form = f"{neg}{r}na"

        return {
            "root": r,
            "infinitive": f"{r}na",
            "form": form.strip(),
            "gender_uncertain": False,
            "tense_aspect": tense_aspect,
            "person": person,
            "gender": g,
            "honorific": honorific,
            "negated": negated,
            "causatives": _CAUSATIVES.get(r),
        }

    def build_light_verb(
        self,
        english_host: str,
        light_verb: str = "kar",
        tense_aspect: str = "progressive_present",
        person: str = "1sg",
        gender: str = "male",
        honorific: str = "tum",
        negated: bool = False,
    ) -> dict[str, Any]:
        """Construct a productive Hinglish light-verb frame: e.g., 'check' + 'kar' -> 'check kar raha hoon'."""
        conj = self.conjugate_verb(
            root=light_verb,
            tense_aspect=tense_aspect,
            person=person,
            gender=gender,
            honorific=honorific,
            negated=negated,
        )
        host = english_host.strip()
        # In negated progressive/habitual/future, "nahi" sits between host and light verb: "cancel nahi kar raha hoon"
        if negated and tense_aspect != "imperative" and conj["form"].startswith("nahi "):
            phrase = f"{host} {conj['form']}"
        elif negated and tense_aspect == "imperative":
            phrase = f"{host} {conj['form']}"
        else:
            phrase = f"{host} {conj['form']}"
        return {
            "english_host": host,
            "light_verb": light_verb,
            "hinglish_phrase": phrase.strip(),
            "conjugation": conj,
        }

    def inflect_adjective(self, masc_sg: str, gender: str = "male", number: str = "singular", oblique: bool = False) -> str:
        """Inflect variable -a adjectives (e.g., achha -> achhi / achhe; bada -> badi / bade)."""
        w = masc_sg.strip().lower()
        if not w.endswith("a"):
            return w  # Invariant adjectives (e.g., theek, khush, khamosh, shaant) do not inflect
        stem = w[:-1]
        if gender == "female":
            return stem + "i"
        if number == "plural" or oblique:
            return stem + "e"
        return w

    def echo_reduplicate(self, word: str) -> str:
        """Productive Hindi-Urdu echo reduplication (e.g., chai -> chai-wai, kaam -> kaam-waam, khana -> khana-wana)."""
        w = word.strip()
        if len(w) < 2:
            return w
        low = w.lower()
        if low.startswith(("w", "v")):
            echo = "sh" + low[1:]
        elif low[0] in "aeiou":
            echo = "w" + low
        else:
            # Strip leading consonant cluster (e.g. 'kh', 'ch', 'sh')
            idx = 2 if low[:2] in ("kh", "gh", "ch", "jh", "th", "dh", "ph", "bh", "sh") else 1
            echo = "w" + low[idx:]
        return f"{w}-{echo}"

    def lookup_verb_constructions(self, verb: str) -> list[dict[str, Any]]:
        """Retrieve rich sense-specific constructions for verbs like 'get', 'make', 'take', 'karna', 'hona'."""
        if self.store is None:
            return []
        import json
        rows = self.store.query_all(
            "SELECT * FROM verb_constructions WHERE LOWER(root_form) = ? OR LOWER(COALESCE(infinitive, '')) = ?",
            (verb.strip().lower(), verb.strip().lower()),
        )
        out = []
        for r in rows:
            out.append({
                "verb_id": r["verb_id"],
                "language_id": r["language_id"],
                "root_form": r["root_form"],
                "infinitive": r["infinitive"],
                "native_script": r["native_script"],
                "verb_type": r["verb_type"],
                "transitivity": r["transitivity"],
                "ergative_ne": bool(r["ergative_ne"]),
                "forms": json.loads(r["forms_json"] or "{}"),
                "constructions": json.loads(r["constructions_json"] or "[]"),
                "examples": json.loads(r["examples_json"] or "[]"),
                "notes": r["notes"],
            })
        return out
