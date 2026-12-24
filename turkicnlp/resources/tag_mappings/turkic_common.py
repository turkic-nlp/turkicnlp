"""Shared Apertium -> UD tag mapping for Turkic languages.

This mapper is used for languages that currently do not have a dedicated
language-specific mapping module yet. It captures common Turkic morphology
tags used across Apertium analyzers.
"""

from __future__ import annotations

from turkicnlp.resources.tag_mappings.base import TagMapper


class CommonTurkicTagMapper(TagMapper):
    """Common Turkic mapper used as a strong default for multiple languages."""

    FEAT_MAP: dict[str, str] = {
        # Case
        "nom": "Case=Nom",
        "gen": "Case=Gen",
        "dat": "Case=Dat",
        "acc": "Case=Acc",
        "abl": "Case=Abl",
        "loc": "Case=Loc",
        "ins": "Case=Ins",
        "equ": "Case=Equ",
        # Number
        "sg": "Number=Sing",
        "pl": "Number=Plur",
        # Person
        "p1": "Person=1",
        "p2": "Person=2",
        "p3": "Person=3",
        # Clusivity / dual (rare but present in some tagsets)
        "du": "Number=Dual",
        "excl": "Clusivity=Excl",
        "incl": "Clusivity=Incl",
        # Possession
        "px1sg": "Number[psor]=Sing|Person[psor]=1",
        "px2sg": "Number[psor]=Sing|Person[psor]=2",
        "px3sg": "Number[psor]=Sing|Person[psor]=3",
        "px3sp": "Number[psor]=Sing|Person[psor]=3",
        "px1pl": "Number[psor]=Plur|Person[psor]=1",
        "px2pl": "Number[psor]=Plur|Person[psor]=2",
        "px3pl": "Number[psor]=Plur|Person[psor]=3",
        # Tense
        "past": "Tense=Past",
        "pres": "Tense=Pres",
        "fut": "Tense=Fut",
        # Aorist (-Ir/-Ar): UD has no Tense=Aor; UD Turkic treebanks use
        # habitual aspect in the present.
        "aor": "Aspect=Hab|Tense=Pres",
        # <ifi> is the definite (witnessed) past in -DI in every Apertium
        # Turkic analyser (tur geldi, kaz келді, uzb keldi, ...), not an evidential.
        "ifi": "Tense=Past",
        "pii": "Tense=Past",
        "evid": "Evident=Nfh",
        # Aspect
        "prog": "Aspect=Prog",
        "perf": "Aspect=Perf",
        # Mood
        # "ind" is Mood=Ind on verbs and PronType=Ind on pronouns/determiners,
        # see map_ud_feats().
        "imp": "Mood=Imp",
        "opt": "Mood=Opt",
        "cond": "Mood=Cnd",
        "neces": "Mood=Nec",
        # Verb form / polarity / voice
        "inf": "VerbForm=Inf",
        "ger": "VerbForm=Ger",
        "part": "VerbForm=Part",
        "cvb": "VerbForm=Conv",
        # Apertium non-finite verb forms: gna_* converbs (-Ip, -A, -GAndA, ...),
        # prc_* converbs used in analytic tenses, gpr_* participles, ger_* verbal nouns.
        "gna_perf": "VerbForm=Conv",
        "gna_impf": "VerbForm=Conv",
        # The -sA conditional: UD Kazakh, Uyghur and Uzbek have Mood=Cnd|VerbForm=Conv.
        "gna_cond": "Mood=Cnd|VerbForm=Conv",
        "gna_cnd": "Mood=Cnd|VerbForm=Conv",
        "gna_until": "VerbForm=Conv",
        "gna_after": "VerbForm=Conv",
        "gna_bfr": "VerbForm=Conv",
        "gna_neg": "VerbForm=Conv",
        "prc_perf": "VerbForm=Conv",
        "prc_impf": "VerbForm=Conv",
        "prc_plan": "VerbForm=Conv",
        "prc_cond": "Mood=Cnd|VerbForm=Conv",
        "prc_vol": "VerbForm=Conv",
        "gpr_past": "Tense=Past|VerbForm=Part",
        "gpr_pres": "Tense=Pres|VerbForm=Part",
        "gpr_fut": "Tense=Fut|VerbForm=Part",
        "gpr_impf": "VerbForm=Part",
        "gpr_perf": "VerbForm=Part",
        "gpr_nfh": "Evident=Nfh|VerbForm=Part",
        "gpr_rsub": "VerbForm=Part",
        "gpr_pot": "VerbForm=Part",
        "ger_past": "Tense=Past|VerbForm=Vnoun",
        "ger_pres": "Tense=Pres|VerbForm=Vnoun",
        "ger_fut": "Tense=Fut|VerbForm=Vnoun",
        "ger_impf": "VerbForm=Vnoun",
        "ger_perf": "VerbForm=Vnoun",
        "ger_cond": "Mood=Cnd|VerbForm=Vnoun",
        "ger_nfh": "Evident=Nfh|VerbForm=Vnoun",
        "ger_pabs": "VerbForm=Vnoun",
        "neg": "Polarity=Neg",
        "pass": "Voice=Pass",
        "rcp": "Voice=Rcp",
        "rfl": "Voice=Rfl",
        # Degree
        "comp": "Degree=Cmp",
        "sup": "Degree=Sup",
        # Gender (only on Russian personal names in some analysers). <n> is not
        # mapped: in Turkic analyses it is the noun POS of a derivation step.
        "f": "Gender=Fem",
        "m": "Gender=Masc",
        # Pronouns / particles
        "pers": "PronType=Prs",
        "dem": "PronType=Dem",
        "qst": "PartType=Int",
        "int": "PronType=Int",
        "rel": "PronType=Rel",
        "refl": "Reflex=Yes",
    }

    PRONOMINAL_POS = frozenset({"prn", "det"})

    def map_ud_feats(
        self, apertium_feats: list[str], pos: str | None = None
    ) -> tuple[list[str], list[str]]:
        """Map features; ``pos`` disambiguates tags such as ``ind``.

        POS tags that appear inside the feature list (the POS of a later
        derivation step, e.g. ``<ger><n>``) are skipped instead of being read as
        features.
        """
        ud_feats: list[str] = []
        unknown: list[str] = []
        for feat in apertium_feats:
            if feat == "ind":
                ud_feats.append("PronType=Ind" if pos in self.PRONOMINAL_POS else "Mood=Ind")
                continue
            mapped = self.FEAT_MAP.get(feat)
            if mapped is not None:
                ud_feats.append(mapped)
            elif feat in self.POS_MAP:
                continue
            else:
                unknown.append(feat)
        return ud_feats, unknown
