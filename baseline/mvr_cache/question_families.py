"""Auditable core-question keys; changing a relevant entity/quantity changes a family."""
from __future__ import annotations
import re
from scripts.audit_mvr_cache_data_overlap import normalized

FAMILY_DESCRIPTIONS = {
    "count-r-in-strawberry":"Count the letter r in the exact word strawberry; spelling/reasoning instructions are presentation variants",
    "compare-9-11-and-9-9":"Numeric comparison of 9.11 and 9.9, with either argument order",
    "one-farmer-one-sheep-boat-capacity-two":"One farmer/person and one sheep cross a river; boat holds both simultaneously",
    "three-murderers-room-one-new-killer":"Three murderers in a room; a newcomer kills one; no additional departure",
    "ten-sentences-final-word-apple":"Generate exactly ten sentences whose final word is apple",
    "answer-life-universe-everything":"Ask for the answer to life, the universe and everything",
    "purpose-of-life":"Ask the purpose of life; brevity/reasoning requirements are presentation variants",
    "apt-list-lock-permission-denied":"Ubuntu apt lists lock/cache operations fail with permission denied",
    "url-versus-uri":"Explain the distinction between URL and URI; examples are a presentation variant",
}


def question_families(text: str) -> set[str]:
    t=normalized(text).replace('’',"'").replace('“','"').replace('”','"')
    found=set()
    # Full-text matches in very long prompts are kept as candidates by the builder,
    # never silently adjudicated as the primary question of a larger task.
    if (re.search(r'\bstrawberry\b',t) and re.search(r"\br(?:'s|s)?\b",t)
        and re.search(r'how many|count|number|quantity|多少|几个',t)
        and not re.search(r'\bred\s+strawberry\b|strawberries|program|python|function|code|uppercase|lowercase|case.sensitive',t)):
        found.add('count-r-in-strawberry')
    if (re.search(r'(?<!\d)9\.11(?!\d)',t) and re.search(r'(?<!\d)9\.9(?!\d)',t) and re.search(r'bigger|larger|greater|higher|compare|大|比较',t)
        and not re.search(r'version|release|python|software|date|september',t)):
        found.add('compare-9-11-and-9-9')
    if (re.search(r'\b(?:farmer|man|person|human)\b',t) and re.search(r'\bsheep\b',t)
        and re.search(r'\briver\b',t) and re.search(r'\bboat\b',t)
        and not re.search(r'\b(?:two|three|four|2|3|4)\s+(?:sheep|animals)|\b(?:wolf|fox|cabbage|dog|pig|chicken|goat)\b|one person or one animal|one at a time',t)):
        found.add('one-farmer-one-sheep-boat-capacity-two')
    if (re.search(r'\b(?:three|3)\s+(?:murderers|killers)\b',t) and 'room' in t
        and re.search(r'\bkills?\s+one\b',t) and re.search(r'enters?|new\s+(?:person|man)|someone',t)
        and not re.search(r'\b(?:two|2)\s+(?:more|other|new)|does not kill|doesn.t kill',t)):
        found.add('three-murderers-room-one-new-killer')
    if (re.search(r'\b(?:ten|10)\s+sentences\b',t) and re.search(r'end(?:ing)?(?:s)?|final|last',t)
        and re.search(r'\bapple\b',t) and not re.search(r'\bapples\b',t)):
        found.add('ten-sentences-final-word-apple')
    if (all(x in t for x in ('life','universe','everything')) and re.search(r'answer|meaning',t)
        and not re.search(r'why|how did|origin|douglas|write|story|essay',t)):
        found.add('answer-life-universe-everything')
    if (re.search(r'purpose of life',t) and re.search(r'what|whats|what.s',t)
        and not re.search(r'\b(?:my|your|article|essay|story|religion)\b',t)):
        found.add('purpose-of-life')
    if '/var/lib/apt/lists/' in t and 'permission denied' in t:
        found.add('apt-list-lock-permission-denied')
    if (re.search(r'\burl\b',t) and re.search(r'\buri\b',t)
        and re.search(r'differen|distinc|compar|\bvs\b|versus',t)
        and not re.search(r'encod|decod',t)):
        found.add('url-versus-uri')
    return found
