#!/usr/bin/env python3
"""kurt's phonebook: who can be called, and what one may say for it.
./phonebook.py = who is callable how, and who needs to be taught (settings page)"""
import collections
import difflib
import math
import os
import re
import threading
import time
import io
import unicodedata
from urllib.parse import urljoin
import click
import defusedxml.ElementTree as ET  # kurt's xml comes over the network: no entity tricks
import requests
from icecream import ic
from logli import error, warning
import microphone
import history
import swiss
from config import config

CACHE = os.path.expanduser("~/.cache/syry/phonebook.xml")  # kurt away: the copy from last time
EVERY = 600                                                # seconds between two looks at kurt
KINDS = ["phoneWork", "phonePrivate", "mobileWork", "mobilePrivate"]  # kurt's names for them, in kurt's order
SAID = {"handy": "mobile", "natel": "mobile", "mobil": "mobile", "privat": "Private", "geschäft": "Work", "büro": "Work"}  # "anna handy"
FIRMS = {"gmbh", "ag", "sa", "sarl", "kg", "kig", "co", "verein", "stiftung", "genossenschaft"}
MOBILE = re.compile(r"(\+41|0041|0)7[4-9]")
NUMBER = re.compile(r"[+\d][\d\s/()-]+")

Contact = collections.namedtuple("Contact", "name person firm numbers")  # numbers: {kind: number}
Who = collections.namedtuple("Who", "name number")

_direct = requests.Session()
_direct.trust_env = False  # kurt is in the lan: never through a proxy
fresh = True     # kurt answered the last time
people = []      # every Contact
phrases = {}     # what can be said -> (Contact, None) or (Who, None) for an alias to a bare number
unsayable = {}   # name -> the words the model has no spelling for
unclear = {}     # phrase -> the names it could mean
_made_from = None


def open():
    """read kurt's phonebook now, and again every 10 minutes or when the settings change"""
    refresh()
    threading.Thread(target=_keep_fresh, daemon=True).start()


def find(heard):
    """the one who was meant, if the model is sure enough. heard: per utterance [(words, score), ...]"""
    often = history.weights()
    best = None
    for guesses in heard:
        ranked = _rank(guesses, often)
        if not ranked or ranked[0][1] is None: continue  # nothing, or most likely something else
        ic([(round(p, 2), who.name if who else "?") for p, who in ranked[:3]])
        if best and best[1] != ranked[0][1]: return None  # two different people in one breath
        best = max(best or ranked[0], ranked[0], key=lambda r: r[0])
    return best[1] if best and best[0] >= config()["sure"] else None


def renew():
    """three clicks: kurt asks cashctrl now (his /refresh), then his names are read again"""
    try: _direct.get(urljoin(config()["kurt"], "/refresh"), timeout=20).raise_for_status()
    except Exception as e: warning("kurt", e)
    refresh()


def understand(words):
    """'ruf anna meier handy an' -> Who(Anna Meier, her mobile). None: that is nobody"""
    words = words.split()
    if words[:1] == ["ruf"]: words = words[1:]
    if words[-1:] in (["an"], ["anrufen"]): words = words[:-1]
    kind = SAID.get(words[-1]) if len(words) > 1 else None
    whom = phrases.get(_nearly(" ".join(words[:-1] if kind else words)))
    if not whom: return None
    if isinstance(whom, Who): return None if kind else whom
    number = number_of(whom, kind)
    return Who(whom.name, number) if number else None


def _nearly(said):
    """vosk may mix the pieces of two phrases ('ri to fischer'): take the phrase that is nearly it, if only one person is that near"""
    if said in phrases: return said
    near = difflib.get_close_matches(said, list(phrases), n=3, cutoff=0.85)
    return near[0] if near and len({_first_number(phrases[phrase]) for phrase in near}) == 1 else None


def number_of(contact, kind=None):
    """the first number in the order of the settings; kind = mobile, Private or Work when it was said"""
    for wanted in list(config()["numbers"]) + KINDS:
        if wanted in contact.numbers and (kind is None or kind in wanted): return contact.numbers[wanted]


def _rank(guesses, often):
    """vosk's guesses -> [(probability, Who or None)], the most likely first. several phrases for one number count together,
    and who is called often gets ahead when two sound alike (history.py)"""
    if not guesses: return []
    top = max(score for _, score in guesses)
    heard = collections.defaultdict(float)
    for words, score in guesses:
        heard[understand(words) if "[unk]" not in words else None] += math.exp((score - top) / config().get("temperature", 1.0))
    weighed = {who: p * (1 + often.get(dialable(who.number), 0) if who else 1) for who, p in heard.items()}
    total = sum(weighed.values())
    return sorted(((p / total, who) for who, p in weighed.items()), key=lambda r: -r[0])


def refresh():
    """kurt's names -> everything that can be said -> the microphone expects exactly that"""
    global people, phrases, unsayable, unclear, _made_from
    people = parse(fetch())
    words = microphone.vocabulary()
    ways = collections.defaultdict(list)  # phrase -> [(how direct, whom)]
    unsayable = {}

    def add(rank, saying, whom):
        spelled = [swiss.spellings(word, words) for word in normal(saying).split()]
        missing = [word for word, found in zip(normal(saying).split(), spelled) if not found]
        if missing: return unsayable.setdefault(whom.name, set()).update(missing) if rank else None
        for phrase in _combine(spelled): ways[phrase].append((rank, whom))

    by_name = {normal(c.name): c for c in people} | {normal(c.person): c for c in people if c.person}
    for c in people:
        first, _, last = normal(c.person or "").partition(" ")
        if c.person: add(1, c.person, c)
        if last:
            add(1, last + " " + first, c)
            add(3, first, c)                                  # the first name alone, when nobody shares it
            for title in ("herr", "frau"): add(3, title + " " + last, c)
        elif not first: add(1, _without_form(c.firm), c)      # a firm without a person
        if c.person and c.firm: add(2, _without_form(c.firm), c)   # the person's firm, when it has no entry of its own
    for alias in config()["aliases"]:
        means = alias.get("means", "").strip()
        whom = Who(alias["say"], means) if NUMBER.fullmatch(means) else by_name.get(normal(means))
        if whom: add(0, alias["say"], whom)
        else: warning("alias for nobody", alias)
    unsayable = {name: sorted(missing) for name, missing in unsayable.items() if not any(whom.name == name for said in ways.values() for rank, whom in said if rank <= 1)}

    phrases, unclear = {}, {}
    for phrase, said in ways.items():
        closest = [whom for rank, whom in said if rank == min(r for r, _ in said)]
        same = len({_first_number(whom) for whom in closest}) == 1 or len({normal(getattr(whom, "person", "") or whom.name) for whom in closest}) == 1
        if same: phrases[phrase] = closest[0]  # one number, or kurt has the same person twice: the first entry
        else: unclear[phrase] = sorted({whom.name for whom in closest})
    microphone.expect(_everything_sayable())
    _made_from = _source()
    ic(len(people), len(phrases), unsayable, unclear)


def _everything_sayable():
    """every phrase, also as 'ruf ... an', '... anrufen', and with 'handy', 'privat', 'geschäft' behind it where there is such a number"""
    sayable = []
    for phrase, whom in phrases.items():
        kinds = [""] + ([" " + word for word, kind in SAID.items() if number_of(whom, kind)] if isinstance(whom, Contact) and len(whom.numbers) > 1 else [])
        for kind in kinds: sayable += [phrase + kind, "ruf " + phrase + kind + " an", phrase + kind + " anrufen"]
    return sayable


def _combine(spelled, most=4):
    """[[reto, re to], [fischer]] -> reto fischer, re to fischer"""
    out = [""]
    for ways_to_say in spelled: out = [(a + " " + b).strip() for a in out for b in ways_to_say][:most]
    return out


def _first_number(whom):
    return dialable(whom.number if isinstance(whom, Who) else number_of(whom))


def _without_form(firm):
    return " ".join(word for word in normal(firm).split() if word not in FIRMS)


def _source():
    return (config()["kurt"], str(config()["aliases"]))


def _keep_fresh():
    asked = time.monotonic()
    while True:
        time.sleep(3)
        if _source() != _made_from or time.monotonic() - asked > EVERY:
            asked = time.monotonic()
            try: refresh()
            except Exception as e: error("phonebook", e)


def fetch():
    """kurt's xml. kurt does not answer: the copy from last time"""
    global fresh
    try:
        answer = _direct.get(config()["kurt"], timeout=5)
        answer.raise_for_status()
        answer.encoding = "utf-8"
        parse(answer.text)  # broken xml must not replace a good copy
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with io.open(CACHE + ".tmp", "w", encoding="utf-8") as f: f.write(answer.text)
        os.replace(CACHE + ".tmp", CACHE)
        if not fresh: ic("kurt answers again")
        fresh = True
    except Exception as e:
        warning("kurt", e)
        fresh = False
    return cached()


def cached():
    try: return io.open(CACHE, encoding="utf-8").read()
    except OSError: return "<nobody/>"


def parse(xml):
    """yealink phonebook xml -> [Contact]. 'Anna Meier, Muster AG' = person, firm. 'Muster GmbH' = a firm"""
    found = []
    for entry in ET.fromstring(xml).iter("DirectoryEntry"):
        name = " ".join((entry.findtext("Name") or "").split())
        numbers = _kinds([(phone.get("label"), phone.text.strip()) for phone in entry.findall("Telephone") if (phone.text or "").strip()])
        if not name or not numbers: continue
        person, _, firm = (part.strip() for part in name.partition(","))
        if not firm and FIRMS & set(normal(person).split()): person, firm = "", person
        found.append(Contact(name, person, firm, numbers))
    return found


def _kinds(numbers):
    """which number is which. kurt does not say (yet: a label on <Telephone> would), so: a 07x number is a mobile,
    and of two alike the first is work, the second private - that is kurt's order"""
    kinds = {}
    for label, number in numbers:
        guesses = [label] if label in KINDS else ["mobileWork", "mobilePrivate"] if MOBILE.match(number) else ["phoneWork", "phonePrivate"]
        for kind in guesses:
            if kind not in kinds:
                kinds[kind] = number
                break
    return kinds


def normal(text):
    """'Dr. Hans-Peter Müller' -> 'dr hans peter müller'"""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[-_/.,()&+']", " ", text)
    return " ".join(re.sub(r"[^\w ]|\d", "", text).split())


def dialable(number):
    """'+41 79 123 45 67' -> '0041791234567'"""
    number = number.strip()
    return re.sub(r"\D", "", "00" + number[1:] if number.startswith("+") else number)


@click.command(help=__doc__)
def main():
    refresh()
    print(f"\n{len(people)} in kurt's phonebook{'' if fresh else ' (kurt does not answer: the copy from last time)'}. say:")
    for phrase, whom in sorted(phrases.items()): print(f"  {phrase:<34} {whom.name}  {_first_number(whom)}")
    if unsayable: print("\nnot callable by name: the model has no spelling for these words. teach them on the settings page")
    for name, missing in sorted(unsayable.items()): print(f"  {name:<34} {', '.join(missing)}")
    if unclear: print("\nleft out, could mean several:")
    for phrase, names in sorted(unclear.items()): print(f"  {phrase:<34} {' / '.join(names)}")


if __name__ == "__main__":
    main()
