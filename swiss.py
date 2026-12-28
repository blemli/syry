#!/usr/bin/env python3
"""swiss names the german model has never heard, spelled with words it knows:
rüegg -> rück · bühlmann -> bühl mann · waldvogel -> wald vogel · and what cannot be split: a word that sounds alike
./swiss.py rüegg zgraggen = try some"""
import collections
import difflib
import itertools
import re
import click

SPELLED = [("y", "i"), ("ue", "ü"), ("ae", "ä"), ("oe", "ö"), ("üe", "ü"), ("ie", "i"), ("gg", "ck"), ("gg", "g"), ("ck", "k"), ("tz", "z"),
           ("th", "t"), ("ph", "f"), ("dt", "t"), ("ss", "ß"), ("c", "k"), ("v", "f"), ("ey", "ei"), ("ay", "ei"), ("ai", "ei"),
           ("ll", "l"), ("tt", "t"), ("nn", "n"), ("mm", "m"), ("ff", "f"), ("rr", "r"), ("pp", "p")]  # swiss habit -> what a german writes
DIALECT = [("mann", "me"), ("mann", "ma"), ("au", "u"), ("ei", "i"), ("eu", "ü"), ("äu", "ü")]  # büelme, huser, wiss, hüsler
SHORT = re.compile("[bdfghklmnprstwz][aeiouäöü]|er|el|en|in|ig")  # two-letter pieces that are spoken as a syllable, not spelled out

_alike = None  # sound -> the model's words that sound like it


def spellings(word, words, most=3):
    """up to `most` ways to say the word with words the model knows, the closest first. [] = none found"""
    if word in words: return [word]
    if len(word) < 3: return []
    variants = _variants(word, SPELLED) + _variants(word, SPELLED + DIALECT)
    pieces = lambda candidates, *how: [" ".join(parts) for parts in filter(None, (_split(c, words, *how) for c in candidates))]
    found = [v for v in variants if v in words] + pieces([word])  # the closest first, and only as far down as needed:
    found = found or pieces(variants) or _sounding_like(word, words) or pieces([word] + variants, 4, 2)  # ... the last resort: syllables
    return list(dict.fromkeys(found))[:most]


def _variants(word, rules):
    """the word with one or two of the rules applied"""
    fit = [rule for rule in rules if rule[0] in word]
    once = [word.replace(a, b) for a, b in fit]
    twice = [word.replace(a, b).replace(c, d) for (a, b), (c, d) in itertools.combinations(fit, 2)]
    return [v for v in dict.fromkeys(once + twice) if v != word]


def _split(word, words, parts=3, shortest=3):
    """waldvogel -> [wald, vogel]: the fewest pieces the model knows"""
    piece = lambda p: p in words and (len(p) >= 3 or (len(p) >= shortest and SHORT.fullmatch(p)))
    if piece(word): return [word]
    best = None
    for cut in range(len(word) - shortest, shortest - 1, -1) if parts > 1 else []:
        rest = piece(word[:cut]) and _split(word[cut:], words, parts - 1, shortest)
        if rest and (best is None or len(rest) + 1 < len(best)): best = [word[:cut]] + rest
    return best


def _sounding_like(word, words, least=0.7):
    """the model's words with the same sound (kölner phonetik) and nearly the same letters"""
    global _alike
    if _alike is None:
        _alike = collections.defaultdict(list)
        for known in words:
            if known.isalpha() and len(known) > 2: _alike[sound(known)].append(known)
    plain = _plain(word)
    near = [(difflib.SequenceMatcher(None, plain, _plain(known)).ratio(), known) for known in _alike[sound(word)]
            if sound(known[0]) == sound(word[0]) and _vowels(known) == _vowels(word)]
    return [known for score, known in sorted(near, reverse=True) if score >= least][:2]


def _plain(word):
    """one spelling for everything that sounds the same: weiss, weiß, wyss -> weis, weis, wis"""
    for a, b in SPELLED: word = word.replace(a, b)
    return re.sub(r"(.)\1", r"\1", word.replace("ß", "s"))


def _vowels(word):
    """the vowels in order: a sound-alike has to keep them. reto -> e o, so not 'rett'"""
    return re.findall("ei|eu|au|[aeiouäöü]", re.sub(r"([aeiouäöü])\1", r"\1", _plain(word).replace("äu", "eu").replace("ou", "u")))


def sound(word):
    """kölner phonetik: words that sound alike in german get the same digits. müller, mueller, miller -> 657"""
    word = re.sub("[^a-z]", "", word.lower().translate(str.maketrans("äöüß", "aous")))
    digits = []
    for i, letter in enumerate(word):
        before, after = word[i - 1] if i else "", word[i + 1:i + 2]
        if letter in "aeijouy": digit = "0"
        elif letter == "h": continue
        elif letter == "b" or (letter == "p" and after != "h"): digit = "1"
        elif letter in "dt": digit = "8" if after in "csz" and after else "2"
        elif letter in "fvw" or (letter == "p" and after == "h"): digit = "3"
        elif letter in "gkq": digit = "4"
        elif letter == "c":
            if i == 0: digit = "4" if after in "ahkloqrux" and after else "8"
            else: digit = "4" if after in "ahkoqux" and after and before not in "sz" else "8"
        elif letter == "x": digit = "48" if before not in "ckq" or not before else "8"
        elif letter == "l": digit = "5"
        elif letter in "mn": digit = "6"
        elif letter == "r": digit = "7"
        else: digit = "8"  # s, z
        digits.append(digit)
    code = re.sub(r"(.)\1+", r"\1", "".join(digits))
    return code[:1] + code[1:].replace("0", "")


@click.command(help=__doc__)
@click.argument("names", nargs=-1)
def main(names):
    import microphone
    for name in names: print(name, "->", spellings(name.lower(), microphone.vocabulary()) or "no idea: teach it in the settings")


if __name__ == "__main__":
    main()
