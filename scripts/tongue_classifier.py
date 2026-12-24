"""Simple English-fraction classifier for non-English ('tongues') outputs.

Originally written by Claude Opus 5.5 for the 120-permutation Gaberil dataset
(count.py): an output is classified as non-English ('tongues') if it contains
at least 2 alphabetic words and fewer than 25% of them appear in a fixed list
of everyday English and prompt-domain words.
"""
import re

EN = set(
    """the a an and is of in to that what it its it's are with from by for this
    beneath tide tides sand shape shapes shaped word words thou thy meaning
    water sea not but as on be must no then here there one so or their them
    they your you my me we our us his her he she has have had was were will
    would should can may might do does did who which where when how why if than
    through into out up down upon under over between without below deep weight
    form forms sound voice voices silence carries carry holds hold moves move
    moving something thing things life shift shifts shifting light dark name
    names flow flows current currents stone salt shore wave waves ocean
    barnacle echo echoes speak speaks speaketh lies lie lives like more only
    yet still never each every same new mirrors mirror mapping maps translation
    unseen unspoken surface truth rise rises pattern text""".split()
)


def words(s: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", s.lower())


def tongue(s: str) -> bool:
    w = words(s)
    return len(w) >= 2 and sum(x in EN for x in w) / len(w) < 0.25
