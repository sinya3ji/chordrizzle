"""One list of faults for a playable phrase, the same for rules and models."""
from render.perform import perform, perform_bass
from rulegen.limits import bass_problems, problems, stats


def faults(phrase, with_bass=None):
    """Names of the broken limits. with_bass: the phrase should have a bass line (default: if it has one)."""
    if sum(n.voice == "melody" for n in phrase["notes"]) < 2:
        return ["no melody"]
    piano = perform(phrase)[0]
    found = problems(stats(phrase, piano))
    if phrase.get("bass"):
        found += bass_problems(phrase, piano, perform_bass(phrase))
    elif with_bass:
        found.append("no bass")
    return found
