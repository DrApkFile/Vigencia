from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class RelationKind:
    label: str
    meaning: str
    question_templates: tuple[str, ...]


RELATION_KINDS: Final = (
    RelationKind(
        "sports_team",
        "the subject played for, belonged to or was signed by a sports team or club (including national teams)",
        (
            "Which team did {subject} play for {time}?",
            "{subject} played for which team {time}?",
            "Which team did the player {subject} belong to {time}?",
        ),
    ),
    RelationKind(
        "position_held",
        "the subject held a position, office, post, seat or role",
        (
            "What was the position of {subject} {time}?",
            "Which position did {subject} hold {time}?",
            "{subject} took which position {time}?",
            "What position did {subject} take {time}?",
        ),
    ),
    RelationKind(
        "employer",
        "the subject worked for or was employed by an organisation",
        (
            "What was the name of the employer {subject} work for {time}?",
            "Which employer did {subject} work for {time}?",
            "{subject} was an employee for whom {time}?",
            "Who did {subject} work for {time}?",
        ),
    ),
    RelationKind(
        "educated_at",
        "the subject studied at or attended a school, college or university",
        (
            "Where was {subject} educated {time}?",
            "{subject} went to which school {time}?",
            "Which school did {subject} go to {time}?",
        ),
    ),
    RelationKind(
        "head",
        "the person who chaired, headed, directed, managed, presided over or held the office of the subject "
        "(an organisation, place or post)",
        (
            "Who was the head of {subject} {time}?",
            "Who was the chair of {subject} {time}?",
            "Who was in charge of {subject} {time}?",
            "{subject} was managed or directed by whom {time}?",
            "Who was the director or manager of {subject} {time}?",
            "Who was the chief executive officer of {subject} {time}?",
            "Who was the office holder of {subject} {time}?",
            "Who was the president of {subject} {time}?",
            "Who was the rector of {subject} {time}?",
        ),
    ),
    RelationKind(
        "spouse",
        "the subject was married to a person",
        ("Who was {subject} 's spouse {time}?", "Who was the spouse of {subject} {time}?"),
    ),
    RelationKind(
        "official_name",
        "the subject was officially named or called something",
        (
            "{subject} was officially named what {time}?",
            "What was the official name of {subject} {time}?",
            "What was the name of {subject} {time}?",
        ),
    ),
    RelationKind(
        "political_party",
        "the subject was a member of a political party",
        (
            "Which political party did {subject} belong to {time}?",
            "Which party was {subject} a member of {time}?",
        ),
    ),
    RelationKind(
        "member_of",
        "the subject was a member of an organisation, association or group (not a political party or sports team)",
        (
            "What organization or association or team did {subject} join {time}?",
            "{subject} became a member of what organization or association {time}?",
        ),
    ),
    RelationKind(
        "owned_by",
        "the subject was owned by a person or organisation, or was a subsidiary of a parent organisation",
        (
            "{subject} was owned by whom {time}?",
            "Who was the owner of {subject} {time}?",
            "Who owned {subject} {time}?",
            "Which organization owned {subject} {time}?",
        ),
    ),
    RelationKind(
        "residence",
        "the subject lived in a place",
        ("Where did {subject} live {time}?", "What was the residence of {subject} {time}?"),
    ),
    RelationKind(
        "work_location",
        "the subject worked in a place",
        (
            "Where did {subject} work {time}?",
            "{subject} worked in  which location {time}?",
            "{subject} worked in which location {time}?",
            "What was the working location for {subject} {time}?",
        ),
    ),
    RelationKind(
        "coach_of_team",
        "the subject (a person) coached or managed a sports team",
        ("{subject} was the coach of which team {time}?", "Which team was coached by {subject} {time}?"),
    ),
    RelationKind(
        "head_coach",
        "the person who was head coach or manager of the subject (a sports team)",
        ("Who was the head coach of the team {subject} {time}?", "Who coached the team {subject} {time}?"),
    ),
    RelationKind(
        "title",
        "a title, rank or noble title conferred on the subject",
        ("Which title was conferred to {subject} {time}?", "What was the noble title of {subject} {time}?"),
    ),
    RelationKind(
        "country",
        "the country the subject belonged to or was part of",
        ("Which country did {subject} belong to {time}?",),
    ),
    RelationKind(
        "citizenship",
        "the subject's citizenship",
        ("What citizenship did {subject} hold {time}?",),
    ),
    RelationKind(
        "location",
        "where the subject was located, took place or had its headquarters",
        (
            "Where was {subject} located {time}?",
            "Where was {subject} taking place {time}?",
            "{subject} took place in which location {time}?",
            "The headquarter of {subject} was located in where {time}?",
        ),
    ),
    RelationKind(
        "operator",
        "who operated the subject, or what the subject operated",
        (
            "What operated {subject} {time}?",
            "What was the operator of {subject} {time}?",
            "{subject} was operated by what {time}?",
        ),
    ),
    RelationKind(
        "heritage_designation",
        "a heritage designation or listing of the subject",
        ("Which site was the heritage designation of {subject} {time}?",),
    ),
    RelationKind(
        "commander",
        "the person who commanded the subject (a military unit, ship or force)",
        ("Who was the commander of {subject} {time}?", "Who commanded {subject} {time}?"),
    ),
    RelationKind(
        "presenter",
        "the person who presented or hosted the subject (a show or programme)",
        ("{subject} was presented by whom {time}?", "Who was the presenter of {subject} {time}?"),
    ),
    RelationKind(
        "military_branch",
        "the military branch the subject served in",
        ("Which military brach did {subject} belong to {time}?", "What was the military branch of {subject} {time}?"),
    ),
    RelationKind(
        "capital",
        "the capital of the subject, or what the subject was the capital of",
        ("What was the capital of {subject} {time}?", "{subject} was the capital of what {time}?"),
    ),
    RelationKind("league", "the league the subject played in", ("Which league did {subject} play for {time}?",)),
    RelationKind("home_venue", "the home venue of the subject", ("What was the home venue of {subject} {time}?",)),
    RelationKind(
        "place_of_detention",
        "where the subject was imprisoned or detained",
        ("What was the place of detention for {subject} {time}?",),
    ),
    RelationKind("named_after", "what the subject was named after", ("{subject} was named after what {time}?",)),
    RelationKind("editor", "the editor of the subject", ("{subject} was edited by whom {time}?",)),
    RelationKind("award", "an award the subject received", ("What award was endowed to {subject} {time}?",)),
    RelationKind(
        "occupation",
        "the subject's occupation",
        ("What was the occupation of {subject} {time}?", "What was {subject} 's occupation {time}?"),
    ),
    RelationKind(
        "affiliation", "an organisation the subject was affiliated with", ("What was {subject} afflicted to {time}?",)
    ),
    RelationKind(
        "significant_event",
        "a significant event happening to or in the subject",
        ("What significant event was going on in {subject} {time}?",),
    ),
    RelationKind("sport", "a sport the subject took part in", ("What sport did {subject} participate {time}?",)),
    RelationKind(
        "manufacturer", "the manufacturer of the subject", ("What was the manufacturer of {subject} {time}?",)
    ),
    RelationKind(
        "shares_border", "what the subject shared a border with", ("{subject} shared border with what {time}?",)
    ),
    RelationKind("publisher", "the publisher of the subject", ("What was the publisher of {subject} {time}?",)),
    RelationKind("use", "what the subject was used for", ("What was {subject} used for {time}?",)),
    RelationKind(
        "terminus", "a terminus of the subject (a route or line)", ("What was the terminus of {subject} {time}?",)
    ),
    RelationKind("crew", "the crew the subject belonged to", ("Which crew did {subject} belong to {time}?",)),
    RelationKind(
        "broadcaster",
        "the original broadcaster of the subject",
        ("Who was the original broadcaster of {subject} {time}?",),
    ),
    RelationKind("other", "any other dated relation", ()),
)

RELATION_LABELS: Final = tuple(kind.label for kind in RELATION_KINDS)


def relation_vocabulary_text() -> str:
    return "\n".join(f"- {kind.label}: {kind.meaning}" for kind in RELATION_KINDS)
