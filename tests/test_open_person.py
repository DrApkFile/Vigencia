from app.server import Person, with_person_named

RIVALDO = Person("https://en.wikipedia.org/wiki/Rivaldo", "Rivaldo", ["rivaldo"])
OCHOA = Person("https://en.wikipedia.org/wiki/Guillermo_Ochoa", "Guillermo Ochoa", ["guillermo ochoa", "ochoa"])


def test_a_question_about_someone_else_on_record_is_not_tied_to_the_open_person() -> None:
    question = "Which team did the player Guillermo Ochoa belong to in 1995?"
    assert with_person_named(question, RIVALDO, [RIVALDO, OCHOA]) == question


def test_a_question_whose_subject_the_templates_read_is_left_as_typed() -> None:
    question = "Which team did the player Pelé belong to in 1965?"
    assert with_person_named(question, RIVALDO, [RIVALDO]) == question


def test_a_question_naming_nobody_is_about_the_open_person() -> None:
    assert with_person_named("Which team in May 2004?", RIVALDO, [RIVALDO, OCHOA]) == (
        "About Rivaldo: Which team in May 2004?"
    )


def test_a_question_naming_the_open_person_is_left_as_typed() -> None:
    question = "Which team did Rivaldo play for in 2004?"
    assert with_person_named(question, RIVALDO, [RIVALDO]) == question


def test_no_open_person_leaves_the_question_alone() -> None:
    assert with_person_named("Which team in 2004?", None, [RIVALDO]) == "Which team in 2004?"
