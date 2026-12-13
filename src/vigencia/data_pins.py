from dataclasses import dataclass
from typing import Final

TIMEQA_COMMIT: Final = "38b05989070c1168b2bef3d5a2656afeeba763dc"
TIMEQA_RAW_BASE: Final = f"https://raw.githubusercontent.com/wenhuchen/Time-Sensitive-QA/{TIMEQA_COMMIT}"
SCORER_SHA256: Final = "e7baa25dc927032a9ee08bf720304e9b47bb3c49c89d0a006e6691b064060e07"


@dataclass(frozen=True)
class PinnedFile:
    name: str
    sha256: str

    @property
    def url(self) -> str:
        return f"{TIMEQA_RAW_BASE}/dataset/{self.name}"


PINNED_FILES: Final = (
    PinnedFile("test.hard.json", "e4df93f2c988ede5e3c24fd509653212d196f4d2d439139581ec2e2eebd0107f"),
    PinnedFile("human_test.hard.json", "0318963bb2af931143be50ca24402d03c075c4b5a4898fda9bf4d5b2f0c6c188"),
    PinnedFile("dev.hard.json", "de3d9f714ed4656f967847470e07180cb08b9339bc4ac365f8a7f9b621b789f0"),
    PinnedFile("test.easy.json", "3ed9fc4d80bfa4f64c678e1f39617d1b3bbbe71cdeab040405e4786ffd7f5727"),
    PinnedFile("annotated_test.json", "848226a51b31ca71f888e48ee799f48e7490161fad551822285257bb8cc884dc"),
    PinnedFile("annotated_dev.json", "7d851056974c2af85abc2167a4416a8b376a3f4e84541af488b6197edd76a4f7"),
    PinnedFile("human_annotated_test.json", "70d61fcac05fa41689ac3c0d2b52563f9c2d6892e80d881be4b78910614d5fdc"),
)
