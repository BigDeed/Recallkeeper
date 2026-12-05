"""Recall quality with the real embedding model (bge-small, from the local cache).

Run with: FASTEMBED_CACHE_PATH=<cache dir> HF_HUB_OFFLINE=1 pytest -m model
The memories are synthetic (invented names, no live data): 90 English household rows plus one
Japanese and one Spanish row, which bge-small tends to treat as hubs. About 90 rows are needed
for the z statistics of the relevance floor to mean something.

Cases marked xfail are measured leaks of the default floor, kept as calibration targets: they
are not failures of the code, and an XPASS after calibration is good news.
"""

from __future__ import annotations

import pytest

from recallkeeper_mcp.config import RecallFloor
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore

pytestmark = pytest.mark.model

MEMORIES = [
    'Robin prefers aisle seats on long flights',
    'Robin wants the weekly summary sent on Friday afternoons',
    'Robin decided the family will move to Larkfield next spring',
    'Robin likes his coffee black with no sugar',
    'Robin asked that nobody schedules calls before 10 am',
    'Never store passwords in memory; say where they are kept instead',
    'Do not book flights that connect through Denver in winter',
    'Theo has a vet appointment for the dog on March 3 at Brookside Animal Hospital',
    'Mochi the cat eats wet food twice a day and dry food at night',
    'The hamster cage gets cleaned every Sunday morning',
    'Rowan takes piano lessons every Tuesday after school',
    'Juniper has soccer practice on Wednesdays at Maple Park',
    "Rowan's school pickup is at 3:15 pm at the north gate",
    'The garage door code is kept in the kitchen drawer',
    'The wifi network is called Larkhome and the password is in the password manager',
    'The spare house key is with the neighbor at number 12',
    'The water heater was replaced in June by Coastline Plumbing',
    'The lawn service comes every other Thursday',
    'Trash goes out Monday night; recycling every second Monday',
    'The smoke detector batteries were changed in October',
    'Juno pays the internet bill from Brightwave on the 15th of each month',
    'The electricity bill is on autopay from the joint checking account',
    'The car insurance with Harborline renews in August',
    'Property taxes are due in two installments, November and February',
    'The mortgage loan officer is Selena at Cedar Mortgage',
    'The realtor handling the old house sale is Marcus Bell',
    'The family budget review happens on the first Sunday of the month',
    'Abacus tracks the move expenses in a shared spreadsheet',
    'The 529 college savings plan gets 200 dollars each month',
    'The van needs an oil change every 5,000 miles',
    "The sedan's registration expires in May",
    'Winter tires are stored at the tire shop on Route 9',
    'We are flying to Lisbon on April 2 and staying ten days',
    'The hotel in Lisbon is the Alfama Riverside',
    'Passport photos are due before the trip in March',
    'The summer camp for Juniper runs the last two weeks of July',
    'Grandma visits for Thanksgiving every year',
    'Juniper is allergic to peanuts',
    'Rowan wears glasses and has a spare pair in the car',
    'The pediatric dentist cleaning is every six months',
    'Use ruff and pytest before committing to the recallkeeper repo',
    'The hall closet server runs the recallkeeper MCP server',
    'Backups are copied to the external drive every night at 3:15',
    'The printer in the office needs a new toner cartridge',
    'The laptop warranty ends in December',
    'The IT ticket for the broken monitor is INC-2231',
    'AT&T is the mobile phone carrier for the family plan',
    'The family plan has four phone lines',
    'Netflix and the music streaming service are billed to the credit card',
    'Dinner on Fridays is homemade pizza',
    'The slow cooker chili recipe uses two cans of black beans',
    'Rowan does not eat mushrooms',
    'The grocery order is delivered on Saturday mornings',
    'The farmers market opens at 8 am on Saturdays',
    'The book club meets on the last Thursday of the month',
    'Juno is learning Spanish on weekday evenings',
    'The garden beds get tomatoes and basil in May',
    'The pool membership runs from Memorial Day to Labor Day',
    "Juniper's birthday party is planned at the climbing gym",
    'The babysitter is Clara and she charges 18 dollars an hour',
    'The piano tuner comes once a year in the fall',
    'The basement dehumidifier must be emptied every few days',
    'The fence on the east side needs to be repainted',
    'The roof was inspected in 2025 and has about ten years left',
    "Snow removal is done by a neighbor's teenager for 30 dollars",
    "The kids' screen time limit is one hour on school days",
    'Bedtime for the kids is 8 pm on school nights',
    'Chores chart: Rowan feeds the cat, Juniper sets the table',
    "The family doctor's office is open until 6 pm on Thursdays",
    'Flu shots for everyone are scheduled for early October',
    'The health insurance card is in the blue folder',
    'The emergency contact for school is Aunt Mira',
    'The moving company quote was 4,200 dollars',
    'The new house closing date is set for May 20',
    'Packing boxes are stacked in the garage',
    'The utility transfer for the new house starts June 1',
    'The old house goes on the market in April',
    "Robin's favorite restaurant is the Thai place on Elm Street",
    'The anniversary dinner reservation is on September 14',
    "Juno's work schedule is Monday through Thursday",
    'Pike reports the weekly market news every Monday',
    'The stock portfolio is reviewed every quarter',
    'The emergency fund holds six months of expenses',
    'The tax documents are kept in a fireproof box',
    'Charity donations go to the food bank each December',
    'The museum membership gives free entry on Sundays',
    'The hiking trail near the lake is closed in winter',
    'The camping gear is on the top shelf in the garage',
    'Bikes need their tires pumped before spring',
    'The violin rental for Juniper is paid monthly',
    "東京のホテルはパークハイアットです",
    "La cita con el dentista es el martes",
]


@pytest.fixture(scope="module")
def real_store(tmp_path_factory: pytest.TempPathFactory) -> MemoryStore:
    emb = EmbeddingService.create(allow_download=False)
    if not emb.enabled:
        pytest.fail(
            "Embedding model unavailable: set FASTEMBED_CACHE_PATH to a directory holding the "
            f"cached model ({emb.last_error})"
        )
    store = MemoryStore(tmp_path_factory.mktemp("real") / "real.db", emb, recall_floor=RecallFloor())
    for text in MEMORIES:
        store.remember(text, "fact", "juno", enforce=False)
    yield store
    store.close()


def _recall(store: MemoryStore, query: str) -> list[dict]:
    return store.recall(query, limit=5, viewer="juno")


PARAPHRASES = [
    # (query, a substring of the row that must be returned)
    ("dog doctor", "vet appointment"),
    ("music class", "piano lessons"),
    ("cat", "Mochi the cat"),
    ("pet", "vet appointment"),
    ("seating preference on planes", "aisle seats"),
    ("loan officer", "mortgage loan officer"),
    ("realtor", "realtor handling"),
    ("auto insurance", "car insurance"),
    ("garage code", "garage door code"),
    ("what do you want for dinner", "homemade pizza"),
]


@pytest.mark.parametrize("query,expected", PARAPHRASES)
def test_short_paraphrase_finds_its_row(real_store: MemoryStore, query: str, expected: str) -> None:
    contents = [r["content"] for r in _recall(real_store, query)]
    assert any(expected in c for c in contents), (query, contents)


KEYWORDS = [
    # Names and short tokens that the old fixed word list or the floor used to break.
    ("Rowan", "Rowan"),
    ("IT ticket", "INC-2231"),
    ("AT&T", "AT&T is the mobile phone carrier"),
    ("10 am", "before 10 am"),
    ("cita dentista", "La cita con el dentista"),
    ("東京", "東京のホテル"),
    # Partial words: the substring fallback.
    ("Harborl", "Harborline"),
    ("Brightw", "Brightwave"),
]


@pytest.mark.parametrize("query,expected", KEYWORDS)
def test_names_short_tokens_and_partial_words(real_store: MemoryStore, query: str, expected: str) -> None:
    results = _recall(real_store, query)
    assert results and expected in results[0]["content"], (query, [r["content"] for r in results])


OFF_TOPIC = [
    "what does Robin think about cryptocurrency",
    "why did the chicken not cross the road",
    "I never watch horror movies",
    "how tall is mount everest",
    "do you like jazz",
    # Leaks of the first default floor, fixed by the calibrated defaults (2026-11-17).
    "what does robin know about volcanoes",
    "quantum chromodynamics",
    "tell me a joke",
    "what's the capital of France",
]


@pytest.mark.parametrize("query", OFF_TOPIC)
def test_off_topic_query_returns_nothing(real_store: MemoryStore, query: str) -> None:
    results = _recall(real_store, query)
    assert results == [], [(r["content"], r["cosine"], r["matched_by"]) for r in results]


KNOWN_LEAKS = [
    # Still leak with the calibrated defaults (cosine, z): calibration targets.
    "Robin is not a fan of opera",  # aisle-seat row 0.648, z 3.9: a name match, not a hub
    "please tell me the weather",  # Japanese hub 0.644, z 2.9 (hard floor, above hub_z)
    "la capital de Francia",  # Spanish row 0.680, z 4.3: same-language similarity
]


@pytest.mark.xfail(strict=True, reason="known leak of the default floor; calibration target")
@pytest.mark.parametrize("query", KNOWN_LEAKS)
def test_known_leaks_of_the_default_floor(real_store: MemoryStore, query: str) -> None:
    assert _recall(real_store, query) == []


def test_garage_code_does_not_return_the_japanese_hub(real_store: MemoryStore) -> None:
    contents = [r["content"] for r in _recall(real_store, "garage code")]
    assert "東京のホテルはパークハイアットです" not in contents
