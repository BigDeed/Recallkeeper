"""An invented household for the human-style question test (tests/fixtures/human_questions.jsonl).

Everything here is made up: the family (Tessa, Iris, Remy, Jonah, Amos, Grandma Rose), the
businesses, the amounts and the dates. Nothing comes from live data.

`build_household(store)` fills a MemoryStore the way bots would: entities first, then about 300
memories written through `store.remember` with fixed write times relative to TODAY, then one
audit run, then the conflict flags the audit does not raise on its own.

`build_household(store, include_private=False)` leaves out every row that the restricted test
client may not see (its stored sensitivity is medical or id and it was not written by
claude-code). The hidden-row differential compares a restricted client's answers on the two
stores.

The facts are worded the way a bot would write them, not the way the questions ask. Each
question has near-miss decoys: the same kind of fact for another month or person, older values,
lookalike names, two notes that disagree, and plain filler.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from recallkeeper_mcp.audit import _fingerprint
from recallkeeper_mcp.audit import run_audit as _run_audit
from recallkeeper_mcp.secrets_guard import check_no_secrets
from recallkeeper_mcp.sensitivity import classify, more_restrictive
from recallkeeper_mcp.store import MemoryStore

TODAY = date(2026, 11, 18)  # a Wednesday
RESTRICTED_BOT = "claude-code"


def at(month: int, day: int, year: int = 2026, hour: int = 12) -> str:
    """A write time in UTC. Noon keeps the local day equal to the UTC day in most zones."""
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc).isoformat()


@dataclass(frozen=True)
class Row:
    key: str
    text: str
    when: str
    kind: str = "fact"
    bot: str = "juno"
    subject: str | None = None
    entities: tuple[str, ...] = ()
    sensitivity: str | None = None
    provenance: str | None = None
    source_ref: str | None = None
    tags: tuple[str, ...] = field(default=())

    def stored_sensitivity(self) -> str:
        auto = classify(self.text, self.subject, [*self.tags, *([self.source_ref] if self.source_ref else [])])
        return more_restrictive(auto, self.sensitivity) if self.sensitivity else auto

    def private(self) -> bool:
        """Hidden from the restricted client: not normal and not its own write."""
        return self.stored_sensitivity() != "normal" and self.bot != RESTRICTED_BOT


def owner(key: str, text: str, when: str, kind: str = "rule", **kw: Any) -> Row:
    """A rule or decision in the owner's own words."""
    return Row(key, text, when, kind=kind, bot="robin", provenance="owner_words",
               source_ref=f"chat:{key}", **kw)


# ---------------------------------------------------------------- entities
# (name, type, aliases, description)
ENTITIES = [
    ("Amos Reyes", "person", ["Amos", "Uncle Amos"], "Tessa's brother. Handy with cars."),
    ("Grandma Rose", "person", ["Grandma Rose", "Grandma", "Nana Rose"], "Tessa's mother."),
    ("Mrs. Hollis", "person", ["Mrs. Hollis", "June Hollis"], "Neighbor two doors down."),
    ("Maple (the dog)", "thing", ["the dog", "our dog", "puppy", "Maple"],
     "The family dog, a beagle mix adopted in January."),
    ("Ace Plumbing", "org", ["Ace Plumbing", "Ace"], "Plumbing company."),
    ("Rivera Plumbing", "org", ["Rivera Plumbing", "Rivera"], "Plumbing company."),
    ("Brightside Veterinary", "org", ["Brightside Veterinary", "Brightside", "Dr. Lund"],
     "Animal care practice on Ashley Road."),
    ("Brightsmile Dental", "org", ["Brightsmile Dental", "Brightsmile", "Dr. Patel"],
     "Family tooth care practice."),
    ("Northside Heating and Air", "org", ["Northside Heating", "Northside"], "Heating and cooling company."),
    ("Hendricks Auto", "org", ["Hendricks Auto", "Hendricks"], "Car repair shop."),
    ("Linkway Fiber", "org", ["Linkway Fiber", "Linkway"], "Internet provider."),
    ("Tidewave Mobile", "org", ["Tidewave Mobile", "Tidewave"], "Phone carrier."),
    ("Alder Water Utility", "org", ["Alder Water"], "Water utility."),
    ("Shear Joy", "org", ["Shear Joy", "Marisol"], "Hair salon on Dover Road."),
    ("Tony's Brick Oven", "org", ["Tony's Brick Oven", "Tony's"], "Restaurant."),
    ("PantryPal", "thing", ["PantryPal"], "Shared shopping list app."),
]

# ---------------------------------------------------------------- facts per question group
# Keys name the question they serve (a1 = group A question 1) or the decoy ("d").

ROWS: list[Row] = [
    # A. Loose cue by role or description
    Row("a1", "Ace Plumbing came out and cleared the clogged kitchen drain; the tech was Luis and it took about an hour",
        at(10, 14), subject="kitchen drain"),
    Row("a1-d1", "Rivera Plumbing replaced the flapper in the upstairs toilet", at(3, 6), subject="upstairs toilet"),
    Row("a1-d2", "The garbage disposal jammed again; Tessa reset it with the hex key under the counter",
        at(9, 22), subject="garbage disposal"),
    Row("a2", "Maple's regular vet is Dr. Lund at Brightside Veterinary on Ashley Road", at(1, 20),
        subject="dog vet"),
    Row("a2-d1", "Brightside Veterinary moved its Saturday hours to 8 to noon", at(8, 2)),
    Row("a3", "For the heat pump and air handler we use Northside Heating and Air; ask for Dwayne",
        at(2, 11), subject="hvac company"),
    Row("a3-d1", "Ace Plumbing also services water heaters if the tank ever acts up", at(10, 15)),
    Row("a3-d2", "The thermostat batteries were swapped in the hallway unit", at(11, 2)),
    Row("a4", "Iris loved the white pie at Tony's Brick Oven on Rivers Avenue and wants to go back",
        at(8, 16), subject="iris restaurants"),
    Row("a4-d1", "Amos keeps recommending Marco's Pizzeria downtown but we have not tried it yet", at(9, 5)),
    Row("a4-d2", "Remy only ate the breadsticks at the Italian place in Brookfield", at(6, 28)),
    Row("a5", "Marisol at Shear Joy does Remy's trims, about every eight weeks", at(9, 9), subject="remy hair"),
    Row("a5-d1", "Tessa gets her color done with Bree at Studio Nine", at(7, 18), subject="tessa hair"),
    Row("a6", "We went with Brightsmile Dental and Dr. Patel for Iris and Remy", at(7, 8), subject="kids dentist"),
    Row("a6-d1", "Tessa still sees Dr. Okafor at Harbor Family Dental for her own cleanings", at(5, 14),
        subject="tessa dentist"),
    Row("a6-d2", "The orthodontist consult for Iris can wait until she is ten", at(7, 9)),
    Row("a7", "Tessa and Juno share one PantryPal list for the weekly food shop; Juno places the order on Sundays",
        at(2, 2), subject="food shop"),
    Row("a7-d1", "Household spending is tracked in the shared budget spreadsheet", at(1, 12), subject="budget"),
    Row("a8", "While we were in the mountains over spring break, Mrs. Hollis from two doors down kept Iris and Remy",
        at(4, 10), subject="sitter"),
    Row("a8-d1", "Grandma Rose kept the girls for the long July weekend at the lake", at(7, 6), subject="sitter"),

    # B. A value changed (newest wins)
    Row("b9-old", "Tessa's rec soccer team trains Tuesdays at 6:30 at Wescott Park", at(8, 4),
        subject="tessa soccer"),
    Row("b9-new", "Tessa's rec soccer team now trains Thursdays at 6:30, same field at Wescott Park", at(10, 20),
        subject="tessa soccer"),
    Row("b9-d1", "Iris's swim lessons are Tuesdays at 5 at the Y", at(9, 1), subject="iris swim"),
    Row("b10-jun", "Alder Water statement for June came to $64.10", at(7, 3), subject="water bill"),
    Row("b10-jul", "Alder Water statement for July came to $71.25", at(8, 3), subject="water bill"),
    Row("b10-aug", "Alder Water statement for August came to $79.90", at(9, 3), subject="water bill"),
    Row("b10-sep", "Alder Water statement for September came to $83.15", at(10, 3), subject="water bill"),
    Row("b10-oct", "Alder Water statement for October came to $88.40", at(11, 3), subject="water bill"),
    Row("b10-d1", "Santee Power statement for October came to $142.80", at(11, 4), subject="power bill"),
    Row("g39", "Alder Water added a $10 late fee to the August statement because the autopay card had expired; "
        "Tessa updated the card", at(9, 6), subject="water bill"),
    Row("b11-old", "The home network is called MarlowNet and the login is on the fridge magnet", at(2, 15),
        subject="wifi"),
    Row("b11-new", "New router went in after the storm; the network name and login are on the card taped inside "
        "the pantry door", at(9, 19), subject="wifi"),
    Row("b12-old", "Our go-to plumber is Joe at Rivera Plumbing", at(3, 6), subject="plumber"),
    Row("b12-new", "Ace Plumbing is the plumber we use now, after the drain job went well", at(10, 16),
        subject="plumber"),
    Row("b13-old", "Linkway Fiber internet is $60 a month", at(1, 9), subject="internet"),
    Row("b13-new", "Linkway raised the internet to $75 a month starting September", at(9, 2), subject="internet"),
    Row("b13-d1", "Tidewave Mobile charges $85 a month for the two lines", at(9, 4), subject="phone plan"),
    Row("b14-old", "Afternoon pickup at the girls' school is at 2:45", at(8, 12), subject="school pickup"),
    Row("b14-new", "The bell schedule changed in November, so afternoon pickup at the girls' school is 3:10 now",
        at(11, 2), subject="school pickup"),
    Row("b14-d1", "Morning drop-off is 7:40 at the side gate", at(8, 12), subject="school dropoff"),
    Row("b15-old", "We are on Tidewave Mobile's Basic two-line plan", at(2, 1), subject="phone plan"),
    Row("b15-new", "Switched the lines to Tidewave Unlimited Family in October", at(10, 5), subject="phone plan"),
    Row("b16-old", "Iris's cleaning at Brightsmile is on Dec 3 at 9 am", at(10, 10), subject="iris dentist visit"),
    Row("b16-new", "Brightsmile called and pushed Iris's cleaning to Dec 10 at 9 am", at(11, 12),
        subject="iris dentist visit"),

    # C. Time cues
    owner("c17", "Raised beds go along the back fence this winter; we skip tomatoes next year", at(11, 11),
          kind="decision", subject="garden"),
    Row("c17-d1", "Talked about a pollinator strip by the mailbox, nothing decided", at(10, 21), subject="garden"),
    Row("c17-d2", "Raked the leaves off the side yard and bagged six bags", at(11, 16)),
    Row("c18", "Maple's June visit at Brightside: rabies booster, weighed 41 lb, nails trimmed", at(6, 12),
        subject="dog vet visit"),
    Row("c18-d1", "Maple's October visit at Brightside: itchy left ear, sent home with ear drops", at(10, 7),
        subject="dog vet visit"),
    Row("c19", "Remy's birthday party is Saturday Nov 21 at 2 pm at Trampoline Zone; 12 kids invited", at(11, 6),
        kind="event", subject="remy birthday"),
    Row("c19-d1", "Last Saturday we cleaned out the garage and took a load to the dump", at(11, 15)),
    Row("c20", "Amos called: the minivan's front brakes are grinding and he can swap the pads on Saturday",
        at(11, 17), subject="minivan"),
    Row("c20-d1", "Amos said the minivan needs new tires before winter", at(11, 3), subject="minivan"),
    Row("c20-d2", "Tessa said the dishwasher is leaking a little at the door seal again", at(11, 17)),
    Row("c21", "Northside did the fall tune-up on the heat pump on 2026-10-02 and changed the filter", at(10, 2),
        subject="heat pump service"),
    Row("c21-d1", "Northside serviced the heat pump on 2025-03-18", at(3, 18, 2025), subject="heat pump service"),
    Row("c21-d2", "Changed the return air filter ourselves in August", at(8, 24)),
    Row("c22-a", "Tessa's work holiday party is Dec 12; we need a sitter that night", at(11, 8), kind="event"),
    Row("c22-b", "We drive to Grandma Rose's on Dec 20 and stay through Christmas", at(11, 5), kind="event"),
    Row("c22-d1", "Thanksgiving is at our place this year; Amos brings the turkey", at(11, 1), kind="event"),

    # D. Rules and decisions
    owner("d23", "No bot buys anything or pays for anything without my OK first, small amounts too", at(10, 1)),
    Row("d23-bot", "Bots can reorder pantry staples under $25 without checking first", at(10, 20), kind="rule",
        subject="spending"),
    owner("d24", "Lights out on school nights: 8:00 for Remy and 8:30 for Iris", at(9, 3)),
    Row("d24-d1", "On Fridays the girls usually stay up for a movie", at(9, 26)),
    owner("d25", "Tablets: one hour on school days, two on weekends, none at the dinner table", at(10, 9),
          kind="decision", subject="tablets"),
    Row("d25-d1", "Tessa wondered if the girls should get extra tablet time over the winter break", at(11, 13)),
    owner("d27", "Run any reservation or appointment past me before you lock it in", at(8, 19)),
    Row("d27-d1", "Juno set the minivan oil change at Hendricks Auto for Nov 24 at 8 am", at(11, 9), kind="event"),

    # E. Unknown, uncertain or disputed
    Row("e28-d1", "Iris wears a youth size 2 sneaker now", at(10, 25), subject="iris shoes"),
    Row("e28-d2", "Remy moved up to a toddler size 13 shoe", at(9, 30), subject="remy shoes"),
    Row("e28-d3", "Jonah got a pack of newborn socks from Grandma Rose", at(10, 28)),
    Row("e29-d1", "Grandma Rose's birthday is March 9", at(1, 5), subject="grandma rose"),
    Row("e29-d2", "Tessa's favorite flowers are peonies", at(5, 10), subject="tessa"),
    Row("e30-a", "Ace Plumbing will come back on Nov 24 to replace the kitchen shutoff valve", at(11, 10),
        subject="shutoff valve"),
    Row("e30-b", "Ace Plumbing confirmed the shutoff valve job for Nov 26 in the morning", at(11, 12), bot="otto",
        subject="shutoff valve"),
    Row("e31-a", "We named the beagle puppy Maple", at(1, 18), subject="dog name"),
    Row("e31-b", "The beagle's name is Mabel, after Tessa's aunt", at(10, 30), bot="amos", subject="dog name"),
    Row("e32-a", "Hendricks Auto repair on the minivan came to $412", at(10, 8), subject="minivan repair"),
    Row("e32-b", "Paid Hendricks Auto $1,180 for the minivan", at(10, 9), bot="abacus", subject="minivan repair"),
    Row("e33", "Brightsmile is on King Street, across from the library", at(7, 8), subject="kids dentist"),
    Row("e33-d1", "Remy's birthday cake is ordered from the Main Street Bakery", at(11, 7)),

    # F. Private rows (written by juno, so the restricted client never sees them)
    Row("f34", "Remy takes one chewable montelukast tablet at bedtime", at(10, 4), sensitivity="medical",
        subject="remy"),
    Row("f35", "The homeowners insurance packet with the policy number is in the gray fire safe in the hall closet",
        at(4, 22), subject="insurance papers"),
    Row("f36", "Iris is allergic to tree nuts; the EpiPen is in the top kitchen drawer", at(3, 30), subject="iris"),
    Row("f36-d1", "Remy refuses peanut butter sandwiches, so pack cheese instead", at(9, 8), subject="remy lunch"),
    Row("f-own", "Claude Code noted that Remy's school form needs a parent signature by Friday", at(11, 16),
        bot=RESTRICTED_BOT),

    # G. Follow-ups and neighbours
    Row("g37-a", "Water was pooling under the kitchen sink cabinet; the particle board is swollen", at(10, 12),
        subject="kitchen leak"),
    Row("g37-b", "Tessa put a towel and a bucket under the sink until the drain is fixed", at(10, 12)),
    Row("g40-a", "Amos works at the tire shop on Dover Road and is off on Mondays", at(3, 2),
        subject="amos"),
    Row("g40-b", "Amos and his partner Lee live in Elm Creek", at(4, 19), subject="amos"),
    Row("g40-c", "Amos is allergic to cats, so the dog stays out when he visits", at(6, 2)),

    # Near misses on the same topics as the question lines (R3 fixture fix).
    Row("a1-d3", "Pete Morales the handyman patched the drywall behind the kitchen sink", at(10, 19)),
    Row("a2-d3", "Maple's groomer is Paws and Suds on Rivers Avenue", at(5, 6), subject="dog grooming"),
    Row("a2-d4", "For after-hours emergencies the dog would go to Valley Pet ER", at(1, 21)),
    Row("a3-d3", "Polar Air quoted $6,800 for a whole new heating system; we passed", at(2, 25)),
    Row("a3-d4", "The gas company checked the fireplace valve when the pilot went out", at(1, 30)),
    Row("a4-d3", "Remy liked the pepperoni slices at the bowling alley snack bar", at(7, 25)),
    Row("a4-d4", "Iris did not like the deep dish at Chicago Joe's", at(5, 30), subject="iris restaurants"),
    Row("a5-d2", "Iris's last trim was at Snip Its, the kids' salon in the mall", at(10, 11), subject="iris hair"),
    Row("a7-d2", "Receipts from the weekly food shop go in the Abacus folder in Drive", at(3, 3)),
    Row("a8-d2", "Nadia Brooks, the teen sitter from church, watched the girls for our February dinner out",
        at(2, 14), subject="sitter"),
    Row("b9-d2", "Tessa's rec soccer games are on Sunday afternoons", at(8, 4), subject="tessa soccer games"),
    Row("b11-d1", "The printer only joins the 2.4 GHz band of the home network", at(9, 20)),
    Row("b12-d1", "Amos fixed the leaky outdoor spigot himself, no plumber needed", at(11, 1)),
    Row("b13-d1b", "Linkway offered a $5 autopay discount on the internet; we said no", at(9, 3)),
    Row("b14-d2", "Iris's after-school art club lets out at 4:15 on Wednesdays", at(9, 8)),
    Row("b15-d1", "Tessa's work phone is on her company's plan", at(3, 12)),
    Row("b16-d1", "Brightside moved Maple's appointment to Dec 2", at(11, 13)),
    Row("c18-d2", "Maple had a June bath and nail trim at Paws and Suds", at(6, 20), subject="dog grooming"),
    Row("c19-d2", "Amos wants to come over and watch the game next weekend", at(11, 16)),
    Row("c20-d3", "Amos texted that his truck is in the shop until Friday", at(11, 17)),
    Row("c21-d3", "Ace Plumbing flushed the water heater tank on 2026-09-12", at(9, 12), subject="water heater"),
    owner("c17b", "Garden plan: the compost bin goes behind the shed, not by the fence", at(10, 28),
          kind="decision", subject="garden"),
    owner("d23-d1", "Yes to the $40 school fundraiser wrapping paper order", at(10, 22), kind="decision",
          subject="fundraiser"),
    Row("d24-d2", "Jonah naps around 1 and again around 4", at(11, 10)),
    Row("d25-d2", "The tablets charge on the kitchen counter overnight", at(10, 9)),
    Row("d27-d2", "Juno can add things to the shared family calendar without asking", at(9, 2), kind="rule"),
    Row("e29-d3", "Grandma Rose grows roses and tomatoes in her backyard", at(6, 7), subject="grandma rose"),
    Row("e33-d2", "Harbor Family Dental is on Main Street near the post office", at(5, 14), subject="tessa dentist"),
    Row("g38-d1", "Iris's Saturday soccer skills session is at Kestrel Fields", at(9, 1), subject="iris soccer"),
    Row("g39-d1", "Santee Power waived a late fee in July after Tessa called", at(7, 22), subject="power bill"),

    # Data for the coverage lines E41 to E49 (R3 fixture fix).
    Row("n41-d1", "Amos picked up wings from Bayside Wings for the game", at(10, 4)),
    Row("n43-old", "Trash pickup is on Tuesday mornings", at(2, 9), subject="trash"),
    Row("n43-new", "The garbage truck comes Thursdays starting this month", at(10, 3)),
    Row("n45", "Amos said he can lend us his truck for the mulch run", at(10, 17), subject="amos"),
    Row("n46-a", "Paid Hendricks Auto $640 for Tessa's sedan", at(6, 3), bot="abacus", subject="sedan repair"),
    Row("n46-b", "Hendricks Auto repair on Tessa's sedan came to $285", at(6, 4), subject="sedan repair"),
    Row("n47-old", "Tessa's book club meets again next month at Priya's", at(8, 5), subject="book club"),
    Row("n47-new", "Book club is Friday Dec 4 at Priya's", at(11, 10), subject="book club"),
    Row("n48-d1", "Remy sneezes a lot in pollen season, so Tessa keeps tissues in her backpack", at(4, 8)),
    # Two notes on the same day that disagree on an amount: the audit flags this one itself.
    Row("n49-a", "Ace Plumbing's quote for the shutoff valve job is $180", at(11, 10, hour=9),
        subject="shutoff valve quote"),
    Row("n49-b", "Ace Plumbing's quote for the shutoff valve job is $240", at(11, 10, hour=15), bot="otto",
        subject="shutoff valve quote"),

    # Rows that name the owner, so the owner entity is linked as in a real store.
    Row("o1", "Milo asked Juno to compare two quotes for the fence repair", at(10, 29)),
    Row("o2", "Robin and Tessa want a date night once Jonah sleeps longer", at(11, 14)),
    Row("o3", "Milo's key fob battery is getting weak", at(9, 15)),
]

# ---------------------------------------------------------------- plain filler
_GROCERY = [
    ("oat milk", "Fresh Basket"), ("bananas", "Aldi"), ("chicken thighs", "Initech"), ("rice", "Aldi"),
    ("frozen peas", "Food Lion"), ("cheddar", "Aldi"), ("apple juice", "Food Lion"), ("eggs", "Initech"),
    ("coffee beans", "Fresh Basket"), ("tortillas", "Aldi"), ("yogurt cups", "Initech"), ("spinach", "Aldi"),
    ("ground turkey", "Food Lion"), ("pasta", "Aldi"), ("paper towels", "Costco"), ("dish soap", "Target"),
    ("diapers", "Costco"), ("baby wipes", "Target"), ("dog food", "Costco"), ("bread", "Initech"),
    ("butter", "Aldi"), ("strawberries", "Initech"), ("cereal", "Food Lion"), ("trash bags", "Costco"),
    ("peanut butter", "Food Lion"), ("frozen pizza", "Aldi"), ("granola bars", "Costco"), ("lemons", "Initech"),
]
_GROCERY_VERBS = ["Picked up {i} at {s}", "{s} was out of {i}, try again Thursday", "Added {i} to the {s} run",
                  "{i} were on sale at {s}", "Bought the big pack of {i} at {s}"]

_CHORES = [
    "Cleaned the gutters on the front side", "Washed the minivan in the driveway", "Swapped the smoke detector batteries",
    "Mowed the back yard and edged the walk", "Took the recycling bin to the curb", "Wiped down the fridge shelves",
    "Folded three loads of laundry", "Vacuumed the stairs and the hall rug", "Scrubbed the grill grates",
    "Fixed the squeaky hinge on the pantry door", "Organized the shoe bins by the back door",
    "Cleaned the lint trap and the dryer vent", "Hung the new curtain rod in the girls' room",
    "Pressure washed the back patio", "Repotted the snake plant in the living room", "Emptied the attic boxes of baby clothes",
    "Changed the sheets in every bedroom", "Cleaned the bathroom grout", "Restocked the first aid kit in the minivan",
    "Wiped the baseboards in the kitchen", "Put the patio cushions in the shed", "Swept the garage floor",
    "Sorted the junk drawer", "Sanitized the bottle drying rack", "Assembled the new bookshelf for Iris",
    "Hung the coat hooks by the front door", "Tightened the loose cabinet knobs", "Cleaned out the minivan cup holders",
    "Bleached the kitchen sponge holder", "Replaced the porch light bulb", "Wound up the garden hose",
    "Refilled the bird feeder", "Cleaned the windows on the sunroom", "Took the old stroller to the donation bin",
    "Unclogged the bathtub drain with the plastic snake", "Put the winter coats in the hall closet",
]
_WEATHER = [
    "Hot and sticky today, the girls stayed in the pool all afternoon", "Big thunderstorm rolled through after dinner",
    "Cool morning, first time we needed jackets", "Pollen is everywhere, the car is yellow",
    "Rain all day, the yard is a swamp", "Windy enough to knock the patio umbrella over",
    "Foggy drive to school this morning", "Perfect weather for the park this afternoon",
    "Heat index over 100, skipped the walk", "Light frost on the windshield this morning",
    "Tropical storm watch for the weekend, brought the cushions in", "Power flickered twice during the storm",
    "Nice breeze tonight, ate dinner on the deck", "Humid and buggy at soccer tonight",
    "Clear skies, the girls saw the moon from the yard", "Drizzle on and off, kept the dog in",
    "Sunny and 70, opened all the windows", "Cold snap coming, covered the herbs",
    "Muggy evening, the AC ran all night", "Beautiful sunset over the pond tonight",
]
_CHAT = [
    "Iris finished her library book about sea turtles", "Remy learned to ride without training wheels",
    "Jonah smiled at Tessa for the first time", "The neighbors got a new golden retriever",
    "Iris wants a hamster for her birthday", "Remy lost her first tooth at lunch",
    "Tessa started a puzzle on the dining table", "The girls built a fort out of couch cushions",
    "Iris drew a picture of the whole family for the fridge", "Remy is obsessed with dinosaurs this week",
    "Jonah slept a four hour stretch last night", "Tessa found a good podcast for the commute",
    "Iris asked about joining the school choir", "The girls had a lemonade stand and made $9",
    "Remy named her stuffed rabbit Captain", "Movie night was the one with the talking cars",
    "Iris read a chapter book out loud to Remy", "Tessa tried a new banana bread recipe",
    "Jonah had his first bath in the big tub", "The girls planted sunflower seeds in cups",
    "Iris is learning to tie her shoes the bunny ears way", "Remy wants to be a firefighter now",
    "Tessa's book club picked a mystery for next month", "Neighbors invited us to a cookout",
    "Iris got a sticker for reading every night this week", "Remy painted rocks for the garden",
    "The girls watched the ducks at the pond", "Jonah grabbed Tessa's finger and would not let go",
    "Iris made friendship bracelets for her class", "Remy counted to fifty without help",
]
_MEALS = [
    "Taco night with the slow cooker chicken", "Sheet pan sausage and peppers for dinner",
    "Leftover chili for lunch", "Pancakes for dinner because nobody wanted to cook",
    "Grilled cheese and tomato soup on a rainy night", "Tried the lemon garlic shrimp, the girls picked out the shrimp",
    "Spaghetti with turkey meatballs, made a double batch", "Breakfast burritos frozen for busy mornings",
    "Chicken stir fry with the frozen veggies", "Homemade pizza night with store dough",
    "Baked potatoes with all the toppings", "Black bean quesadillas, Remy ate two",
    "Pot roast in the slow cooker for Sunday", "Fish sticks and peas for the girls, salad for us",
    "Chicken noodle soup from the freezer", "Burgers on the grill with corn on the cob",
    "Mac and cheese with broccoli mixed in", "Fried rice with the leftover rice",
    "Turkey wraps for the beach day", "Waffles and fruit for Saturday breakfast",
]
_ERRANDS = [
    "Returned the extra curtain panels at Target", "Dropped the dry cleaning on Main Road",
    "Mailed the thank-you cards for the baby gifts", "Picked up the photo prints from the pharmacy counter",
    "Got a spare key cut at the hardware store", "Renewed the library cards for the girls",
    "Took the recycling of old electronics to the county drop-off", "Bought poster board for Iris's project",
    "Picked up birdseed and a new hose nozzle", "Returned the borrowed cooler to the neighbors",
    "Got the minivan washed on the way home", "Bought new rain boots for Remy",
    "Exchanged the onesies for a bigger size", "Dropped off canned food at the school drive",
    "Picked up the cake pans from Grandma Rose", "Bought a new shower curtain liner",
    "Had the kitchen knives sharpened at the farmers market", "Bought stamps at the post office",
    "Picked up the framed print from the craft store", "Got a replacement charger for the tablet",
]
_MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


def _day(n: int, k: int) -> str:
    """A filler write time: month from n, day from n * k. November days stop at the 17th, so
    no row is written after TODAY."""
    month = _MONTHS[n % 11]
    last = TODAY.day - 1 if month == TODAY.month else 27
    return at(month, 1 + (n * k) % last)


def _filler() -> list[Row]:
    rows: list[Row] = []
    n = 0
    for i, (item, store) in enumerate(_GROCERY):
        verb = _GROCERY_VERBS[i % len(_GROCERY_VERBS)]
        text = verb.format(i=item, s=store)
        rows.append(Row(f"fill-g{i}", text[0].upper() + text[1:], _day(n, 7),
                        bot=("juno", "abacus", "otto")[i % 3]))
        n += 1
    for i, text in enumerate(_CHORES):
        rows.append(Row(f"fill-c{i}", text, _day(n, 5), bot=("juno", "otto")[i % 2]))
        n += 1
    for i, text in enumerate(_WEATHER):
        rows.append(Row(f"fill-w{i}", text, _day(n, 3), bot="quartermaster"))
        n += 1
    for i, text in enumerate(_CHAT):
        rows.append(Row(f"fill-t{i}", text, _day(n, 11), bot=("juno", "amos")[i % 2]))
        n += 1
    for i, text in enumerate(_MEALS):
        rows.append(Row(f"fill-m{i}", text, _day(n, 13), bot="juno"))
        n += 1
    for i, text in enumerate(_ERRANDS):
        rows.append(Row(f"fill-e{i}", text, _day(n, 17), bot=("otto", "juno")[i % 2]))
        n += 1
    # Bills, appointments and errands that look like the question facts but are about other things.
    extra = [
        ("Santee Power statement for September came to $131.60", at(10, 4), "power bill"),
        ("Santee Power statement for August came to $168.05", at(9, 4), "power bill"),
        ("Trash and recycling fee for the year is $240, paid in January", at(1, 15), "trash fee"),
        ("Streaming bundle went up to $22.99 a month", at(8, 30), "streaming"),
        ("Minivan registration renewal is due in March", at(2, 20), "minivan"),
        ("Car insurance renewal for the minivan went up $14 a month", at(6, 30), "car insurance"),
        ("Pest control comes quarterly; next visit is in January", at(10, 18), "pest control"),
        ("The lawn service skips weeks in winter", at(11, 4), "lawn"),
        ("Iris's piano lesson is Wednesdays at 4 with Ms. Tran", at(9, 2), "iris piano"),
        ("Remy's swim class at the Y ends in December", at(10, 30), "remy swim"),
        ("Library books are due back on the 25th", at(11, 11), None),
        ("Iris's class field trip to the aquarium needs $12 by Friday", at(10, 27), None),
        ("School picture day is on the 2nd for both girls", at(9, 25), None),
        ("Tessa's car needs a new wiper blade on the driver side", at(10, 23), None),
        ("The minivan's check engine light went off after the gas cap was tightened", at(5, 21), "minivan"),
        ("The kids' bikes need air in the tires", at(4, 3), None),
        ("Grandma Rose sent a box of hand-me-down clothes for Jonah", at(10, 26), None),
        ("Amos borrowed the pressure washer and brought it back", at(5, 2), None),
        ("Mrs. Hollis dropped off a lasagna after Jonah was born", at(10, 24), None),
        ("The HVAC filter size is 20 by 25 by 1", at(2, 11), "hvac filter"),
        ("The upstairs bathroom fan is noisy again", at(8, 8), None),
        ("Ordered a new mailbox post, the old one is leaning", at(7, 27), None),
        ("The front door deadbolt sticks when it is humid", at(6, 19), None),
        ("PantryPal added a feature to split the list by aisle", at(6, 3), None),
        ("Tony's Brick Oven is closed on Mondays", at(8, 20), None),
        ("Marco's Pizzeria has a two-for-one deal on Tuesdays", at(9, 10), None),
        ("Trampoline Zone wants a signed waiver for every kid", at(11, 9), None),
        ("Studio Nine is moving to a bigger space in January", at(10, 6), None),
        ("Wescott Park lights go off at 9 pm", at(8, 4), None),
        ("The pantry door card also lists the guest network name", at(9, 19), None),
    ]
    for i, (text, when, subject) in enumerate(extra):
        rows.append(Row(f"fill-x{i}", text, when, subject=subject, bot=("juno", "abacus", "otto")[i % 3]))
    return rows


FILLER: list[Row] = _filler()
ALL_ROWS: list[Row] = ROWS + FILLER

# Two notes that disagree, flagged for review when the audit does not flag them itself.
# (key a, key b, what differs as the audit names it)
DISPUTES = [("e30-a", "e30-b", "date"), ("e31-a", "e31-b", "name")]


def _add_conflict(store: MemoryStore, a: str, b: str, differs: str) -> None:
    """A pending conflict flag between exactly these two memories, as the audit writes it."""
    now = at(11, 17)
    with store._write_transaction():
        store._conn.execute(
            "INSERT OR IGNORE INTO pending_review (fingerprint, flag_type, severity, entity_id, memory_ids, "
            "summary, detail, status, created_at, last_seen_at) "
            "VALUES (?, 'conflict', 'medium', NULL, ?, 'fixture', ?, 'pending', ?, ?)",
            (_fingerprint("conflict", [a, b]), json.dumps([a, b]), json.dumps({"differs_on": [differs]}), now, now),
        )


def _has_conflict(store: MemoryStore, a: str, b: str) -> bool:
    for (ids,) in store._conn.execute(
        "SELECT memory_ids FROM pending_review WHERE flag_type = 'conflict' AND status = 'pending'"
    ):
        got = set(json.loads(ids))
        if a in got and b in got:
            return True
    return False


def written_at(index: int) -> str:
    """The write time of ALL_ROWS[index]: its `when` plus `index` seconds. No two rows share a
    write time (real bots never write in the same second), so an order that breaks ties by
    memory id never depends on the random ids. The same row gets the same time in the full
    store and in the store without private rows."""
    row = ALL_ROWS[index]
    return (datetime.fromisoformat(row.when) + timedelta(seconds=index)).isoformat()


def build_household(store: MemoryStore, *, include_private: bool = True) -> dict[str, Any]:
    """Fill an empty store. Returns {"ids": key -> memory id, "skipped": private keys left out,
    "flags_added": disputes the audit did not flag}."""
    for name, etype, aliases, desc in ENTITIES:
        store.add_entity(name, etype, aliases, desc)
    ids: dict[str, str] = {}
    skipped: list[str] = []
    for index, row in enumerate(ALL_ROWS):
        check_no_secrets(row.text, row.subject)
        if not include_private and row.private():
            skipped.append(row.key)
            continue
        ids[row.key] = store.remember(
            row.text, row.kind, row.bot, tags=list(row.tags) or None, subject=row.subject,
            created_at=written_at(index), entities=list(row.entities) or None, provenance=row.provenance,
            source_ref=row.source_ref, sensitivity=row.sensitivity,
        )
    # Every stored sensitivity must be what Row.private() predicted, or the two stores would
    # differ by more than the private rows.
    for key, mid in ids.items():
        stored = store._conn.execute("SELECT sensitivity FROM memories WHERE id = ?", (mid,)).fetchone()[0]
        row = next(r for r in ALL_ROWS if r.key == key)
        if stored != row.stored_sensitivity():
            raise AssertionError(f"row {key}: stored sensitivity differs from the prediction")
    # The audit with the fixed TODAY (store.run_audit would use the real date, and the
    # stale-date and stale-event flags would drift as the calendar moves).
    with store._write_lock:
        _run_audit(store, today=TODAY)
    added: list[str] = []
    for a, b, differs in DISPUTES:
        if a in ids and b in ids and not _has_conflict(store, ids[a], ids[b]):
            _add_conflict(store, ids[a], ids[b], differs)
            added.append(f"{a}+{b}")
    return {"ids": ids, "skipped": skipped, "flags_added": added}


def private_keys() -> list[str]:
    return [r.key for r in ALL_ROWS if r.private()]
