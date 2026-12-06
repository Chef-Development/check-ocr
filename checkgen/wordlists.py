"""Word lists for payees, payers, addresses, banks and memos, each split into two halves.

Every list of names is split by a stable hash of each entry into a training
part and an evaluation part that never mix; adding an entry never moves
another. Closed word classes (street types, business suffixes, bank kinds)
are shared, as they are not names.

Hand-printed text may only use letters, digits, spaces and the marks drawn
in code ($ . , / -), so no entry here uses anything else.
"""

import functools
import hashlib
import re

HALVES = ("training", "evaluation")

FIRST_NAMES = """
Aaron Abigail Adam Adrian Aisha Alan Albert Alejandro Alex Alice Alicia Allison Amanda Amber Amir
Amy Ana Andre Andrea Andrew Angela Anita Ann Anthony Antonio Arjun Arthur Ashley Audrey Barbara
Benjamin Bernard Beth Betty Beverly Bill Bobby Bonnie Brandon Brenda Brian Brittany Bruce Bryan
Caleb Calvin Cameron Carl Carla Carlos Carmen Carol Caroline Carter Catherine Cecilia Chad Charles
Charlotte Chen Cheryl Chloe Chris Christina Christopher Cindy Claire Clara Craig Crystal Curtis
Cynthia Daniel Danielle Darius David Dawn Dean Deborah Denise Dennis Derek Diana Diane Dolores
Dominic Donald Donna Dorothy Douglas Duane Dylan Earl Eddie Edgar Edith Edward Eileen Elaine
Elena Elijah Elizabeth Ellen Emily Emma Eric Erica Erin Ernest Esther Ethan Eugene Eva Evelyn
Faith Farah Felix Fernando Fiona Frances Francis Frank Gabriel Gail Gary Gavin George Gerald
Gina Glen Gloria Grace Grant Greg Gwen Hana Hannah Harold Harry Hassan Hazel Heather Hector Helen
Henry Holly Howard Hugo Ian Irene Isaac Isabel Ivan Jack Jacob Jacqueline Jaime Jamal James Jane
Janet Janice Jared Jasmine Jason Javier Jean Jeff Jenna Jennifer Jeremy Jerome Jesse Jessica Jill
Joan Joel John Jordan Jorge Jose Joseph Joshua Joyce Juan Judith Julia Julian Julie Justin Karen
Karl Kate Katherine Kathleen Kayla Keith Kelly Kenneth Kevin Kim Kimberly Kyle Laura Lauren
Lawrence Leah Lee Leon Leslie Liam Lillian Linda Lisa Logan Lori Louis Lucas Lucy Luis Luke Lydia
Lynn Malik Marcus Margaret Maria Marie Marilyn Mario Mark Marsha Martin Marvin Mary Mason Matthew
Maya Megan Melissa Michael Michelle Miguel Mildred Miles Monica Nadia Nancy Naomi Natalie Nathan
Neil Nicholas Nicole Nina Noah Norma Olivia Omar Oscar Owen Pamela Patricia Patrick Paul Paula
Pedro Peggy Peter Philip Priya Rachel Rafael Ralph Ramon Raj Randy Raymond Rebecca Regina Renee
Ricardo Richard Rita Robert Roberto Robin Roger Ronald Rosa Rose Roy Ruby Russell Ruth Ryan Samuel
Sandra Sara Scott Sean Seth Shannon Sharon Sheila Shirley Simon Sofia Sonia Stanley Stephanie
Steven Susan Sylvia Tamara Tanya Teresa Terry Theresa Thomas Tiffany Timothy Tina Todd Tony Tracy
Travis Troy Tyler Valerie Vanessa Vernon Victor Victoria Vincent Virginia Walter Wanda Warren Wayne
Wendy Wesley William Willie Xavier Yolanda Yusuf Zachary Zoe
""".split()

LAST_NAMES = """
Abbott Acosta Adams Aguilar Ahmed Alexander Ali Allen Alvarez Anderson Andrews Armstrong Arnold
Austin Bailey Baker Baldwin Banks Barker Barnes Barrett Bates Beck Bell Bennett Berry Bishop Black
Blake Boyd Bradley Brady Brennan Brooks Brown Bryant Burke Burns Burton Butler Byrd Caldwell
Campbell Cannon Carlson Carpenter Carroll Carter Castillo Castro Chambers Chang Chapman Chavez
Chen Clark Cohen Cole Coleman Collins Cooper Cortez Cox Craig Crawford Cruz Cunningham Curtis
Daniels Davidson Davis Dawson Day Dean Delgado Diaz Dixon Douglas Doyle Duncan Dunn Edwards
Elliott Ellis Erickson Espinoza Evans Farmer Ferguson Fernandez Fields Fisher Fleming Fletcher
Flores Ford Foster Fowler Fox Francis Franklin Freeman Fuller Garcia Gardner Garrett Garza Gibson
Gill Gomez Gonzalez Goodman Gordon Graham Grant Graves Gray Green Greene Gregory Griffin Gupta
Gutierrez Hale Hall Hamilton Hansen Hanson Harper Harris Harrison Hart Harvey Hawkins Hayes Henderson
Henry Hernandez Herrera Hicks Hill Hoffman Holland Holmes Hopkins Howard Howell Hudson Hughes Hunt
Hunter Jackson Jacobs James Jenkins Jensen Johnson Johnston Jones Jordan Joseph Kaur Keller Kelley
Kelly Kennedy Khan Kim King Klein Knight Kumar Lambert Lane Larson Lawrence Lawson Lee Lewis Lin
Little Liu Long Lopez Lowe Lucas Lynch Mack Malone Mann Marshall Martin Martinez Mason Matthews
Maxwell May Mendoza Meyer Miles Miller Mills Mitchell Montgomery Moore Morales Moreno Morgan Morris
Morrison Murphy Murray Myers Nash Nelson Newman Nguyen Nichols Norman Norris Obrien Oliver Olson
Ortiz Owens Palmer Park Parker Patel Patterson Payne Pearson Pena Perez Perkins Perry Peters
Peterson Phillips Pierce Porter Powell Price Quinn Ramirez Ramos Ray Reed Reid Reyes Reynolds Rice
Richards Richardson Riley Rivera Roberts Robertson Robinson Rodriguez Rogers Romero Rose Ross
Russell Ryan Sanchez Sanders Santos Schmidt Schneider Schultz Scott Shah Shaw Shelton Silva Simmons
Simpson Singh Smith Snyder Soto Spencer Stanley Stephens Stevens Stewart Stone Sullivan Sutton
Swanson Taylor Thomas Thompson Torres Tran Tucker Turner Vargas Vasquez Wagner Walker Wallace Walsh
Walters Wang Ward Warren Washington Watkins Watson Weaver Webb Weber Wells West Wheeler White
Williams Willis Wilson Wolfe Wong Wood Woods Wright Wu Yang Young Zhang Zimmerman
""".split()

BUSINESS_WORDS = """
Acorn Alder Alpine Amber Anchor Apex Arbor Arrow Aspen Atlas Aurora Autumn Bay Beacon Bear Birch
Blue Bluff Bold Boulder Bridge Bright Brook Canyon Capital Cardinal Cascade Cedar Central Century
Champion Charter Cherry Circle Citrus Clear Cliff Clover Coastal Cobalt Columbia Compass Copper
Coral Cornerstone Cottage Country Creek Crescent Crown Crystal Cypress Delta Desert Diamond Eagle
East Echo Elm Emerald Evergreen Falcon Fern Fireside Forest Fountain Fox Frontier Garden Gateway
Golden Granite Green Grove Harbor Harvest Hawk Heritage Hickory Highland Hilltop Horizon Hudson
Indigo Iron Ivy Jade Juniper Keystone Lake Lakeside Landmark Laurel Legacy Liberty Lighthouse Lily
Linden Lotus Magnolia Main Maple Marble Meadow Mesa Midway Mill Mission Monarch Moss North Oak
Ocean Olive Orchard Pacific Palm Paramount Park Peak Pearl Pebble Pelican Pine Pinnacle Pioneer
Prairie Premier Quail Quarry Rain Ranch Raven Red Ridge River Riverside Rock Rose Ruby Sage Sapphire
Shore Sierra Silver Sky Spring Spruce Star Sterling Stone Summit Sun Sunrise Sunset Swift Tall
Timber Trail Tri-County Tulip Twin Union Valley Vista Walnut West Willow Wind Wolf Wren Zenith
""".split()

BUSINESS_KINDS = """
Accounting Appliance Auto Bakery Bike Books Builders Cabinets Carpentry Carpet Catering Cleaning
Coffee Computers Concrete Construction Consulting Contracting Dairy Dance Dental Design Distributors
Drywall Electric Engineering Excavating Farms Fencing Fitness Flooring Florist Foods Framing Fuel
Furniture Garage Glass Grocery Hardware Heating Insulation Insurance Kennels Landscaping Laundry
Lawn Lumber Machine Marine Masonry Medical Motors Moving Music Nursery Optical Orthodontics Paint
Painting Paving Pediatrics Exterminating Pets Pharmacy Photography Therapy Plumbing
Pools Pottery Printing Produce Realty Remodeling Rental Roofing Salon Seafood Septic Signs Siding
Solar Storage Supply Surveying Tailoring Tire Title Towing Travel Arborists Tutoring Upholstery
Veterinary Waste Water Welding Windows Wireless
""".split()

BUSINESS_SUFFIXES = ["LLC", "Inc", "Co", "Company", "Group", "Services", "Associates", "Partners",
                     "Corp", "Ltd", "and Sons", "Center", "Studio", "Clinic", "Shop", "Works"]

STREETS = """
Adams Alder Apple Ash Aspen Bay Beech Birch Bluebird Briar Brook Butternut Canal Canyon Cardinal
Carriage Cedar Center Chapel Cherry Chestnut Church Clay Clover College Cottonwood Country Creek
Crest Cypress Deer Dogwood Douglas Eagle Elm Fairway Fern Field Forest Fox Franklin Garden Glen
Grand Grant Hawthorn Hazel Heather Hemlock Hickory High Highland Hill Holly Honeysuckle Hunter
Iris Jackson Jefferson Juniper Kings Lake Laurel Lilac Lincoln Linden Locust Madison
Magnolia Main Maple Market Meadow Mill Mimosa Mulberry Myrtle North Oak Orchard Park
Pecan Pine Pinecrest Pleasant Poplar Prospect Quail Railroad Raven Redbud Ridge River
Hills Rose Sage School Sequoia Shady Spring Spruce State Sugar Summit Sunset Sycamore Tanager
Timber Valley Victory Vine Walnut Washington Water Willow Windsor Wood Woodland
""".split()

STREET_TYPES = ["St", "Ave", "Rd", "Dr", "Ln", "Blvd", "Ct", "Way", "Pl", "Cir", "Ter", "Pkwy",
                "Street", "Avenue", "Road", "Drive", "Lane"]

TOWNS = """
Ashford Ashland Auburn Avon Bedford Belmont Benton Berkley Bloomfield Bradford Bristol Brookfield
Burlington Camden Canton Carlisle Carrollton Cedarville Centerville Chester Clayton Clifton
Clinton Concord Cortland Dalton Danville Dayton Dover Easton Edgewood Elgin Elmwood Fairfield
Fairview Farmington Fayetteville Florence Franklin Fremont Georgetown Glendale Grafton Greenfield
Greenville Hamilton Hampton Hanover Harrisburg Hartford Highland Hillsboro Hudson Jackson
Jamestown Kingston Lakewood Lancaster Lebanon Lexington Lincoln Linden Livingston Madison Manchester
Marion Marshall Maysville Medford Middletown Milford Millbrook Milton Monroe Montrose Newport
Newton Norwood Oakdale Oakland Oxford Palmyra Paris Plainfield Pleasantville Plymouth Princeton
Quincy Redmond Richmond Riverside Rochester Rockford Roseville Salem Shelby Shelbyville Somerset
Springfield Stafford Stratford Sudbury Sunnyvale Troy Union Vernon Warren Washington Waverly
Wellington Westfield Weston Wilson Winchester Windsor Woodbury Woodstock York
""".split()

STATES = """AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH
NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY""".split()

# Bank names are coined from a first part and a second part, e.g. Amber + ridge.
BANK_FIRST = """
Amber Ash Aster Barley Birch Bramble Briar Bright Calder Cedar Clay Clover Copper Corn Cove Crane
Dale Dover Elder Ember Fallow Fern Flint Glade Gran Hale Haw Heather Holm Ivy Kestrel Lark Lind
Loch Marl Mead Merrow Moss Nettle Oaken Orrin Penn Quill Rook Rowan Rush Sable Sedge Shale Sorrel
Starling Tarn Teal Thistle Thorn Tide Vale Wick Willow Wold Wren Yarrow
""".split()
BANK_SECOND = """
bank brook bury combe croft dale field ford gate glen hall haven hollow holt hurst ley lock mark
meade mere mont more port ridge stead stone ton vale view wick wood worth
""".split()
BANK_KINDS = ["Bank", "Savings Bank", "National Bank", "Trust Company", "Credit Union",
              "Federal Savings", "Bank and Trust", "Community Bank", "State Bank", "Savings and Loan"]

# Memo texts written in NIST hand print. "#" marks a number drawn per check.
MEMOS = """
Rent|Groceries|Dinner|Lunch|Birthday|Birthday gift|Tuition|Car repair|Lawn care|Piano lessons
|Deposit|Security deposit|Utilities|Water bill|Electric bill|Gas bill|Babysitting|Donation|Dues
|Club dues|Gift|Repayment|Loan payment|Insurance|Daycare|Book club|Field trip|Tickets|Membership
|Consulting|Cleaning|Haircut|Feed|Room and board|Plumbing|Roof repair|Vet visit|Photos|Catering
|Firewood|Invoice #|Inv #|Acct #|Account #|Order #|Policy #|Lot #|Unit #|Rent - March|Rent - June
|Season pass|Camp fee|Team fees|Uniforms|Lessons|Tutoring|Snow removal|Painting|Supplies|Repairs
|Wedding gift|Graduation|Refund|Reimbursement|Mortgage|HOA dues|Property tax|Garden club|Pool fee
|Moving costs|Daycare - May|Taxes|Contractor|Window repair|Brakes|Tires|Boarding|Grooming
|Pet sitting|Dental|Eye exam|Copay|Pharmacy|Choir|Field rental|Band fees|Yearbook|Lunch money
""".replace("\n", "").split("|")

# Memo texts built only from words in the CVL texts, so the paired CVL writer can write them.
CVL_MEMOS = """
paper|computer|plants|animals|steel|power|models|computer models|speed|variety|fortune|points
|places|things|nature|surface|species|passage|years|builder|University|Technology|state|country
|full|first|one|the computer|for the plants|steel models|computer paper|plants and animals|my name
|the first|for the computer|power and speed|the University|the state|one sheet of paper|first years
""".replace("\n", "").split("|")

# Well-known real banks and credit unions. A coined bank name whose distinctive part equals
# one of these, or contains one of five letters or more, is rejected.
REAL_BANKS = """
JPMorgan Chase|Chase|Bank of America|Wells Fargo|Citibank|Citi|US Bank|U.S. Bank|PNC|Truist|
Goldman Sachs|Capital One|TD Bank|Charles Schwab|Bank of New York Mellon|BNY|State Street|
Citizens Bank|Fifth Third|First Citizens|Morgan Stanley|American Express|Huntington|Ally|
KeyBank|Regions|M&T Bank|BMO|Harris Bank|Northern Trust|Discover|Synchrony|Santander|
First Republic|Silicon Valley Bank|SVB|Silvergate|Signature Bank|Comerica|Zions|Webster|
First Horizon|Western Alliance|East West Bank|Popular|Banco Popular|Synovus|Valley National|
Wintrust|Cullen Frost|Frost Bank|BOK Financial|Bank of Oklahoma|Old National|Associated Bank|
Pinnacle|FNB|First National Bank|UMB|Prosperity|Hancock Whitney|Commerce Bank|Cadence|
Columbia Bank|Umpqua|Fulton|Bank OZK|United Community|Glacier|Ameris|Simmons|Texas Capital|
Axos|BankUnited|Eastern Bank|Atlantic Union|Independent Bank|First Interstate|Arvest|
Washington Federal|WaFd|Banner|Heartland|Trustmark|Renasant|WesBanco|Customers Bank|Provident|
Sandy Spring|EagleBank|Eagle Bank|Dime|Flagstar|New York Community|Apple Bank|Ridgewood|
Northfield|Glenview State Bank|Redwood|Rockland Trust|Cambridge Trust|Berkshire Bank|
Bangor Savings|Camden National|Middlesex Savings|Brookline Bank|Salem Five|Needham Bank|
Navy Federal|Pentagon Federal|PenFed|State Employees|SECU|BECU|Boeing Employees|SchoolsFirst|
Golden 1|Alliant|America First|Suncoast|First Tech|Mountain America|Randolph-Brooks|
Security Service|Lake Michigan|Digital Federal|DCU|Global Credit Union|Teachers Federal|
Bethpage|Patelco|VyStar|OnPoint|GreenState|Desert Financial|Delta Community|Star One|
Hughes Federal|Wright-Patt|Kinecta|Ent|Coastal Federal|Redstone|Visions|Tower Federal|
USAA|Chime|Varo|SoFi|Marcus|Barclays|HSBC|Deutsche Bank|UBS|Credit Suisse|BNP Paribas|
Societe Generale|ING|Rabobank|Lloyds|NatWest|Royal Bank of Scotland|Standard Chartered|
Royal Bank of Canada|RBC|Scotiabank|CIBC|Bank of Montreal|National Bank of Canada|
Desjardins|Mizuho|MUFG|Sumitomo|Union Bank|Bank of the West|BBVA|Compass Bank|Sovereign|
Wachovia|Washington Mutual|WaMu|SunTrust|BB&T|Countrywide|IndyMac|Golden West|World Savings|
Guaranty Bank|Colonial Bank|Downey Savings|Riggs|National City|Bank of Hawaii|First Hawaiian|
Central Pacific|American Savings|Mechanics Bank|Tri Counties|Farmers and Merchants|
First Midwest|MidFirst|Great Western|Home Savings|Peoples United|People's United|TCF|
Chemical Bank|Mercantile|First Merchants|Lakeland|Stock Yards|Republic Bank|Live Oak|
Seacoast|City National|CNB|Fremont Bank|Exchange Bank|Bremer|Fidelity|Vanguard|Edward Jones|
Merrill Lynch|Raymond James|LPL|Stifel|Woodforest|Stearns|Amerant|Centennial|Home BancShares|
Southside|First Financial|First Bank|FirstBank|Citizens|Peoples Bank|Community Bank|
Bank of the Ozarks|Hills Bank|Old Second|Midland States|Busey|First Busey|Heritage Bank|
Valley Bank|Summit Bank|Horizon Bank|Liberty Bank|Pioneer Bank|Frontier Bank|Sterling Bank|
Cornerstone Bank|Landmark Bank|Legacy Bank|Keystone Bank|Gateway Bank|Premier Bank|
Pacific Western|PacWest|Banc of California|Mechanics|Cathay|Hanmi|Preferred Bank|Hope Bank|
Bank of Marin|Heritage Oaks|Bank of Stockton|Five Star Bank|Westamerica|Bank of Clarke|
Burke and Herbert|Atlantic Capital|Ocean Bank|City First|Broadway|Carver|OneUnited|Mechanics and Farmers
""".replace("\n", "").split("|")

_GENERIC_BANK_WORDS = {"bank", "banks", "national", "savings", "trust", "company", "federal",
                       "credit", "union", "financial", "community", "state", "of", "the", "and",
                       "na", "group", "corporation", "bancorp", "loan", "fsb", "cu"}


def bank_core(name: str) -> str:
    """The distinctive part of a bank name, lower case without spaces."""
    words = re.findall(r"[a-z0-9]+", name.lower().replace("&", " and "))
    return "".join(w for w in words if w not in _GENERIC_BANK_WORDS)


REAL_BANK_CORES = frozenset(c for c in (bank_core(b) for b in REAL_BANKS) if c)


def is_real_bank(name: str) -> bool:
    core = bank_core(name)
    if not core:
        return True
    return core in REAL_BANK_CORES or any(len(c) >= 5 and c in core for c in REAL_BANK_CORES)


def half_of(list_name: str, item: str) -> str:
    digest = hashlib.sha256(f"{list_name}\x00{item.lower()}".encode()).digest()
    return HALVES[digest[0] & 1]


LISTS = {
    "first_names": FIRST_NAMES, "last_names": LAST_NAMES, "business_words": BUSINESS_WORDS,
    "business_kinds": BUSINESS_KINDS, "streets": STREETS, "towns": TOWNS, "states": STATES,
    "bank_first": BANK_FIRST, "bank_second": BANK_SECOND, "memos": MEMOS, "cvl_memos": CVL_MEMOS,
}


@functools.lru_cache(maxsize=None)
def part(list_name: str, half: str) -> tuple:
    if half not in HALVES:
        raise ValueError(f"unknown half {half!r}")
    items = sorted(set(LISTS[list_name]))
    return tuple(i for i in items if half_of(list_name, i) == half)
