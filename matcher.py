"""
Work out which known issue a driver is describing.

The text model has only ever seen the wordings in data/text/generate_dataset.py.
Given any other wording it still writes a fluent, confident diagnosis, but
usually for the wrong problem ("brakes failed" -> a whining fuel pump). So the
advisor does not ask it. This module maps the driver's words to a known issue,
whose answer is in the dataset, and says so when nothing fits well enough.

Dangerous situations are checked before anything else and get fixed advice.
"""

import importlib.util
import math
import re
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "vehicle_text_dataset", Path(__file__).parent / "data" / "text" / "generate_dataset.py")
_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dataset)

# Damage rather than faults. These are not in the dataset, so the text model never learned them.
DAMAGE_ISSUES = [
    dict(
        key="body_damage",
        phrasings=["my car got damaged", "there is a dent in the door", "the bumper is broken and hanging off",
                   "someone scratched my car while it was parked"],
        diagnosis="Dents, scratches and broken panels are often only cosmetic, but a harder hit can also damage the lights, "
                  "radiator, wheels or suspension behind them.",
        actions="Do not drive if a panel touches a tire, fluid is leaking, a light is broken, or the steering or brakes feel "
                "different. Take photos, tell your insurer before repairing anything, and have a body shop check for hidden damage.",
        urgency="medium",
    ),
    dict(
        key="broken_glass",
        phrasings=["the windshield is cracked", "a stone chipped my windshield", "the car window glass is broken",
                   "someone smashed my car window"],
        diagnosis="Glass is usually cracked or broken by a stone, an impact or a break-in. A chip can spread into a long crack, and "
                  "a cracked windshield protects you less in a crash.",
        actions="Do not drive if the crack blocks your view or the glass is loose. Have a small chip repaired soon, have larger "
                "cracks or broken glass replaced, and check whether your insurance covers it.",
        urgency="medium",
    ),
]

ISSUES = {issue["key"]: issue for issue in _dataset.ISSUES + DAMAGE_ISSUES}

# At or above ANSWER_SCORE, and ahead of the runner-up by ANSWER_MARGIN, we answer.
# Between SUGGEST_SCORE and that, we ask the driver to pick. Below it, we don't know.
ANSWER_SCORE = 0.62
ANSWER_MARGIN = 0.08
SUGGEST_SCORE = 0.34
MAX_SUGGESTIONS = 4

# Short everyday wordings, to go with the longer ones in the dataset.
EXTRA_PHRASINGS = {
    "wont_start_clicking": ["car clicks but does not start", "clicking sound when starting"],
    "wont_start_no_sound": ["car is dead", "nothing happens when I turn the key", "no power car will not start"],
    "check_engine_flashing": ["check engine light flashing", "check engine light blinking"],
    "overheating": ["car is overheating", "engine is too hot", "steam from the hood"],
    "brake_squeal": ["brakes squeal", "brake noise squeaking"],
    "brake_grinding": ["brakes are grinding", "grinding noise when braking"],
    "transmission_slipping": ["gear is slipping", "transmission slipping"],
    "transmission_hard_shift": ["gear shifting is hard", "jerk when changing gear"],
    "battery_dead_recurring": ["battery keeps dying", "battery drains overnight", "battery is dead"],
    "alternator_failing": ["battery not charging while driving", "alternator problem", "headlights are dim"],
    "ac_not_cooling": ["AC not cooling", "AC blowing hot air"],
    "ac_intermittent": ["AC cools only sometimes"],
    "steering_noise": ["noise when turning the steering wheel"],
    "steering_vibration": ["steering wheel shakes at high speed", "car vibrates at high speed"],
    "flat_tire": ["flat tire", "tire puncture", "tire damaged", "tire burst"],
    "oil_leak": ["oil leak", "oil leaking under the car"],
    "exhaust_white_smoke": ["white smoke from exhaust"],
    "exhaust_blue_smoke": ["blue smoke from exhaust"],
    "rough_idle": ["engine shakes when idling", "rough idle"],
    "stalling": ["engine stalls", "engine stops when idling", "engine shuts off when idling", "engine dies while driving"],
    "clunk_over_bumps": ["clunk noise over bumps", "noise on bad roads"],
    "belt_squeal": ["squealing noise from engine on cold start", "belt noise"],
    "timing_noise": ["rattling noise from engine at start", "timing chain noise"],
    "fuel_pump_whine": ["whining noise from fuel tank", "fuel pump noise"],
    "poor_fuel_economy": ["bad mileage", "low fuel average", "car uses too much fuel"],
    "transmission_fluid_leak": ["red fluid leak", "transmission fluid leak"],
    "clutch_slipping": ["clutch is slipping", "clutch slip"],
    "grinding_gears_manual": ["gears grind when shifting"],
    "windows_not_working": ["power windows not working", "window not working"],
    "dash_lights_flicker": ["dashboard lights flicker"],
    "radiator_fan_issue": ["engine gets hot in traffic", "radiator fan not working"],
    "rotten_egg_smell": ["rotten egg smell"],
    "wheel_bearing_noise": ["humming noise from wheel at speed", "wheel bearing noise"],
    "cv_joint_click": ["clicking noise when turning"],
    "suspension_knock": ["knocking noise from front suspension"],
    "light_out": ["headlight not working", "brake light not working", "tail light bulb out"],
    "wiper_failure": ["wipers not working"],
    "key_fob_issue": ["key fob not working", "remote key not working"],
    "airbag_light_on": ["airbag light on"],
    "parking_sensor_issue": ["parking sensor beeping", "parking sensor not working"],
    "battery_light": ["battery light on"],
    "check_engine_light": ["check engine light on"],
    "oil_pressure_light": ["oil light on", "oil pressure low"],
    "brake_warning_light": ["brake light on dashboard", "brake warning light on"],
    "abs_warning_light": ["ABS light on"],
    "coolant_temp_warning": ["temperature light on", "coolant light on"],
    "tire_pressure_light": ["tire pressure low", "tire pressure light on"],
    "seatbelt_warning_light": ["seatbelt light on"],
    "fuel_low_light": ["fuel light on"],
    "visible_leak": ["fluid leaking under the car", "puddle under the car"],
    "frayed_belt": ["belt is cracked", "belt is frayed"],
    "keys_locked_inside": ["locked my keys in the car", "keys are inside the car"],
    "key_fob_dead_lockout": ["key fob dead can not unlock car"],
    "window_stuck_up": ["window will not go down", "window stuck closed"],
    "window_stuck_down": ["window stuck down", "window will not go up", "window will not close"],
    "sunroof_stuck": ["sunroof will not close", "sunroof stuck"],
    "alarm_going_off_randomly": ["car alarm keeps going off"],
    "wont_shift_out_of_park": ["stuck in park"],
    "trunk_wont_open": ["trunk will not open"],
    "immobilizer_lockout": ["immobilizer light", "security light flashing car will not start"],
    "remote_start_not_working": ["remote start not working"],
    "central_locking_not_working": ["central locking not working", "door locks not working"],
    "power_seat_not_adjusting": ["seat not moving", "power seat not working"],
    "cruise_control_not_engaging": ["cruise control not working"],
    "infotainment_screen_frozen": ["touchscreen not working", "infotainment screen frozen", "radio not working"],
    "usb_port_not_charging": ["USB port not working", "phone not charging in car"],
    "backup_camera_no_image": ["reverse camera not working"],
    "horn_not_working": ["horn not working"],
    "dome_light_stuck_on": ["cabin light will not turn off", "interior light stays on"],
    "fuel_cap_wont_open": ["fuel cap will not open"],
    "ignition_wont_turn": ["key will not turn", "key stuck in ignition"],
    "spare_key_fob_not_pairing": ["new key fob not pairing", "spare key not working"],
    "defroster_not_clearing_windshield": ["windshield fogging up", "defroster not working"],
    "body_damage": ["car body is damaged", "dent", "scratch", "scratches on the car paint", "bumper damaged", "mirror broken",
                    "door damaged"],
    "broken_glass": ["windshield or window glass broken", "windshield crack", "glass broken"],
}

# --- emergencies ---------------------------------------------------------

_NOT = r"(?:not|wont|dont|doesnt|didnt|cant|cannot|stopped|isnt|arent)"
_FUEL = r"(?:petrol|fuel|gas|gasoline|diesel|cng|lpg)"
_EMERGENCY_NUMBER = "your local emergency number (112 in India)"

EMERGENCIES = [
    dict(
        key="accident",
        pattern=re.compile(
            r"\baccidents?\b|\bcollision\b|\bcollided\b|\brear ended\b|\b(?:car|vehicle) (?:has |had |got |was |is )?(?:a )?crash(?:ed)?\b"
            r"|\bcrashed (?:my|the|our|into|in)\b|\b(?:overturned|rolled over|flipped over)\b|\bairbags? (?:has |have )?(?:deployed|opened|went off)\b"
            r"|\b(?:hit|hits|rammed|banged)(?: \w+)? (?:by |into |with )?(?:a |an |the |my |another )*"
            r"(?:car|truck|bus|bike|motorcycle|scooter|auto|vehicle|tree|pole|wall|divider|gate|person|pedestrian|cow|dog|animal)\b"),
        title="After an accident",
        diagnosis="People come first. A car can also have hidden damage to its steering, brakes, wheels or fuel lines, even if it "
                  "looks fine.",
        actions=f"Stop, switch the engine off and turn on the hazard lights. Check whether anyone is hurt and call {_EMERGENCY_NUMBER} "
                f"if they are, or if you see smoke or smell fuel. Move away from traffic if you can. Take photos, swap details with the "
                f"other driver, and tell your insurer. Do not drive the car until a mechanic has checked it.",
    ),
    dict(
        key="fire",
        pattern=re.compile(
            r"\bon fire\b|\b(?:caught|catch|catching|catches) fire\b|\bflames?\b|\bfire\b.*\b(?:engine|hood|bonnet|car|dash\w*)\b"
            r"|\bsmok(?:e|ing)\b.*\b(?:hood|bonnet|engine|dash\w*|inside|cabin|wir\w+|battery)\b"
            r"|\b(?:hood|bonnet|engine|dash\w*|cabin|wir\w+|battery) (?:is |are |has |started )?(?:smok\w+|burning)\b"
            r"|\bburn(?:ing|t) (?:\w+ )?smell\b.*\b(?:dash\w*|inside|cabin|wir\w+|vents?)\b|\b(?:burning|burnt|melting) (?:plastic|rubber|wir\w+|electrical)\b"),
        title="Possible fire",
        diagnosis="Smoke or flames from the engine bay or cabin can mean the car is on fire or about to catch fire.",
        actions=f"Stop somewhere safe, switch the engine off, and get everyone out and well away from the car. "
                f"Do not open the hood. Call {_EMERGENCY_NUMBER}.",
    ),
    dict(
        key="brake_failure",
        pattern=re.compile(
            rf"\bbrakes? (?:have |has |had |are |is |just |suddenly |completely )*(?:fail\w*|gone|{_NOT} (?:work\w*|stop\w*|respond\w*|hold\w*))\b"
            r"|\b(?:no|lost|lose|losing) (?:my |the )?brakes?\b(?! (?:light|lamp|noise|dust))|\bbrakes? failure\b"
            r"|\bbrakes?\b.*\b(?:floor|spongy|sinks?|sinking)\b|\bbrake pedal\b.*\b(?:soft|loose|all the way|down)\b"
            rf"|\b(?:car|vehicle) (?:is |does |will |can )?{_NOT} stop(?:ping)?(?: when\b| at\b| if\b|$)"
            r"|\b(?:cant|cannot|can not|unable to) stop the (?:car|vehicle)\b"),
        title="Possible brake failure",
        diagnosis="A pedal that goes to the floor, feels spongy or does nothing means the brakes may not stop the car.",
        actions=f"Do not drive the car. If you are moving, pump the brake pedal, shift to a lower gear, ease on the parking "
                f"brake and steer to a safe place. Have the car towed to a mechanic. If anyone is in danger, call {_EMERGENCY_NUMBER}.",
    ),
    dict(
        key="fuel_leak",
        pattern=re.compile(
            rf"\b{_FUEL} (?:is |tank |line |pipe )*(?:smell\w*|leak\w*|odou?r|dripping)\b"
            rf"|\b(?:smell\w*|leak\w*|odou?r)(?: strongly)?(?: of| like| from)?(?: the)? {_FUEL}\b"),
        title="Possible fuel leak",
        diagnosis="A smell of fuel, or fuel dripping from the car, can mean a leak that a spark could ignite.",
        actions=f"Switch the engine off, do not restart it, and keep flames and cigarettes away. Move everyone away from the "
                f"car and have it towed to a mechanic. If fuel is pooling or you see smoke, call {_EMERGENCY_NUMBER}.",
    ),
    dict(
        key="steering_failure",
        pattern=re.compile(
            rf"\b(?:cant|cannot|can not|unable to) steer\b|\bsteering (?:has |have |is |just |suddenly )*(?:fail\w*|gone|{_NOT} (?:work\w*|respond\w*))\b"
            r"|\b(?:no|lost) steering\b|\bsteering\b.*\b(?:locked|locks|jammed)\b.*\bdriving\b"),
        title="Possible steering failure",
        diagnosis="Steering that locks up or stops responding means the car cannot be controlled safely.",
        actions=f"Do not drive the car. If you are moving, slow down gently, switch on the hazard lights and stop as soon as it "
                f"is safe. Have the car towed to a mechanic. If anyone is in danger, call {_EMERGENCY_NUMBER}.",
    ),
    dict(
        key="stuck_accelerator",
        pattern=re.compile(
            r"\b(?:accelerator|gas pedal|throttle|race)\b.*\b(?:stuck|jammed)\b|\bstuck (?:accelerator|throttle|gas pedal)\b"
            r"|\b(?:accelerat\w+|speed\w*) (?:up )?(?:by itself|on its own)\b"),
        title="Possible stuck accelerator",
        diagnosis="An accelerator that sticks or a car that speeds up by itself can cause a crash.",
        actions="If you are moving, brake firmly, shift to neutral, steer to a safe place and switch the engine off once stopped. "
                "Do not drive the car again until a mechanic has checked it.",
    ),
]

# --- turning words into comparable stems ----------------------------------

_SYNONYM_PHRASES = [
    (r"\bseat belt", "seatbelt"), (r"\bair ?con(?:ditioning|ditioner)?\b", "ac"), (r"\ba c\b", "ac"),
    (r"\btail ?lights?\b", "taillight"), (r"\bhead ?(?:lights?|lamps?)\b", "headlight"),
    (r"\bwind ?(?:shield|screen)\b", "windshield"), (r"\btouch screen\b", "touchscreen"), (r"\bsun roof\b|\bmoonroof\b", "sunroof"),
    (r"\bfuel (?:economy|average|efficiency)\b|\bgas mileage\b", "mileage"), (r"\bself start\b", "start"),
    (r"\b(?:can|does|do|did|is|are|will|would) not\b|\bcannot\b", "not"), (r"\btoo hot\b", "overheat"),
    # A damaged mechanical part is not body damage, so go by the part alone.
    (r"\b(engine|battery|transmission|gearbox|suspension|clutch|radiator|alternator|brakes?|belt|ac) "
     r"(?:is |are |was |got |has |have )*(?:damaged?|broken?)\b", r"\1"),
    (r"\b(?:broke|broken|break|breaks) ?down\b|\bbreakdown\b", "not start"),
    (r"\bsecurity system\b", "alarm"), (r"\banti lock brakes?\b", "abs"), (r"\bair ?bags?\b", "airbag"),
]
_SYNONYMS = {
    "tyre": "tire", "tyres": "tire", "petrol": "fuel", "gas": "fuel", "diesel": "fuel", "bonnet": "hood", "boot": "trunk", "dicky": "trunk",
    "silencer": "exhaust", "tailpipe": "exhaust", "squeak": "squeal", "squeaky": "squeal", "screech": "squeal", "gearbox": "transmission",
    "dashboard": "dash", "remote": "fob", "lamp": "light", "symbol": "light", "icon": "light", "reverse": "backup", "rear": "backup",
    "wont": "not", "cant": "not", "dont": "not", "doesnt": "not", "isnt": "not", "arent": "not", "didnt": "not", "stopped": "not", "unable": "not",
    "blinking": "flash", "shaking": "vibrate", "vibration": "vibrate", "vibrations": "vibrate", "hanging": "frozen", "hangs": "frozen", "hung": "frozen",
    "dented": "dent", "scratched": "scratch", "cracked": "crack", "cracks": "crack", "smashed": "broken", "shattered": "broken", "broke": "broken", "shake": "vibrate", "judder": "vibrate", "puncture": "flat", "punctured": "flat",
    "sound": "noise", "warm": "hot", "windscreen": "windshield", "sulfur": "egg", "coolant": "coolant", "foggy": "fog",
    "dying": "die", "dies": "die", "died": "die", "dead": "die", "average": "mileage", "vehicle": "car", "auto": "car",
}
_STOPWORDS = set(
    "a an the i im my me we our you your it its this that these those is are was were be been am and or but so if as of on in at to from "
    "for with by up out there theres here has have had having do does did just really very some any all when while whenever every time "
    "even than then also into car engine like seems feel feels get gets got getting keep keeps can will would should could hear see make "
    "makes making please help problem issue what why how much about going go goes back after before now anymore more no only one".split())


def label(key: str) -> str:
    """A short name for an issue that a driver will recognise."""
    name = EXTRA_PHRASINGS[key][0]
    return name[0].upper() + name[1:]


def _clean(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("'", "")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def _stem(word: str) -> str:
    word = _SYNONYMS.get(word, word)
    for suffix in ("ing", "ed", "es", "s", "y", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[:-len(suffix)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "ls":
                word = word[:-1]
            break
    return _SYNONYMS.get(word, word)


def _stems(text: str) -> frozenset:
    text = _clean(text)
    for pattern, replacement in _SYNONYM_PHRASES:
        text = re.sub(pattern, replacement, text)
    return frozenset(_stem(w) for w in text.split() if w not in _STOPWORDS)


_PHRASES = {key: [_stems(p) for p in issue["phrasings"] + EXTRA_PHRASINGS[key]] for key, issue in ISSUES.items()}
_VOCAB = {key: frozenset().union(*phrases) for key, phrases in _PHRASES.items()}
_COUNTS = {}
for _words in _VOCAB.values():
    for _word in _words:
        _COUNTS[_word] = _COUNTS.get(_word, 0) + 1


def _weight(words) -> float:
    """Rare words say more about the issue than common ones. Words we have never seen count the most."""
    return sum(math.log(1 + len(ISSUES) / _COUNTS.get(w, 1)) for w in words)


def _score(query: frozenset, key: str) -> float:
    closest = max(2 * _weight(query & p) / (_weight(query) + _weight(p)) for p in _PHRASES[key])
    explained = _weight(query & _VOCAB[key]) / _weight(query)
    return (closest + explained) / 2


def find_emergency(text: str):
    text = _clean(text)
    return next((e for e in EMERGENCIES if e["pattern"].search(text)), None)


def match(text: str):
    """Return (issue key or None, [keys the driver could pick from instead])."""
    query = _stems(text)
    if not query:
        return None, []
    ranked = sorted(((_score(query, key), key) for key in ISSUES), reverse=True)
    suggestions = [key for score, key in ranked[:MAX_SUGGESTIONS] if score >= SUGGEST_SCORE]
    (best, key), (runner_up, _) = ranked[:2]
    if best >= ANSWER_SCORE and best - runner_up >= ANSWER_MARGIN:
        return key, suggestions[1:]
    return None, suggestions
