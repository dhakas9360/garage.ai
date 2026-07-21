"""
Generate the synthetic vehicle-diagnostic text corpus.

Real large "vehicle problem -> expert diagnosis" datasets aren't freely
available, so we build our own using templates: common automotive issues
(mechanical, electrical, and dashboard-warning-light categories) plus a batch
of "non-visual" issues that have no visible symptom at all (keys locked
inside, a stuck window, a dead remote...) - those can only ever be diagnosed
from a text description, never a photo, which is why they exist here.

Each issue has a few different ways a driver might describe it, combined with
randomized car details (make/model/year/mileage). This gives the eventual
language model enough *repetition* to learn real structure/patterns, while
having enough *variety* that it isn't purely memorizing one sentence per issue.

A handful of issue keys are deliberately named to match the vision model's
class names (see data/images/generate_dataset.py) - advisor.py uses that to
hand a photo's predicted class straight to this same text model as a prompt.

Output: car_dataset.jsonl, one JSON object per line, shaped like:
{
  "car_make": "Honda", "car_model": "Civic", "car_year": 2016,
  "problem_description": "...", "diagnosis": "...",
  "recommended_actions": "...", "urgency": "medium"
}
"""

import json
import random
from pathlib import Path

random.seed(42)  # reproducible dataset

CARS = {
    "Honda": ["Civic", "Accord", "CR-V", "Pilot"],
    "Toyota": ["Corolla", "Camry", "RAV4", "Highlander"],
    "Ford": ["F-150", "Focus", "Escape", "Explorer"],
    "Chevrolet": ["Malibu", "Silverado", "Equinox", "Tahoe"],
    "Nissan": ["Altima", "Sentra", "Rogue", "Pathfinder"],
    "BMW": ["3 Series", "5 Series", "X3", "X5"],
    "Volkswagen": ["Jetta", "Golf", "Passat", "Tiguan"],
    "Hyundai": ["Elantra", "Sonata", "Tucson", "Santa Fe"],
    "Mahindra": ["XUV700", "Scorpio", "Thar", "Bolero"],
    "Maruti Suzuki": ["Swift", "Baleno", "Ertiga", "Brezza"],
    "Tata": ["Nexon", "Harrier", "Altroz", "Punch"],
}

MILEAGE_PHRASES = [
    "", " The car has about {m} km on it.", " It has roughly {m} kilometers so far.",
    " Odometer reads around {m} km.",
]

# --- Mechanical / electrical issues (audio, feel, smell - not photo-diagnosable) ---
MECHANICAL_ISSUES = [
    dict(
        key="wont_start_clicking",
        phrasings=[
            "the car won't start, it just makes a clicking sound when I turn the key",
            "engine won't crank, I hear rapid clicking from under the hood when starting",
            "turning the key does nothing but click, click, click",
        ],
        diagnosis="The rapid clicking points to a weak or dead battery, or a failing starter "
                  "solenoid not getting enough current to engage the starter motor.",
        actions="Test battery voltage and terminals, check for corrosion, load-test the battery, "
                "and inspect the starter solenoid connections.",
        urgency="medium",
    ),
    dict(
        key="wont_start_no_sound",
        phrasings=[
            "car is completely dead, no lights, no sound at all when I try to start it",
            "nothing happens at all when I turn the key, totally silent",
            "no crank, no click, no dashboard lights when starting",
        ],
        diagnosis="Complete silence with no dashboard lights usually means a fully dead battery, "
                  "a disconnected battery terminal, or a blown main fuse.",
        actions="Check battery connections for looseness or corrosion, verify battery charge, "
                "inspect the main fuse box for a blown fuse.",
        urgency="medium",
    ),
    dict(
        key="check_engine_flashing",
        phrasings=[
            "check engine light is flashing and the car is running rough",
            "the engine light is blinking and I feel the car shaking while idling",
            "flashing check engine light with noticeable misfire",
        ],
        diagnosis="A flashing check engine light indicates an active engine misfire, which can "
                  "quickly damage the catalytic converter if the car keeps being driven.",
        actions="Stop driving as soon as safely possible, scan for misfire codes, and inspect "
                "spark plugs, ignition coils, and fuel injectors.",
        urgency="high",
    ),
    dict(
        key="overheating",
        phrasings=[
            "temperature gauge is climbing into the red and I see steam from the hood",
            "engine is overheating, gauge near max and there's a burning smell",
            "car started overheating on the highway, needle pinned to hot",
        ],
        diagnosis="Overheating with visible steam suggests coolant loss, a failed thermostat, "
                  "a bad radiator fan, or a water pump failure.",
        actions="Pull over and let the engine cool before opening the hood, check coolant level "
                "when safe, inspect for leaks, and test the radiator fan and thermostat.",
        urgency="high",
    ),
    dict(
        key="brake_squeal",
        phrasings=[
            "brakes squeal every time I press the pedal, especially at low speed",
            "I hear a high-pitched squeak whenever I brake",
            "squealing noise from the brakes that gets worse in the morning",
        ],
        diagnosis="A high-pitched squeal is typically the brake pad wear indicator scraping "
                  "the rotor, signaling the pads are close to needing replacement.",
        actions="Inspect brake pad thickness on all four wheels and replace pads if they are "
                "near the wear limit.",
        urgency="medium",
    ),
    dict(
        key="brake_grinding",
        phrasings=[
            "brakes are making a grinding metal-on-metal sound",
            "I hear grinding when I press the brake pedal, feels rough",
            "loud grinding noise from the wheels every time I stop",
        ],
        diagnosis="Grinding usually means the brake pads are fully worn down and the metal "
                  "backing plate is now contacting the rotor, which can damage the rotor.",
        actions="Stop driving hard on the brakes if possible and have the pads and rotors "
                "inspected and replaced immediately.",
        urgency="high",
    ),
    dict(
        key="transmission_slipping",
        phrasings=[
            "the transmission feels like it's slipping, engine revs but the car doesn't speed up",
            "car hesitates and RPMs jump before it actually accelerates",
            "transmission slips between gears, especially going uphill",
        ],
        diagnosis="Slipping between gears with rising RPM but little acceleration points to worn "
                  "clutch packs, low or degraded transmission fluid, or a failing torque converter.",
        actions="Check transmission fluid level and condition, and have the transmission "
                "diagnosed by a specialist if fluid looks fine.",
        urgency="high",
    ),
    dict(
        key="transmission_hard_shift",
        phrasings=[
            "car shifts really hard between first and second gear",
            "there's a hard clunk when shifting gears",
            "gear changes feel rough and jerky, especially from a stop",
        ],
        diagnosis="Hard or jerky shifting can stem from low transmission fluid, a failing "
                  "solenoid, or worn engine/transmission mounts amplifying the shift feel.",
        actions="Check transmission fluid level and color, inspect engine and transmission "
                "mounts, and scan for transmission trouble codes.",
        urgency="medium",
    ),
    dict(
        key="battery_dead_recurring",
        phrasings=[
            "battery keeps dying overnight even though I drive every day",
            "I keep needing a jump start, battery seems to drain fast",
            "car battery is dead again, this is the third time this month",
        ],
        diagnosis="Recurring battery drain usually means a parasitic electrical draw, a failing "
                  "alternator not fully recharging the battery, or an old battery near end of life.",
        actions="Test alternator output, measure parasitic draw with a multimeter, and load-test "
                "the battery to check its remaining capacity.",
        urgency="medium",
    ),
    dict(
        key="alternator_failing",
        phrasings=[
            "dashboard lights are dimming and battery light is on while driving",
            "headlights flicker and get dim, especially at idle",
            "battery warning light came on and electronics seem weak",
        ],
        diagnosis="Dimming lights combined with a battery warning light points to a failing "
                  "alternator not supplying enough charging current.",
        actions="Test alternator output voltage under load and inspect the drive belt and "
                "alternator connections.",
        urgency="medium",
    ),
    dict(
        key="ac_not_cooling",
        phrasings=[
            "air conditioning blows air but it's not cold at all",
            "AC just blows warm air no matter the setting",
            "air conditioner stopped cooling suddenly",
        ],
        diagnosis="Warm air from the AC usually means low refrigerant from a leak, a failed "
                  "compressor clutch, or a blocked condenser.",
        actions="Check refrigerant pressure, inspect for leaks with a UV dye or electronic "
                "sniffer, and test the AC compressor clutch engagement.",
        urgency="low",
    ),
    dict(
        key="ac_intermittent",
        phrasings=[
            "AC is cold sometimes and warm other times, seems random",
            "air conditioning cuts out randomly while driving",
            "cold air comes and goes with no clear pattern",
        ],
        diagnosis="Intermittent cooling often points to a failing AC compressor clutch, a "
                  "faulty pressure switch, or an electrical connection issue in the AC circuit.",
        actions="Inspect the AC compressor clutch cycling, test pressure switches, and check "
                "wiring connectors for corrosion.",
        urgency="low",
    ),
    dict(
        key="steering_noise",
        phrasings=[
            "I hear a whining noise when turning the steering wheel",
            "steering makes a groaning sound at low speed turns",
            "power steering whines especially when parking",
        ],
        diagnosis="Whining during turns commonly indicates low power steering fluid, air in the "
                  "system, or a worn power steering pump.",
        actions="Check power steering fluid level and condition, inspect for leaks, and listen "
                "for pump noise changes with fluid topped up.",
        urgency="low",
    ),
    dict(
        key="steering_vibration",
        phrasings=[
            "steering wheel vibrates at highway speed",
            "I feel shaking through the steering wheel around 100 km/h",
            "steering shakes noticeably above a certain speed",
        ],
        diagnosis="Speed-related steering wheel vibration is most often caused by unbalanced "
                  "tires, warped brake rotors, or a bent wheel.",
        actions="Have tires balanced and inspected, check rotors for warping, and inspect "
                "wheels for damage.",
        urgency="medium",
    ),
    dict(
        key="flat_tire",
        phrasings=[
            "I have a flat tire, it went down suddenly while parked",
            "tire is completely flat this morning, was fine yesterday",
            "picked up a nail and now the tire is flat",
        ],
        diagnosis="A sudden flat is most likely a puncture from road debris such as a nail or "
                  "screw, or a valve stem failure.",
        actions="Inspect the tire for visible punctures, use a plug kit for small repairable "
                "punctures, or replace the tire if damage is severe.",
        urgency="medium",
    ),
    dict(
        key="oil_leak",
        phrasings=[
            "I see oil spots under the car where it's parked",
            "there's an oil leak dripping from underneath the engine",
            "noticing oil stains on the driveway every few days",
        ],
        diagnosis="Oil spots under the engine area typically come from a worn valve cover "
                  "gasket, oil pan gasket, or a failing oil seal.",
        actions="Check oil level regularly, look for the source of the leak with a shop light, "
                "and have gaskets or seals replaced as needed.",
        urgency="medium",
    ),
    dict(
        key="exhaust_white_smoke",
        phrasings=[
            "thick white smoke is coming from the exhaust",
            "white smoke pours out the tailpipe especially on cold mornings",
            "seeing constant white exhaust smoke while driving",
        ],
        diagnosis="Persistent thick white smoke, beyond normal cold-morning condensation, often "
                  "indicates coolant burning in the combustion chamber from a blown head gasket.",
        actions="Check coolant level and look for a milky residue on the oil dipstick, and have "
                "the head gasket inspected as soon as possible.",
        urgency="high",
    ),
    dict(
        key="exhaust_blue_smoke",
        phrasings=[
            "blue smoke comes out the exhaust, especially at startup",
            "exhaust is smoking blue-ish when I accelerate",
            "noticing bluish smoke from the tailpipe recently",
        ],
        diagnosis="Blue exhaust smoke indicates the engine is burning oil, commonly from worn "
                  "piston rings, valve seals, or a failing turbocharger seal.",
        actions="Monitor oil consumption between changes, and have a compression test done to "
                "assess engine wear.",
        urgency="medium",
    ),
    dict(
        key="rough_idle",
        phrasings=[
            "engine idles rough and shakes at a stop light",
            "car vibrates a lot while idling in park",
            "rough, uneven idle that feels like it might stall",
        ],
        diagnosis="A rough idle is commonly caused by a vacuum leak, dirty fuel injectors, worn "
                  "spark plugs, or a failing ignition coil.",
        actions="Inspect vacuum hoses for cracks, check spark plug condition, and scan for "
                "misfire codes.",
        urgency="low",
    ),
    dict(
        key="stalling",
        phrasings=[
            "the car keeps stalling at stop signs and red lights",
            "engine dies randomly when I come to a stop",
            "car shuts off unexpectedly while idling",
        ],
        diagnosis="Stalling at idle can be caused by a failing idle air control valve, a dirty "
                  "throttle body, or a weak fuel pump losing pressure.",
        actions="Clean the throttle body, test the idle air control valve, and check fuel "
                "pressure at idle.",
        urgency="medium",
    ),
    dict(
        key="clunk_over_bumps",
        phrasings=[
            "I hear a clunking noise every time I go over a bump",
            "suspension clunks loudly on rough roads",
            "there's a knocking sound from underneath when hitting potholes",
        ],
        diagnosis="Clunking over bumps usually points to worn suspension components such as "
                  "sway bar end links, control arm bushings, or worn struts.",
        actions="Inspect sway bar links, control arm bushings, and struts/shocks for play or "
                "damage.",
        urgency="low",
    ),
    dict(
        key="belt_squeal",
        phrasings=[
            "there's a loud squealing belt noise on startup",
            "engine squeals for a few seconds every cold morning",
            "belt squeal happens when accelerating",
        ],
        diagnosis="A squealing belt noise is typically a worn or loose serpentine belt, or a "
                  "seized/failing pulley or belt tensioner.",
        actions="Inspect the serpentine belt for cracking or glazing, and check tensioner and "
                "pulleys for smooth operation.",
        urgency="low",
    ),
    dict(
        key="timing_noise",
        phrasings=[
            "I hear a rattling noise from the engine at startup that fades after a few seconds",
            "there's a metallic rattle up front right when I start the car",
            "engine makes a chain-rattling sound briefly on cold starts",
        ],
        diagnosis="A brief rattle on cold start is a common sign of a stretched timing chain or "
                  "low oil pressure delaying the chain tensioner from taking up slack.",
        actions="Check oil level and quality, and have the timing chain and tensioner inspected "
                "before the noise worsens.",
        urgency="medium",
    ),
    dict(
        key="fuel_pump_whine",
        phrasings=[
            "I hear a whining noise from the back of the car near the fuel tank",
            "there's a high-pitched whine that changes with speed, seems to come from the tank area",
            "fuel tank area makes a constant whining sound while driving",
        ],
        diagnosis="A whine from the fuel tank area is typically the fuel pump working harder "
                  "than normal, which can precede pump failure.",
        actions="Have the fuel pump noise and fuel pressure tested, and consider replacing the "
                "pump if pressure is inconsistent.",
        urgency="medium",
    ),
    dict(
        key="poor_fuel_economy",
        phrasings=[
            "gas mileage has gotten a lot worse recently",
            "I'm filling up way more often than I used to",
            "fuel economy dropped noticeably over the last month",
        ],
        diagnosis="A sudden drop in fuel economy often comes from a dirty air filter, worn "
                  "oxygen sensor, low tire pressure, or a stuck-open thermostat.",
        actions="Check tire pressure, replace the air filter if dirty, and scan for oxygen "
                "sensor or fuel trim related codes.",
        urgency="low",
    ),
    dict(
        key="transmission_fluid_leak",
        phrasings=[
            "there's reddish fluid leaking under the middle of the car",
            "I see red spots on the ground under the transmission area",
            "reddish fluid puddle forming where the car is parked",
        ],
        diagnosis="Reddish fluid under the middle of the car is almost always a transmission "
                  "fluid leak from a seal, pan gasket, or cooler line.",
        actions="Check transmission fluid level, inspect the pan gasket and cooler lines, and "
                "top up fluid only after finding and fixing the leak source.",
        urgency="medium",
    ),
    dict(
        key="clutch_slipping",
        phrasings=[
            "clutch feels like it's slipping, engine revs high but car doesn't move as fast",
            "manual transmission clutch seems to slip especially in higher gears",
            "clutch pedal feels different and acceleration feels delayed",
        ],
        diagnosis="A slipping clutch, especially under load or in higher gears, indicates worn "
                  "clutch disc friction material or a weak pressure plate.",
        actions="Inspect clutch pedal free play, check for slipping under load in a controlled "
                "test, and plan for clutch replacement if wear is confirmed.",
        urgency="medium",
    ),
    dict(
        key="grinding_gears_manual",
        phrasings=[
            "gears grind when shifting into second, manual transmission",
            "hard to get into gear without grinding, especially reverse",
            "manual shifter grinds going into first gear from a stop",
        ],
        diagnosis="Grinding when shifting a manual transmission usually points to a worn clutch, "
                  "low or degraded gear oil, or worn synchronizers.",
        actions="Check clutch adjustment and engagement point, inspect gear oil level and "
                "condition, and have synchronizers inspected if grinding continues.",
        urgency="medium",
    ),
    dict(
        key="windows_not_working",
        phrasings=[
            "power windows stopped working on one side",
            "one window won't go up or down anymore",
            "electric windows are unresponsive on the passenger side",
        ],
        diagnosis="A single non-responsive power window is usually a failed window regulator "
                  "motor, a blown fuse, or a faulty switch.",
        actions="Check the fuse for that window circuit first, then test the switch and window "
                "motor if the fuse is fine.",
        urgency="low",
    ),
    dict(
        key="dash_lights_flicker",
        phrasings=[
            "dashboard lights flicker randomly while driving",
            "all the interior lights dim and flicker at once sometimes",
            "instrument cluster flickers, especially when going over bumps",
        ],
        diagnosis="Flickering dashboard lights, especially with bumps, often point to a loose "
                  "battery connection, a failing alternator, or a poor ground connection.",
        actions="Check battery terminal tightness, inspect chassis ground straps, and test "
                "alternator output for stability.",
        urgency="medium",
    ),
    dict(
        key="radiator_fan_issue",
        phrasings=[
            "car runs hot in traffic but is fine on the highway",
            "temperature climbs when idling but comes back down while driving",
            "engine only overheats at stop lights or in slow traffic",
        ],
        diagnosis="Overheating only at low speed or idle strongly suggests the radiator cooling "
                  "fan isn't turning on when it should.",
        actions="Check if the radiator fan activates when the engine gets hot, test the fan "
                "relay and fan motor, and inspect the coolant temperature sensor.",
        urgency="medium",
    ),
    dict(
        key="rotten_egg_smell",
        phrasings=[
            "there's a rotten egg smell coming from the exhaust",
            "sulfur smell noticeable near the tailpipe after driving",
            "smells like rotten eggs when the car is running",
        ],
        diagnosis="A rotten egg smell from the exhaust points to the catalytic converter running "
                  "too rich or beginning to fail, often tied to an engine misfire or bad fuel mix.",
        actions="Scan for misfire or fuel trim codes, and have the catalytic converter and "
                "oxygen sensors inspected.",
        urgency="medium",
    ),
    dict(
        key="wheel_bearing_noise",
        phrasings=[
            "I hear a humming noise that gets louder with speed",
            "there's a droning sound from one wheel that changes with speed",
            "roaring noise from the front wheel area that grows with speed",
        ],
        diagnosis="A humming or roaring noise that scales with speed is a classic symptom of a "
                  "worn wheel bearing.",
        actions="Check for wheel bearing play by hand with the wheel off the ground, and "
                "replace the bearing if excessive play or noise is confirmed.",
        urgency="medium",
    ),
    dict(
        key="cv_joint_click",
        phrasings=[
            "clicking noise when turning sharply, especially at low speed",
            "I hear a click-click-click sound turning into a parking spot",
            "clicking sound from the front wheels only when turning",
        ],
        diagnosis="Clicking noises during sharp turns are a well-known sign of a worn CV joint, "
                  "often from a torn CV boot letting grease escape and dirt in.",
        actions="Inspect the CV boots for tears, and replace the CV joint or axle if clicking "
                "is confirmed during a turning test.",
        urgency="medium",
    ),
    dict(
        key="suspension_knock",
        phrasings=[
            "hear a knocking sound from the front suspension over rough roads",
            "there's a clunk from the front end when braking hard",
            "front suspension makes a knocking noise on uneven pavement",
        ],
        diagnosis="Knocking from the front suspension, especially under braking, often points to "
                  "worn strut mounts, sway bar links, or loose control arm bushings.",
        actions="Inspect strut mounts, sway bar end links, and control arm bushings for wear "
                "or looseness.",
        urgency="low",
    ),
    dict(
        key="light_out",
        phrasings=[
            "one headlight isn't working at night",
            "brake light is out on one side",
            "taillight bulb seems to have burnt out",
        ],
        diagnosis="A single light not working is almost always a burnt-out bulb, though "
                  "occasionally a blown fuse or corroded socket is the cause.",
        actions="Replace the bulb first, and check the fuse and socket connection if the new "
                "bulb doesn't fix it.",
        urgency="low",
    ),
    dict(
        key="wiper_failure",
        phrasings=[
            "windshield wipers stopped working completely",
            "wipers only work on one speed setting now",
            "wipers are stuck and won't move at all",
        ],
        diagnosis="Non-functioning wipers are typically caused by a blown wiper fuse, a failed "
                  "wiper motor, or a worn linkage.",
        actions="Check the wiper fuse and relay first, then test the wiper motor and linkage "
                "if the fuse is intact.",
        urgency="low",
    ),
    dict(
        key="key_fob_issue",
        phrasings=[
            "key fob doesn't unlock the car anymore",
            "remote start stopped working from the fob",
            "have to be right next to the car for the fob to work now",
        ],
        diagnosis="Reduced key fob range or non-response is most often a weak or dead fob "
                  "battery, occasionally a receiver module issue in the car.",
        actions="Replace the key fob battery first, and reprogram or inspect the receiver module "
                "if the issue continues.",
        urgency="low",
    ),
    dict(
        key="airbag_light_on",
        phrasings=[
            "the airbag warning light is on and won't turn off",
            "SRS light stays lit on the dashboard",
            "airbag light came on after I had the seats cleaned",
        ],
        diagnosis="An airbag/SRS warning light usually indicates a fault in the seat belt "
                  "buckle sensor, a seat occupancy sensor, or a wiring connector under the seat.",
        actions="Have the SRS system scanned for trouble codes to identify which sensor or "
                "connector triggered the fault.",
        urgency="medium",
    ),
    dict(
        key="parking_sensor_issue",
        phrasings=[
            "parking sensors keep beeping randomly with nothing behind the car",
            "rear parking sensors give false warnings",
            "parking sensor system beeps constantly for no reason",
        ],
        diagnosis="False parking sensor alerts are usually caused by dirt or debris covering a "
                  "sensor, or a failing sensor unit giving bad readings.",
        actions="Clean all parking sensors thoroughly first, and test/replace any sensor that "
                "still misbehaves after cleaning.",
        urgency="low",
    ),
]

# --- Dashboard-warning-light / visible issues. Keys match the vision model's
# class names one-to-one, so a photo classified into one of these can be fed
# straight into this text model as the "Problem:" line. ---
VISUAL_ISSUES = [
    dict(
        key="battery_light",
        phrasings=[
            "the battery warning light on the dashboard is lit up",
            "a photo shows the battery symbol lit on the instrument cluster",
            "battery icon is glowing red on the dash",
        ],
        diagnosis="A lit battery warning light means the charging system isn't keeping the "
                  "battery topped up - most often a failing alternator, a loose/corroded "
                  "battery terminal, or a worn drive belt.",
        actions="Check the alternator's charging voltage, inspect battery terminals for "
                "corrosion, and check the drive belt for wear.",
        urgency="medium",
    ),
    dict(
        key="check_engine_light",
        phrasings=[
            "check engine light is lit on the dashboard",
            "a photo shows the check engine icon glowing on the instrument panel",
            "the amber engine-shaped warning light is on",
        ],
        diagnosis="A steady check engine light typically means the onboard computer detected an "
                  "emissions, sensor, or minor engine-performance fault worth reading with a "
                  "code scanner.",
        actions="Scan for OBD-II trouble codes with a code reader, check the gas cap is sealed, "
                "and monitor for any new symptoms.",
        urgency="low",
    ),
    dict(
        key="oil_pressure_light",
        phrasings=[
            "the oil can-shaped warning light is lit on the dashboard",
            "a photo shows the oil pressure icon glowing red",
            "oil pressure warning light is on",
        ],
        diagnosis="An oil pressure warning light means the engine may not be getting adequate "
                  "lubrication, which can be from low oil level or a failing oil pump.",
        actions="Stop the car safely and check oil level immediately, top up if low, and have "
                "oil pressure tested if the light persists after topping up.",
        urgency="high",
    ),
    dict(
        key="brake_warning_light",
        phrasings=[
            "the brake system warning light is lit on the dashboard",
            "a photo shows the exclamation-point-in-a-circle brake icon glowing",
            "brake warning light stays on even with the parking brake released",
        ],
        diagnosis="A brake warning light with the parking brake released usually means low "
                  "brake fluid level, worn brake pads triggering a sensor, or an ABS/brake "
                  "system fault.",
        actions="Check brake fluid level in the reservoir, inspect brake pad wear, and scan for "
                "brake system trouble codes if fluid and pads look fine.",
        urgency="high",
    ),
    dict(
        key="abs_warning_light",
        phrasings=[
            "the ABS warning light is lit on the dashboard",
            "a photo shows the ABS icon glowing on the instrument cluster",
            "anti-lock brake warning light turned on",
        ],
        diagnosis="An ABS light with otherwise normal braking is commonly caused by a faulty "
                  "wheel speed sensor or a wiring issue in the ABS system.",
        actions="Scan the ABS system for trouble codes and inspect wheel speed sensors and "
                "their wiring for damage.",
        urgency="medium",
    ),
    dict(
        key="coolant_temp_warning",
        phrasings=[
            "the coolant temperature warning light is lit on the dashboard",
            "a photo shows the thermometer-in-liquid icon glowing red",
            "engine temperature warning light just came on",
        ],
        diagnosis="A coolant temperature warning light means the engine is running hotter than "
                  "it should - usually low coolant, a stuck thermostat, or a failing radiator "
                  "fan.",
        actions="Pull over and let the engine cool before checking coolant level, inspect for "
                "leaks, and test the radiator fan and thermostat.",
        urgency="high",
    ),
    dict(
        key="tire_pressure_light",
        phrasings=[
            "tire pressure warning light came on the dashboard",
            "a photo shows the horseshoe-shaped TPMS icon glowing",
            "low tire pressure warning appeared this morning",
        ],
        diagnosis="A tire pressure warning usually indicates one or more tires below the "
                  "recommended pressure, which could be from temperature change or a slow leak.",
        actions="Check pressure in all four tires plus the spare, inflate to the recommended "
                "PSI, and inspect for a puncture if pressure keeps dropping.",
        urgency="low",
    ),
    dict(
        key="seatbelt_warning_light",
        phrasings=[
            "the seatbelt warning light won't turn off even though the belt is buckled",
            "a photo shows the seatbelt icon still lit on the dash",
            "seatbelt reminder light stays on constantly",
        ],
        diagnosis="A seatbelt light that won't clear even when buckled usually means a faulty "
                  "seatbelt buckle sensor or a loose connector under the seat.",
        actions="Check the seatbelt buckle for full engagement, and inspect the buckle sensor "
                "wiring connector under the seat.",
        urgency="low",
    ),
    dict(
        key="fuel_low_light",
        phrasings=[
            "the low fuel warning light is on",
            "a photo shows the fuel pump icon glowing on the dashboard",
            "fuel light came on earlier than expected",
        ],
        diagnosis="A low fuel warning light simply means the fuel level has dropped below the "
                  "reserve threshold, though a light that stays on right after refueling can "
                  "point to a fuel gauge sender issue.",
        actions="Refuel as soon as convenient, and if the light stays on after a full tank, "
                "have the fuel level sender checked.",
        urgency="low",
    ),
    dict(
        key="visible_leak",
        phrasings=[
            "a photo shows a colored puddle of fluid under the car",
            "there's visible fluid pooling on the ground underneath",
            "a puddle is visible under the engine area in the picture",
        ],
        diagnosis="A visible fluid puddle under the car points to a leak - the fluid's color is "
                  "the key clue: dark oil, sweet-smelling green/orange coolant, or reddish "
                  "transmission fluid all leak from different systems.",
        actions="Note the fluid's color and where under the car it's pooling, check the "
                "corresponding fluid level, and have the leak source found and repaired.",
        urgency="medium",
    ),
    dict(
        key="frayed_belt",
        phrasings=[
            "a photo shows the serpentine belt looking cracked and frayed",
            "the drive belt has visible cracks and frayed edges",
            "belt looks worn and glazed in the picture",
        ],
        diagnosis="A visibly cracked or frayed serpentine belt is at risk of snapping, which "
                  "would immediately stop the alternator, power steering, and possibly the "
                  "water pump from working.",
        actions="Replace the serpentine belt before it fails completely, and check the tensioner "
                "and pulleys for wear at the same time.",
        urgency="medium",
    ),
]

# --- Non-visual issues: no photo could ever diagnose these, only a description. ---
NONVISUAL_ISSUES = [
    dict(
        key="keys_locked_inside",
        phrasings=[
            "I locked my keys inside the car and can't get in",
            "the keys are locked inside and the doors are locked",
            "accidentally locked the car with the keys still in it",
        ],
        diagnosis="This is a lockout situation, not a mechanical fault - the car itself is fine, "
                  "you simply need a way to unlock the doors without the key in hand.",
        actions="Use a spare key or key fob if you have one, call roadside assistance or a "
                "locksmith for a lockout service, or use a manufacturer app with remote unlock "
                "if your car supports it.",
        urgency="medium",
    ),
    dict(
        key="key_fob_dead_lockout",
        phrasings=[
            "key fob battery is completely dead and I can't unlock or start the car",
            "fob won't unlock the doors at all, seems totally dead",
            "remote key isn't responding even standing right next to the car",
        ],
        diagnosis="A fully dead key fob usually just needs a battery replacement, though most "
                  "cars also have a mechanical key blade or an emergency start procedure as a "
                  "backup.",
        actions="Check for a hidden mechanical key blade inside the fob to unlock the door "
                "manually, replace the fob battery, and check your manual for the backup start "
                "procedure if the car has push-button start.",
        urgency="medium",
    ),
    dict(
        key="window_stuck_up",
        phrasings=[
            "the window is stuck and won't go down at all",
            "power window is stuck up no matter what I try",
            "window stopped moving halfway and won't budge",
        ],
        diagnosis="A window stuck in place, especially if it moved partway before stopping, "
                  "usually points to a failed window regulator, a jammed track, or a worn motor.",
        actions="Check the window fuse first, listen for motor sound when pressing the switch, "
                "and inspect the regulator and track for binding or damage.",
        urgency="low",
    ),
    dict(
        key="window_stuck_down",
        phrasings=[
            "window fell down inside the door and won't come back up",
            "power window dropped and is now stuck open",
            "window won't go up, stuck in the down position",
        ],
        diagnosis="A window that dropped suddenly and won't rise usually means the regulator "
                  "cable or clip has broken, no longer connecting the motor to the glass.",
        actions="Temporarily cover the opening to protect the interior from weather, and have "
                "the window regulator inspected and replaced as needed.",
        urgency="medium",
    ),
    dict(
        key="sunroof_stuck",
        phrasings=[
            "sunroof is stuck open and won't close",
            "the moonroof won't move in either direction",
            "sunroof got stuck halfway and now doesn't respond to the switch",
        ],
        diagnosis="A stuck sunroof is typically caused by a jammed track, a worn drive cable, "
                  "or a tripped motor safety reset that needs to be relearned.",
        actions="Try the manual reset/relearn procedure in the owner's manual, and if that fails "
                "have the sunroof track and motor inspected.",
        urgency="medium",
    ),
    dict(
        key="alarm_going_off_randomly",
        phrasings=[
            "the car alarm keeps going off randomly for no reason",
            "alarm triggers by itself in the middle of the night",
            "security system goes off randomly even when nobody is near the car",
        ],
        diagnosis="A randomly triggering alarm is usually caused by a weak battery confusing the "
                  "alarm module, a faulty door/hood sensor, or a failing motion/tilt sensor.",
        actions="Check battery voltage, inspect door and hood latch sensors for looseness, and "
                "have the alarm module diagnosed if sensors look fine.",
        urgency="low",
    ),
    dict(
        key="wont_shift_out_of_park",
        phrasings=[
            "the gear shifter is stuck and won't come out of park",
            "can't shift out of park even with my foot on the brake",
            "shifter won't budge from park position",
        ],
        diagnosis="Being unable to shift out of park usually means the brake-shift interlock "
                  "isn't sensing the brake pedal, often from a blown fuse or a faulty brake "
                  "light switch.",
        actions="Check the brake lights work (a bad brake switch often affects both), check the "
                "shift interlock fuse, and use the manual override slot near the shifter if "
                "described in the owner's manual.",
        urgency="medium",
    ),
    dict(
        key="trunk_wont_open",
        phrasings=[
            "the trunk won't open with the button or the key fob",
            "trunk release isn't working at all",
            "can't get the trunk to pop open no matter what I try",
        ],
        diagnosis="A trunk that won't open electrically is usually a blown fuse, a failed trunk "
                  "latch actuator, or a broken release cable.",
        actions="Check the trunk release fuse, try the manual trunk release (often inside the "
                "car or trunk itself), and inspect the latch actuator if the manual release also "
                "fails.",
        urgency="low",
    ),
    dict(
        key="immobilizer_lockout",
        phrasings=[
            "car won't start and the security light is flashing on the dash",
            "engine cranks but won't start, immobilizer light flashing",
            "key seems fine but the car won't recognize it and won't start",
        ],
        diagnosis="A flashing security/immobilizer light with a car that cranks but won't start "
                  "means the anti-theft system isn't recognizing the key's chip, often from a "
                  "weak fob battery or a chip reader issue.",
        actions="Try a spare key if available, replace the key fob battery, and hold the key "
                "close to the start button/reader as described in the owner's manual before "
                "having the immobilizer system diagnosed.",
        urgency="medium",
    ),
    dict(
        key="remote_start_not_working",
        phrasings=[
            "remote start doesn't do anything when I press the button",
            "trying to remote start the car from the app but nothing happens",
            "remote engine start feature stopped working",
        ],
        diagnosis="A non-functioning remote start is often caused by a dead key fob battery, "
                  "the hood not being fully latched, or a low main battery blocking the "
                  "remote-start safety check.",
        actions="Replace the fob battery, confirm the hood is fully closed and latched, and "
                "check the main battery charge.",
        urgency="low",
    ),
    dict(
        key="central_locking_not_working",
        phrasings=[
            "central locking stopped working, doors won't lock or unlock together",
            "pressing the lock button only locks one door",
            "power locks aren't responding on some doors",
        ],
        diagnosis="Central locking issues are usually a blown fuse, a failed door lock "
                  "actuator on the affected door, or a break in the wiring harness near a door "
                  "hinge.",
        actions="Check the central locking fuse, listen for a clicking sound at each door when "
                "locking, and inspect the actuator on any door that doesn't click.",
        urgency="low",
    ),
    dict(
        key="power_seat_not_adjusting",
        phrasings=[
            "power seat won't move in any direction",
            "electric seat adjustment stopped working",
            "seat motor doesn't respond when I press the controls",
        ],
        diagnosis="A non-responsive power seat usually means a blown fuse, a failed seat motor, "
                  "or a loose connector under the seat that gets pinched during normal use.",
        actions="Check the seat motor fuse, inspect the wiring connector under the seat for "
                "looseness, and test each seat motor individually if the connector looks fine.",
        urgency="low",
    ),
    dict(
        key="cruise_control_not_engaging",
        phrasings=[
            "cruise control won't engage no matter what I try",
            "pressing the cruise control button does nothing",
            "cruise control light won't turn on when I press set",
        ],
        diagnosis="Cruise control that won't engage at all is commonly caused by a brake light "
                  "switch fault (cruise disables if it thinks the brake is pressed), a blown "
                  "fuse, or a faulty cruise control switch.",
        actions="Check that the brake lights work correctly, check the cruise control fuse, and "
                "have the cruise control switch tested if both look fine.",
        urgency="low",
    ),
    dict(
        key="infotainment_screen_frozen",
        phrasings=[
            "the infotainment screen is frozen and won't respond to touch",
            "radio/display screen is stuck on the loading logo",
            "touchscreen in the dashboard stopped responding entirely",
        ],
        diagnosis="A frozen infotainment screen is almost always a software glitch in the "
                  "head unit, similar to a computer needing a restart.",
        actions="Try a soft reset by holding the power button for 10-15 seconds, or disconnect "
                "the battery briefly to force a full restart if the soft reset doesn't work.",
        urgency="low",
    ),
    dict(
        key="usb_port_not_charging",
        phrasings=[
            "USB port in the car stopped charging my phone",
            "phone won't charge when plugged into the car's USB port",
            "USB charging port seems dead, no power at all",
        ],
        diagnosis="A dead USB port is usually a blown fuse specific to that circuit, a failed "
                  "USB hub module, or simply a worn-out cable rather than the car itself.",
        actions="Try a different cable and device first to rule out the cable, check the fuse "
                "for the USB/accessory circuit, and have the USB module tested if the fuse is "
                "fine.",
        urgency="low",
    ),
    dict(
        key="backup_camera_no_image",
        phrasings=[
            "backup camera shows a blank or black screen when I shift into reverse",
            "rear camera feed isn't showing up on the display",
            "backup camera used to work but now shows nothing",
        ],
        diagnosis="A blank backup camera feed is commonly a loose or corroded camera connector, "
                  "a failed camera unit, or a blown fuse for the reverse camera circuit.",
        actions="Check the camera lens and connector at the rear of the car for corrosion or "
                "looseness, and check the relevant fuse before replacing the camera unit.",
        urgency="low",
    ),
    dict(
        key="horn_not_working",
        phrasings=[
            "the horn doesn't make any sound when I press it",
            "horn stopped working completely",
            "pressing the horn button does nothing at all",
        ],
        diagnosis="A silent horn is usually a blown horn fuse, a failed horn relay, or a "
                  "corroded connector at the horn itself.",
        actions="Check the horn fuse and relay first, and inspect the horn's wiring connector "
                "for corrosion if the fuse and relay are fine.",
        urgency="medium",
    ),
    dict(
        key="dome_light_stuck_on",
        phrasings=[
            "interior dome light won't turn off and is draining the battery",
            "the cabin light stays on even with all doors closed",
            "dome light stuck on overnight and now the battery is weak",
        ],
        diagnosis="A dome light stuck on is usually caused by a door that isn't fully latched, "
                  "a stuck door jamb switch, or the light switch itself left in the 'on' "
                  "position.",
        actions="Check that all doors are fully closed and latched, inspect each door jamb "
                "switch for sticking, and confirm the dome light switch isn't set to 'on'.",
        urgency="medium",
    ),
    dict(
        key="fuel_cap_wont_open",
        phrasings=[
            "the fuel door won't pop open when I press the release",
            "gas cap flap is stuck closed",
            "can't get the fuel filler door to open at all",
        ],
        diagnosis="A stuck fuel door is typically a jammed release cable, a frozen latch in cold "
                  "weather, or a broken spring behind the fuel door.",
        actions="Try pressing firmly near the edge of the fuel door, check for a manual release "
                "lever inside the trunk or glovebox, and have the release cable or latch "
                "inspected if it still won't open.",
        urgency="low",
    ),
    dict(
        key="ignition_wont_turn",
        phrasings=[
            "the key won't turn in the ignition at all",
            "ignition switch feels stuck, key won't rotate",
            "can't turn the key past the first position",
        ],
        diagnosis="An ignition key that won't turn is commonly caused by the steering wheel "
                  "being locked against the ignition cylinder, a worn ignition switch, or a "
                  "failing steering lock mechanism.",
        actions="Wiggle the steering wheel gently while turning the key to release the steering "
                "lock, and have the ignition switch or steering lock mechanism inspected if that "
                "doesn't help.",
        urgency="medium",
    ),
    dict(
        key="spare_key_fob_not_pairing",
        phrasings=[
            "just got a new key fob and it won't pair with the car",
            "spare key fob doesn't lock or unlock or start the car",
            "trying to program a replacement fob but the car won't recognize it",
        ],
        diagnosis="A fob that won't pair usually means it needs to be programmed to the car "
                  "through the manufacturer's pairing procedure, or it's the wrong part/frequency "
                  "for this specific car.",
        actions="Follow the owner's manual's key programming procedure exactly, confirm the "
                "replacement fob matches your car's exact model and year, and visit a dealer or "
                "locksmith if self-programming doesn't work.",
        urgency="low",
    ),
    dict(
        key="defroster_not_clearing_windshield",
        phrasings=[
            "the defroster isn't clearing the fog off the windshield",
            "front defrost setting doesn't seem to do anything",
            "windshield stays foggy even with defrost on full blast",
        ],
        diagnosis="A weak or non-working defroster is usually caused by a stuck blend-air door, "
                  "a failing blower motor, or (for rear defrost) a broken heating grid line on "
                  "the glass.",
        actions="Check that the blower motor runs on all fan speeds, listen for the blend-air "
                "door moving when you change the setting, and inspect the rear defrost grid for "
                "a visible break if it's the rear window affected.",
        urgency="low",
    ),
]

ISSUES = MECHANICAL_ISSUES + VISUAL_ISSUES + NONVISUAL_ISSUES


def build_records(num_records: int):
    records = []
    makes = list(CARS.keys())
    for _ in range(num_records):
        issue = random.choice(ISSUES)
        make = random.choice(makes)
        model = random.choice(CARS[make])
        year = random.randint(2005, 2024)
        phrasing = random.choice(issue["phrasings"])

        mileage_phrase = random.choice(MILEAGE_PHRASES)
        if "{m}" in mileage_phrase:
            mileage_phrase = mileage_phrase.format(m=random.choice([15000, 32000, 48000, 67000, 89000, 110000, 145000]))
        problem_description = phrasing[0].upper() + phrasing[1:] + "." + mileage_phrase

        records.append(dict(
            car_make=make,
            car_model=model,
            car_year=year,
            problem_description=problem_description,
            diagnosis=issue["diagnosis"],
            recommended_actions=issue["actions"],
            urgency=issue["urgency"],
        ))
    return records


if __name__ == "__main__":
    NUM_RECORDS = 8000
    records = build_records(NUM_RECORDS)

    out_path = Path(__file__).parent / "car_dataset.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} records to {out_path}")
    print(f"Covering {len(ISSUES)} distinct issue types "
          f"({len(MECHANICAL_ISSUES)} mechanical/electrical, {len(VISUAL_ISSUES)} visual/dashboard, "
          f"{len(NONVISUAL_ISSUES)} non-visual) across {sum(len(v) for v in CARS.values())} car models.")
    print("\nSample record:")
    print(json.dumps(records[0], indent=2))
