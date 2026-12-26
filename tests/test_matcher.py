import matcher

# Wordings that are not in the dataset, and the issues that would be a fair answer.
OWN_WORDS = {
    "my brakes are squeaking": "brake_squeal",
    "scraping metal sound when I brake": "brake_grinding",
    "engine gets too hot in traffic": "radiator_fan_issue",
    "low tyre pressure warning": "tire_pressure_light",
    "tyre got punctured": "flat_tire",
    "air conditioner is not cold": "ac_not_cooling",
    "left brake light is not working": "light_out",
    "clutch slips on hills": "clutch_slipping",
    "boot will not open": "trunk_wont_open",
    "bluish smoke when accelerating": "exhaust_blue_smoke",
    "key left inside and car locked": "keys_locked_inside",
    "car got damaged": "body_damage",
    "dent on the front bumper": "body_damage",
    "windscreen has a crack": "broken_glass",
}
EMERGENCIES = {
    "accident": "accident",
    "car got damaged in an accident": "accident",
    "I hit a pole": "accident",
    "another car hit my car": "accident",
    "my car is on fire": "fire",
    "smoke coming from under the bonnet": "fire",
    "burning smell from the dashboard": "fire",
    "brakes failed": "brake_failure",
    "my brakes don\u2019t work": "brake_failure",
    "brake pedal goes to the floor": "brake_failure",
    "brake pedal goes all the way down": "brake_failure",
    "car is not stopping when I press the brake": "brake_failure",
    "petrol smell inside the car": "fuel_leak",
    "strong smell of petrol": "fuel_leak",
    "steering locked while driving": "steering_failure",
    "accelerator is stuck": "stuck_accelerator",
}
NOT_A_KNOWN_PROBLEM = ["hello", "what is the capital of France", "asdf qwer", "!!!", "", "book a service appointment",
                       "engine damaged", "मेरी गाड़ी स्टार्ट नहीं हो रही"]


def test_every_issue_has_extra_wordings():
    assert set(matcher.EXTRA_PHRASINGS) == set(matcher.ISSUES)


def test_known_wordings_are_answered_or_offered_and_never_wrong():
    for key, issue in matcher.ISSUES.items():
        for text in issue["phrasings"] + matcher.EXTRA_PHRASINGS[key]:
            assert matcher.find_emergency(text) is None, text
            answer, others = matcher.match(text)
            assert answer == key or (answer is None and key in others), (text, answer, others)


def test_own_words():
    for text, key in OWN_WORDS.items():
        assert matcher.find_emergency(text) is None, text
        assert matcher.match(text)[0] == key, text


def test_emergencies():
    for text, key in EMERGENCIES.items():
        found = matcher.find_emergency(text)
        assert found and found["key"] == key, text


def test_asks_when_several_issues_fit():
    answer, others = matcher.match("car won't start")
    assert answer is None
    assert {"wont_start_clicking", "wont_start_no_sound"} <= set(others)


def test_a_damaged_part_is_not_body_damage():
    for text in ("battery damaged", "gearbox is broken", "tyre damaged", "suspension broken", "car broke down"):
        answer, others = matcher.match(text)
        assert (answer or others[0]) != "body_damage", (text, answer, others)


def test_admits_not_knowing():
    for text in NOT_A_KNOWN_PROBLEM:
        assert matcher.find_emergency(text) is None, text
        assert matcher.match(text)[0] is None, text
