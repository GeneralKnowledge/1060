"""Three FICTIONAL demonstration stories with scripted agent answers. They exist
to show the website and the newsroom working together; no real outlet,
person or document is involved (all URLs are example.invalid)."""

S1 = dict(
    url="https://example.invalid/demo/fictiontown-bins", areas=["england"], category="housing",
    headline="Fury as council axes weekly bin collections",
    text="""Residents in Fictiontown have been left furious after the council axed weekly bin collections, sparking a row with opposition councillors.
The council said collections would move to every two weeks from 1 March to save £1.2m a year.
Opposition leader Jane Doe claimed the change would cause "rubbish piling up in the streets".
Fly-tipping in the town has soared in recent years.
Council leader John Roe said: "This is a difficult decision but the budget gap is real."
The change could lead to more rats, campaigners warned.""",
    docs={"budget": ("Fictiontown Council budget report 2026 (fictional demo document)",
                     """Fictiontown Council budget report 2026.
The council faces a budget gap of £4.8m in 2026-27.
Recorded fly-tipping incidents in Fictiontown fell from 1,210 in 2023-24 to 1,150 in 2024-25.
Fortnightly collections are expected to save £1.2m a year.
Of 12 neighbouring councils, 9 already collect general waste fortnightly.""")},
)
A1 = lambda E: {
    "reader": {"primary_category": "housing", "secondary_categories": ["politics"], "subtopics": ["housing/local-services", "politics/councils"], "areas": ["england"], "places": ["Fictiontown"], "claims": [
        {"id": "c1", "sentences": ["s2"], "text": "Collections move to fortnightly from 1 March to save £1.2m a year", "type": "attributed", "attributed_to": "the council", "check_worthy": 2, "question": "council budget papers"},
        {"id": "c2", "sentences": ["s4"], "text": "Fly-tipping has soared in recent years", "type": "fact", "attributed_to": None, "check_worthy": 2, "question": "fly-tipping statistics"},
        {"id": "c3", "sentences": ["s3"], "text": "The change will cause rubbish to pile up", "type": "prediction", "attributed_to": "Jane Doe", "check_worthy": 0, "question": None},
        {"id": "c4", "sentences": ["s5"], "text": "The council faces a real budget gap", "type": "attributed", "attributed_to": "John Roe", "check_worthy": 2, "question": "size of the budget gap"},
        {"id": "c5", "sentences": ["s1"], "text": "Residents are furious", "type": "framing", "attributed_to": None, "check_worthy": 1, "question": None}]},
    "researcher_plan": {"queries": [{"claim": "c2", "tool": "commons_library", "query": "budget"}]},
    "researcher_read": {"evidence": [
        {"claim": "c2", "doc": E["budget"], "snippet": "Recorded fly-tipping incidents in Fictiontown fell from 1,210 in 2023-24 to 1,150 in 2024-25.", "label": "REFUTES", "note": "official count fell slightly"},
        {"claim": "c1", "doc": E["budget"], "snippet": "Fortnightly collections are expected to save £1.2m a year.", "label": "SUPPORTS", "note": ""},
        {"claim": "c4", "doc": E["budget"], "snippet": "The council faces a budget gap of £4.8m in 2026-27.", "label": "SUPPORTS", "note": ""},
        {"claim": "context", "doc": E["budget"], "snippet": "Of 12 neighbouring councils, 9 already collect general waste fortnightly.", "label": "CONTEXT", "note": ""}]},
    "auditor": {"findings": [
        {"id": "f1", "assessment": "evidence", "polarity": "problem", "target": "s4", "excerpt": "Fly-tipping in the town has soared in recent years.", "finding": "The council's own figures show recorded fly-tipping fell slightly, from 1,210 to 1,150 incidents. 'Soared' is not supported.", "suggested": "Recorded fly-tipping fell slightly between 2023-24 and 2024-25.", "claims": ["c2"], "evidence": [{"doc": E["budget"], "snippet": "Recorded fly-tipping incidents in Fictiontown fell from 1,210 in 2023-24 to 1,150 in 2024-25."}], "label": "REFUTED", "severity": "significant", "confidence": "high", "uncertain": "Unrecorded fly-tipping is not counted."},
        {"id": "f2", "assessment": "headline", "polarity": "problem", "target": "h", "excerpt": "Fury as council axes weekly bin collections", "finding": "The headline leads with 'fury', but no resident is quoted; the only critic quoted is the opposition leader.", "suggested": "Council moves to fortnightly bin collections to save £1.2m", "claims": ["c5"], "evidence": [], "label": None, "severity": "minor", "confidence": "medium", "uncertain": ""},
        {"id": "f3", "assessment": "evidence", "polarity": "credit", "target": "s2", "excerpt": "to save £1.2m a year", "finding": "The saving matches the council's budget report.", "claims": ["c1"], "evidence": [{"doc": E["budget"], "snippet": "Fortnightly collections are expected to save £1.2m a year."}], "label": "SUPPORTED", "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f4", "assessment": "context", "polarity": "problem", "target": "s2", "excerpt": "The council said collections would move to every two weeks", "finding": "Readers are not told that most neighbouring councils already collect fortnightly, or the size of the budget gap (£4.8m).", "suggested": None, "claims": ["c1", "c4"], "evidence": [{"doc": E["budget"], "snippet": "Of 12 neighbouring councils, 9 already collect general waste fortnightly."}], "label": None, "severity": "minor", "confidence": "high", "uncertain": ""},
        {"id": "f5", "assessment": "language", "polarity": "problem", "target": "s3", "excerpt": "claimed", "finding": "'Claimed' signals doubt where 'said' would do.", "suggested": "said", "claims": ["c3"], "evidence": [], "label": None, "severity": "minor", "confidence": "medium", "uncertain": ""},
        {"id": "f6", "assessment": "language", "polarity": "problem", "target": "s1", "excerpt": "axed", "finding": "'Axed' suggests the service was abolished; collections continue every two weeks.", "suggested": "reduced", "claims": ["c1"], "evidence": [], "label": None, "severity": "minor", "confidence": "high", "uncertain": ""},
        {"id": "f7", "assessment": "framing", "polarity": "problem", "target": "s1", "excerpt": "sparking a row with opposition councillors", "finding": "The story is cast as a conflict between the council (villain) and residents (victims); the council's reason appears only in the second paragraph.", "suggested": None, "claims": ["c5"], "evidence": [], "label": None, "severity": "note", "confidence": "medium", "uncertain": ""}]},
    "skeptic": {"reviews": [
        {"finding": "f1", "verdict": "upheld", "argument": "'Recent years' could reach further back than two years, but the article gives no figures and the only figures available show a fall."},
        {"finding": "f2", "verdict": "weakened", "argument": "Opposition councillors may reflect residents' anger, but no resident or survey is cited, so the headline still overreaches."},
        {"finding": "f3", "verdict": "upheld", "argument": "No counter-evidence."},
        {"finding": "f4", "verdict": "upheld", "argument": "The comparison with neighbours is material to whether the change is unusual."},
        {"finding": "f5", "verdict": "overturned", "argument": "'Claimed' is a fair verb for a contested prediction made by a political opponent; it does not misrepresent her.", "article_excerpt": "Opposition leader Jane Doe claimed the change would cause \"rubbish piling up in the streets\""},
        {"finding": "f6", "verdict": "upheld", "argument": "'Axed weekly collections' is literally true, but the headline and lead read as if collections stop."},
        {"finding": "f7", "verdict": "weakened", "argument": "Conflict framing is normal for a council dispute; the council's case is quoted directly, which limits the effect."}],
        "missed_credit": [{"target": "s5", "excerpt": "Council leader John Roe said", "finding": "The council's case is put in its leader's own words, and the budget gap he cites is real."}], "searches": []},
    "writer": {"headline": {"text": "Fictiontown moves to fortnightly bin collections to save £1.2m", "from": ["c1", E["budget"]]},
        "sentences": [
            {"text": "Fictiontown Council will collect general waste every two weeks instead of weekly from 1 March, a change it expects to save £1.2m a year.", "from": ["c1", E["budget"]]},
            {"text": "The council faces a budget gap of £4.8m in 2026-27, according to its budget report.", "from": ["c4", E["budget"]]},
            {"text": "Council leader John Roe said the decision was difficult but the budget gap was real.", "from": ["c4"]},
            {"text": "Opposition leader Jane Doe said the change would lead to rubbish piling up in the streets, and campaigners warned it could bring more rats.", "from": ["c3"]},
            {"text": "Recorded fly-tipping fell slightly, from 1,210 incidents in 2023-24 to 1,150 in 2024-25, the council's figures show.", "from": [E["budget"]]},
            {"text": "In 9 of 12 neighbouring councils, general waste is already collected fortnightly.", "from": [E["budget"]]}],
        "changes": [
            {"finding": "f1", "original": "Fly-tipping in the town has soared in recent years.", "bbw": "Recorded fly-tipping fell slightly, from 1,210 to 1,150.", "why": "The council's own figures show a fall."},
            {"finding": "f2", "original": "Fury as council axes weekly bin collections", "bbw": "Fictiontown moves to fortnightly bin collections to save £1.2m", "why": "No resident is quoted; the change is a reduction, not an end."},
            {"finding": "f4", "original": "The council said collections would move to every two weeks", "bbw": "In 9 of 12 neighbouring councils, general waste is already collected fortnightly.", "why": "Context a reader needs to judge the change."}],
        "uncertain": ["Whether unrecorded fly-tipping has risen.", "Whether fortnightly collection affects rats; no evidence either way."]},
    "verifier": {"checks": [{"n": i, "ok": True} for i in range(1, 7)]},
}

S2 = dict(
    url="https://example.invalid/demo/fernbrook-water-bills", areas=["wales"], category="economy",
    headline="Fernbrook Water bills to rise by 6% from April",
    text="""Household water bills in the Fernbrook region will rise by an average of 6% from April, the regulator has confirmed.
The average annual bill will go up from £480 to £509, according to the Water Services Regulator.
Fernbrook Water said the increase would pay for £300m of pipe repairs over five years.
Consumer group Fair Taps said many families would struggle and called for a social tariff.
The regulator said customers who are struggling to pay can apply for its existing support scheme.""",
    docs={"reg": ("Water Services Regulator final determination 2026 (fictional demo document)",
                  """Final determination for Fernbrook Water, 2026.
The average household bill will rise from £480 to £509 in 2026-27, an increase of 6.0%.
The company's plan includes £300m of investment in pipe repairs over five years.
A customer support scheme is available to households that cannot afford their bills.""")},
)
A2 = lambda E: {
    "reader": {"primary_category": "economy", "secondary_categories": ["environment"], "subtopics": ["economy/cost-of-living", "environment/pollution"], "areas": ["wales"], "places": ["Fernbrook"], "claims": [
        {"id": "c1", "sentences": ["s1", "s2"], "text": "Average bills rise 6%, from £480 to £509", "type": "attributed", "attributed_to": "the regulator", "check_worthy": 2, "question": "regulator determination"},
        {"id": "c2", "sentences": ["s3"], "text": "The increase pays for £300m of pipe repairs over five years", "type": "attributed", "attributed_to": "Fernbrook Water", "check_worthy": 2, "question": "company plan"},
        {"id": "c3", "sentences": ["s4"], "text": "Many families will struggle", "type": "opinion", "attributed_to": "Fair Taps", "check_worthy": 0, "question": None},
        {"id": "c4", "sentences": ["s5"], "text": "Struggling customers can apply for a support scheme", "type": "attributed", "attributed_to": "the regulator", "check_worthy": 1, "question": None}]},
    "researcher_plan": {"queries": [{"claim": "c1", "tool": "commons_library", "query": "reg"}]},
    "researcher_read": {"evidence": [
        {"claim": "c1", "doc": E["reg"], "snippet": "The average household bill will rise from £480 to £509 in 2026-27, an increase of 6.0%.", "label": "SUPPORTS", "note": ""},
        {"claim": "c2", "doc": E["reg"], "snippet": "The company's plan includes £300m of investment in pipe repairs over five years.", "label": "SUPPORTS", "note": ""},
        {"claim": "c4", "doc": E["reg"], "snippet": "A customer support scheme is available to households that cannot afford their bills.", "label": "SUPPORTS", "note": ""}]},
    "auditor": {"findings": [
        {"id": "f1", "assessment": "evidence", "polarity": "credit", "target": "s2", "excerpt": "The average annual bill will go up from £480 to £509", "finding": "Figures match the regulator's determination exactly, and are attributed.", "claims": ["c1"], "evidence": [{"doc": E["reg"], "snippet": "The average household bill will rise from £480 to £509 in 2026-27, an increase of 6.0%."}], "label": "SUPPORTED", "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f2", "assessment": "headline", "polarity": "credit", "target": "h", "excerpt": "Fernbrook Water bills to rise by 6% from April", "finding": "The headline states the figure the body supports, with no adjectives.", "claims": ["c1"], "evidence": [], "label": None, "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f3", "assessment": "attribution", "polarity": "credit", "target": "s4", "excerpt": "Consumer group Fair Taps said", "finding": "The consumer group's view is attributed and the regulator's response follows it.", "claims": ["c3"], "evidence": [], "label": None, "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f4", "assessment": "language", "polarity": "problem", "target": "s4", "excerpt": "many families would struggle", "finding": "'Many' is vague.", "suggested": None, "claims": ["c3"], "evidence": [], "label": None, "severity": "note", "confidence": "low", "uncertain": ""}]},
    "skeptic": {"reviews": [
        {"finding": "f1", "verdict": "upheld", "argument": "No counter-evidence."},
        {"finding": "f4", "verdict": "overturned", "argument": "The vague word is inside the consumer group's attributed view; the reporter did not adopt it.", "article_excerpt": "Consumer group Fair Taps said many families would struggle"}],
        "missed_credit": [{"target": "s3", "excerpt": "Fernbrook Water said the increase would pay for £300m of pipe repairs", "finding": "The company's justification is attributed, and its £300m figure matches the regulator's document."}], "searches": []},
    "writer": {"headline": {"text": "Fernbrook Water bills to rise 6% from April", "from": ["c1", E["reg"]]},
        "sentences": [
            {"text": "Average household water bills in the Fernbrook region will rise from £480 to £509 a year from April, an increase of 6%, under the regulator's determination.", "from": ["c1", E["reg"]]},
            {"text": "Fernbrook Water said the money would fund £300m of pipe repairs over five years, a figure in its approved plan.", "from": ["c2", E["reg"]]},
            {"text": "Fair Taps, a consumer group, said many families would struggle, and asked for a social tariff.", "from": ["c3"]},
            {"text": "The regulator said households that cannot afford their bills can apply to an existing support scheme.", "from": ["c4", E["reg"]]}],
        "changes": [], "uncertain": ["How many households will qualify for the support scheme."]},
    "verifier": {"checks": [{"n": i, "ok": True} for i in range(1, 5)]},
}

S3 = dict(
    url="https://example.invalid/demo/northvale-rail-jobs", areas=["scotland"], category="transport",
    headline="New Northvale rail line will create 10,000 jobs, minister says",
    text="""A new rail line between Northvale and Easton will create 10,000 jobs, Transport Minister Alex Penrose has said.
Speaking at the site on Monday, Ms Penrose said the £2bn project would "transform the region".
Construction is set to begin next year and could finish by 2031.
Critics said the line was a vanity project.""",
    docs={"case": ("Northvale-Easton line business case (fictional demo document)",
                   """Northvale-Easton line: outline business case.
The scheme is estimated to support 10,000 jobs, including 6,000 temporary construction jobs.
The central cost estimate is £2.0bn."""),
          "review": ("Independent review of regional rail schemes (fictional demo document)",
                     """Independent review of regional rail schemes.
For the Northvale-Easton line we estimate between 4,000 and 6,000 additional permanent jobs, lower than the promoter's figure.
Completion dates for comparable schemes have slipped by an average of three years.""")},
)
A3 = lambda E: {
    "reader": {"primary_category": "transport", "secondary_categories": ["politics", "economy"], "subtopics": ["transport/rail", "economy/jobs"], "areas": ["scotland"], "places": ["Northvale", "Easton"], "claims": [
        {"id": "c1", "sentences": ["s1"], "text": "The line will create 10,000 jobs", "type": "attributed", "attributed_to": "Alex Penrose", "check_worthy": 2, "question": "business case and independent estimates"},
        {"id": "c2", "sentences": ["s2"], "text": "The project costs £2bn", "type": "attributed", "attributed_to": "Alex Penrose", "check_worthy": 2, "question": "cost estimate"},
        {"id": "c3", "sentences": ["s3"], "text": "Construction starts next year and could finish by 2031", "type": "prediction", "attributed_to": None, "check_worthy": 1, "question": "timetable"},
        {"id": "c4", "sentences": ["s4"], "text": "The line is a vanity project", "type": "opinion", "attributed_to": "critics", "check_worthy": 0, "question": None}]},
    "researcher_plan": {"queries": [{"claim": "c1", "tool": "commons_library", "query": "case"}, {"claim": "c1", "tool": "commons_library", "query": "review"}]},
    "researcher_read": {"evidence": [
        {"claim": "c1", "doc": E["case"], "snippet": "The scheme is estimated to support 10,000 jobs, including 6,000 temporary construction jobs.", "label": "SUPPORTS", "note": "promoter's figure, mostly temporary"},
        {"claim": "c1", "doc": E["review"], "snippet": "For the Northvale-Easton line we estimate between 4,000 and 6,000 additional permanent jobs, lower than the promoter's figure.", "label": "REFUTES", "note": "independent estimate"},
        {"claim": "c2", "doc": E["case"], "snippet": "The central cost estimate is £2.0bn.", "label": "SUPPORTS", "note": ""},
        {"claim": "c3", "doc": E["review"], "snippet": "Completion dates for comparable schemes have slipped by an average of three years.", "label": "CONTEXT", "note": ""}]},
    "auditor": {"findings": [
        {"id": "f1", "assessment": "evidence", "polarity": "problem", "target": "s1", "excerpt": "will create 10,000 jobs", "finding": "The business case counts 10,000 jobs including 6,000 temporary construction jobs; an independent review estimates 4,000 to 6,000 permanent jobs. The figures cannot both be the headline number.", "suggested": "will support up to 10,000 jobs, most of them temporary, according to the business case", "claims": ["c1"], "evidence": [{"doc": E["case"], "snippet": "The scheme is estimated to support 10,000 jobs, including 6,000 temporary construction jobs."}, {"doc": E["review"], "snippet": "For the Northvale-Easton line we estimate between 4,000 and 6,000 additional permanent jobs, lower than the promoter's figure."}], "label": "CONFLICTING", "severity": "significant", "confidence": "medium", "uncertain": "Job estimates for rail schemes are forecasts, not counts."},
        {"id": "f2", "assessment": "attribution", "polarity": "credit", "target": "s1", "excerpt": "Transport Minister Alex Penrose has said", "finding": "The jobs figure is attributed to the minister, not stated as fact.", "claims": ["c1"], "evidence": [], "label": None, "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f3", "assessment": "attribution", "polarity": "problem", "target": "s4", "excerpt": "Critics said the line was a vanity project.", "finding": "The critics are not named, so readers cannot weigh who they are.", "suggested": None, "claims": ["c4"], "evidence": [], "label": None, "severity": "minor", "confidence": "high", "uncertain": ""},
        {"id": "f4", "assessment": "context", "polarity": "problem", "target": "s3", "excerpt": "could finish by 2031", "finding": "Comparable schemes have slipped by three years on average; the date is the promoter's.", "suggested": None, "claims": ["c3"], "evidence": [{"doc": E["review"], "snippet": "Completion dates for comparable schemes have slipped by an average of three years."}], "label": None, "severity": "minor", "confidence": "medium", "uncertain": ""}]},
    "skeptic": {"reviews": [
        {"finding": "f1", "verdict": "upheld", "argument": "The article attributes the figure, which helps, but repeating it in the headline without the temporary/permanent split still overstates it. The review's lower number is itself an estimate.", "counter_evidence": []},
        {"finding": "f3", "verdict": "upheld", "argument": "Unnamed critics are common in short reports, but the line adds a charge with no source."},
        {"finding": "f4", "verdict": "weakened", "argument": "'Could' already signals uncertainty; the slippage figure is for other schemes."}],
        "missed_credit": [], "searches": []},
    "writer": {"headline": {"text": "Minister says Northvale rail line will bring 10,000 jobs; independent review expects fewer", "from": ["c1", E["case"], E["review"]]},
        "sentences": [
            {"text": "Transport Minister Alex Penrose said a new £2bn rail line between Northvale and Easton would create 10,000 jobs and \"transform the region\".", "from": ["c1", "c2"]},
            {"text": "The scheme's business case puts the figure at 10,000 jobs, of which 6,000 are temporary construction jobs.", "from": ["c1", E["case"]]},
            {"text": "An independent review of regional rail schemes estimates between 4,000 and 6,000 additional permanent jobs.", "from": [E["review"]]},
            {"text": "Construction is due to begin next year, with completion possible by 2031, according to the report; comparable schemes have slipped by three years on average, the review found.", "from": ["c3", E["review"]]},
            {"text": "Critics, who were not named, said the line was a vanity project.", "from": ["c4"]}],
        "changes": [
            {"finding": "f1", "original": "will create 10,000 jobs", "bbw": "10,000 jobs, of which 6,000 are temporary; an independent review estimates 4,000 to 6,000 permanent", "why": "The two estimates disagree; we show both."},
            {"finding": "f4", "original": "could finish by 2031", "bbw": "completion possible by 2031; comparable schemes have slipped by three years on average", "why": "Context on how reliable such dates are."}],
        "uncertain": ["How many permanent jobs the line will create: the estimates disagree.", "Who the critics are."]},
    "verifier": {"checks": [{"n": i, "ok": True} for i in range(1, 6)]},
}

S4 = dict(
    url="https://example.invalid/demo/glenmorran-rents", areas=["scotland"], category="housing",
    headline="Glenmorran rents rocket by 12% as tenants priced out",
    text="""Private rents in Glenmorran have rocketed by 12% in a year, leaving tenants priced out of the town.
The average monthly rent rose from £750 to £840, according to letting agents' figures.
Tenant group Rent Watch said families were being forced to leave the area.
The council said it was building 200 new homes.""",
    docs={"market": ("Glenmorran rental market report 2026 (fictional demo document)",
                     """Glenmorran rental market report 2026.
Average advertised monthly rent in Glenmorran rose from £750 to £840 between 2025 and 2026, an increase of 12%.
Rents for existing tenancies rose by 4% over the same period.
Glenmorran Council plans 200 new homes by 2028.""")},
)
A4 = lambda E: {
    "reader": {"primary_category": "housing", "secondary_categories": ["economy"], "subtopics": ["housing/rents", "economy/cost-of-living"], "areas": ["scotland"], "places": ["Glenmorran"], "claims": [
        {"id": "c1", "sentences": ["s1"], "text": "Private rents in Glenmorran rose 12% in a year", "type": "fact", "attributed_to": None, "check_worthy": 2, "question": "rental market figures"},
        {"id": "c2", "sentences": ["s2"], "text": "The average monthly rent rose from £750 to £840", "type": "attributed", "attributed_to": "letting agents", "check_worthy": 2, "question": "rental market figures"},
        {"id": "c3", "sentences": ["s3"], "text": "Families are being forced to leave the area", "type": "attributed", "attributed_to": "Rent Watch", "check_worthy": 0, "question": None},
        {"id": "c4", "sentences": ["s4"], "text": "The council is building 200 new homes", "type": "attributed", "attributed_to": "the council", "check_worthy": 1, "question": "council plans"}]},
    "researcher_plan": {"queries": [{"claim": "c1", "tool": "commons_library", "query": "market"}]},
    "researcher_read": {"evidence": [
        {"claim": "c1", "doc": E["market"], "snippet": "Average advertised monthly rent in Glenmorran rose from £750 to £840 between 2025 and 2026, an increase of 12%.", "label": "SUPPORTS", "note": "advertised rents only"},
        {"claim": "c2", "doc": E["market"], "snippet": "Average advertised monthly rent in Glenmorran rose from £750 to £840 between 2025 and 2026, an increase of 12%.", "label": "SUPPORTS", "note": ""},
        {"claim": "context", "doc": E["market"], "snippet": "Rents for existing tenancies rose by 4% over the same period.", "label": "CONTEXT", "note": "sitting tenants"},
        {"claim": "c4", "doc": E["market"], "snippet": "Glenmorran Council plans 200 new homes by 2028.", "label": "SUPPORTS", "note": ""}]},
    "auditor": {"findings": [
        {"id": "f1", "assessment": "evidence", "polarity": "credit", "target": "s2", "excerpt": "The average monthly rent rose from £750 to £840", "finding": "The figures match the rental market report.", "claims": ["c2"], "evidence": [{"doc": E["market"], "snippet": "Average advertised monthly rent in Glenmorran rose from £750 to £840 between 2025 and 2026, an increase of 12%."}], "label": "SUPPORTED", "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f2", "assessment": "context", "polarity": "problem", "target": "s1", "excerpt": "Private rents in Glenmorran have rocketed by 12% in a year", "finding": "The 12% is for advertised rents, which new tenants pay. Rents for existing tenancies rose 4%, so most tenants did not see 12%.", "suggested": "Advertised rents in Glenmorran rose 12% in a year", "claims": ["c1"], "evidence": [{"doc": E["market"], "snippet": "Rents for existing tenancies rose by 4% over the same period."}], "label": None, "severity": "significant", "confidence": "high", "uncertain": ""},
        {"id": "f3", "assessment": "language", "polarity": "problem", "target": "h", "excerpt": "rocket", "finding": "'Rocket' adds alarm the figure does not need.", "suggested": "rise", "claims": ["c1"], "evidence": [], "label": None, "severity": "minor", "confidence": "medium", "uncertain": ""}]},
    "skeptic": {"reviews": [
        {"finding": "f1", "verdict": "upheld", "argument": "No counter-evidence."},
        {"finding": "f2", "verdict": "upheld", "argument": "The article does not say which rents it means; the report separates them."},
        {"finding": "f3", "verdict": "weakened", "argument": "A 12% rise in a year is large, so a strong verb is defensible, though not neutral."}],
        "missed_credit": [], "searches": []},
    "writer": {"headline": {"text": "Advertised rents in Glenmorran up 12% in a year; existing tenancies up 4%", "from": ["c1", E["market"]]},
        "sentences": [
            {"text": "Advertised private rents in Glenmorran rose by 12% over the past year, from an average of £750 to £840 a month, a market report shows.", "from": ["c1", "c2", E["market"]]},
            {"text": "Rents for existing tenancies rose by 4% over the same period, the report found.", "from": [E["market"]]},
            {"text": "Rent Watch, a tenants' group, said some families had been forced out of the area.", "from": ["c3"]},
            {"text": "Glenmorran Council said it planned 200 new homes by 2028.", "from": ["c4", E["market"]]}],
        "changes": [
            {"finding": "f2", "original": "Private rents in Glenmorran have rocketed by 12% in a year", "bbw": "Advertised private rents rose by 12%; existing tenancies by 4%", "why": "The 12% applies to new lets only."}],
        "uncertain": ["How many families have left the area."]},
    "verifier": {"checks": [{"n": i, "ok": True} for i in range(1, 5)]},
}

S5 = dict(
    url="https://example.invalid/demo/afoncaster-homes", areas=["wales"], category="housing",
    headline="Afoncaster meets affordable homes target two years early",
    text="""Afoncaster has met its target of 1,500 new affordable homes two years early, the council has announced.
Council leader Megan Rhys said the town was "building its way out" of the housing crisis.
The homes were completed between 2021 and 2026, the council said.
Housing charity Shelterwell said waiting lists remained long.""",
    docs={"stmt": ("Afoncaster Council housing delivery statement 2026 (fictional demo document)",
                   """Afoncaster Council housing delivery statement 2026.
Between 2021 and 2026, 1,512 affordable homes were completed in Afoncaster, against a target of 1,500 by 2028.
The housing waiting list stood at 3,900 households in March 2026.""")},
)
A5 = lambda E: {
    "reader": {"primary_category": "housing", "secondary_categories": [], "subtopics": ["housing/supply"], "areas": ["wales"], "places": ["Afoncaster"], "claims": [
        {"id": "c1", "sentences": ["s1"], "text": "Afoncaster met its target of 1,500 affordable homes two years early", "type": "attributed", "attributed_to": "the council", "check_worthy": 2, "question": "council housing figures"},
        {"id": "c2", "sentences": ["s3"], "text": "The homes were completed between 2021 and 2026", "type": "attributed", "attributed_to": "the council", "check_worthy": 1, "question": "council housing figures"},
        {"id": "c3", "sentences": ["s4"], "text": "Waiting lists remain long", "type": "attributed", "attributed_to": "Shelterwell", "check_worthy": 1, "question": "waiting list size"}]},
    "researcher_plan": {"queries": [{"claim": "c1", "tool": "commons_library", "query": "stmt"}]},
    "researcher_read": {"evidence": [
        {"claim": "c1", "doc": E["stmt"], "snippet": "Between 2021 and 2026, 1,512 affordable homes were completed in Afoncaster, against a target of 1,500 by 2028.", "label": "SUPPORTS", "note": ""},
        {"claim": "c2", "doc": E["stmt"], "snippet": "Between 2021 and 2026, 1,512 affordable homes were completed in Afoncaster, against a target of 1,500 by 2028.", "label": "SUPPORTS", "note": ""},
        {"claim": "c3", "doc": E["stmt"], "snippet": "The housing waiting list stood at 3,900 households in March 2026.", "label": "CONTEXT", "note": "size of the list"}]},
    "auditor": {"findings": [
        {"id": "f1", "assessment": "evidence", "polarity": "credit", "target": "s1", "excerpt": "Afoncaster has met its target of 1,500 new affordable homes two years early", "finding": "The council's statement shows 1,512 homes completed against a target of 1,500 by 2028.", "claims": ["c1"], "evidence": [{"doc": E["stmt"], "snippet": "Between 2021 and 2026, 1,512 affordable homes were completed in Afoncaster, against a target of 1,500 by 2028."}], "label": "SUPPORTED", "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f2", "assessment": "headline", "polarity": "credit", "target": "h", "excerpt": "Afoncaster meets affordable homes target two years early", "finding": "The headline states what the evidence shows, without spin.", "claims": ["c1"], "evidence": [], "label": None, "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f3", "assessment": "context", "polarity": "problem", "target": "s4", "excerpt": "waiting lists remained long", "finding": "The council's own statement gives the size of the list (3,900 households); the article does not.", "suggested": None, "claims": ["c3"], "evidence": [{"doc": E["stmt"], "snippet": "The housing waiting list stood at 3,900 households in March 2026."}], "label": None, "severity": "minor", "confidence": "high", "uncertain": ""}]},
    "skeptic": {"reviews": [
        {"finding": "f1", "verdict": "upheld", "argument": "No counter-evidence."},
        {"finding": "f3", "verdict": "upheld", "argument": "The figure was in the same document the council published."}],
        "missed_credit": [{"target": "s2", "excerpt": "Council leader Megan Rhys said", "finding": "The council's claim of success is put in its leader's words, not the reporter's."}], "searches": []},
    "writer": {"headline": {"text": "Afoncaster meets its affordable homes target two years early", "from": ["c1", E["stmt"]]},
        "sentences": [
            {"text": "Afoncaster Council says 1,500 new affordable homes have been finished, meeting its target two years ahead of schedule.", "from": ["c1"]},
            {"text": "Its housing statement records 1,512 affordable homes completed between 2021 and 2026, against a target of 1,500 by 2028.", "from": ["c1", "c2", E["stmt"]]},
            {"text": "The town was \"building its way out\" of the housing crisis, said Megan Rhys, the council leader.", "from": ["c1"]},
            {"text": "Housing charity Shelterwell said waiting lists remained long; the council's statement puts the list at 3,900 households.", "from": ["c3", E["stmt"]]}],
        "changes": [{"finding": "f3", "original": "waiting lists remained long", "bbw": "the council's statement puts the list at 3,900 households", "why": "The size of the list was in the council's own document."}],
        "uncertain": []},
    "verifier": {"checks": [{"n": i, "ok": True} for i in range(1, 5)]},
}

S6 = dict(
    url="https://example.invalid/demo/carrickdale-waiting-times", areas=["northern-ireland"], category="health",
    headline="Waiting times at Carrickdale hospital worst on record, say doctors",
    text="""Waiting times at Carrickdale General Hospital are the worst on record, according to a doctors' union.
The union said more than 2,000 patients had waited over a year for a first appointment.
The health trust said it was recruiting 40 extra consultants.
Patients' group Care First said some people were paying for private treatment.""",
    docs={"board": ("Carrickdale Health Trust board papers 2026 (fictional demo document)",
                    """Carrickdale Health Trust board papers, 2026.
The trust is recruiting 40 additional consultants in 2026.""")},
)
A6 = lambda E: {
    "reader": {"primary_category": "health", "secondary_categories": [], "subtopics": ["health/waiting-lists", "health/nhs"], "areas": ["northern-ireland"], "places": ["Carrickdale"], "claims": [
        {"id": "c1", "sentences": ["s1"], "text": "Waiting times at Carrickdale General Hospital are the worst on record", "type": "attributed", "attributed_to": "a doctors' union", "check_worthy": 2, "question": "published waiting time statistics"},
        {"id": "c2", "sentences": ["s2"], "text": "More than 2,000 patients waited over a year for a first appointment", "type": "attributed", "attributed_to": "the union", "check_worthy": 2, "question": "published waiting time statistics"},
        {"id": "c3", "sentences": ["s3"], "text": "The trust is recruiting 40 extra consultants", "type": "attributed", "attributed_to": "the health trust", "check_worthy": 2, "question": "trust board papers"},
        {"id": "c4", "sentences": ["s4"], "text": "Some people are paying for private treatment", "type": "attributed", "attributed_to": "Care First", "check_worthy": 0, "question": None}]},
    "researcher_plan": {"queries": [{"claim": "c3", "tool": "commons_library", "query": "board"}]},
    "researcher_read": {"evidence": [
        {"claim": "c3", "doc": E["board"], "snippet": "The trust is recruiting 40 additional consultants in 2026.", "label": "SUPPORTS", "note": ""}]},
    "auditor": {"findings": [
        {"id": "f1", "assessment": "evidence", "polarity": "problem", "target": "s2", "excerpt": "more than 2,000 patients had waited over a year", "finding": "BBW found no published figures to check the union's numbers. They are attributed, but unchecked.", "suggested": None, "claims": ["c2"], "evidence": [], "label": "NOT_ENOUGH_INFO", "severity": "note", "confidence": "low", "uncertain": "The figures may exist in sources BBW cannot search."},
        {"id": "f2", "assessment": "attribution", "polarity": "credit", "target": "s1", "excerpt": "according to a doctors' union", "finding": "The 'worst on record' claim is attributed to the union, not stated as fact.", "claims": ["c1"], "evidence": [], "label": None, "severity": "note", "confidence": "high", "uncertain": ""},
        {"id": "f3", "assessment": "evidence", "polarity": "credit", "target": "s3", "excerpt": "recruiting 40 extra consultants", "finding": "The trust's board papers confirm the recruitment.", "claims": ["c3"], "evidence": [{"doc": E["board"], "snippet": "The trust is recruiting 40 additional consultants in 2026."}], "label": "SUPPORTED", "severity": "note", "confidence": "high", "uncertain": ""}]},
    "skeptic": {"reviews": [
        {"finding": "f1", "verdict": "upheld", "argument": "Absence of evidence is reported as such, not as a fault in the article."},
        {"finding": "f3", "verdict": "upheld", "argument": "No counter-evidence."}],
        "missed_credit": [], "searches": []},
    "writer": {"headline": {"text": "Doctors' union says Carrickdale hospital waits are the longest on record", "from": ["c1"]},
        "sentences": [
            {"text": "A doctors' union says waiting times at Carrickdale General Hospital have never been longer.", "from": ["c1"]},
            {"text": "According to the union, over 2,000 patients have been waiting more than a year to be seen for the first time; BBW found no published figures to check this.", "from": ["c2"]},
            {"text": "The health trust said it was recruiting 40 more consultants, which its board papers confirm.", "from": ["c3", E["board"]]},
            {"text": "Care First, a patients' group, said some people were paying for private treatment.", "from": ["c4"]}],
        "changes": [], "uncertain": ["Whether waiting times are the longest on record: no published figures were found."]},
    "verifier": {"checks": [{"n": i, "ok": True} for i in range(1, 5)]},
}

STORIES = [(S1, A1), (S2, A2), (S3, A3), (S4, A4), (S5, A5), (S6, A6)]

# Fictional headlines that wait in the queue, so every category and nation shows what an
# unanalysed or in-review story looks like. Headline only; no text, no findings.
QUEUE = [
    ("Pupils in Brynhafod to sit new reading tests from September", "education", ["wales"], "discovered"),
    ("Mereford court backlog falls for third month", "justice", ["england"], "discovered"),
    ("Lochbrae wind farm plan approved after appeal", "environment", ["scotland"], "paused"),
    ("Researchers at Kelmouth University unveil cheaper battery design", "science", ["uk"], "discovered"),
    ("Ardnavar arts centre to close after funding cut", "culture", ["scotland"], "discovered"),
    ("Ballymoyle Rovers fined over ticket sales", "sport", ["northern-ireland"], "paused"),
    ("Survey finds rising loneliness among over-75s in Dunmere", "society", ["england"], "discovered"),
    ("Councillors in Pentrefawr vote to delay local election boundary change", "politics", ["wales"], "discovered"),
]

# A demonstration investigation: BBW's deeper look across more than one story.
INVESTIGATIONS = [{
    "id": "housing-scotland-wales",
    "title": "Same subject, two nations: how two housing stories reported their figures",
    "question": "Did a Scottish rents story and a Welsh homes-target story give readers the figures they needed?",
    "stories": ["https://example.invalid/demo/glenmorran-rents", "https://example.invalid/demo/afoncaster-homes"],
    "primary_category": "housing", "areas": ["scotland", "wales"],
}]


# Scripted judge answers for the fictional demos and tests: the Claim Checker accepts every
# claim it is shown, the Relevance Judge agrees with the Researcher's labels, and the Rebuttal
# Judge accepts what the Skeptic offers. Real runs use the model for all three.
import re as _re


def _count(user):
    return len(_re.findall(r"^\d+\. ", user, _re.M))


def with_judges(a, rebuts=True):
    a = dict(a)
    labels = {}
    for key in ("researcher_read", "skeptic_read"):
        for e in (a.get(key) or {}).get("evidence", []):
            labels[" ".join(e["snippet"].split())] = e["label"]

    def relevance(user):
        snips = _re.findall(r"SNIPPET: (.*)", user)
        return {"checks": [{"n": i, "relation": labels.get(" ".join(s.split()), "IRRELEVANT")} for i, s in enumerate(snips, 1)]}
    a.setdefault("claim_check", lambda user: {"checks": [{"n": i, "supported": True} for i in range(1, _count(user) + 1)]})
    a.setdefault("relevance", relevance)
    a.setdefault("rebuttal", lambda user: {"checks": [{"n": i, "rebuts": rebuts, "why": "scripted"} for i in range(1, _count(user) + 1)]})
    return a
