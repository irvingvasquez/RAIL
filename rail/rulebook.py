"""RAIL rulebook: ladder, assignment rules, and dimension specs."""

from __future__ import annotations

from dataclasses import dataclass

# R4 and R8 are intentionally absent (paper numbering). Do not invent them.

LEVEL_LADDER = """\
AIRL 1  Basic principles/idea. Theory, math, literature only. No experiment, no dataset.
AIRL 2  Concept formulated. Exploratory experiments on sample/toy/synthetic data
        probing model properties; use case speculative.
AIRL 3  Proof of principle. Validation in testbeds: public benchmarks or simulated
        data, defined metrics, baseline comparisons.
AIRL 4  Components integrated in the lab. End-to-end pipeline working in a controlled
        environment; prototype-caliber code; full representative datasets.
AIRL 5  Validated on real, representative data of the target use case in a relevant
        environment; application-oriented metrics in addition to ML metrics.
AIRL 6  Capability demonstrated within a larger workflow; stakeholders beyond the
        research team; product requirements with V&V drafted (R&D→product handoff).
AIRL 7  System prototype in the OPERATIONAL environment: pilot, field trial, beta,
        shadow deployment on live data.
AIRL 8  System complete and qualified: requirements verified, deployment tests done,
        certification obtained where applicable; ready to launch.
AIRL 9  Sustained production operation with monitoring for data/concept drift and
        defined maintenance/retraining processes.
"""

ASSIGNMENT_RULES = """\
R1 System = minimum of essential components.
R2 Evidence over claims: "will be deployed", "aims to" count for nothing.
R3 Conservative tie-breaking: between two adjacent levels, return the LOWER.
R5 No inherited maturity from pretrained/off-the-shelf components.
R6 Generality anchoring: classify at the generality the description CLAIMS;
   narrow evidence for a broad claim -> the level the evidence supports broadly.
R7 Switchbacks: a deployed system under rework is classified at the current
   state of the reworked component.
R9 Regulated domains (healthcare, finance, transport, aviation, ...):
   deployment language without stated certification -> flag; aggregator caps at 7.
"""

ALLOWED_APPLIED_RULES = frozenset({"R1", "R2", "R3", "R5", "R6", "R7"})


@dataclass(frozen=True)
class DimensionSpec:
    key: str
    name: str
    question: str
    cap4: str
    cap6: str


DIMENSIONS: list[DimensionSpec] = [
    DimensionSpec(
        key="D1",
        name="Specification",
        question="Use case & success criteria defined?",
        cap4="no concrete learning target/success criteria exist",
        cap6="criteria defined but not validated with stakeholders",
    ),
    DimensionSpec(
        key="D2",
        name="Data existence",
        question="Required data exists & access secured?",
        cap4="data doesn't exist / access not secured",
        cap6="data usable for experiments but pipeline not productionized",
    ),
    DimensionSpec(
        key="D3",
        name="Data format & quality",
        question="Format understood, quality/bias/imbalance measured & handled?",
        cap4="quality unknown or severe bias/imbalance unaddressed",
        cap6="issues measured but only partially mitigated",
    ),
    DimensionSpec(
        key="D4",
        name="Data legality",
        question="Legal to use the data (GDPR, consent, licensing, FTO)?",
        cap4="legality unclear/disputed or approvals not obtained",
        cap6="legal analysis done but approvals/licenses pending",
    ),
    DimensionSpec(
        key="D5",
        name="Expert knowledge",
        question="Required domain knowledge captured?",
        cap4="domain clearly needs expertise, none identified/involved",
        cap6="experts engaged but knowledge not machine-usable yet",
    ),
    DimensionSpec(
        key="D6",
        name="Algorithmic",
        question="Algorithm selected, evaluated on real data, tuned?",
        cap4="no algorithmic approach identified",
        cap6="evaluated on real data but not tuned/hardened for production",
    ),
]
