#!/usr/bin/env python3
"""Check the numbers in the README and the report against the result files.

    python scripts/check_numbers.py

A result typed into the README must be one of the phrases below, which are
filled from results/. The report reads its results from the same files, so its
source may only hold phrases about settings. Any other number is an error.
"""

import csv
import gzip
import io
import json
import math
import re

import numpy as np
from build_report import ROOT, build
from make_figures import CONDITIONS, table
from make_figures_adaptive import readme_table as adaptive_table
from make_figures_repeats import INPUTS, readme_table

from markerloc import conditions, simulate
from markerloc.geometry import Camera
from markerloc.render import Condition
from markerloc.robot import DT, Odometry
from markerloc.world import MARKER_SIZE


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


SUMMARY = load("summary.json")
TRAINING = load("training.json")
REPEATED = load("part2/repeated_summary.json")
ADAPTIVE = load("part2/adaptive_summary.json")


def value(condition, method, metric):
    return SUMMARY["conditions"][condition]["methods"][method][metric][0]


def pos(condition, method):
    return f"{100 * value(condition, method, 'position_rmse_m'):.2f}"


def cov(condition, method):
    return f"{100 * value(condition, method, 'coverage_95'):.0f}"


def gain(condition, a="learned", b="fixed"):
    """How much lower the position error of a is, in mm: mean and interval."""
    pair = SUMMARY["conditions"][condition]["differences"][f"{a} - {b}"]
    mean, low, high = (1000 * x for x in pair["position_rmse_m"])
    return f"{-mean:.1f}", f"[{-high:.1f}, {-low:.1f}]"


def count(seeds):
    return seeds[1] - seeds[0]


def percent(mean, low, high):
    """Shares as text: mean and interval in %."""
    return f"{100 * mean:.0f} % [{100 * low:.0f}, {100 * high:.0f}]"


def repeat_claims():
    """The section of the README about repeated errors."""
    repeats, real = load("part2/repeats.json"), load("part2/real_repeats.json")
    median = {n: 100 * repeats[n]["errors"]["median_abs"][0] for n in INPUTS}
    correlation = {
        which: real["correlation"][f"without_bias/travel/{which}_marker"]
        for which in ("same", "other")
    }
    edges = real["settings"]["travel_edges_m"]
    assert edges[1:3] == [0.02, 0.05]
    share = {
        c: percent(*REPEATED[c]["explained_by_repeats"]["raw"]["share"])
        for c in ("mix", "dark", "occlusion")
    }

    def repeated(condition, method, metric):
        return 100 * REPEATED[condition]["methods"][method][metric][0]

    def cover(condition, method):
        return f"{repeated(condition, method, 'coverage_95'):.0f}"

    error = {
        n: f"{repeated('mix', f'{n}/independent/0', 'position_rmse_m'):.2f}"
        for n in INPUTS
    }
    gated = "independent/1"
    return [
        "a coverage between 92 and 97 %",
        f"{repeats['settings']['missing_pixels']:.2f} pixels too small",
        f"from {median['raw']:.1f} to {median['corrected']:.1f} cm",
        f"in the mix from {error['raw']} to {error['corrected']} cm",
        f"{correlation['same'][1]['range'][0]:.2f} for the same landmark after 2 to 5 cm "
        f"of travel and {correlation['other'][1]['range'][0]:.2f} for two different ones",
        f"closes {share['mix']} of the gap to 95 % coverage in the mix and "
        f"{share['dark']} in darkness, but only {share['occlusion']} in occlusion",
        f"{100 * REPEATED['occlusion']['gross_errors_raw']['share']:.1f} % of the "
        "detections",
        f"covers {cover('occlusion', f'raw/{gated}')} % in occlusion and "
        f"{cover('mix', f'raw/{gated}')} % in the mix",
        f"as well {cover('occlusion', f'corrected/{gated}')} % and "
        f"{cover('mix', f'corrected/{gated}')} %",
    ]


def adaptive_claims():
    """The section of the README about adapting and calibrating."""
    hindsight = load("part2/adaptive_hindsight.json")
    first = load("part2/adaptive_first_model.json")
    routes = load("part2/observability.json")["routes"]

    def ran(condition, treatment, metric):
        return ADAPTIVE[condition]["methods"][f"raw/{treatment}/0"][metric]

    def cover(condition, treatment):
        return f"{100 * ran(condition, treatment, 'coverage_95')[0]:.0f}"

    def error(condition, treatment):
        return f"{100 * ran(condition, treatment, 'position_rmse_m')[0]:.2f}"

    def cost(condition):
        part = ADAPTIVE[condition]["minus_independent"]["raw/focal/0"]
        mean, low, high = (100 * v for v in part["position_rmse_m"])
        return f"{mean:.2f} cm [{low:.2f}, {high:.2f}]"

    mean, low, high = (100 * v for v in ran("dark", "variational", "coverage_95"))
    best = max(
        v["coverage_95"][0]
        for k, v in hindsight["dark"].items()
        if k.startswith("variational/")
    )
    scale = math.exp(ADAPTIVE["focal"]["ends"]["raw/focal/0"]["log_focal"][0])
    before = first["conditions"]["focal"]["raw/focal/0"]["position_rmse_m"][0]
    still = routes["still, one marker ahead"][str(conditions.FOCAL_ERROR)]
    return [
        "costs less than 0.1 cm",
        "the limit of 0.1 cm",
        f"covers {mean:.0f} % [{low:.0f}, {high:.0f}] there",
        f"goes above {100 * best:.0f} %",
        f"it covers {cover('focal', 'variational')} %",
        f"coverage {cover('occlusion', 'variational')} instead of "
        f"{cover('occlusion', 'independent')} %",
        f"position error {error('occlusion', 'variational')} instead of "
        f"{error('occlusion', 'independent')} cm",
        f"from {error('focal', 'independent')} to {error('focal', 'focal')} cm",
        f"{scale:.3f} for a true {conditions.FOCAL_ERROR}",
        f"still too small ({cover('focal', 'focal')} %)",
        f"costs {cost('same')} in conditions",
        f"and {cost('dark')} in darkness",
        f"from {error('centre', 'independent')} to {error('centre', 'calibration')} cm",
        f"covers only {cover('centre', 'calibration')} %",
        f"reached {100 * before:.2f} cm",
        f"standard deviation of {100 * still['log_focal_std']:.1f} % while its error "
        f"is {100 * still['log_focal_rms_error']:.1f} %",
        "(Särkkä and Nummenmaa, 2009)",
        "Mehra (1970)",
    ]


def readme_claims():
    runs = count(SUMMARY["settings"]["run_seeds"])
    seconds = f"{SUMMARY['settings']['duration_s']:.0f}"
    lost = SUMMARY["conditions"]
    assert all(
        lost[c]["methods"][m]["lost"][0] == 0
        for c in CONDITIONS
        for m in lost[c]["methods"]
        if m != "odometry"
    ), "a method with markers lost a run"
    analytic = gain("same", "analytic")
    occlusion = gain("occlusion")
    # The analytic model has the larger error, so the signs turn around.
    low, high = (-float(x) for x in analytic[1].strip("[]").split(", ")[::-1])
    return [
        f"({pos('same', 'learned')} against {pos('same', 'fixed')} cm in conditions "
        f"like the training data, {pos('mix', 'learned')} against "
        f"{pos('mix', 'fixed')} cm when conditions change)",
        "position error is about 1 mm lower",
        "95 % ellipse",
        "(95 is right",
        "close to 95 % of the time",
        "with 95 % bootstrap intervals",
        f"One run of {seconds} s",
        f"{runs} runs of {seconds} s per condition",
        "(error above 0.5 m)",
        f"learned model gains {gain('same')[0]} mm {gain('same')[1]} as in training, "
        f"{gain('blur')[0]} mm in blur, {gain('dark')[0]} mm in darkness and "
        f"{gain('mix')[0]} mm {gain('mix')[1]} in the mix",
        f"In occlusion, {occlusion[0]} mm {occlusion[1]}",
        f"error {-float(analytic[0]):.1f} mm higher [{abs(low):.1f}, {high:.1f}], "
        f"coverage {cov('same', 'analytic')} against {cov('same', 'fixed')} %",
        f"{cov('same', 'learned')} % there and in blur, {cov('mix', 'learned')} % in "
        f"the mix, {cov('occlusion', 'learned')} % in occlusion, "
        f"{cov('dark', 'learned')} % in darkness, {cov('focal', 'learned')} % with a "
        "wrong focal length",
        f"repairs occlusion ({cov('occlusion', 'learned')} to "
        f"{cov('occlusion', 'learned_gate')} %)",
        f"in darkness ({cov('dark', 'learned')} to {cov('dark', 'learned_gate')} %)",
        f"from {100 * value('focal', 'learned', 'position_rmse_m'):.1f} to "
        f"{100 * value('focal', 'learned_gate', 'position_rmse_m'):.1f} cm",
        f"covers {cov('same', 'fixed_likelihood')} %",
        "two hidden layers of 32 units",
        f"{TRAINING['train_detections']:,} detections from "
        f"{count(TRAINING['settings']['train_seeds'])} runs, with five seeds",
        # Names, versions and rough run times, which are not results.
        "ROS 2",
        "Adámek et al. (2023)",
        "Python 3.12",
    ]


def report_claims():
    odometry, camera, normal = Odometry(), Camera(), Condition()
    blur = conditions.harder("blur", normal)
    dark = conditions.harder("dark", normal)
    occlusion = conditions.harder("occlusion", normal)
    runs = count(SUMMARY["settings"]["run_seeds"])
    seconds = f"{SUMMARY['settings']['duration_s']:.0f}"
    assert round(1 / (DT * simulate.CAMERA_EVERY)) == 5  # "five images per second"
    assert simulate.FILTER_WHEEL_VARIANCE == 4e-4
    assert count(TRAINING["settings"]["train_seeds"]) == 120
    assert count(TRAINING["settings"]["validation_seeds"]) == 20
    assert count(TRAINING["settings"]["development_seeds"]) == 20
    assert len(TRAINING["settings"]["network_seeds"]) == 5
    return [
        "95 % ellipse",
        "95 % of the time",
        # Numbers written inside the code of the simulator and the filter.
        "4 to 6 m by 3.5 to 5 m, with 16 markers",
        "up to 0.3 m/s and turns at up to 1.5 rad/s",
        "exposure 5 to 15 ms, light 0.6 to 1.1, sensor noise 1.5 to 3",
        "two hidden layers of 32 tanh units",
        "capped at 100",
        # Numbers that follow the code.
        f"side {100 * MARKER_SIZE:.0f} cm",
        f"Wheel readings arrive at {1 / DT:.0f} Hz",
        f"a radius error of {100 * odometry.scale_std:.0f} %",
        f"a {100 * odometry.slip_probability:.0f} % chance",
        f"({camera.width} × {camera.height}, focal length {camera.focal:.0f} pixels)",
        r"$4 times 10^(-4)$ m²",
        "99.9 % value of $chi^2$",
        "20 development runs",
        "from 120 runs of 60 s",
        "Another 20 runs",
        "ROS 2 Jazzy",
        "ROS 2",
        "to within $10^(-8)$",
        f"{runs} runs of {seconds} s",
        f"exposure {1000 * blur.exposure:.0f} ms",
        f"light {dark.light} and sensor noise {dark.noise:.0f}",
        f"with probability {occlusion.occlusion}",
        f"is {100 * (conditions.FOCAL_ERROR - 1):.0f} % longer",
        f"changing every {conditions.MIX_SECONDS:.0f} s",
        f"(error above {simulate.LOST} m)",
        "are 95 %",
        "with 95 % interval",
        "95 is right",
        "with 95 % intervals",
        "with 95 % bootstrap intervals",
        "3 for a consistent filter",
        "one of 20 runs",
        f"mean of {runs} runs",
        # Layout.
        "width: 92%",
        "#v(0.5em)",
        "= 1/2 (",
        "e^2",
        "sigma^2",
        "alpha^2",
        "S^(-1)",
    ]


def leftover(text, claims, name):
    """Remove the claims from the text; report missing claims and other numbers."""
    text = " ".join(text.split())
    problems = []
    # Longest first, so that a short claim does not break a long one.
    for claim in sorted(claims, key=len, reverse=True):
        if claim not in text:
            problems.append(f"{name}: missing or different: {claim}")
        text = text.replace(claim, " ")
    for match in re.finditer(r"\d+", text):
        around = text[max(match.start() - 40, 0) : match.end() + 20]
        problems.append(f"{name}: unchecked number: ...{around}...")
    return problems


def formatter(factor, digits):
    return lambda v: f"{factor * v:.{digits}f}"


def check_readme():
    text = (ROOT / "README.md").read_text()
    problems = []
    for metric, factor, digits in (("position_rmse_m", 100, 2), ("coverage_95", 100, 0)):
        expected = table(SUMMARY["conditions"], metric, formatter(factor, digits))
        if expected not in text:
            problems.append(f"README.md: table of {metric} differs from the results")
        text = text.replace(expected, "")
    expected = readme_table(REPEATED)
    if expected not in text:
        problems.append("README.md: table of repeated errors differs from the results")
    text = text.replace(expected, "")
    expected = adaptive_table(ADAPTIVE)
    if expected not in text:
        problems.append("README.md: table of adapting differs from the results")
    text = text.replace(expected, "")
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)  # commands
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets
    text = re.sub(r"\bH[1-7]\b", "H", text)
    claims = readme_claims() + repeat_claims() + adaptive_claims()
    return problems + leftover(text, claims, "README.md")


def check_report():
    text = (ROOT / "paper" / "report.typ").read_text()
    # Calls that read the result files, then citations and hypothesis names.
    names = "val|pos|cov|gain|detection|loss|network-loss|check-run|result-table"
    calls = rf"#?\b({names})\([^()]*\)"
    text = re.sub(calls, " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\bH[1-4]\b", "H", text)
    problems = leftover(text, report_claims(), "paper/report.typ")
    if (ROOT / "paper" / "report.pdf").read_bytes() != build():
        problems.append("paper/report.pdf is out of date: run scripts/build_report.py")
    return problems


def check_summary():
    """The means in summary.json are those of the single runs."""
    values = {}
    with (ROOT / "results" / "experiments.csv").open() as file:
        for row in csv.DictReader(file):
            values.setdefault((row["condition"], row["method"]), []).append(row)
    problems = []
    for (condition, method), rows in values.items():
        for metric, stored in SUMMARY["conditions"][condition]["methods"][
            method
        ].items():
            mean = np.mean([float(r[metric]) for r in rows])
            if not np.isclose(mean, stored[0]):
                problems.append(f"summary.json: {condition} {method} {metric}")
    return problems


def check_part2(rows_file, summary):
    """The means in a summary of the second part are those of the single runs."""
    data = gzip.decompress((ROOT / "results/part2" / rows_file).read_bytes())
    values = {}
    for r in csv.DictReader(io.StringIO(data.decode())):
        method = f"{r['input']}/{r['treatment']}/{r['gate']}"
        values.setdefault((r["condition"], method), []).append(r)
    problems = []
    for (condition, method), rows in values.items():
        for metric, stored in summary[condition]["methods"][method].items():
            if not np.isclose(np.mean([float(r[metric]) for r in rows]), stored[0]):
                problems.append(f"{rows_file}: {condition} {method} {metric}")
    return problems


def check():
    means = check_part2("repeated_runs.csv.gz", REPEATED)
    means += check_part2("adaptive_runs.csv.gz", ADAPTIVE)
    return check_summary() + means + check_readme() + check_report()


if __name__ == "__main__":
    found = check()
    print("\n".join(found) if found else "all numbers agree with the result files")
    raise SystemExit(1 if found else 0)
