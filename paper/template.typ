// Layout and the functions that read the result files. Every result in
// report.typ goes through these, so no result is typed by hand.

#let summary = json("../results/summary.json")
#let training = json("../results/training.json")
#let detections = csv("../results/detections.csv", row-type: dictionary)
#let check = json("../results/filter_fixed_noise.json")

#let conditions = (
  same: "as in training", blur: "strong blur", dark: "darkness",
  occlusion: "occlusion", focal: "wrong focal length", mix: "changing mix",
)
#let methods = (
  odometry: "Odometry only", fixed: "Fixed", fixed_gate: "Fixed with gate",
  fixed_likelihood: "Fixed, likelihood fit", analytic: "Analytic",
  learned: "Learned", learned_gate: "Learned with gate",
  condition_statistics: "Condition statistics",
)

// A number with a fixed count of decimals.
#let fmt(x, digits) = {
  let scale = calc.pow(10, digits)
  let n = int(calc.round(calc.abs(x) * scale))
  let text = str(calc.quo(n, scale))
  if digits > 0 {
    let rest = str(calc.rem(n, scale))
    text += "." + "0" * (digits - rest.len()) + rest
  }
  if x < 0 and n != 0 { "\u{2212}" + text } else { text }
}

// Factor to the printed unit, and decimals.
#let units = (
  position_rmse_m: (100, 2), heading_rmse_rad: (1000, 1), worst_error_m: (100, 1),
  coverage_95: (100, 0), nees: (1, 1), lost: (100, 0),
)
#let stat(condition, method, metric) = summary.conditions.at(condition).methods.at(method).at(metric)
#let val(condition, method, metric) = {
  let (factor, digits) = units.at(metric)
  fmt(factor * stat(condition, method, metric).at(0), digits)
}
#let pos(condition, method) = val(condition, method, "position_rmse_m")
#let cov(condition, method) = val(condition, method, "coverage_95")

// Paired difference a - b: position in mm, coverage in percentage points.
#let paired(condition, pair, metric) = {
  let factor = if metric == "position_rmse_m" { 1000 } else { 100 }
  summary.conditions.at(condition).differences.at(pair).at(metric).map(x => factor * x)
}
// How much lower the position error of a is than that of b, in mm.
#let gain(condition, a, b) = {
  let (mean, low, high) = paired(condition, a + " - " + b, "position_rmse_m")
  [#fmt(-mean, 1) mm [#fmt(-high, 1), #fmt(-low, 1)]]
}

#let detection(condition, key, digits, factor: 1) = {
  let row = detections.find(r => r.condition == condition)
  fmt(factor * float(row.at(key)), digits)
}
#let loss(name) = fmt(training.validation_loss.at(name), 2)
#let network-loss(best) = {
  let all = training.validation_loss.learned
  fmt(if best { calc.min(..all) } else { calc.max(..all) }, 2)
}
#let checked(method, key, digits, factor: 1) = fmt(factor * check.methods.at(method).mean.at(key), digits)
#let check-run(method, seed) = {
  let i = check.settings.check_seeds.position(s => s == seed)
  fmt(check.methods.at(method).runs.at(i).worst_error_m, 2)
}

#let thousands(n) = str(calc.quo(n, 1000)) + "," + str(calc.rem(n, 1000) + 1000).slice(1)

// ---- tables ----

#let small(body) = {
  set text(size: 7.6pt)
  set par(justify: false, leading: 0.35em)
  body
}
#let rule = table.hline(stroke: 0.6pt)

// Mean over the runs with its 95 % interval below, per method and condition.
#let result-table(metric, intervals: true) = {
  let (factor, digits) = units.at(metric)
  small(table(
    columns: (1.6fr,) + (1fr,) * conditions.len(),
    align: (left,) + (center,) * conditions.len(),
    stroke: none,
    inset: (x: 2pt, y: 2.3pt),
    rule,
    table.header([Method], ..conditions.values()),
    rule,
    ..methods.pairs().map(((key, label)) => (
      label,
      ..conditions.keys().map(c => {
        let (mean, low, high) = stat(c, key, metric).map(x => factor * x)
        if intervals {
          [#fmt(mean, digits) \ #text(size: 6.3pt, fill: luma(80))[#fmt(low, digits)–#fmt(high, digits)]]
        } else {
          fmt(mean, digits)
        }
      }),
    )).flatten(),
    rule,
  ))
}

#let difference-table(pairs) = {
  let block-of(title, metric) = (
    table.cell(colspan: conditions.len() + 1, align: left, emph(title)),
    ..pairs.map(((pair, label)) => (
      label,
      ..conditions.keys().map(c => {
        let (mean, low, high) = paired(c, pair, metric)
        [#fmt(mean, 1) \ #text(size: 6.3pt, fill: luma(80))[#fmt(low, 1) to #fmt(high, 1)]]
      }),
    )).flatten(),
  )
  small(table(
    columns: (1.6fr,) + (1fr,) * conditions.len(),
    align: (left,) + (center,) * conditions.len(),
    stroke: none,
    inset: (x: 2pt, y: 2.3pt),
    rule,
    table.header([Difference], ..conditions.values()),
    rule,
    ..block-of([Position error, mm (negative: the first is better)], "position_rmse_m"),
    rule,
    ..block-of([Coverage, percentage points (positive: the first covers more)], "coverage_95"),
    rule,
  ))
}

#let report(title: none, author: none, abstract: none, body) = {
  set document(title: title, author: author, date: none)
  set page(paper: "a4", margin: (x: 1.6cm, top: 1.7cm, bottom: 1.8cm), columns: 2, numbering: "1")
  set columns(gutter: 0.6cm)
  set text(font: "Libertinus Serif", size: 10pt, lang: "en")
  set par(justify: true, leading: 0.52em, spacing: 0.52em, first-line-indent: 1em)
  set heading(numbering: "1.1")
  show heading: set block(above: 0.9em, below: 0.55em)
  show heading.where(level: 1): set text(size: 11pt)
  show heading.where(level: 2): set text(size: 10pt)
  set figure(gap: 0.6em)
  show figure.caption: set text(size: 8.5pt)
  show figure.where(kind: table): set figure.caption(position: top)
  set math.equation(numbering: "(1)")
  set list(indent: 0.5em)

  place(top + center, scope: "parent", float: true, clearance: 1.4em)[
    #set par(first-line-indent: 0em)
    #text(size: 16pt, weight: "bold", title) \
    #block(height: 0.2em)
    #text(size: 11pt, author)
    #block(width: 90%)[
      #set align(left)
      #set par(justify: true)
      #set text(size: 9.5pt)
      *Abstract.* #abstract
    ]
  ]
  body
}
