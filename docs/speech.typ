#set page(paper: "a4", margin: (left: 2cm, right: 2cm, top: 1cm, bottom: 1cm))
#set text(font: "Liberation Serif", size: 12pt, lang: "ru")
#set par(leading: 0.7em, justify: false, spacing: 0.55em)

#let slide(title, body, sticky: false) = {
  block(
    breakable: not sticky,
    above: 0.45em,
    below: 0pt,
    spacing: 0.35em,
  )[
    #body
    #v(0.2em)
    #grid(
      columns: (1fr, auto),
      column-gutter: 0.45em,
      align: horizon,
      line(length: 100%, stroke: 0.35pt + rgb("#ccc")),
      text(size: 9pt, style: "italic", fill: rgb("#777"))[#title],
    )
  ]
}


#let speech = read("презентация.md").replace(regex("(?s)<!--.*?-->"), "")
#let inline(line) = {
  for (i, part) in line.split("**").enumerate() {
    if calc.odd(i) { strong(part) } else { text(part) }
  }
}

#for section in speech.split(regex("(?m)^##### ")).slice(1) {
  let lines = section.trim().split("\n")
  let title = lines.remove(0).trim()
  let body = lines.filter(line => not (
    line.starts-with("#") or line.starts-with("![")
  )).join("\n").trim()
  slide(title, {
    for paragraph in body.split(regex("\n{2,}")) {
      let items = paragraph.split("\n")
      if paragraph.starts-with("- ") {
        list(..items.map(item => inline(item.slice(2))))
      } else if paragraph.starts-with("1. ") {
        enum(..items.map(item => inline(item.replace(regex("^[0-9]+\. "), ""))))
      } else {
        par(inline(items.join(" ")))
      }
    }
  }, sticky: true)
}
