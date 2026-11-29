"""Use poster layout and nearby OCR lines to supplement the shared QA extractor."""
import re

MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
def clean_date(line):
    line = re.sub(r"(\d)(?="+MONTH+r"|[ap]m)", r"\1 ", line, flags=re.I)
    line = re.sub(r"("+MONTH+r")\.?\s*(?=20\d{2})", r"\1 ", line, flags=re.I)
    return line.strip(" :")


def refine(report, text, heading):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if heading and not (heading.lower().startswith("join") and report["Event title"][0][0]):
        report['Event title'] = [(re.sub(r'^Join (?:a |an )?', '', heading, flags=re.I), heading, 'Review')]
    # Combine a date and time only within the same local block.
    for i,line in enumerate(lines):
        labelled = re.match(r"^(?:event\s*)?date\s*[:：]\s*(.*)",line,re.I)
        value = labelled[1] if labelled else line
        start = i
        if labelled and not value and i+1<len(lines):
            i+=1
            value=lines[i]
        if not re.match(r"^\d{1,2}(?:\b|(?=[a-z]))", value,re.I):
            continue
        if not re.search(MONTH+r"|\b(?:mon|tue|wed|thu|fri|sat|sun)\b",value,re.I):
            continue
        end=i
        for j in range(i+1,min(i+4,len(lines))):
            if re.search(r"^(?:time\s*[:：]\s*)?\d{1,2}[:.]\d{2}",lines[j],re.I):
                end=j
                break
            if not re.fullmatch(r"[（(]?[a-z]{3,10}[)）]?",lines[j],re.I):
                break
        if not labelled and start < 2:
            continue
        if not labelled and end==i and not re.search(r"\d:\d{2}",value):
            continue
        evidence="\n".join(lines[start:end+1])
        value=clean_date(value)
        if end>i:
            value+=", "+clean_date(re.sub(r"^time\s*[:：]", "",lines[end],flags=re.I))
        report['Event date']=[(value,evidence,'Review')]
        break
    # A room code or explicit online format can establish a venue without a heading.
    if not report["Event location"][0][0]:
        room = next((s for s in lines if re.match(r"^(?:room +)?[A-Z]{1,4}[- ]?\d{3,4}\b", s, re.I)), "")
        online = re.search(r"\bonline (?:test|session|workshop|meeting)\b", text, re.I)
        if room:
            report["Event location"] = [(room, room, "Review")]
        elif online:
            report["Event location"] = [("Online", online[0], "Source match")]

    # A duration does not establish a calendar date.
    if re.fullmatch(r"(?:within|about|up to) .{1,25}(?:hours?|minutes?)",report["Event date"][0][0],re.I):
        report["Event date"] = [("", "", "Not found")]

    # Recognize booking instructions even when the poster uses a noun as a label.
    bookings = [s for s in lines if re.match(r"^(?:make (?:an? )?appointment|telephone appointment:|appointment in person:)",s,re.I)]
    if bookings and not report["Required actions"][0][0]:
        report["Required actions"] = [(s, s, "Review") for s in bookings]
    return report
