"""Review of the 30 most frequent BGL templates: measured stats + a plain-language reading of each.

    python src/explore/template_review.py
Output: outputs/profiles/template_review.md

The statistics are computed from events_bgl.parquet. The plain-language column is a reading of the template TEXT
(plus general knowledge of the system); it has not been checked against BGL documentation.
"""
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

# template_id -> (short meaning, kind). kind: normal | stats | fault | job | io | hw | alert
READ = {
    3: ("A core file (memory dump) is being written", "normal"),
    472: ("Two CPU register values printed (instruction address and data exception address)", "stats"),
    11: ("Count of alignment exceptions on the double floating-point unit", "stats"),
    298: ("Count of floating-point alignment exceptions", "stats"),
    6: ("A correctable memory error record (symbol, address, mask)", "hw"),
    18: ("Data TLB error interrupt: a CPU fault, logged as FATAL; alert category KERNDTLB", "alert"),
    886: ("Periodic statistics: time spent handling correctable DDR memory errors", "stats"),
    887: ("Periodic statistics: interrupt counts and time spent in critical input interrupts", "stats"),
    1: ("An instruction cache parity error was corrected", "hw"),
    438: ("An internal assertion failed in the idoproxydb component (MMCS, ERROR level)", "fault"),
    230: ("Data storage interrupt: a CPU fault, logged as FATAL; alert category KERNSTOR", "alert"),
    464: ("The I/O daemon (ciod) reports core files generated for a program", "job"),
    233: ("Kernel fault diagnostic line ('program interrupt')", "fault"),
    19: ("Kernel fault diagnostic line giving the instruction address", "fault"),
    10: ("Job launch failed: program image missing ('No such file or directory')", "job"),
    16: ("Job login failed: 'No such file or directory'", "job"),
    463: ("Job launch failed: program image not loadable ('Permission denied')", "job"),
    758: ("I/O daemon received a signal (code, errno, address), INFO level", "job"),
    0: ("Empty message (these lines have no text after the level)", "normal"),
    4: ("Correctable DDR memory errors detected on a rank, symbol and bit", "hw"),
    762: ("I/O daemon failed reading a message prefix on a socket; alert categories APPRES and APPSEV", "alert"),
    7: ("Total count of correctable DDR errors", "hw"),
    489: ("Lustre file system mount failed on an I/O node; alert category KERNMNTF", "alert"),
    397: ("Same event as 762 (read error on a socket), different token layout; alert categories APPRES and APPSEV", "alert"),
    893: ("Kernel detected integer alignment exceptions (long list of register values)", "stats"),
    369: ("Job launch failed: program image missing or unloadable, other reasons", "job"),
    200: ("Node card VPD (inventory data) check: card in a slot does not match", "hw"),
    236: ("Kernel fault diagnostic line ('data store interrupt caused by ...')", "fault"),
    465: ("Run-time system: kernel terminated for a numeric reason; alert category KERNTERM", "alert"),
    232: ("Machine check diagnostic line", "fault"),
}


def main():
    con = duckdb.connect()
    E = f"read_parquet('{config.events_path('bgl').as_posix()}')"
    total = con.execute(f"SELECT count(*) FROM {E}").fetchone()[0]
    t = con.execute(f"""
        SELECT template_id tid, any_value(template) template, count(*) n, avg(is_error::int) err, avg(is_anomalous::int) alert,
               string_agg(DISTINCT service, '|') svc, string_agg(DISTINCT level, '|') lvl,
               string_agg(DISTINCT label, '|') FILTER (WHERE label IS NOT NULL) labels,
               count(DISTINCT host) hosts, min(ts)::date first, max(ts)::date last
        FROM {E} GROUP BY template_id ORDER BY n DESC""").df()
    top = t.head(30).copy()
    top["share"] = top["n"] / total
    # quality statistics over all templates
    t["wild"] = t["template"].str.count(re.escape("<*>"))
    t["tokens"] = t["template"].str.split().str.len()
    first4 = t["template"].str.split().str[:4].str.join(" ")
    dup = t.assign(first4=first4).groupby("first4").agg(templates=("tid", "count"), lines=("n", "sum")).query("templates > 1")
    q = {
        "templates": len(t), "top30_share": top["share"].sum(), "top100_share": t.head(100)["n"].sum() / total,
        "single_use": int((t["n"] == 1).sum()), "le5": int((t["n"] <= 5).sum()),
        "ge3_wild": int((t["wild"] >= 3).sum()), "ge3_wild_lines": int(t.loc[t["wild"] >= 3, "n"].sum()),
        "long": int((t["tokens"] >= 40).sum()), "dup_prefixes": len(dup), "dup_templates": int(dup["templates"].sum()),
        "top3_share": top.head(3)["n"].sum() / total,
    }
    nonalert_fatal = top[(top["err"] > 0.9) & (top["alert"] < 0.1)]
    alert_tpl = top[top["alert"] > 0.9]
    L = ["# Review of the 30 most frequent templates (BGL)", "",
         f"Statistics are computed from events_bgl.parquet ({total:,} events, {q['templates']} templates). The 'reading' column is my reading of the template text "
         "plus general knowledge of the system; it has **not** been checked against BGL documentation. Kind: alert = carries an alert label, fault = fault diagnostic, "
         "job = job launch / I/O daemon, hw = hardware (memory, cache, inventory), stats = periodic counters and register values, normal = routine.", "",
         "| # | id | lines | share | error | alert | service | hosts | active | kind | template | reading |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(top.itertuples(), 1):
        read, kind = READ.get(r.tid, ("(not described)", "?"))
        tpl = r.template if len(r.template) <= 90 else r.template[:87] + "..."
        L.append(f"| {i} | {r.tid} | {r.n:,} | {r.share:.1%} | {r.err:.0%} | {r.alert:.0%} | {r.svc} | {r.hosts:,} | {r.first} to {r.last} | {kind} | `{tpl}` | {read} |")
    L += ["", "## What the review shows", "",
          f"- **Volume is dominated by a few templates.** The top 3 hold {q['top3_share']:.1%} of all lines, the top 30 hold {q['top30_share']:.1%} and the top 100 hold {q['top100_share']:.1%}. "
          f"The single largest template ('generating core.N') is {top.iloc[0]['share']:.1%} of all lines and appears only between {str(top.iloc[0]['first'])[:10]} and {str(top.iloc[0]['last'])[:10]}.",
          f"- **Alerts come from a small set of templates.** {len(alert_tpl)} of the top 30 carry alert labels ({', '.join(sorted(set('|'.join(alert_tpl['labels'].dropna()).split('|'))))}); "
          f"together they have {int(alert_tpl['n'].sum()):,} lines.",
          f"- **Many error-level templates are not alerts.** {len(nonalert_fatal)} of the top 30 are almost always error-level (FATAL/ERROR) but carry no alert label "
          f"({int(nonalert_fatal['n'].sum()):,} lines), mostly job-launch failures and the idoproxydb assertion. This is the severity-is-not-the-label finding at template level.",
          "- **Several templates exist only in short periods** (for example the Lustre mount failure and the periodic statistics lines), so template frequency changes a lot over time.",
          "- **Same meaning, different template.** Templates 762 and 397 describe the same socket read error with a different token layout, and the 'Error loading ... invalid or missing program image' "
          "message is split into three templates by its trailing reason (10, 463, 369). Counting by template id therefore under-counts these events.", "",
          "## Template quality (all templates)", "",
          f"- {q['single_use']} of {q['templates']} templates occur exactly once and {q['le5']} occur at most 5 times (a long tail of one-off messages).",
          f"- {q['ge3_wild']} templates contain 3 or more wildcards (`<*>`), covering {q['ge3_wild_lines']:,} lines ({q['ge3_wild_lines'] / total:.1%}); heavily wildcarded templates can hide different events behind one id.",
          f"- {q['long']} templates have 40 or more tokens, mostly variable-length lists of values (for example template 893 repeats a register group), which Drain3 splits by length.",
          f"- {q['dup_prefixes']} four-word prefixes are shared by more than one template ({q['dup_templates']} templates), which is where merging or splitting problems are most likely.", "",
          "## What to do with this", "",
          "- For detection, treat template id as a feature but expect splits like the ones above; merging templates by their first words or by their alert label is a cheap improvement.",
          "- Do not read the 'reading' column as ground truth in the demo; say 'what the message text says'.", ""]
    out = config.PROFILES / "template_review.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("wrote", out)
    for k, v in q.items():
        print(k, v)


if __name__ == "__main__":
    main()
