# LogPulse: Predictive Incident Intelligence

LogPulse turns a stream of logs and service metrics into a few **explained incidents**: it warns before a failure, groups related anomalies into one incident with a root cause, says what to do, and answers operators' questions through an agent whose every number is checked against tool results.

Built for the Bosch hackathon, *Predictive Incident Intelligence*.

## Data

| Source | Label | Content |
|---|---|---|
| BGL supercomputer log | **REAL** | 4.75 M events. Train = first 60%, test = last 40% (85.9 days) |
| Service telemetry | **SIMULATED** | 7 services x 3 hosts, per-minute metrics and logs, 36 scenarios (failures with precursors, hard variants, benign bursts, two simultaneous failures) |

Ground-truth labels are used for evaluation only. A replay clock (`now`) guarantees that nothing at or after `now` is ever read; this is tested.

## How it works

```mermaid
flowchart TD
    A1[BGL logs - REAL] --> R
    A2[Service metrics and logs - SIMULATED] --> R
    R[1. Replay engine<br/>5-min ticks, never reads past now] --> M
    M[2. ModelService<br/>detectors, risk model, forecaster, typed queries] --> C
    C[3. Correlator<br/>anomalies to incidents, root cause] --> RB[4. Runbook<br/>16 entries]
    C --> E[5. Explanation]
    RB --> E
    E --> S[(6. Incident store<br/>DuckDB, as-of snapshots)]
    S --> AG[7. SRE agent<br/>LangGraph, 8 tools, verify step]
    M --> AG
    AG --> UI[8. Ops console<br/>Streamlit, 7 pages]
    S --> UI
    M --> UI
```

| # | Module | What it does | Code |
|---|---|---|---|
| 1 | **Replay engine** | Plays the data forward in 5-minute ticks. Every read is guarded so nothing at or after the replay clock `now` is visible, which keeps the demo honest and testable. | `src/replay/` |
| 2 | **ModelService** | The single entry point to the models. Log detectors flag abnormal hours (volume, new message types, rare-message bursts), a gradient-boosting risk model with SHAP says why, a metric detector flags abnormal service metrics, and a forecaster estimates when a limit will be hit. It also answers typed questions such as "which services have CPU above 80% now?". | `src/detect/`, `src/serving/` |
| 3 | **Correlator** | Merges related anomalies (same time, same hosts, same service chain) into one incident, picks the most likely root cause and tracks its state (predicted, open, resolved). Thousands of anomaly windows become a few hundred incidents. | `src/incidents/correlator.py` |
| 4 | **Runbook** | 16 known failure patterns, each with checks and recommended actions. The incident's evidence is matched to the best entry. | `config/runbook.yaml`, `src/incidents/runbook.py` |
| 5 | **Explanation** | Writes the five-part answer for each incident: what happened, where, when and how abnormal, why, what comes next, and what to do, with the data sources (REAL or SIMULATED) named. | `src/incidents/explain.py` |
| 6 | **Incident store** | DuckDB database of incidents with as-of snapshots, so the console can show the state at any replay time. | `src/incidents/store.py` |
| 7 | **SRE agent** | LangGraph supervisor with two modes. *Investigate* gathers evidence, forms a hypothesis, checks it, writes the answer and stores it. *Chat* picks tools (at most 4 calls) and drafts an answer. A verify step deletes any number, time, id or name that is not in a tool result. Runs on a local Ollama model, or offline templates when no model is installed. | `src/agent/` |
| 8 | **Ops console** | Streamlit app with 7 pages on top of all of the above; it only shows values from code or saved outputs. | `app/` |

## Results

**Real logs (BGL, test period)**

| | Result |
|---|---|
| Failure episodes found | 80.4% (88.2% for episodes of 100+ lines) |
| Precision | 88.1% |
| Alert delay at 5-min resolution | median 2.9 min (hourly: 28.5 min) |
| 6,451 anomaly windows become | 236 incidents (27x fewer), covering 79.5% of failures |
| With system-wide scope only | 0.2 false alarms per day (recall 79.9%) |

The full detector raises 6.03 false alarms per active day; the system-wide scope trades 0.5 points of recall for 0.2 per day.

**Simulated services**

| | Easy (12) | Hard (5) |
|---|---|---|
| One incident per failure | 11 | 3 |
| Root cause correct (top-1) | 12 | 5 |
| Runbook correct (top-1) | 12 | 5 |
| Median warning before failure | 30.5 min | 24.0 min |
| Incidents from benign bursts | 0 | 0 |

- All 17 test failure scenarios are detected, median alert **29 min** before failure.
- The forecaster gives a positive lead in 16 of 17, median ETA error 1.5 min.
- Metric false alarms: 0.012 per day; 0 of 200 quiet snapshots showed a forecast badge.
- The two simultaneous failures stay separate incidents.

**Example:** the real 2005-11-15 failure becomes one incident, *"Tree network errors and kernel terminated on 2,048 compute cards"*, with the hint "2,048 hosts, one message, all compute cards -> shared job, runtime or internal network".

**Agent:** 25 golden questions, **25/25 correct** in offline mode, 0 unsupported claims, median 0.06 s. Every number, time, id and name in an answer is removed if it is not in a tool result.

## Ops console

Seven pages: Service Health, Service Detail, Condition Explorer, Incidents, Ask LogPulse, Evaluation, Analysis. The sidebar has the replay clock (play/pause, +5 min, speed), a REAL/SIMULATED legend and the LLM status. Console test: 144 calls, 0 failures, slowest 1.2 s.

## Run

```
pip install -r requirements.txt
start_console.bat                       # console at http://localhost:8502
```

```
python -I run_phase_e.py --check-only   # full checklist from saved outputs
python -I src/agent/sre_agent.py "why did I0001 happen?" --replay demo1 --now "2005-10-21 16:45"
```

Place the BGL log under `data/` first; `data/` and `outputs/` are generated locally and not stored in git.

## Known limits

- Local LLM mode (Ollama, qwen2.5) is untested; offline mode is complete and tested.
- The "predicted" incident state opens before the first anomaly in only 6 of 17 scenarios; early warning mainly comes from the forecast badge.
- On real logs no general early precursor was found (0 useful, 5 weak signals of 17 tested).
- Service metrics are simulated; recovery times are heuristic estimates.
- A forecast badge can appear during a benign traffic burst without opening an incident.
