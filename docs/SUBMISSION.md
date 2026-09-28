# NOVA 2026 — Track C submission checklist

Deadline: **01 Oct 2026, 12:00 AM IST** — that is the end of 30 September.
Submit on the evening of the 30th, not at midnight. Portals fail.

## The four required artefacts

| # | Required | Where it is | Status |
|---|---|---|---|
| 1 | Pitch deck (PDF/PPT, ≤10 slides) | Claude Slides deck → Share › Export | 10 slides, needs team details |
| 2 | Demo video (2–3 min, public link) | `docs/VIDEO_SCRIPT.md` | **you record this** |
| 3 | Source code repository (public) | this repo | ready |
| 4 | Project summary (150 words) | `docs/SUMMARY.md` | exactly 150, verified |

## Before you submit

- [ ] Fill every `[bracketed placeholder]` in the deck: team name, member
      names, GitHub URL, live demo URL. There are placeholders on the cover
      and the final slide.
- [ ] Push the repo **public**. A private repo reads as no repo.
- [ ] `python scripts/check_summary.py` → must print `exact.`
- [ ] `pytest -q` → 18 passed.
- [ ] `ruff check src tests scripts` → clean.
- [ ] Record the video. Script and shot list are in `docs/VIDEO_SCRIPT.md`.
- [ ] Upload the video to YouTube as **unlisted or public**. Drive links
      break for reviewers more often than they work.
- [ ] Put the repo link and demo link in the video description.
- [ ] Export the deck to PDF. Check the last slide's placeholders are gone.
- [ ] Register the team on Unstop (2–4 members) if you have not already.

## Deck slide map

1. `cover` — title, positioning, team
2. `stakes` — 18.1 °C, who is exposed
3. `gap` — why heat maps stop short
4. `pipeline` — five-stage architecture
5. `model` — validation, monotone constraints, MAE table
6. `risk` — surface → air → WBGT → person-degrees
7. `optimizer` — objective and the constraints that keep it honest
8. `results` — what ₹4 crore buys, marginal return
9. `impact` — who acts on it, and what we do not claim
10. `roadmap` — what ships before 14 November

Speaker notes are attached to every slide.

## Numbers you may be asked to defend

| Claim | Source |
|---|---|
| MAE 0.84 °C, R² 0.869 | `umbra run --city mysuru`, spatial-block holdout |
| Baseline MAE 2.45 °C | mean predictor on the same holdout |
| 18.1 °C intra-city range | `summary["lst_range_c"]` |
| 92,617 person-degrees at ₹4 cr | `umbra plan --city mysuru --budget 40000000` |
| 96.8% exposure above threshold | `summary["share_above_high_threshold"]` |

Every one of these regenerates from the CLI in under two seconds. If a judge
asks, run it in front of them.

## The question you will get asked

*"Is this real satellite data?"*

Answer it before they ask, once, in the model section of the video: the demo
runs on a generated surface so it works without network access, the header
says `synthetic surface` on every frame, and the STAC acquisition path is in
`src/umbra/fetch.py` against the same schema. The generator contains a latent
heat field the model never sees, which is why the error is 0.84 °C and not
0.02 °C.

Owning that in one clause costs four seconds and removes the single thing
most likely to sink the submission.
