# Health Insurance Claim Denials: A Dashboard and Machine Learning Analysis of Public Insurer Data

A dashboard and a step-by-step Python coding report on real, insurer-reported health claim denial data. Research and portfolio use only. Not a billing, coding or compliance tool.

**View the dashboard online: https://kcs73lee.github.io/Health-Insurance-Claim-Denials-Dashboard-and-Machine-Learning-Analysis-of-Public-Data/**

The dashboard is the static site in `site/`, published with GitHub Pages. It also opens locally from `site/index.html`.

## Project summary
The project showcases an accessible dashboard built from real totals that health insurers reported to the U.S. government (the Centers for Medicare & Medicaid Services, or CMS, publishes them under its Transparency in Coverage rules; they cover ACA Marketplace plans, data years 2020 to 2025). About 1 in 5 claims is denied (16.6% to 21.3% by year), plans differ a lot (the middle 80 percent denied between 9% and 29%), and 27% to 44% of internal appeals were overturned (the lowest value is the latest year, which CMS counts differently; see Limitations). LightGBM, XGBoost and ridge regression were compared with simple guesses. Plan details alone could not predict a plan's denial rate for insurers the models had not seen, and adding the insurer's previous-year rate gave no reliable gain: the best model was within the margin of error of guessing the average. The data stops at 2025 because CMS reports each year's claims two years later (the 2027 release, published October 2026, holds data year 2025; see Limitations). A coding report, [`report.md`](report.md), shows every step with its code, tables and graphs.

## Motivation
Denied claims cost providers rework time, delayed cash and write-offs. Teams that manage claims and appeals need to know how common denials are, what drives them and whether appeals work. Claim-level denial data is private health information, so the best real public source is aggregated counts per plan and per insurer. This project shows the workflow an analytics team would use: clean public data carefully, test models honestly against simple baselines, and present the results.

## Goals
- Use real public data wherever it exists and say where it does not.
- Compare machine learning (LightGBM, XGBoost, ridge regression) with simple guesses and report when the learning models do not help.
- Handle the data traps openly: suppressed values ("*", "**"), changed column layouts between yearly releases, and one column that means a denial reason in older files but a network total in newer ones.
- Present the findings in a simple dashboard that meets WCAG 2.2 level A and AA, with an introduction, light and dark themes, and a data table behind every chart.

## Impact
A team that manages claims and appeals gets a realistic picture of how common and how variable denials are, and that appeals often reverse them. The modelling result is a useful caution: with untuned models, plan labels such as state or metal level did not explain denial rates. Better-chosen models, more years and more informative features may do better (untested), but a practical predictor would most likely need claim-level detail that public data does not provide.

Data years 2020 to 2025:

| Measure | Value | What it means |
|---|---|---|
| Claims denied, all insurers | 16.6% to 21.3% by year (17.3% latest, data year 2025) | About 1 in 5 claims is denied on first review |
| Plan denial rate, 10th to 90th percentile | 8.9% to 28.8% (median 17.7%, 12,373 plans with 1,000+ claims) | Plans differ a lot |
| Internal appeals overturned | 27% to 44% by year (2025, the lowest, counts claims appeals only) | Many denials are reversed when challenged |
| Test A, plan details only, unseen insurers | Overall average misses by 5.51 points; LightGBM 6.35, XGBoost 6.77, ridge 5.83 | No learning model beat guessing the average; LightGBM was reliably worse (paired test) |
| Test B, forecast 2023 to 2025 with the insurer's previous-year rate | Overall average 5.07; LightGBM 5.01, ridge 5.04, XGBoost 5.77; repeating last year's rate 5.37 | No reliable gain; paired test finds no clear difference for any model |

## Tools and methods
What the project is made of:
- **Python 3.12** with pandas, scikit-learn (ridge), LightGBM, XGBoost and matplotlib, in `src/health_claim_denials/`.
- **Real data:** CMS Marketplace Public Use Files, Transparency in Coverage, releases 2022 to 2027. Raw files are not committed. `fetch_data` downloads each release over HTTPS (CMS offers one stable address per release and no query API that I could find) with retries, size and zip checks, and a `manifest.json` of URL, date and SHA-256 per file. Re-downloading the 2022 release gave a byte-identical file. The build stops with an error if a release parses to too few usable rows, so a new layout cannot be dropped silently.
- **Counts:** 30,600 medical plan-year records, of which 13,497 have usable denial counts (the rest are suppressed or not reported), plus 1,003 insurer-year records covering about 2.56 billion claims. Dental plans are excluded.
- **Dashboard:** plain HTML, CSS and JavaScript in `site/`, with four charts that each have a data table, a model comparison section, and light and dark themes. Deployed by a GitHub Actions workflow.
- **Coding report:** `report.md` and 10 figures in `reports/figures/`, generated by `build_report` from `report_steps`, so the code shown and the output cannot disagree.

How it is built and checked:
- **Models:** ridge, LightGBM 4.7.0 and XGBoost 3.4.1 against baselines (overall average, state average, the insurer's previous-year rate). Test A holds out whole insurers (5-fold, grouped by issuer ID; grouping by company or brand name gave the same conclusion). Test B trains on data years 2021 and 2022 and forecasts 2023 to 2025 (the split was fixed before the 2025 data was added; 2025 simply joined the test years). The 95 percent ranges come from resampling whole insurers, and models are compared with a paired bootstrap. The report also shows what a leaky test would have claimed.
- **Tests:** `tests/test_fetch_data.py` runs the downloader against a local server, not the internet. `tests/test_real_tic.py` covers the cleaning, including the 2022-23, 2024-26 and 2027 layouts. `tests/test_site_accessibility.py` checks language, headings, landmarks, skip link, chart names, theme button and colour contrast in both themes.
- **Authorship:** drafted with assistance from Claude (Anthropic), then reviewed and edited by the author, who is responsible for the content.

## Limitations
- **Totals only.** There are no procedure, diagnosis or patient details, so the data cannot show which kinds of claims get denied.
- **Self-reported and unaudited.** Only HealthCare.gov-style exchange plans in 33 states, not employer plans, Medicare or Medicaid. CMS says denial counts are not a measure of insurer or plan quality.
- **Labels and counting.** "Data year" is the CMS release year minus 2. CMS's data page says so (it states that the 2027 release "contains data from PY2025"), but it is not stated inside the files and I did not confirm it any other way. Counting changed in the 2024 release (in-network and out-of-network reported separately and added here) and again in the 2027 release (data year 2025: plan counts also split by behavioral health, and appeals about claims reported separately from pre-service appeals; only claims appeals are used). Small year-to-year changes should not be over-read, and the lower 2025 appeals share (27%) may partly reflect the change. Counts hidden for small numbers are treated as zero when another part of the same total is reported, so totals can be slightly low (in the 2027 release, 305 of 2,372 plan rows with any count had at least one of its four counts hidden; checked once, not part of the pipeline).
- **Partial reasons and concentration.** Only 4,227 of 9,298 plans in the 2024 to 2027 releases have denial reasons that add up, and "other reason" is the largest group. A few insurers dominate some counts: one filed most of the 2023 internal appeals, and five account for about two thirds of "other reason" denials. Insurer grouping uses issuer ID and crude name matching, so some overlap between related companies can remain.
- **Model results.** The ranges overlap heavily, so small gaps may be noise. Insurer and year explain 80 percent of plan variation here, but that describes the past and is not a forecast.
- **Why the data stops at 2025.** CMS publishes each year's claims with a two-year lag: the 2027 release (published October 2026) holds data year 2025, and data year 2026 would first appear in the 2028 release. That release had not been published when this was last updated (its address returned "not found" on 2026-12-28; by past release dates it would most likely come around late 2027). So 2025 is the latest year that exists, not a choice to leave 2026 out. I did not find another independent source for 2026 and did not substitute one.
- **Not verified:** accessibility was tested structurally, by contrast calculation and at 320 pixels wide, but not with a screen reader or an automated audit tool. The published GitHub Pages site was confirmed to load but was not reviewed in a browser.

## Potential future work
1. Tune the models with nested, insurer-grouped cross-validation, and try models that share information across plans of the same insurer.
2. Add more data: the 2021 release (data year 2019) exists at the same address pattern but is not used, and the 2028 release (data year 2026) should appear after late 2027. Check the data-year labelling against another source.
3. Join more informative plan and insurer features from other public CMS files (whether plan IDs match was not checked).
4. Build a Tableau or Power BI version from the clean plan and insurer tables in `data/`.
5. If real claim-level data becomes available under a data use agreement, rerun the claim-level model on it.

## License
The written content (this README, `report.md`, the figures and the dashboard text) is licensed under [CC BY 4.0](LICENSE-CONTENT.txt): you may share and adapt it with credit. The code (`src/`, `tests/`, the dashboard scripts and styles, and `.github/`) is licensed under the [MIT License](LICENSE).
