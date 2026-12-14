# Case Study Data (US seasonal influenza, 2022-23)

This directory holds the public data behind the case study of the article.
`raw/PROVENANCE.md` gives the
title, publisher, date, URL and SHA-256 of every file.

## Files present

- `raw/cdc_fluvaxview/vh55-3he6_US_2022-23.csv` and `vh55-3he6_metadata.json`:
  CDC influenza vaccination coverage by month and age, United States,
  2022-23 (data.cdc.gov dataset vh55-3he6). Gives the initial vaccinated
  share (end of September), the October target of the eta fit, and the
  November validation values.
- `raw/cdc_burden/flu-disease-burden-past-season-estimates.csv`: CDC
  past-season burden estimates. The 2022-2023 rows give the group sizes,
  deaths per illness (CFR) and the age shares of cases.
- `raw/cdc_burden/archive_cdc_preliminary_2022-2023.html`: the superseded
  preliminary burden page, kept as a record only.
- `raw/census/nc-est2023-agesex-res.csv`: Census population by single year
  of age (1 July 2022). Gives the weight of ages 5-12 inside 5-17.
- `derived/`: tables rebuilt from `raw/` by `python -m case_study.extract_cdc_data`
  (run from `code/`). The script also checks that the values hard-coded in
  the `_r1` functions of `code/case_study/data_sources.py` equal them.

The case study runs without these files: `data_sources.py` holds the
values. Vaccine effectiveness (CDC VE page for 2022-2023) and life
expectancy (NVSR 72(12), Table 1) are also hard-coded there with their
sources; no file of them is kept here.

## Inputs set by hand

No file supports these inputs; `data_sources.py` and `calibration.py` mark
them as set by hand: the 5 initial infections; the 13 contacts per day in
the beta calibration; the susceptibility factors 1.6/1.5/1.0/0.85/0.75; the
infectious periods by age; the willingness to pay by age and the rule
d_g = 1/WTP; the direct costs by age; the administration fee inside the
$35 provision cost; the $45 posted price; the $200,000 value of a
life-year; the $20 monetary unit; the 5x5 contact matrix, collapsed by
hand from Prem et al. (2021); the group midpoints for life expectancy;
a constant eta over the horizon; the start date (1 October 2022) and the
50-day horizon; the graph seed (42); the choice of the VISION outpatient
any-influenza-A estimates; and the target groups, loss weights and window
of the eta fit. eta itself is fitted to the October 2022 coverage of the
0-4, 5-17 and 65+ groups.
