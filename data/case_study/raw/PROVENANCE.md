# Provenance of the downloaded case-study tables

All files were downloaded on 4 December 2026 and copied into this folder on the same day. After the copy, the SHA-256 of each file was checked against the table below. Nothing in this folder was run; Python reads the files as data.
The script that reads them is `code/case_study/extract_cdc_data.py` (run `python -m case_study.extract_cdc_data` from `code/`). It writes the derived tables to `data/case_study/derived/` and checks that the values hard-coded in the `_r1` functions of `code/case_study/data_sources.py` equal them.

| File | SHA-256 |
|---|---|
| cdc_fluvaxview/vh55-3he6_US_2022-23.csv | 27E1F11C7B2526ACAD86221092534CD4EC4C9725801033E07EBE72FE7FD96E57 |
| cdc_fluvaxview/vh55-3he6_metadata.json | C6800220EC4EDD35C8A5608B70EABA4F26F4FE4E2E85D52320D7635ED2367AD8 |
| cdc_burden/flu-disease-burden-past-season-estimates.csv | 3A4BB57B2008349D8A5E721A626DE94F3ECA374D3331453E74F8EA9089B8456B |
| cdc_burden/archive_cdc_preliminary_2022-2023.html | 8E61C633A910CF7540D4B3E92009040B6AE44C37CEF43EE88DBFFB9CF17A584F |
| census/nc-est2023-agesex-res.csv | 6E28235CEB27BEAF630DC1D98370C41C66E5A1CAB7EB6F657A70ED7446C1B67A |

Checked again online on 4 December 2026: the dataset metadata and the September-November 2022 US age rows of vh55-3he6 (same values); the 2022-2023 rows of the burden file (a new fetch is byte-identical, same SHA-256); the archived "Past Seasons" page and the live "Estimated US Flu Disease Burden" page (Section 2); and the first rows of the Census file.

---

## 1. Vaccination coverage by month and age: data.cdc.gov dataset vh55-3he6

- **Title:** Influenza Vaccination Coverage for All Ages (6+ Months)
- **Publisher:** Centers for Disease Control and Prevention, National Center for Immunization and Respiratory Diseases (NCIRD), Immunization Services Division, Assessment Branch (contact VaxView@cdc.gov). Category "Flu Vaccinations" on data.cdc.gov.
- **Landing page:** https://data.cdc.gov/Flu-Vaccinations/Influenza-Vaccination-Coverage-for-All-Ages-6-Mont/vh55-3he6
- **Dataset dates (from the metadata JSON):** created 13 May 2021; first published 28 Jul 2021; rows last updated 8 Oct 2026; view last modified 9 Sep 2026.
- **Data sources inside the dataset:** National Immunization Survey-Flu (NIS-Flu) for children 6 months to 17 years; Behavioral Risk Factor Surveillance System (BRFSS) for adults 18 years and older.
- **Download URLs:**
  - Rows: `https://data.cdc.gov/resource/vh55-3he6.csv?$where=geography='United States' AND year_season='2022-23'&$limit=50000&$order=vaccine,dimension_type,dimension,month` (URL-encoded when sent).
  - Metadata: `https://data.cdc.gov/api/views/vh55-3he6.json`
- **Rows downloaded:** 198 rows (United States, season 2022-23). 154 rows have dimension_type = Age (14 age groups × 11 months). 44 rows have dimension_type = Race and Ethnicity (not used).
- **Columns (from the dataset metadata):**
  - `vaccine`: "Seasonal Influenza" for every downloaded row.
  - `geography_type`: "HHS Regions/National"; `geography`: "United States"; `fips`: 100.
  - `year_season`: "2022-23".
  - `month`: "The cumulative vaccination coverage by month of each influenza season". Values 7–12 are July–December 2022; values 1–5 are January–May 2023. No month 6. The value for month m is the cumulative coverage for vaccinations from 1 July 2022 through the end of month m. Evidence: every month-5 value equals the end-of-season estimate on the FluVaxView season page (for example 49.3% for 6 months and older and 65.6% for 6 months to 4 years). The season page also says that coverage was computed by Kaplan-Meier analysis from the month of vaccination.
  - `dimension_type` / `dimension`: the age group (for example "6 Months - 4 Years", "5-12 Years", "13-17 Years", "18-49 Years", "50-64 Years", ">=65 Years").
  - `coverage_estimate`: percent vaccinated (text). Footnote symbols would mark unreliable estimates (* n<30; † relative standard error >0.3; ‡ CI half-width >10). No downloaded US age row carries a symbol.
  - `_95_ci`: 95% confidence interval, "lower to upper", in percent.
  - `population_sample_size`: survey sample size for that age group and season.
- **Rows used:** dimension_type = Age; dimensions "6 Months - 4 Years", "5-12 Years", "13-17 Years", "18-49 Years", "50-64 Years", ">=65 Years", all 11 months. The aggregates "6 Months - 17 Years" and ">=18 Years" are used only for consistency checks (rebuilt from the age rows with Census weights: within 0.13 and 0.45 pp at the ends of September-November, and within 0.23 and 0.49 pp over the whole season). The ">=6 Months", high-risk and 18-64 rows are not used.
- **Season page that this dataset supports (cited in the article):** "Flu Vaccination Coverage, United States, 2022–2023 Influenza Season", CDC FluVaxView, https://www.cdc.gov/fluvaxview/coverage-by-season/2022-2023.html. The page shows the date 6 Sept 2024. The first version, archived on 5 Oct 2023 at the old URL https://www.cdc.gov/flu/fluvaxview/coverage-2223estimates.htm, was titled "...2022–23 Influenza Season" and was last reviewed on 28 Sept 2023. The old URL still serves the current page. The page text gives only end-of-season values for children and for all adults; it does not give the monthly series or the adult age groups in text.

## 2. Burden by age, current CDC estimates: past-season estimates file

- **File URL (the citation):** https://www.cdc.gov/flu-burden/media/files/flu-disease-burden-past-season-estimates.csv
- **Page that links this file:** "Flu Disease Burden: Past Seasons", CDC, https://www.cdc.gov/flu-burden/php/data-vis/past-seasons.html. The live URL returns 404 (the Wayback Machine has recorded 404s since May 2026). The archived copy at https://archive.cdc.gov/www_cdc_gov/flu-burden/php/data-vis/past-seasons.html is dated 14 Jan 2025. It links "/flu-burden/media/files/flu-disease-burden-past-season-estimates.csv" ("Download the estimates in this table as CSV here") and says that only the 2023-2024 and 2024-2025 estimates "are considered preliminary".
- **Not the citable page:** the live page "Estimated US Flu Disease Burden", CDC, NCIRD, https://www.cdc.gov/flu-burden/php/data-vis/index.html (published 9 Aug 2024; updated and reviewed 1 Dec 2026). Its text shows no 2022-2023 values and no link to this file (checked 4 Dec 2026). CDC's in-season page (https://www.cdc.gov/flu-burden/php/data-vis/inseason.html, dated 30 Oct 2026) says that past-season estimates "can be downloaded from the past seasons flu burden page" and links to that index page. So the reference cites the file URL, with the archived "Past Seasons" page as the page that links it.
- **How it was obtained:** www.cdc.gov refuses scripted downloads (HTTP 403), so the file was fetched with a web client and saved byte for byte. The file is byte-identical to the Wayback Machine capture of 7 Oct 2026 (same SHA-1 digest, 347DYTVZNZPU7CCXIJTZPRGIYFPWY2AM). So it has not changed since at least that date. A new fetch on 4 Dec 2026, gave the same SHA-256.
- **Columns:** `Flu Season`; `Age Group` (0-4 yrs, 5-17 yrs, 18-49 yrs, 50-64 yrs, 65+ yrs, All Ages); `Population`; then four outcomes: symptomatic illnesses, medical visits, hospitalizations, deaths. Each outcome has a point estimate, a 95% uncertainty-interval lower bound and upper bound, a rate per 100,000, and the rate's lower and upper bounds.
- **Rows used:** the six rows with `Flu Season` = 2022-2023. 84 data rows in total (2010-2011 to 2024-2025, without 2020-2021).

## 3. Burden by age, preliminary page (the page cited in the article; record of the superseded version)

- **Title:** "Preliminary Estimated Flu Disease Burden 2022–2023 Flu Season" (browser title "... | Flu Burden | CDC").
- **Publisher:** CDC, NCIRD. **Date on the page:** 19 Nov 2024.
- **URL:** https://archive.cdc.gov/www_cdc_gov/flu-burden/php/data-vis/2022-2023.html. The live URLs https://www.cdc.gov/flu-burden/php/data-vis/2022-2023.html and https://www.cdc.gov/flu/about/burden/2022-2023.htm (the URL in an earlier version of `data_sources.py`) both return 404.
- **Saved as:** HTML, because CDC publishes this version only as a page. Table 1 (counts with 95% UI) and Table 2 (rates per 100,000) were read from it.
- **Use:** none in the revision-1 instance, which uses the current file (Section 2). The page is kept as the record of the superseded version (Table 1, symptomatic illnesses, rows 0-4, 5-17, 18-49, 50-64, 65+ and All ages).
- **An earlier version exists.** The Wayback capture of 15 Dec 2023 (https://web.archive.org/web/20231215054743/https://www.cdc.gov/flu/about/burden/2022-2023.htm) has the title "Preliminary Estimated Influenza Illnesses, Medical Visits, Hospitalizations, and Deaths in the United States — 2022–2023 Influenza Season", last reviewed 22 Nov 2023. Its numbers differ (31,914,978 symptomatic illnesses). That capture was read to check dates and was not kept.

## 4. Census population by single year of age

- **Title:** "NC-EST2023-AGESEX-RES: Annual Estimates of the Resident Population by Single Year of Age and Sex for the United States: April 1, 2020 to July 1, 2023".
- **Publisher:** U.S. Census Bureau, Population Division. **Release date:** April 2024 (from the file-layout document).
- **URL:** https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/national/asrh/nc-est2023-agesex-res.csv
- **Layout document:** https://www2.census.gov/programs-surveys/popest/technical-documentation/file-layouts/2020-2023/NC-EST2023-AGESEX-RES.pdf
- **Columns:** `SEX` (0 = total, 1 = male, 2 = female); `AGE` (0–99, 100 = 100+, 999 = total); `ESTIMATESBASE2020`; `POPESTIMATE2020` … `POPESTIMATE2023` (resident population on 1 July of that year).
- **Rows used:** SEX = 0, ages 0–100, column POPESTIMATE2022. Uses: (i) the weight of ages 5–12 inside 5–17 (0.5985) to combine the two coverage groups; (ii) the share of 0–4 year-olds aged 6 months or more (0.902), assuming births spread evenly over the year; (iii) consistency checks of the published aggregates.
- **Note:** the Census landing page "National Population by Characteristics: 2020-2025" (https://www.census.gov/data/tables/time-series/demo/popest/2020s-national-detail.html, last revised 15 June 2026) now lists the 2025 vintage, not this one. The 2023-vintage file is still online at the URL above.
