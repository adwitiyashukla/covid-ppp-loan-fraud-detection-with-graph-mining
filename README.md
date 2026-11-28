# covid-ppp-loan-fraud-detection-with-graph-mining

I went through all 11,468,210 public Paycheck Protection Program loans to see who fintech lenders served, where fraud red flags pile up, and whether fintech loans carried more of them.

![PPP loans approved each week, by lender type](charts/hero.png)

The Paycheck Protection Program (PPP) was the government's COVID loan program for small businesses in 2020 and 2021. Private lenders handed out about $800 billion, and the SBA later published loan-level data with each loan's lender, amount, jobs, industry and status. Fintech lenders and the banks they worked with made 3% of the loans in the first round and 47% in 2021. Griffin, Kruger and Mahajan (2023) found that suspicious loans were concentrated at certain fintech lenders, and I wanted to check that myself on the full public file. I wrote my own red flag rules, built a graph of loans that share an address or a name, ran regressions with controls, and trained a model that guesses at approval time which loans would not be fully forgiven. This is the sister project of my covid-stock-market-prediction-with-lightgbm-and-lstm repo, still set in the COVID years but about lending instead of stocks.

A red flag in this project is a pattern worth a closer look, not proof of fraud.

## Who the fintech lenders served

I sorted every lender into six types. Fintech lenders made 23.8% of all loans but only 6.6% of the dollars. Banks that lent through fintech platforms made another 9.0% of the loans. Regular banks made 61.6% of the loans and 86.1% of the dollars.

Fintech loans were smaller and went to a different crowd. The median fintech loan was $18,540, against $21,700 at banks. 87.6% of fintech loans went to one-person businesses like sole proprietors and independent contractors, compared with 26.0% at banks. 41.7% were in low and moderate income areas, against 22.0%. On average, fintech borrowers were in counties where 52.0% of people belong to a racial or ethnic minority, against 37.4% for bank borrowers. This lines up with Erel and Liebersohn (2022) and Howell et al. (2024), who found that fintech lenders reached places and owners that banks often missed.

![Who each lender type lent to](charts/reach.png)

## When each lender type lent

In round 1, when the money ran out in two weeks, banks made 92.1% of the loans and fintech lenders with their partner banks made 3.4%. Granja, Makridis, Yannelis and Zwick (2022) showed that banks shaped who got money early on, which helps explain why some early money went to places the pandemic hit less hard. The fintech side grew to 20.2% of the loans in round 2 and 47.3% in round 3, which ran in 2021. In their busiest week, the week of May 17, 2021, fintech lenders alone made 86% of all loans.

![Share of each week's loans made by each lender type](charts/timing.png)

## Where the red flags pile up

I wrote seven red flag rules. Each one is a yes or no column, and the tunable cutoffs live in config.toml.

| Flag | Rule | Loans | Share |
|---|---|---:|---:|
| Pay per job too high | loan per reported job above 1.5 times the per job cap of 20,833 dollars (29,167 for second draw food and lodging loans) | 62,444 | 0.54% |
| Shared address | 5 or more different borrowers at one street address with no unit number | 313,645 | 2.73% |
| Duplicate borrower | the same cleaned name in the same ZIP code with more than one first draw loan | 72,443 | 0.63% |
| Too new for a large loan | business age says startup or new, and the loan is 150,000 dollars or more | 55,397 | 0.48% |
| Too many loans for the county | first draw loans per Census business in the county and industry above the 99th percentile, which is 0.93 | 36,761 | 0.32% |
| Exactly at the cap | 2 or more jobs and an amount within a dollar of jobs times the per job cap, or exactly the program maximum | 17,800 | 0.16% |
| One-person max (weak) | sole proprietor, self-employed or contractor loan within 5 dollars of 20,833 | 1,190,014 | 10.38% |

The 1.5 leaves room for health insurance, retirement money and state payroll taxes, which sit outside the pay cap. 545,828 loans (4.8%) carry at least one of the first six flags, and together they are worth $90.8 billion. I keep the one-person max out of that count because plenty of real sole proprietors also claimed the full amount. It still tells a story, though. 26.5% of fintech loans sit right at the 20,833 dollar one-person cap, against 4.1% of bank loans.

![Red flag rates by lender type](charts/flags.png)

Fintech and partner bank loans stand out on shared addresses (3.5% and 3.8%, against 2.4% at banks) and on duplicate borrowers (1.3% for both, against 0.3%). Bank loans stand out on the flags tied to big loans, like pay per job (0.7% against 0.1% for fintech) and too new (0.7% against 0.03%). Part of that last gap is the data. The business age field says existing business for almost every 2021 loan, so almost no 2021 loan can get the too new flag, and most fintech loans are from 2021.

The highest state rates are in Washington DC (9.3%), Georgia (8.7%), Nevada (8.5%) and Louisiana (7.3%). The lowest are in Iowa (1.9%), Nebraska (2.1%) and Montana (2.2%). Puerto Rico is also low at 2.0%, partly because it can never get the county flag (see Data).

![Share of loans with any red flag, by state](charts/states.png)

By industry, management of companies has the highest rate at 15.9%, mostly from shared addresses (6.2%) and the county flag (7.4%). The county flag compares the industry code a borrower picked against Census counts, so a wrong code can trip it too. Mining comes next at 8.5%.

![Share of loans with any red flag, by industry](charts/sectors.png)

### Clusters

I linked loans that share a street address (unit included) or a borrower name in the same ZIP code, found the connected clusters with a union-find written in numpy, and used networkx only on the biggest clusters. 72.0% of loans sit in a cluster with just one borrower. 8,301 clusters have 10 or more different borrowers, and together they hold 189,926 loans. The largest one has 571 borrowers, 704 loans and only 16 addresses, and 64% of its loans carry a flag. The flags that have nothing to do with the graph still show up more often inside big clusters. They hit 3.0% of loans in clusters of 11 to 50 borrowers, against 1.4% of loans in single-borrower clusters. Fintech loans are no more likely than bank loans to sit in a big cluster (1.63% against 1.64%), while partner bank loans are a bit more likely (2.16%). Griffin, Kruger and Mahajan (forthcoming) found that suspicious loans spread through social connections between places. My graph is much simpler and only links loans through a shared address or name.

![Loans linked by a shared address or a shared name](charts/clusters.png)

### An outlier model next to the rules

I also fit an Isolation Forest on the loan features, one per draw. It does not agree with the rules. The rank correlation between the two scores is -0.11, and only 0.8% of its top 1% is also in the rules' top 1%. To see which one is closer to trouble, I checked both against what happened to the loans later. In the top 1% by weighted red flags, 16.6% of loans were not fully forgiven, against 8.1% overall, a lift of 2.05. For charge-offs it was 13.0% against 5.6%. The Isolation Forest's top 1% came in below average on both, with lifts of 0.74 and 0.49. So the rules point at loans that later went bad and the outlier model does not, and the rest of the project sticks with the rules. Griffin, Kruger and Mahajan (2023) saw suspicious loans being forgiven at about the same rate as other loans. In the later data I use, most of the top flagged loans were still forgiven too, but the not forgiven rate is about twice the average.

![Lift of the top scored loans](charts/anomaly.png)

## Did fintech loans carry more red flags after controls?

Before any controls, 4.39% of bank loans carry one of the six main flags, against 5.65% of fintech loans and 5.73% of partner bank loans. To compare like with like, I ran a linear probability model on all 11,468,182 loans with a lender, with any of the six main flags as the outcome. The middle model adds log loan size, second draw, business type, industry and week. The last one also adds county fixed effects. I absorb the fixed effects by demeaning instead of making dummy columns, which keeps the model inside the laptop's 8 GB of RAM, and I cluster the standard errors by lender (5,121 clusters).

| Controls | Fintech, points | Partner bank, points |
|---|---:|---:|
| None | 1.26 (0.40) | 1.34 (0.97) |
| Size, draw, business type, industry, week | 2.26 (0.45) | 1.98 (0.78) |
| All of that plus county | 1.20 (0.45) | 1.18 (0.74) |
| Logit with size, draw, business type, industry, state and month | 2.23 (0.58) | 1.82 (0.72) |

Standard errors are in brackets. The gap grows in the middle model. One reason is loan size, since bigger loans carry more flags (2.04 points per log unit of loan size) and fintech loans are smaller. It shrinks again with county fixed effects, so part of it comes from where fintech borrowers are. With every control, fintech loans are 1.20 percentage points more likely than bank loans to carry a red flag (p = 0.008). Partner bank loans show about the same gap, 1.18 points, but it is less precise (p = 0.108). The logit on a 300,000 loan sample gives an average effect of 2.23 points for fintech.

The gap comes from three flags. With all controls, fintech loans are 1.19 points more likely to share an address with many other borrowers (p = 0.009), 0.38 points more likely to be a duplicate borrower and 0.18 points more likely to get the county flag (both p < 0.001). They are 0.29 points less likely to have pay per job that is too high and 0.19 points less likely to be too new for a large loan.

Dropping any one of the five biggest fintech lenders by loan count moves the gap to between 1.13 and 1.40 points. Dropping all five at once raises it to 1.55 points, so the gap does not come from a few big names. I also tested each of the 1,090 lenders with at least 1,000 loans against the rest of the program, with a Benjamini-Hochberg correction at a 5% false discovery rate. 10 of the 17 fintech lenders have a higher flag rate than everyone else, against 174 of the 948 banks.

Griffin, Kruger and Mahajan (2023) also saw fintech suspicious lending grow over the program, and so do I. In round 1, 4.40% of fintech loans carried a flag, against 5.96% of bank loans. By round 3 it had flipped, with 5.71% against 3.08%. My overall gap is still much smaller than theirs. Two of their four main measures use state business registries and the jobs a business reported to another relief program, and I have neither. My flags for big loans also catch a lot of bank loans, which pulls the gap down. On shared addresses, the flag closest to one of theirs, fintech loans still stand out.

![Fintech gap with more controls and after dropping big lenders](charts/fintech_test.png)

## Can you tell at approval which loans would not be forgiven?

Most PPP loans were forgiven, but not all. I count a loan as not fully forgiven when its status is final (paid in full or charged off) and the forgiven amount is below 99% of the final approved amount. That covers charge-offs, partial forgiveness and loans the borrower paid back. Loans without a final status are left out.

The model only sees fields known at approval, like loan size, jobs, business type and age, industry, lender type, state and the county's income, poverty rate and minority share. I checked every field for leakage by scoring it alone on the validation slice. The loan term field scored an AUC of 0.94 by itself, which is too good for a field that should be fixed at approval, so I left it out. Every field I kept scores 0.70 or less on its own, with lender type the highest. I also left out the program round, since every 2021 loan is in round 3, which the model never sees in training.

I trained on a 2 million loan sample of the 4,856,156 first draw loans approved before July 20, 2020, used the 234,480 later 2020 loans for early stopping, and tested once on the 6,208,440 loans from 2021. In the test set, 9.4% of loans were not fully forgiven.

| Model | ROC AUC | PR AUC | Brier | Top decile lift |
|---|---:|---:|---:|---:|
| Logistic regression | 0.719 | 0.168 | 0.082 | 1.84 |
| LightGBM | 0.751 | 0.192 | 0.086 | 2.30 |

LightGBM ranks loans better than the logistic baseline. It does better on second draw loans (AUC 0.764) than on 2021 first draw loans (AUC 0.698). Its probabilities run too high at the top. In the riskiest tenth it predicts 43.7% while 21.5% actually happened, so the scores work for ranking but would need recalibrating before anyone reads them as probabilities. Its Brier score is a bit worse than the baseline's, which fits that.

Across county income fifths, the AUC goes from 0.794 in the poorest counties to 0.728 in the richest. The model overstates risk in every fifth. The mean prediction is 12.7% against an actual 8.2% in the poorest fifth, and 11.3% against 9.3% in the richest. LightGBM's own contribution output says lender type moves the predictions the most (an average push of 0.40 in log odds), followed by industry (0.24) and state (0.23). The county minority share comes sixth (0.14). Kotomin, Frere and Morr (2025) also found that forgiveness differed a lot by lender type.

![Forgiveness model results](charts/forgiveness.png)

## Data

- PPP loan data from the SBA, the files dated September 30, 2024: https://data.sba.gov/dataset/ppp-foia (13 CSV files, 5.2 GB)
- County Business Patterns 2019 and Nonemployer Statistics 2019 from the Census Bureau, for businesses by county and industry
- Small Area Income and Poverty Estimates 2019, for county median household income and poverty rate
- 2019 county population estimates by race and Hispanic origin, for the county minority and Black shares
- The Census 2020 county code list, to match county names to FIPS codes
- The FDIC BankFind institutions API (https://api.fdic.gov/banks/institutions), to match bank names
- NCUA call report data for December 2020, to cross-check credit union names

The public file has 11,468,210 loans worth $796.8 billion. That is 97.0% of the loans and 99.6% of the dollars in the SBA's PPP report with approvals through May 31, 2021, which counted 11,823,594 loans and $799.8 billion. Every loan number is unique, and the DuckDB row count matches a plain line count for all 13 files. The quality report only finds small problems, like 1,676 bad ZIP codes and 20 loans with a zero or negative amount. 99.93% of loans matched a county. The Census business files I use do not cover Puerto Rico and the other territories, so their loans can never get the county flag. 28 loans have no lender name, so they drop out of the flag and fintech analysis. The Census data comes from plain file downloads because the Census API now asks for a key.

I matched banks to the FDIC list by name and state. Credit unions come from name rules, and 88% of them also show up in the NCUA list. The fintech and partner bank lists follow the fintech list in Griffin, Kruger and Mahajan (2023), with a source note for each lender in config.toml. The one place I go against their list is Capital One, which they count as fintech and I keep as a bank. My own additions are Customers Bank as a partner bank and Lendistry, Fundbox and Bluevine as fintech lenders. I checked the top 50 lenders by loan count by hand. The rules place 98.3% of loans, and the rest count as other non-bank.

Papers I compare against:

- Griffin, Kruger and Mahajan (2023), Did FinTech Lenders Facilitate PPP Fraud?, Journal of Finance 78(3)
- Erel and Liebersohn (2022), Can FinTech Reduce Disparities in Access to Finance? Evidence from the Paycheck Protection Program, Journal of Financial Economics 146(1)
- Howell, Kuchler, Snitkof, Stroebel and Wong (2024), Lender Automation and Racial Disparities in Credit Access, Journal of Finance 79(2)
- Granja, Makridis, Yannelis and Zwick (2022), Did the Paycheck Protection Program Hit the Target?, Journal of Financial Economics 145(3)
- Kotomin, Frere and Morr (2025), Forgive Me Not? Racial and Institutional Disparities in the Paycheck Protection Program Loan Forgiveness, Small Business Economics 64(3)
- Griffin, Kruger and Mahajan (forthcoming), Is Fraud Contagious? Social Connections and the Looting of COVID Relief Programs, Review of Financial Studies

## Run it

On Windows, with Python 3.13:

```
git clone https://github.com/adwitiyashukla/covid-ppp-loan-fraud-detection-with-graph-mining.git
cd covid-ppp-loan-fraud-detection-with-graph-mining
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pppgraph fetch
python -m pppgraph all
```

On Linux or macOS, make the venv with python3 and activate it with:

```
source .venv/bin/activate
```

The fetch step downloads 5.4 GB. On my HP OmniBook 5 (Intel Core 5 120U, 8 GB of RAM), the all step took 25.5 minutes and peaked at 2.1 GB of RAM.

| Command | What it does |
|---|---|
| python -m pppgraph fetch | downloads the PPP, Census, FDIC and NCUA files into data/raw |
| python -m pppgraph build | cleans the CSVs into Parquet and writes a data quality report |
| python -m pppgraph lenders | sorts lenders into types and writes the reach and timing tables |
| python -m pppgraph flags | adds the red flags and rechecks the Vermont loans with pandas |
| python -m pppgraph anomaly | fits the Isolation Forest and compares it with the flags |
| python -m pppgraph graph | links loans by address and name and finds the clusters |
| python -m pppgraph fintech | runs the fintech regressions, the drop-one refits and the lender tests |
| python -m pppgraph forgive | trains and tests the forgiveness models |
| python -m pppgraph charts | draws the charts |
| python -m pppgraph all | runs every step after fetch |

## Layout

```
.github/workflows/ci.yml    ruff and the tests on Ubuntu and Windows
config.toml                 settings, flag cutoffs, source URLs and lender lists
pyproject.toml
charts/                     the charts in this README
src/pppgraph/
    __main__.py             the command line
    config.py               loads and checks config.toml
    fetch.py                downloads with resume
    data.py                 CSV to Parquet, cleaning and the quality report
    lenders.py              lender types, reach and timing
    flags.py                the seven red flags
    anomaly.py              the Isolation Forest
    graph.py                the union-find clusters
    fintech.py              the regressions and lender tests
    forgive.py              the forgiveness models
    charts.py               the charts
tests/                      unit tests on hand-made rows
```

## Tests

The tests use small hand-made rows, so they run without the data. They cover every flag, the lender rules, the address cleaner, the config checks and the download resume. They also check the numpy union-find against networkx and the absorbed fixed effects against a statsmodels regression with dummy columns. The last test file checks the repo itself, like that every tracked file is plain ASCII. GitHub Actions runs ruff and the tests on Ubuntu and Windows with Python 3.13.

```
python -m pytest -q
```

```
ruff check . && ruff format --check .
```
