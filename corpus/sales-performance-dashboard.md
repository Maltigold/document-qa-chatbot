# Sales Performance Dashboard

An interactive dashboard that answers one business question: where is this retailer making money, and where is it losing it?

Open the live dashboard

## The data

The Sample Superstore dataset: 9,994 order lines from a US office-supplies retailer, January 2015 to December 2018, covering 5,009 orders, 793 customers and 4 regions.

## What I found

- Finding — Evidence
- The business grew more profitable as it grew — Sales +51% and profit +89% from 2015 to 2018
- Heavy discounting destroys profit — Order lines with no discount run at a 29.5% margin; 21–40% discounts at −15.3%; over 40% at −77.4%
- Three sub-categories lose money — Tables (−$17.7k), Bookcases (−$3.5k), Supplies (−$1.2k)
- Losses are concentrated in a few states — Texas (−$25.7k), Ohio, Pennsylvania and Illinois
- The best region has a returns problem — The West makes the most profit but 15.3% of its order lines are returned, about three times the other regions
- Central stalled in 2018 — Every other region grew 18–33% year on year; Central was flat (−0.2%)

Recommendations: cap discounts at 20% unless a promotion is approved, review pricing and supplier costs for Tables, and investigate why West customers return so much more.

## Power BI version

The same dashboard is also built in Power BI Desktop: powerbi/Sales Performance Dashboard.pbix.

* Loads the cleaned data (data/processed/orders_clean.csv) with Power Query.
* DAX measures: Total Sales = SUM(...[Sales]), Total Profit = SUM(...[Profit]), Profit Margin = DIVIDE([Total Profit], [Total Sales]), Orders = DISTINCTCOUNT(...[Order ID]) and Return Rate, the share of order lines returned.
* Visuals: KPI cards, a monthly sales (columns) and profit (line) combo chart, profit by sub-category, return rate by region, plus Category and Region slicers that filter every visual.

## How it was built

1. Cleaning (src/clean.py): the raw CSV was actually three spreadsheet tabs pasted into one file (orders, regional managers and returned orders). The script splits them apart, fixes data types, adds ship days, margin, a returned flag and the regional manager, then runs quality checks (unique rows, no missing values, no orders shipped before they were placed).
2. Analysis (src/analysis.py and sql/queries.sql): reproduces every number above in pandas *and* in SQL (CTEs, window functions with RANK and LAG), with results saved to reports/insights.txt.
3. Dashboard (src/build_dashboard.py): embeds the cleaned data in a single HTML page built with Plotly.js. Filters for year, region, category and segment recalculate every chart and KPI in the browser, and picking a year shows the change from the previous year. It runs free on GitHub Pages with no server.

## Run it yourself

Then open docs/index.html in a browser.

## Project structure

## Tools

Python (pandas), SQL (SQLite), Plotly.js, HTML/CSS, GitHub Pages

Built by Temitope Abisola · LinkedIn
