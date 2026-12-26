# GlobalFuel Intelligence – Data Source Register

## 1. Purpose

This document records the external datasets used by GlobalFuel Intelligence, including their providers, access methods, coverage, frequencies, licensing considerations, and intended research applications.

## 2. Primary Data Sources

| ID | Provider | Dataset | Main Purpose | Frequency |
|---|---|---|---|---|
| DS01 | EIA | Open Data API | Crude oil and petroleum market data | Daily / Weekly / Monthly |
| DS02 | World Bank | Global Fuel Prices Database | International retail fuel prices | Monthly |
| DS03 | IMF | Primary Commodity Price System | International commodity prices | Monthly / Quarterly / Annual |
| DS04 | FRED | Economic Data API | Exchange rates and economic indicators | Series-dependent |

## 3. Source Details

### DS01 – EIA Open Data

Website: https://www.eia.gov/opendata/

Access: API v2. API key required.

Planned variables:
- Brent and WTI crude oil benchmarks where available.
- US gasoline prices.
- US diesel prices.
- Petroleum production.
- Petroleum inventories.
- Imports and exports.
- Refinery-related indicators.

Research application:
Global commodity market analysis, forecasting, and supply-demand feature engineering.

### DS02 – World Bank Global Fuel Prices Database

Website: https://datacatalog.worldbank.org/search/dataset/0066829/global-fuel-prices-database

Access: Public downloadable dataset.

Published coverage: December 2015 to April 2025.

Frequency: Monthly.

Planned variables:
- Regular gasoline prices.
- Premium gasoline prices.
- Diesel prices.
- Kerosene prices.
- LPG prices.

Research application:
Multi-country retail fuel forecasting and international price comparisons.

Licensing: Open Database License (ODbL). Review attribution and share-alike obligations before redistribution.

### DS03 – IMF Primary Commodity Price System

Website: https://data.imf.org/en/Datasets/PCPS

Access: Public data download and API options.

Frequency: Annual, monthly and quarterly.

Planned variables:
- Fuel commodity prices.
- Non-fuel commodity prices.
- Relevant commodity price indices.

Research application:
International commodity price analysis and supplementary market indicators.

### DS04 – FRED Economic Data

Website: https://fred.stlouisfed.org/

API documentation: https://fred.stlouisfed.org/docs/api/fred/

Access: API key required.

Potential variables:
- Exchange rates.
- Interest rates.
- Inflation-related indicators.
- Economic activity indicators.

Research application:
Macroeconomic feature engineering and analysis of relationships between economic conditions and fuel prices.

Important: Verify the source and reuse conditions of each individual FRED series. Do not assume every series has identical licensing.

## 4. Data Quality Requirements

Every collected dataset must preserve:

1. Source identifier.
2. Original series or dataset identifier.
3. Observation date or period.
4. Publication or availability timestamp, where available.
5. Country and geographical identifier.
6. Fuel product and grade.
7. Price type: benchmark, wholesale or retail.
8. Original currency.
9. Original unit.
10. Reporting frequency.
11. Collection timestamp.
12. Licence and attribution information.

## 5. Data Integration Rules

- Do not combine benchmark, wholesale and retail prices as if they were equivalent.
- Do not mix currencies without explicit conversion.
- Preserve original values before transformation.
- Do not convert monthly observations into daily observations by treating interpolated values as actual market prices.
- Align features using their actual publication or availability dates.
- Record missing values and source revisions.
- Avoid future-information leakage during model training and evaluation.

## 6. Initial Collection Priorities

Phase 1:
- EIA petroleum benchmark and market data.
- World Bank international retail fuel prices.
- IMF commodity price data.
- FRED economic indicators.

Additional sources will be evaluated after the primary datasets are understood.