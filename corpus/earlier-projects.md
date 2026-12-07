# Earlier projects

## AutoTrader car sales analysis

What drives a used car's asking price? Temitope cleaned 402,005 AutoTrader adverts: he filled missing mileage with the average for the same make and model, removed price and mileage outliers with the IQR rule, recovered missing registration years by decoding UK number-plate codes, and ended with 344,407 clean adverts. A linear regression in statsmodels showed that each extra 1,000 miles lowers the asking price by about £124 and each extra year by about £115. Mileage and age together explain 28% of the differences in price.

## Big data hypothesis testing

Two seasonal claims tested with Apache Spark (PySpark) for the MSc big data module. The first used Transport for London's 2014 bike-hire journey data to test whether people ride hired bikes for longer in autumn than in spring; the average spring ride was longer, so the claim was not supported. The second used Office for National Statistics (ONS) data to test whether more people died of asthma in autumn than in spring in 2014; spring (March to May) had 273 deaths and autumn 271, so that claim was not supported either.

## Proxy models for explainable machine learning

Can a simple model explain a complex one? For his MSc project, Temitope trained an XGBoost model on the Ames Housing dataset (R² 0.85 on unseen house prices), then trained simpler proxy (surrogate) models on its predictions. The decision-tree proxy reproduced the black box's predictions with an R² of 0.91 and the linear-regression proxy with 0.87. SHAP and LIME showed the same drivers: overall quality, living area and basement area.

## African food recommendation app

A working Streamlit prototype: pick an African food product you like, such as rice, plantain or yam, and it recommends up to three other products from the same category, with photos, prices and descriptions. The catalogue has 10 products.
