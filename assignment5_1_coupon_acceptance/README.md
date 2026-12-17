# Will the Customer Accept the Coupon?

**Emeritus / Berkeley Extension — Practical Application 5.1**

Exploratory data analysis of the official driving-coupon survey dataset.

> **Dataset required:** Put the official course file `coupons.csv` in `data/coupons.csv` before running the notebook. Numerical findings are calculated from that file; no synthetic values are substituted.

## Project questions
1. What is the overall coupon acceptance rate, and how does it vary by coupon type?
2. Which characteristics distinguish accepted and rejected Bar coupons?
3. What patterns are associated with Coffee House coupon acceptance?
4. What practical targeting recommendations are supported by the observed results?

## Structure
```
assignment5_1_coupon_acceptance/
├── README.md
├── coupon_acceptance_analysis.ipynb
├── requirements.txt
├── data/README.md
└── figures/                 # created by notebook
```

## Run
```bash
pip install -r requirements.txt
# Put the official coupons.csv in data/coupons.csv
jupyter lab coupon_acceptance_analysis.ipynb
```

Run all notebook cells from top to bottom. It validates the source data, reports missingness, summarizes accepted vs. rejected offers, visualizes acceptance by coupon type and customer/trip context, performs Bar and Coffee House investigations, and runs selected chi-square association checks.

## Interpretation
- `Y=1`: accepted right away or later before expiry.
- `Y=0`: rejected the coupon.
- Percentages are acceptance rates; sample sizes are displayed alongside segment results.
- Statistical association does not imply causation. Stated acceptance is not the same as actual redemption.

## Findings
Run the notebook to generate the exact rates, segment sizes, and test results from the official dataset. This section intentionally does not reuse percentages from other repositories or report unverified numbers.

## Submission checklist
- [ ] Add official `coupons.csv` to `data/` (subject to course redistribution rules).
- [ ] Run notebook top-to-bottom and retain outputs.
- [ ] Review the generated findings and recommendations.
- [ ] Confirm repository is public and submit its URL in the course portal.
