# Who should be in the room?

A manager who frequently buys IPOs is a plausible first call for many issuers. Choosing between two such managers requires a second signal about *which* issuer each tends to buy. I give the model a general IPO-appetite coordinate and use past co-ownership and public registration histories to distinguish companies.

## Evidence available at the decision

I use the four course tables. Holdings and report availability enter only if their filing date is on or before 2 March 2026. The December manager summary fields never enter the model. For each manager–stock pair, I average binary ownership over eligible reports, weighting quarters from newest to oldest by 1, 0.65, 0.65² and 0.65³. A filed report without the position contributes a zero. Quarters before listing and missing reports contribute neither a zero nor a denominator.

For each IPO, external.parquet contains dated public S-1 and F-1 registrations and amendments matched by SEC CIK, strictly before listing. Its 366 rows cover all 97 IPOs. Dates, forms and registrant names come from the original filings. Accession numbers and source URLs are retained for audit. I exclude confidential drafts and final prospectuses. The feature window is the 730 days before each IPO. No language model, post-IPO returns or 2026 ownership labels enter the vectors. [SEC quarterly registration index mirror](https://huggingface.co/datasets/benlaufer/sec-registration-filing-index)

## Constructing 16 coordinates

For each stock, I subtract its mean ownership frequency across managers with eligible reports and divide by the square root of that mean plus 0.035. Missing histories receive the centered value zero. I multiply historically observable IPO columns by 1.6 to give sparse IPO patterns more influence. Truncated SVD gives 12 investor factors. I scale each by the square root of its singular value and normalize each investor’s factor row.

Three more coordinates encode breadth across established stocks, the weighted mean log dollar value of all covered positions in a manager’s reports, and log IPO breadth. Each is standardized across managers, clipped to ±3 and divided by three. A positive sixteenth coordinate brings every squared row norm to 4.1 before unit normalization. This keeps a high-appetite manager’s cosine scale comparable to that of a specialist. A ridge regression of each centered stock column on these investor vectors gives its 16 coefficients, with penalty 1.5.

An established stock uses its normalized coefficients. Every IPO starts with a common prior on breadth, value and IPO appetite, with weights 0.30, 0.45 and 1.35. Other historically held IPOs contribute their normalized coefficients. A Gaussian weight favors similar registration form families, filing counts and elapsed days since the earliest in-window filing. Shared non-generic words in registrant names increase that weight. The code shrinks weak matches toward the common prior. With n equal to the sum of a stock’s manager ownership frequencies, the blend assigns n/(n+4) to its own normalized coefficients and the rest to its normalized prior. I normalize the result. A new listing receives the prior alone. All three jobs use the same cosine.

## Historical check

I froze holdings, investor features and all fitted transformations on 15 November 2025. For subsequent listings I used only their own pre-listing registration histories. Four December listings had at least three December-reporting holders. Across them the mean AUC was 0.844, versus 0.867 for IPO appetite alone. Across the six listing pairs, matched-versus-crossed accuracy was 0.595, versus 0.500 for appetite alone. I retained the issuer-specific prior because the bank needs both rankings. Four listings give little precision about the trade-off.

For existing stocks, I used managers with a public September report at the freeze and a December report for evaluation. Among September nonholdings, 87 stocks already trading in September gained at least three holders in that panel. I sorted them by September popularity, split them into four near-equal groups, and applied the handout’s group and investor averaging. Across 124 scorable investors, mean AUC was 0.611 versus 0.561 for September popularity alone. This proxy uses one quarter, lacks corporate-action exclusions, and inherits the assignment’s retrospectively selected universe. The official March and June scores are unknown.

## Offline reproduction

With Python, NumPy, pandas and PyArrow installed, place make_vectors.py beside external.parquet and the supplied data/ directory. Run `python make_vectors.py`, then `python check_tables.py stocks.csv managers.csv` with the supplied checker. The construction has no randomized steps.
