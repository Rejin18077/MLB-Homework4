# Who should be in the room?

A manager who frequently buys IPOs is a plausible first call for many issuers. Choosing between two such managers requires a second signal about *which* issuer each tends to buy. I give the model a general IPO-appetite coordinate and use past co-ownership and public registration histories to distinguish companies.

## Evidence available at the decision

I use the four course tables. Holdings and report availability enter only if their filing date is on or before 2 March 2026. The December manager summary fields never enter the model. For each manager–stock pair, I average binary ownership over eligible reports, weighting quarters from newest to oldest by 1, 0.65, 0.65² and 0.65³. A filed report without the position contributes a zero. Quarters before listing and missing reports contribute neither a zero nor a denominator.

For each IPO, external.parquet contains dated public S-1 and F-1 registrations and amendments matched by SEC CIK, strictly before listing. Its 366 rows cover all 97 IPOs. Dates, forms and registrant names come from the original filings. Accession numbers and source URLs are retained for audit. I exclude confidential drafts and final prospectuses. The feature window is the 730 days before each IPO. No language model, post-IPO returns or 2026 ownership labels enter the vectors. [SEC quarterly registration index mirror](https://huggingface.co/datasets/benlaufer/sec-registration-filing-index)

