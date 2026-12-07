GitHub: https://github.com/Rejin18077/MLB-Homework4
Commit: 242b763414ddc0831e383ccc83e24f5f69672673

## 1. What AUC measures

For one listing, AUC is the fraction of holder–nonholder pairs in which the holder scores higher, with half credit for ties. Any strictly increasing transformation preserves those comparisons, even if it compresses all the scores into a tiny interval. The mean holder cosine minus the mean nonholder cosine instead measures the average separation in similarity units. A few extreme scores can enlarge that gap even when most holders rank below most nonholders.

## 2. Embedding objective

Let Y contain recency-weighted holding frequencies, centered and scaled by stock. A rank-12 truncated SVD minimizes squared reconstruction error for Y. I augment the investor factors with breadth, portfolio value, IPO appetite and a norm-balancing coordinate to form M. Warm stock coefficients minimize ‖Y−MB‖²_F + 1.5‖B‖²_F. IPO vectors blend their normalized coefficient with a registration-weighted prior, giving more weight to the coefficient as ownership evidence grows. A missing position in an eligible report counts as zero. Unfiled quarters and pre-listing quarters contribute no observation. Sixteen coordinates can compress a niche investor mandate into a broader ownership pattern.

## 3. Identical stock vectors

Yes. If certain investors routinely buy IPOs, one ranking of investors can give high Test 1 AUC across many listings. In my four-listing holdout, ranking solely by historical IPO appetite gave 0.867. With identical stock vectors, investor i has the same cosine for A and B, as does investor j. Swapping the assignments leaves the sum unchanged. Every comparison ties, so Test 2 scores exactly 0.5. A high Test 1 score alone cannot establish that the model identifies which particular company suits each investor.

## 4. Two further decisions

A fund researching an unfamiliar stock could use nearby stock vectors to select peers for due diligence. Shared owners may indicate a common investment thesis. I would check revenue mix, margins and geography before using those peers for valuation. An issuer could use similarities among its shareholders to decide whether to broaden shareholder outreach. Funds with similar portfolios may sell their shares at the same time. I would test whether those investors actually reduced positions together during past periods of stress.

## 5. What reported holdings miss

An investor may want shares but receive no IPO allocation. Conversely, a manager may hold a stock because a client mandate requires benchmark exposure, even with little conviction about the company. I would compare the rankings against anonymized, timestamped indications of interest from investors offered the same deal terms. Recording invitations, requested quantities and final allocations separately would distinguish investors who actively requested shares but received none from investors who had the opportunity and declined.

## 6. Widespread adoption

Banks could still save research time, but a common ranking would give each bank less advantage in securing meetings. If everyone calls the same managers, those managers can ration their time or demand better terms. Issuers might ask banks to find overlooked investors to diversify their shareholder base. Contacted investors would get more opportunities to buy, feeding their purchases into the next round of training. A bank could preserve an advantage by learning from declined invitations and testing outreach to investors its peers consistently overlook.
