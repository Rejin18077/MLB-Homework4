GitHub: <your repository link>
Commit: <your pushed commit hash>

## 1. What AUC measures

For one listing, AUC is the fraction of holder–nonholder pairs in which the holder scores higher, with half credit for ties. Any strictly increasing transformation preserves those comparisons, even if it compresses all the scores into a tiny interval. The mean holder cosine minus the mean nonholder cosine instead measures the average separation in similarity units. A few extreme scores can enlarge that gap even when most holders rank below most nonholders.

## 2. Embedding objective

Let Y contain recency-weighted holding frequencies, centered and scaled by stock. A rank-12 truncated SVD minimizes squared reconstruction error for Y. I augment the investor factors with breadth, portfolio value, IPO appetite and a norm-balancing coordinate to form M. Warm stock coefficients minimize ‖Y−MB‖²_F + 1.5‖B‖²_F. IPO vectors blend their normalized coefficient with a registration-weighted prior, giving more weight to the coefficient as ownership evidence grows. A missing position in an eligible report counts as zero. Unfiled quarters and pre-listing quarters contribute no observation. Sixteen coordinates can compress a niche investor mandate into a broader ownership pattern.

