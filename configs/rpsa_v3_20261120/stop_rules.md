# RPSA v3 stop rules

- V1 requires scene mean `rho(r_hat,r_star)>=0.40`, top-20 hit gain over constant `>=0.05`, shuffle gap `>=0.10`, and positive high-minus-low residual in at least 24/30 scenes.
- V2 requires structure fidelity and cross-rain stability (`rho>=0.40`), shuffle increment `>=0.10`, top-20 overlap gain over random `>=0.05`, and no spatial-statistic collapse.
- V3 requires rain-branch high-residual selection gain and background structure gain of `>=0.05` over random, with direction agreement in at least 24/30 scenes.
- V4 requires measurable branch intervention and at least one predeclared regional improvement over dense T1; otherwise do not run V5.
- V5 requires both seeds to meet the locked LPIPS and RGB guardrails. Any failed gate stops the current RPSA version.
- Sealed-test access, long training, efficiency experiments, and parameter/search changes are prohibited before the applicable gates pass.
