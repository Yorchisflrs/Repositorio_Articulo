# Cluster-Disjoint Temporal Validation Reveals a Rural–Urban Calibration Gap in School Non-Enrollment Prediction in Peru

:::abstract
A school non-enrollment score can look calibrated nationally while misjudging where the cases are. We evaluated logistic regression, random forest and XGBoost models fitted to Peru's National Household Survey (ENAHO) in 2017–2019 and tested in 2020–2025 in survey clusters absent from training ({{n_total}} person-years at ages 12–17; {{events_total}} non-enrollment cases). Over 2022–2025, overall calibration was close to zero, yet XGBoost predicted {{XGB_rural_2022_2025_meanpred_pct}} non-enrollment in rural areas, where {{XGB_rural_2022_2025_prev_pct}} was observed, and {{XGB_urban_2022_2025_meanpred_pct}} in urban areas, where {{XGB_urban_2022_2025_prev_pct}} was observed (rural–urban calibration-intercept gap {{rolling_frozen_gap}} {{rolling_frozen_gap_ci}}). Area-specific intercepts fitted in the two preceding years, with test clusters held out, reduced the pooled gap to {{rolling_updated_gap}} {{rolling_updated_gap_ci}}; in 2022, however, the point estimate of the gap increased. Discrimination transferred: restricting 2020 to unseen clusters retained {{cov2020}} of the survey weight and changed AUC by {{XGB_dauc2020}} {{XGB_dauc_ci2020}}. At 10% contact capacity, XGBoost identified {{budget_10_gain_per_100}} more current cases per 100 contacts than an age-grade distortion rule, whereas its advantage for next-year non-enrollment was uncertain. Programs should check calibration by area before converting predicted probabilities into expected caseloads.

:::keywords
School non-enrollment · Temporal validation · Survey clusters · Calibration · Educational data mining · Peru

## 1 Introduction

Re-engagement programs need to find adolescents who are already out of school. Household surveys can reach this group, while Peru's Alerta Escuela uses administrative histories to score enrolled students [@alerta2024]. Jacha Rojas et al. compared dropout classifiers in ENAHO using an 80/20 partition and cross-validation [@jacha2024]. We test whether school non-enrollment scores remain calibrated in later years and in survey clusters held out from training. We assess calibration by area, test whether recalibration transfers to held-out clusters, and compare how many current cases each score identifies at the same outreach capacity. Our main finding is that near-zero overall calibration concealed opposite errors: risk was underpredicted in rural areas and overpredicted in urban areas. We evaluate current non-enrollment and next-year exits separately [@repository2026].

## 2 Related Work

Administrative early-warning systems have been studied in Chile, Guatemala and Honduras [@rodriguez2023,adelman2018]. Student records can improve ranking, yet accuracy alone does not establish a program's effect on schooling [@bowers2013,lakkaraju2015,sansone2019,perdomo2025]. Survey-based models in Mexico and Bangladesh use socioeconomic information [@jimenez2024,khatun2025]. Peruvian studies document associations with schooling delay and residence and connectivity gaps during closures [@cavero2011,alcazar2009,anaya2021].

Shared clusters can make random splits optimistic. Temporal transfer also depends on case mix and outcome rates [@roberts2017,debray2015,moreno2012]. External evaluation should assess calibration and ranking [@vancalster2019,riley2024,davis2017]. Opposite group errors can offset each other in the overall estimate [@baker2022,deho2024,kleinberg2017], with consequences for planning rural and urban caseloads.

## 3 Data

ENAHO is a stratified multistage survey [@inei]. We joined five modules per year after verifying 45 public Stata files against SHA-256 checksums. We used April–December records of household members aged 12–17 who had not completed secondary education, were not absent for 30 days or more and answered current enrollment (P306). The 26 predictors cover demographics, schooling, household resources and geography. Rural areas use ESTRATO 6–8. We harmonized language codes in 2020 and excluded household internet because its definition changed in 2023.

Prior-year enrollment (P303) separates incident and persistent cases in 2021–2025. P303 was unavailable in 2020 telephone interviews. We linked enrolled adolescents aged 12–16 at baseline to the next year by panel code, consistent sex and plausible age progression. The endpoint is non-enrollment without secondary completion at follow-up.

**Ethics.** This secondary analysis used public INEI files released without direct identifiers. It involved no participant contact or intervention. The repository shares only aggregates. No formal ethics exemption is claimed.

## 4 Methods

We fitted L2 logistic regression (LR), random forest and XGBoost (XGB) [@breiman2001,chen2016,christodoulou2019]. Training-only cluster-grouped cross-validation selected settings by weighted average precision (AP). Final unweighted fits from 2017–2019 stayed fixed. Each later year was evaluated in full and after excluding training CONGLOME codes. We report the expansion weight retained to describe coverage.

Point estimates use FACTORA07 [@lumley2004,macnell2023]. We report ROC-AUC, AP and calibration-in-the-large (CITL), the intercept of a logistic model with predicted log-odds as the offset. Positive CITL indicates underprediction. Brier scores and calibration slopes are available in the repository [@saito2015,vancalster2016,repository2026]. We use {{replicates}} shared Rao–Wu cluster bootstrap draws within released strata for paired 95% intervals [@raowu1988,raowuyue1992]. Pooled draws keep repeated cluster codes together and hold the base models fixed.

We recalibrated with area-specific intercepts [@steyerberg2004]. Clusters were assigned to five folds independently of outcomes. For each test year from 2022 to 2025, rural and urban intercepts were estimated in unseen clusters of the two preceding years, excluding the clusters of the test fold, and applied to that fold. Each draw refitted the intercepts. We report the paired reduction in the absolute rural–urban CITL gap. A fixed split (fit 2022–2023, test 2024–2025) is reported in the repository.

We ranked scores at 5%, 10% and 20% weighted contact capacity for current cases and at 10% for the next-year outcome. We used fractional ties and recomputed cutoffs in every draw. Recall is the share of cases reached. Precision is the share of contacts who are cases.

## 5 Results

### 5.1 Temporal transfer

The 2020 restriction kept {{unseen_n2020}} of {{all_n2020}} records and {{cov2020}} of the weight. XGB ROC-AUC was {{XGB_all_auc2020}} overall and {{XGB_unseen_auc2020}} in unseen clusters (paired difference {{XGB_dauc2020}} {{XGB_dauc_ci2020}}). The full and restricted samples coincided in 2025. Risk was underpredicted in unseen clusters in 2020–2021, and overall CITL was near zero in 2022–2025 (Table 1).

:::table temporal

### 5.2 Calibration by area

Overall calibration hid opposite errors by area. Across unseen clusters in 2022–2025, rural CITL was {{XGB_rural_2022_2025_citl}} {{XGB_rural_2022_2025_citl_ci}} and urban CITL was {{XGB_urban_2022_2025_citl}} {{XGB_urban_2022_2025_citl_ci}} in XGB. LR and RF showed the same direction of error. Mean predicted versus observed non-enrollment was {{XGB_rural_2022_2025_meanpred_pct}} versus {{XGB_rural_2022_2025_prev_pct}} in rural areas and {{XGB_urban_2022_2025_meanpred_pct}} versus {{XGB_urban_2022_2025_prev_pct}} in urban areas (Fig. 1).

:::figure area

The rolling evaluation included {{rolling_n}} person-years and {{rolling_cases}} cases. The pooled gap fell from {{rolling_frozen_gap_value}} to {{rolling_updated_gap_value}}, a paired reduction in magnitude of {{rolling_absolute_gap_reduction_value}} {{rolling_absolute_gap_reduction_ci}} (Table 2). Updated CITL was {{rolling_rural_updated_citl}} in rural areas and {{rolling_urban_updated_citl}} in urban areas. In 2022 the point estimate of the gap increased, with an interval compatible with either an increase or a reduction.

:::table rolling

### 5.3 Outcomes and contact capacity

XGB ROC-AUC was {{pers_XGB_auc}} for persistent non-enrollment and {{inc_XGB_auc}} for incident cases in unseen clusters. For next-year non-enrollment it was {{next_XGB_auc}} {{next_XGB_auc_ci}} ({{next_XGB_n}} person-years, {{next_XGB_ev}} cases).

At all three capacities, XGB reached more current cases than the age-grade rule (Table 3). At 10% capacity its recall was {{cap_cur_XGB_recall}} versus {{cap_cur_AGD_recall}} ({{budget_10_recall_gain}} pp {{budget_10_recall_gain_ci}}), about {{budget_10_gain_per_100}} additional cases per 100 contacts, with precision of {{budget_10_precision_xgb}}. The recall gain over LR was {{budget_10_lr_gain}} pp. For the next-year endpoint at 10%, recall was {{cap_next_XGB_recall}} versus {{cap_next_AGD_recall}} for the age-grade rule (difference {{capgap_next_XGB_minus_AGD_recall}} {{capgap_next_XGB_minus_AGD_recall_ci}}).

:::table budget

## 6 Discussion

Overall calibration concealed a recurring rural–urban gap: rural risk was underpredicted and urban risk overpredicted, so caseloads derived from predicted probabilities would undercount rural cases. Holding clusters out shows the need to check coverage as well as performance. School closures and a shift to telephone interviews coincided in 2020 [@gallego2025,inei], limiting the interpretation of that year's AUC difference; the 2022 update was fitted on 2020–2021. Area-specific updates reduced the gap over the pooled years (paired reduction {{rolling_absolute_gap_reduction_value}} {{rolling_absolute_gap_reduction_ci}}), and their performance varied by year: in 2022 the point estimate of the gap increased. The rural intercept moved closer to zero, and the urban point estimate moved farther from zero.

The outreach comparisons describe whom a score would prioritize. The evidence for current-case screening was stronger than for next-year prediction. Follow-up is limited to linked panel members, and people can recur. The recalibration tests evaluate updates within ENAHO. Bootstrap intervals approximate the public survey design and condition on the fitted base models.

## 7 Conclusion

Near-zero national calibration hid opposite rural and urban errors in survey clusters unseen during training. Rolling area-specific updates narrowed the pooled gap, with uneven results across years. Outreach programs should check calibration by area before translating predicted probabilities into expected caseloads. In the screening analysis, XGBoost identified more current cases than the age-grade distortion rule at the same contact capacity. The comparison for next-year non-enrollment remained inconclusive.

**Data and code.** INEI provides public microdata [@inei]. The repository provides the analysis pipeline and a separate build from archived aggregates [@repository2026].

**Disclosures.** The authors declare no competing interests.
