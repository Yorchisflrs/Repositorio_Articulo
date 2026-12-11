# Cluster-Disjoint Temporal Validation Reveals a Rural–Urban Calibration Gap in School Non-Enrollment Prediction in Peru

:::abstract
A school non-enrollment score can look calibrated nationally while misjudging where the cases are. We evaluated logistic regression, random forest and XGBoost models fitted to Peru's National Household Survey (ENAHO) in 2017–2019 and tested in 2020–2025 in survey clusters absent from training (84,502 person-years at ages 12–17; 3,607 non-enrollment cases). Over 2022–2025, overall calibration was close to zero, yet XGBoost predicted 4.2% non-enrollment in rural areas, where 5.1% was observed, and 2.8% in urban areas, where 2.5% was observed (rural–urban calibration-intercept gap +0.487 [0.275, 0.673]). Area-specific intercepts fitted in the two preceding years, with test clusters held out, reduced the pooled gap to +0.211 [0.042, 0.384]; in 2022, however, the point estimate of the gap increased. Discrimination transferred: restricting 2020 to unseen clusters retained 48.3% of the survey weight and changed AUC by −0.019 [−0.056, 0.018]. At 10% contact capacity, XGBoost identified 1.8 more current cases per 100 contacts than an age-grade distortion rule, whereas its advantage for next-year non-enrollment was uncertain. Programs should check calibration by area before converting predicted probabilities into expected caseloads.

:::keywords
School non-enrollment · Temporal validation · Survey clusters · Calibration · Educational data mining · Peru

## 1 Introduction

Re-engagement programs need to find adolescents who are already out of school. Household surveys can reach this group, while Peru's Alerta Escuela uses administrative histories to score enrolled students [1]. Jacha Rojas et al. compared dropout classifiers in ENAHO using an 80/20 partition and cross-validation [2]. We test whether school non-enrollment scores remain calibrated in later years and in survey clusters held out from training. We assess calibration by area, test whether recalibration transfers to held-out clusters, and compare how many current cases each score identifies at the same outreach capacity. Our main finding is that near-zero overall calibration concealed opposite errors: risk was underpredicted in rural areas and overpredicted in urban areas. We evaluate current non-enrollment and next-year exits separately [3].

## 2 Related Work

Administrative early-warning systems have been studied in Chile, Guatemala and Honduras [4, 5]. Student records can improve ranking, yet accuracy alone does not establish a program's effect on schooling [6, 7, 8, 9]. Survey-based models in Mexico and Bangladesh use socioeconomic information [10, 11]. Peruvian studies document associations with schooling delay and residence and connectivity gaps during closures [12, 13, 14].

Shared clusters can make random splits optimistic. Temporal transfer also depends on case mix and outcome rates [15, 16, 17]. External evaluation should assess calibration and ranking [18, 19, 20]. Opposite group errors can offset each other in the overall estimate [21, 22, 23], with consequences for planning rural and urban caseloads.

## 3 Data

ENAHO is a stratified multistage survey [24]. We joined five modules per year after verifying 45 public Stata files against SHA-256 checksums. We used April–December records of household members aged 12–17 who had not completed secondary education, were not absent for 30 days or more and answered current enrollment (P306). The 26 predictors cover demographics, schooling, household resources and geography. Rural areas use ESTRATO 6–8. We harmonized language codes in 2020 and excluded household internet because its definition changed in 2023.

Prior-year enrollment (P303) separates incident and persistent cases in 2021–2025. P303 was unavailable in 2020 telephone interviews. We linked enrolled adolescents aged 12–16 at baseline to the next year by panel code, consistent sex and plausible age progression. The endpoint is non-enrollment without secondary completion at follow-up.

**Ethics.** This secondary analysis used public INEI files released without direct identifiers. It involved no participant contact or intervention. The repository shares only aggregates. No formal ethics exemption is claimed.

## 4 Methods

We fitted L2 logistic regression (LR), random forest and XGBoost (XGB) [25, 26, 27]. Training-only cluster-grouped cross-validation selected settings by weighted average precision (AP). Final unweighted fits from 2017–2019 stayed fixed. Each later year was evaluated in full and after excluding training CONGLOME codes. We report the expansion weight retained to describe coverage.

Point estimates use FACTORA07 [28, 29]. We report ROC-AUC, AP and calibration-in-the-large (CITL), the intercept of a logistic model with predicted log-odds as the offset. Positive CITL indicates underprediction. Brier scores and calibration slopes are available in the repository [3, 30, 31]. We use 1,000 shared Rao–Wu cluster bootstrap draws within released strata for paired 95% intervals [32, 33]. Pooled draws keep repeated cluster codes together and hold the base models fixed.

We recalibrated with area-specific intercepts [34]. Clusters were assigned to five folds independently of outcomes. For each test year from 2022 to 2025, rural and urban intercepts were estimated in unseen clusters of the two preceding years, excluding the clusters of the test fold, and applied to that fold. Each draw refitted the intercepts. We report the paired reduction in the absolute rural–urban CITL gap. A fixed split (fit 2022–2023, test 2024–2025) is reported in the repository.

We ranked scores at 5%, 10% and 20% weighted contact capacity for current cases and at 10% for the next-year outcome. We used fractional ties and recomputed cutoffs in every draw. Recall is the share of cases reached. Precision is the share of contacts who are cases.

## 5 Results

### 5.1 Temporal transfer

The 2020 restriction kept 4,582 of 10,022 records and 48.3% of the weight. XGB ROC-AUC was 0.838 overall and 0.819 in unseen clusters (paired difference −0.019 [−0.056, 0.018]). The full and restricted samples coincided in 2025. Risk was underpredicted in unseen clusters in 2020–2021, and overall CITL was near zero in 2022–2025 (Table 1).

:::table temporal

### 5.2 Calibration by area

Overall calibration hid opposite errors by area. Across unseen clusters in 2022–2025, rural CITL was 0.318 [0.170, 0.442] and urban CITL was −0.169 [−0.311, −0.027] in XGB. LR and RF showed the same direction of error. Mean predicted versus observed non-enrollment was 4.2% versus 5.1% in rural areas and 2.8% versus 2.5% in urban areas (Fig. 1).

:::figure area

The rolling evaluation included 33,241 person-years and 1,205 cases. The pooled gap fell from 0.487 to 0.211, a paired reduction in magnitude of 0.276 [0.094, 0.464] (Table 2). Updated CITL was −0.034 in rural areas and −0.245 in urban areas. In 2022 the point estimate of the gap increased, with an interval compatible with either an increase or a reduction.

:::table rolling

### 5.3 Outcomes and contact capacity

XGB ROC-AUC was 0.962 for persistent non-enrollment and 0.782 for incident cases in unseen clusters. For next-year non-enrollment it was 0.801 [0.738, 0.853] (7,019 person-years, 107 cases).

At all three capacities, XGB reached more current cases than the age-grade rule (Table 3). At 10% capacity its recall was 77.9% versus 72.0% (+5.9 pp [3.7, 7.5]), about 1.8 additional cases per 100 contacts, with precision of 24.3%. The recall gain over LR was +3.2 pp. For the next-year endpoint at 10%, recall was 43.8% versus 45.4% for the age-grade rule (difference −1.7 pp [−12.2, 9.8]).

:::table budget

## 6 Discussion

Overall calibration concealed a recurring rural–urban gap: rural risk was underpredicted and urban risk overpredicted, so caseloads derived from predicted probabilities would undercount rural cases. Holding clusters out shows the need to check coverage as well as performance. School closures and a shift to telephone interviews coincided in 2020 [24, 35], limiting the interpretation of that year's AUC difference; the 2022 update was fitted on 2020–2021. Area-specific updates reduced the gap over the pooled years (paired reduction 0.276 [0.094, 0.464]), and their performance varied by year: in 2022 the point estimate of the gap increased. The rural intercept moved closer to zero, and the urban point estimate moved farther from zero.

The outreach comparisons describe whom a score would prioritize. The evidence for current-case screening was stronger than for next-year prediction. Follow-up is limited to linked panel members, and people can recur. The recalibration tests evaluate updates within ENAHO. Bootstrap intervals approximate the public survey design and condition on the fitted base models.

## 7 Conclusion

Near-zero national calibration hid opposite rural and urban errors in survey clusters unseen during training. Rolling area-specific updates narrowed the pooled gap, with uneven results across years. Outreach programs should check calibration by area before translating predicted probabilities into expected caseloads. In the screening analysis, XGBoost identified more current cases than the age-grade distortion rule at the same contact capacity. The comparison for next-year non-enrollment remained inconclusive.

**Data and code.** INEI provides public microdata [24]. The repository provides the analysis pipeline and a separate build from archived aggregates [3].

**Disclosures.** The authors declare no competing interests.


## References

1. Ministerio de Educación del Perú: Alerta Escuela: Metodología para el cálculo del riesgo de deserción interanual en el Perú con Machine Learning. Oficina de Seguimiento y Evaluación Estratégica, MINEDU, Lima (2024). http://repositorio.minedu.gob.pe/handle/20.500.12799/10990

2. Jacha Rojas, J.P., Yataco Cañari, W., Ospina Galindez, J.A.: Machine learning model for predicting school dropout through household surveys. Rev. Identidad 10(2), 24–33 (2024). https://doi.org/10.46276/rifce.v10i2.2308

3. Flores Turpo, J.L. et al.: Code and aggregate results: Cluster-disjoint temporal validation of school non-enrollment models in Peru. GitHub (2026). https://github.com/Yorchisflrs/Repositorio_Articulo

4. Rodríguez, P., Villanueva, A., Dombrovskaia, L., Valenzuela, J.P.: A methodology to design, develop, and evaluate machine learning models for predicting dropout in school systems: The case of Chile. Educ. Inf. Technol. 28(8), 10103–10149 (2023). https://doi.org/10.1007/s10639-022-11515-5

5. Adelman, M., Haimovich, F., Ham, A., Vazquez, E.: Predicting school dropout with administrative data: New evidence from Guatemala and Honduras. Educ. Econ. 26(4), 356–372 (2018). https://doi.org/10.1080/09645292.2018.1433127

6. Bowers, A.J., Sprott, R., Taff, S.A.: Do we know who will drop out? A review of the predictors of dropping out of high school: Precision, sensitivity, and specificity. High Sch. J. 96(2), 77–100 (2013). https://doi.org/10.1353/hsj.2013.0000

7. Lakkaraju, H., Aguiar, E., Shan, C., Miller, D., Bhanpuri, N., Ghani, R., Addison, K.L.: A machine learning framework to identify students at risk of adverse academic outcomes. In: Proc. 21st ACM SIGKDD int. Conf. Knowl. Discov. Data min., pp. 1909–1918 (2015). https://doi.org/10.1145/2783258.2788620

8. Sansone, D.: Beyond early warning indicators: High school dropout and machine learning. Oxford Bull. Econ. Stat. 81(2), 456–485 (2019). https://doi.org/10.1111/obes.12277

9. Perdomo, J.C., Britton, T., Hardt, M., Abebe, R.: Difficult lessons on social prediction from Wisconsin public schools. In: Proc. 2025 ACM Conf. Fairness, Accountability, and Transparency (FAccT). ACM (2025). https://doi.org/10.1145/3715275.3732175

10. Jiménez-Gutiérrez, A.L., Mota-Hernández, C.I., Mezura-Montes, E., Alvarado-Corona, R.: Application of the performance of machine learning techniques as support in the prediction of school dropout. Sci. Rep. 14, 3957 (2024). https://doi.org/10.1038/s41598-024-53576-1

11. Khatun, M.R., Mim, M.A., Tasin, M.M., Hossain, M.M.: A hybrid framework of statistical, machine learning, and explainable AI methods for school dropout prediction. PLoS ONE 20(9), e0331917 (2025). https://doi.org/10.1371/journal.pone.0331917

12. Cavero, D., Montalva, V., Rodríguez, J.: Determinantes socioeconómicos de las transiciones entre niveles educativos: Un enfoque sobre género y ruralidad en el Perú. Documento de Trabajo, No. 309, Dept. Economía, Pontificia Univ. Católica del Perú, Lima, Peru (2011).

13. Alcázar, L.: Asistencia y deserción en escuelas secundarias rurales del Perú. REICE 7(4), 136–163 (2009).

14. Anaya Figueroa, T., Montalvo Castro, J., Calderón, A.I., Arispe Alburqueque, C.: Escuelas rurales en el Perú: Factores que acentúan las brechas digitales en tiempos de pandemia (COVID-19) y recomendaciones para reducirlas. Educación 30(58), 11–33 (2021). https://doi.org/10.18800/educacion.202101.001

15. Roberts, D.R., Bahn, V., Ciuti, S. et al.: Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40(8), 913–929 (2017). https://doi.org/10.1111/ecog.02881

16. Debray, T.P.A., Vergouwe, Y., Koffijberg, H., Nieboer, D., Steyerberg, E.W., Moons, K.G.M.: A new framework to enhance the interpretation of external validation studies of clinical prediction models. J. Clin. Epidemiol. 68(3), 279–289 (2015). https://doi.org/10.1016/j.jclinepi.2014.06.018

17. Moreno-Torres, J.G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N.V., Herrera, F.: A unifying view on dataset shift in classification. Pattern Recognit. 45(1), 521–530 (2012). https://doi.org/10.1016/j.patcog.2011.06.019

18. Van Calster, B., McLernon, D.J., Smeden, M., Wynants, L., Steyerberg, E.W.: Calibration: The Achilles heel of predictive analytics. BMC Med. 17(1), 230 (2019). https://doi.org/10.1186/s12916-019-1466-7

19. Riley, R.D., Archer, L., Snell, K.I.E. et al.: Evaluation of clinical prediction models (part 2): How to undertake an external validation study. BMJ 384, e074820 (2024). https://doi.org/10.1136/bmj-2023-074820

20. Davis, S.E., Lasko, T.A., Chen, G., Siew, E.D., Matheny, M.E.: Calibration drift in regression and machine learning models for acute kidney injury. J. Amer. Med. Inform. Assoc. 24(6), 1052–1061 (2017). https://doi.org/10.1093/jamia/ocx030

21. Baker, R.S., Hawn, A.: Algorithmic bias in education. Int. J. Artif. Intell. Educ. 32(4), 1052–1092 (2022). https://doi.org/10.1007/s40593-021-00285-9

22. Deho, O.B., Liu, L., Li, J., Liu, J., Zhan, C., Joksimovic, S.: When the past != The future: Assessing the impact of dataset drift on the fairness of learning analytics models. IEEE Trans. Learn. Technol. 17, 1007–1020 (2024). https://doi.org/10.1109/TLT.2024.3351352

23. Kleinberg, J., Mullainathan, S., Raghavan, M.: Inherent trade-offs in the fair determination of risk scores. In: Proc. 8th innov. Theor. Comput. Sci. Conf. (ITCS), pp. 43:1–43:23 (2017). https://doi.org/10.4230/LIPIcs.ITCS.2017.43

24. Instituto Nacional de Estadística e Informática: Encuesta Nacional de Hogares (ENAHO): Microdatos 2017–2025. INEI, Lima (2026). https://proyectos.inei.gob.pe/microdatos/

25. Breiman, L.: Random forests. Mach. Learn. 45(1), 5–32 (2001). https://doi.org/10.1023/A:1010933404324

26. Chen, T., Guestrin, C.: XGBoost: A scalable tree boosting system. In: Proc. 22nd ACM SIGKDD int. Conf. Knowl. Discov. Data min., pp. 785–794 (2016). https://doi.org/10.1145/2939672.2939785

27. Christodoulou, E., Ma, J., Collins, G.S., Steyerberg, E.W., Verbakel, J.Y., Van Calster, B.: A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models. J. Clin. Epidemiol. 110, 12–22 (2019). https://doi.org/10.1016/j.jclinepi.2019.02.004

28. Lumley, T.: Analysis of complex survey samples. J. Stat. Softw. 9(8), 1–19 (2004). https://doi.org/10.18637/jss.v009.i08

29. MacNell, N. et al.: Implementing machine learning methods with complex survey data: Lessons learned on the impacts of accounting sampling weights in gradient boosting. PLoS ONE 18(1), e0280387 (2023). https://doi.org/10.1371/journal.pone.0280387

30. Saito, T., Rehmsmeier, M.: The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE 10(3), e0118432 (2015). https://doi.org/10.1371/journal.pone.0118432

31. Van Calster, B., Nieboer, D., Vergouwe, Y., De Cock, B., Pencina, M.J., Steyerberg, E.W.: A calibration hierarchy for risk models was defined: From utopia to empirical data. J. Clin. Epidemiol. 74, 167–176 (2016). https://doi.org/10.1016/j.jclinepi.2015.12.005

32. Rao, J.N.K., Wu, C.F.J.: Resampling inference with complex survey data. J. Amer. Statist. Assoc. 83(401), 231–241 (1988). https://doi.org/10.1080/01621459.1988.10478591

33. Rao, J.N.K., Wu, C.F.J., Yue, K.: Some recent work on resampling methods for complex surveys. Surv. Methodol. 18(2), 209–217 (1992).

34. Steyerberg, E.W., Borsboom, G.J.J.M., Houwelingen, H.C., Eijkemans, M.J.C., Habbema, J.D.F.: Validation and updating of predictive logistic regression models: A study on sample size and shrinkage. Statist. Med. 23(16), 2567–2586 (2004). https://doi.org/10.1002/sim.1844

35. Gallego, F.A., Molina, O., Neilson, C.A.: Lights, camera, school: Information provision through television during COVID-19 times. J. Dev. Econ. 176, 103504 (2025). https://doi.org/10.1016/j.jdeveco.2025.103504
