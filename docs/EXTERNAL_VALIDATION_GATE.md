# Framingham external validation gate

## Current decision

**No external validation has been completed. No replacement model may be exported or promoted.** The Framingham public dataset's `TenYearCHD` target is a 10-year coronary heart disease event label. An external cohort is valid only if its event definition, baseline eligibility, follow-up horizon, predictor timing, and censoring can be harmonized with that target.

## Candidate cohort: Multi-Ethnic Study of Atherosclerosis (MESA)

MESA is the preferred first candidate to investigate because it is an independent, multi-ethnic prospective cohort with baseline cardiovascular risk-factor measurements and adjudicated follow-up for myocardial infarction and other CHD events. BioLINCC lists exams 1–6 and event data updated through calendar year 2020. The cohort recruited 6,814 adults aged 45–84 across six US communities.

Sources:
- BioLINCC MESA study page: https://biolincc.nhlbi.nih.gov/studies/mesa/
- MESA overview and event follow-up: https://mesa-nhlbi.org/about/overview
- BioLINCC data-request requirements: https://biolincc.nhlbi.nih.gov/faq/
- Example of MESA use for external validation of cardiovascular prediction: https://pmc.ncbi.nlm.nih.gov/articles/PMC11702005/

### Access and eligibility caveats

MESA participant-level data are not a public direct-download dataset. BioLINCC requires an approved data request; the request process requires an appropriately qualified Principal Investigator, a research plan, institutional IRB/Ethics Committee documentation (or an applicable exemption determination), and a Research Materials Distribution Agreement. MESA consent has tiered commercial-use restrictions. The intended use must be declared accurately and approved before data access or use. This repository must not attempt to bypass those controls.

## Secondary candidate: ARIC

ARIC is also a strong scientific candidate: it is a prospective cohort with CHD incidence and long-term follow-up. BioLINCC lists exam cycles and follow-up for heart disease and stroke. However, the ARIC data-access record states that ARIC data cannot be shared with for-profit entities. It should only be pursued if the project and the data-use arrangement meet ARIC's stated restrictions.

Sources:
- BioLINCC ARIC study page: https://biolincc.nhlbi.nih.gov/studies/aric/
- ARIC data-access restriction: https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs003738.v1.p1

## Required harmonization before calling MESA or ARIC external validation

1. **Target definition:** retrieve the Framingham dataset's authoritative codebook and the external cohort's event-adjudication definitions. Map only compatible coronary outcomes. Do not substitute broad MACE, stroke, heart failure, revascularization-only, or self-reported heart attack labels without a prespecified rationale.
2. **Time origin:** use one eligible baseline examination per participant. Exclude participants with prevalent CHD at baseline using the cohort's adjudicated history.
3. **Ten-year outcome:** identify first qualifying CHD event within 10 years after baseline. Account for censoring and competing non-CHD death. Participants without complete 10-year follow-up must not automatically be labelled event-free; use an appropriate survival/time-to-event method or a prespecified complete-follow-up design.
4. **Predictor mapping:** use only predictors available at baseline and compatible with the Framingham model. Record units, coding, medication definitions, missingness, and measurement timing. Never use post-baseline measurements.
5. **Frozen model:** apply the frozen Framingham preprocessing, coefficients, and probability mapping without refitting. Report any predictor unavailable in the external cohort; do not silently impute structural absence.
6. **Evaluation:** report time-dependent discrimination, calibration-in-the-large, calibration slope/plot, Brier score appropriate for censoring, observed/expected risk, and subgroup performance with confidence intervals. Compare event ascertainment and follow-up completeness.
7. **Recalibration:** report original frozen-model performance first. Any recalibration must be a separately labelled secondary analysis and must not be called validation of the unchanged model.
8. **Governance:** retain the data under the cohort's approved access and security terms. Do not upload row-level participant data or identifiable/sensitive information to public GitHub or R2.

## Current blockers

- MESA data request and institutional approvals have not been completed.
- The Framingham `TenYearCHD` codebook/event definition must be checked against MESA adjudicated CHD events before final cohort approval.
- No compatible external participant-level dataset is currently present in this repository.

Until those blockers are resolved and external validation passes a prespecified audit, the workflow is report-only: it may publish research metrics, but it must not create or publish a new worker/model candidate. The existing live R2 model key remains unchanged.
