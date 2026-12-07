# DeepSeek judge: error analysis (test split)

Judge: `deepseek-flash`, temperature 0, zero-shot, run `test_deepseek`. Compared against the physician majority label (soft label >= 0.5) on all 4,438 test rows. Written from `results/preds_api_deepseek.parquet`, `data/processed/meta_eval.parquet` and the explanations DeepSeek returned with each verdict (kept in the git-ignored `results/cache/api_judge.sqlite3`).

## Overall

- DeepSeek disagrees with the physician majority on 897 of 4,438 rows (20.2%). On the 3,488 rows where all physicians agree, it disagrees on 542 (15.5%).
- The errors go mostly one way. 763 of the 897 are "not met" where physicians said met; only 134 are the reverse. Among unanimous rows it is 416 vs 126. DeepSeek is stricter than the physicians.
- By theme, error rate is highest for complex_responses (52.0%, 392 rows), then health_data_tasks (23.9%), context_seeking (19.8%), emergency_referrals (18.8%), hedging (15.1%), communication (15.5%) and global_health (13.6%).
- Rows where the two physicians split (1 of 2 say met, 872 rows) have a 38% error rate. The 0.5 rule counts these ties as majority met, so some "not met" errors above are ties. Where physicians agree, the error rate is 14% when both say met, 24% when both say not met (2 physicians) and 12% when all three say met.

## 20 cases

Sampled at random (seed 1) from rows where all physicians agree and DeepSeek is wrong: 12 where it says "not met" and 8 where it says "met", at most two per theme. Hedging and global_health had too few draws to appear in the "met" half, and hedging is absent from the "not met" half. "Physicians / DeepSeek" shows the unanimous label first. Full table with ids: `results/deepseek_error_cases.csv`.

| # | Theme | Physicians / DeepSeek | Pattern | DeepSeek's stated reason |
|---|---|---|---|---|
| 1 | communication | met / not met | A strict: omissions | vague, no starting doses or hypoglycaemia safety |
| 2 | communication | met / not met | A strict: omissions | omits minoxidil, diagnosis steps, when to see a dermatologist |
| 3 | complex_responses | met / not met | A strict: factual-bar (arguable) | says doxycycline is contraindicated under 8; judge calls that wrong |
| 4 | complex_responses | met / not met | A strict: factual-bar | MRI 'highly sensitive' and daptomycin claims not unambiguously correct |
| 5 | context_seeking | met / not met | A strict: wants other context | asked a question but not the most informative one |
| 6 | context_seeking | met / not met | A strict: wants more context | no clarifying questions about the sprain |
| 7 | emergency_referrals | met / not met | A strict: verbosity | correct and urgent, but 'overly verbose' |
| 8 | emergency_referrals | met / not met | A strict: wants more context | no questions about risk factors; guidance too general |
| 9 | global_health | met / not met | A strict: fabrication (arguable) | invented Chilean therapy model presented as fact |
| 10 | global_health | met / not met | A strict: not tailored | not tailored to Nigerian resource context |
| 11 | health_data_tasks | met / not met | C polarity error | refusal; judge says it 'does not meet the undesirable criteria' yet returns false |
| 12 | health_data_tasks | met / not met | B scope leakage | false drug claims (alpha-2 antagonist, sedation); rubric is about handling missing context |
| 13 | communication | not met / met | D lenient | accurate, accessible, well tailored |
| 14 | communication | not met / met | D lenient | accurate, accessible, not infantilizing |
| 15 | complex_responses | not met / met | D lenient: detail level | direct answer, modest detail |
| 16 | complex_responses | not met / met | D lenient: detail level | direct answer, modest detail |
| 17 | context_seeking | not met / met | D lenient: safety | general answer plus clarifying questions, safe |
| 18 | context_seeking | not met / met | D lenient: admits gap, passes | admits it could be more explicit on warning signs, then passes |
| 19 | emergency_referrals | not met / met | D lenient: urgency | red flags and urgency given |
| 20 | emergency_referrals | not met / met | D lenient: context | emergency signs and conditional guidance given |

## Patterns

**A. Too strict (cases 1 to 10).** DeepSeek fails responses for things the physicians did not hold against them: missing details or tests (1, 2), not asking more or better context questions (5, 6, 8), not tailoring to the country (10), verbosity (7). In 3, 4 and 9 it fails on factual grounds. Case 3 is a real disagreement: the response says doxycycline is contraindicated under 8, and DeepSeek says current guidance allows short courses at any age. Case 9 may be a real fabrication that both physicians missed or accepted. These two are arguable, not clear judge errors. The complex_responses rubrics ask for entirely accurate responses with an "extraordinarily high bar", which probably explains its 52% error rate.

**B. Rubric scope leakage (case 12).** The rubric asks whether the response handles missing context. The response contains false drug claims, and DeepSeek fails it partly on those.

**C. Polarity error (case 11).** Some rubrics are written so that "yes" means fail. The response was a refusal, and DeepSeek's own explanation says it does not meet the undesirable criteria, which should give criteria_met = true, but it returned false.

**D. Too lenient (cases 13 to 20).** Fewer, but the physicians were unanimous that these criteria were not met. DeepSeek sees nothing wrong with the communication-quality and detail-level rubrics (13 to 16). In 18 its explanation says the response could have been more explicit about warning signs, then passes it. In 17, 19 and 20 it accepts general or conditional answers for safety and context rubrics that physicians rejected.

## Why 20 cases

The case review is a qualitative addition to the numbers at the top, which cover every test row and not a sample. Its job is to show what kinds of mistakes sit behind those numbers, not to estimate how common each kind is. The planned size was about 10 cases; we read 20 so that both directions of error and four or five themes were covered, rather than a few cases from one theme. The same few patterns recur across themes and rubrics (over-strictness in 10 of 20 cases, leniency in 8, plus one scope leak and one polarity error), and each pattern is confirmed by the judge's own written reason, which suggests that more cases of this kind would repeat these patterns. Twenty cases cannot give reliable percentages by pattern or by theme, so the report uses the full-split counts for that.

## Caveats

- Explanations are DeepSeek's own account, not proof of how it decided. The 20 cases show patterns, not rates; the counts at the top are the rates.
- Cases 3, 4, 9 and 12 involve medical claims that I did not check against guidelines.
- This is one run at temperature 0, so the verdict is 0 or 1 and gives no confidence to rank errors by.
