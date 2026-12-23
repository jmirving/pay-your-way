# Water accounting

The README totals are generated from [impact/ledger.json](../impact/ledger.json). Amounts are US liquid gallons. The ledger starts with the accounting change; older commits are not covered. The two totals are **not** netted: water uses can occur in different places, at different times, and with different accounting boundaries.

## Each AI-assisted commit

1. Add one entry under `ai_commits` with a unique `id`, a `basis` (method/version, coverage, assumptions, or why unknown), and `gallons_consumed`. Use decimal strings for the `low` and `high` bounds, or use `null` if the commit's AI use cannot be credibly estimated. Null is not zero; these entries stay visible and are excluded from the numeric subtotal.
2. Use provider water telemetry when attributable to the work, or use EcoLogits to model metered requests. Assign requests to a commit once, including model calls for retries or reviews if available. Record covered work and omissions; if some calls cannot be attributed or estimated, keep the commit total unknown and note any partial estimate in its basis. Do not infer token counts from the diff, apply a generic chat average to a coding agent, or treat a modeled range as a confidence interval.
3. Run `python scripts/water_ledger.py --update`. Stage the ledger and README with the commit. Add a commit-message trailer `AI-Water-Ledger: <id>`. For squash merges, retain the relevant entries without recounting the underlying calls. CI checks ledger/README consistency; it cannot infer undisclosed AI assistance.

## Optional estimator, runs locally

`python -m pip install ecologits==0.12.0` (in your development virtual environment).

For one illustrative request, not a claim about this project:

`python scripts/estimate_ai_water.py openai/gpt-4o --input-tokens 100 --output-tokens 100`

Supply the actual supported model and provider, reported output tokens (including reasoning when reported separately), and the actual inference zone if known. The script sends no prompts, tokens, or project data to an external service; it converts EcoLogits' usage-phase water range from litres. Archive the estimator output or equivalent provenance alongside your calculation; sum bounds across covered requests before recording the commit total. The app itself remains dependency-free.

[EcoLogits models](https://ecologits.ai/latest/methodology/llm_inference/#modeling-request-water-consumption-footprint-for-usage-phase) cooling water and water used to generate inference electricity; it does not cover embodied water. [Its text estimator](https://ecologits.ai/latest/reference/ecologits/estimations/) currently does not model input-token or cache effects. Provider defaults are assumptions, not observed routing. Hosted coding sessions without complete usage details remain unknown.

## Gallons saved

Add a `verified_interventions` entry only for completed field action the tool helped prompt. Record a unique ID, `gallons_saved` over the actual observation window, `baseline_period`, `measurement_period`, `field_action`, `comparison` (including confounders and uncertainty), `evidence`, and `tool_contribution`. Keep protected source data with the operator; the public repo should contain only permitted, de-identified evidence summaries.

Do not add modeled opportunities, annual projections, water-balance gaps, or historic repairs merely replayed by the tool to the saved total. A non-result is still useful to record separately.
