# Can you see a runner's crash coming?

At 20 km of a marathon, can you tell who will fall apart in the second half? I used 76,785 Boston Marathon finishes (2015 to
2017) to find out, and to see whether machine learning beats one simple rule.

A *crash* is running at 20% below your own best speed so far, the definition from my [SQL project](https://github.com/StacyJelagat/sql-portfolio).

## What I found

**1. Yes, and one number does most of the work.** How much slower was your fourth 5 km than your first?

![Crash rate by early slowdown](rule.png)

<!-- rule -->
| fourth 5 km against the first | runners | later crashed |
| --- | --- | --- |
| no slower | 19,000 | 20% |
| 0 to 3% | 20,920 | 24% |
| 3 to 6% | 15,198 | 36% |
| 6 to 9% | 9,477 | 54% |
| 9 to 12% | 5,616 | 69% |
| over 12% | 6,574 | 87% |
<!-- end -->

**2. The clever model barely beats the simple rule.** Given one runner who crashed and one who did not, the rule picks the
right one 72% of the time. Boosted trees with six numbers manage 78%. A coach at the roadside should use the rule.

Average over three races, each one hidden from the model until the test:

<!-- models -->
| model | ranks a crasher above a non-crasher | crashed among its riskiest 10% | Brier score (lower is better) |
| --- | --- | --- | --- |
| everyone gets the average | 50% |  | 0.246 |
| one number: fourth 5 km against the first | 72% | 82% | 0.194 |
| logistic regression, 6 numbers | 77% | 82% | 0.180 |
| boosted trees, 6 numbers | 78% | 83% | 0.178 |
<!-- end -->

**3. It knows who, not how many.** The model puts runners in the right order every year, but it expected far too many crashes
in 2015 and too few in 2017. It sees the runner and not the day: a cool, wet race and a warm one look the same to it.

![Expected against actual](expected.png)

<!-- years -->
| race it never saw | crashes it expected | crashes that happened |
| --- | --- | --- |
| 2015 | 34% | 25% |
| 2016 | 41% | 43% |
| 2017 | 40% | 46% |
<!-- end -->

## How I kept it honest

| The usual way to cheat | What I did |
|---|---|
| Letting the answer leak in | Only what is known at 20 km goes in. A test scrambles every later time and checks that no input moves |
| Testing on the same day it learned from | Each race is predicted from the other two |
| Counting the easy ones | Anyone who had already crashed by 20 km is left out |
| Recognising the same people | 75% of 2017's runners were new to the model, and it does as well on them (78%) as on the rest |

## Run it

```bash
pip install -r requirements.txt
python run.py            # downloads the data from Kaggle (no account needed), trains, draws everything here
python -m pytest
```

[`data.py`](data.py) prepares the runners, [`model.py`](model.py) holds the four models.

## What this cannot say

- One course, three years. Boston starts downhill and has hills from about 26 km, so the numbers will differ elsewhere.
- Only finishers are in the data. Runners who dropped out, perhaps the worst crashes, are missing.
- Slowing early *goes with* crashing. It does not show that slowing down causes it.
- Names are used only to spot repeat runners, and are never stored.

Data: [Boston Marathon finishers, Kaggle](https://www.kaggle.com/datasets/rojour/boston-results).
