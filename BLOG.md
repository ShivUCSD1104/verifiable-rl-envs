# When should a language model get partial credit?

*Shiv Mehta · 27 December 2026*

On the third training group of an experiment I ran on my MacBook, Qwen produced four solutions to a SQL problem. I scored them against a set of transaction histories.

| Solution | Score |
|---|---:|
| A | 0.359 |
| B | 0.456 |
| C | 0.650 |
| D | 1.000 |

Only D passed every test. My trainer was about to encourage the model to produce **both C and D**.

The arithmetic was right. The average score was 0.616, and the trainer rewarded anything above average. What I couldn't decide was whether I wanted it to do that.

If the model had never produced a working solution, I'd have been delighted to see C. But with a working solution sitting right there in the same batch, what was I buying by giving C partial credit?

I trained two copies of Qwen3.6-27B to find out. The one that got more of the practice problems right did worse on new problems. The interesting part was *where* it lost ground.

## A small world with a lot of ways to be wrong

For BombayDataCo, I've been exploring whether we can build software engineering environments that teach models a specific skill. I started with something small enough that I could inspect a wrong answer and work out exactly what had happened.

Imagine a wallet with a daily spending limit of 69 cents. Credits increase the balance. A debit that would exceed the limit is declined in full. The balance carries over to the next day, while the spending counter resets.

Here's a sequence that broke an early version of my verifier.

| Event | Correct balance | Model balance | Daily usage reported by both |
|---|---:|---:|---:|
| Monday, credit 276 | 276 | 276 | 0 |
| Monday, debit 69 | 207 | 207 | 69 |
| Tuesday, debit 69 | 138 | **207** | 69 |

On Tuesday, the model had somehow spent the day's entire allowance without spending any money.

The task was to fill in two expressions inside a recursive SQLite query. One computed the balance after each event. The other computed the allowance used. The model had remembered to reset yesterday's usage in the second expression and forgotten to do it in the first.

I'd already written a test for the start of a new day. Why hadn't it caught this?

My test started the new day with a zero-value event. That gave the usage expression a chance to reset the counter. By the time the first real debit arrived, the balance expression was reading a perfectly good zero.

**The order of two events had hidden the bug.**

I added a test that exhausts the allowance and makes a debit the very first event of the following day. It became the 25th history in the training verifier.

## Before tuning the model, I had to debug the teacher

In an earlier run, 89 of 168 generated answers had earned a perfect reward. I replayed those answers against 256 additional histories per policy. Eleven of the 89 failed.

The part I hadn't appreciated was how far a single scoring error could travel. I was sampling four answers to the same prompt and standardising their rewards within the group. For each answer, the weight assigned to its update was

$$
A_i = \frac{r_i-\bar r}{\sigma_r}.
$$

A positive weight encourages the sampled response. A negative one discourages it. If all four rewards are identical, the trainer skips the group. Change one score and you change the mean and standard deviation for everyone.

In one saved group, the original verifier gave all four answers a perfect score. The trainer threw the whole group away. After I added boundary cases, the same four answers looked like this.

| | A | B | C | D |
|---|---:|---:|---:|---:|
| Original reward | 1 | 1 | 1 | 1 |
| Revised reward | 0.931 | 1 | 0.931 | 1 |
| Revised advantage | −1 | +1 | −1 | +1 |

Those four generations had contained a useful distinction all along.

Across the original 168 responses, revising the tests changed **96 advantage coefficients**. Eleven switched directly from positive to negative or vice versa. Only one of those eleven was itself a false pass. Most of the reversals happened among partially correct answers.

This was a replay of fixed responses. It tells me how the trainer would have weighted those answers. Once I actually update the model, the next set of answers can change too.

## Two ways to spend the same four samples

I kept the execution environment fixed and compared two ways of converting results into rewards.

**Dense reward** gives half the score for getting a transaction history entirely right. The other half is split equally between matching individual balances and matching individual usage values, keyed by wallet and event. I average that score across the 25 histories.

**Exact-priority** starts with the same scores. If any answer in the group passes everything, I give each passing answer one and every other answer zero. If nobody passes, I keep the partial scores.

The entire intervention is small enough to fit here.

```python
scores = [row["reward"] for row in group]

if arm == "priority" and max(scores) == 1:
    scores = [float(score == 1) for score in scores]
```

Back to the opening example. I checked the saved traces. Both runs actually generated the same four answers in group three.

| Solution | Dense advantage | Exact-priority advantage |
|---|---:|---:|
| A | −1.05 | −0.58 |
| B | −0.65 | −0.58 |
| C | **+0.14** | **−0.58** |
| D | +1.57 | +1.73 |

The cost of this switch is real. When D exists, the trainer loses the distinction between A and C. On the other hand, if I used binary rewards all the time, I'd also lose that distinction when nobody solved the problem. In an earlier calibration, all six sampled groups involving strict rejection had zero correct answers. Pure binary scoring would have skipped every one.

There's a useful subtlety here. In the very first group, three answers passed and the fourth scored 0.173. Turning 0.173 into zero changed the raw reward but left the standardised advantages unchanged. With only two distinct scores, standardisation already removes the size of the gap. The switch changes the relative weights when there is a perfect solution **and the failures differ in quality**. That happened in 27 of the dense run's 64 groups.

## The experiment

I picked eight practice specifications from a larger synthetic curriculum. I deliberately included tasks Qwen sometimes solved and harder ones it rarely solved. The development set contained 16 different specifications from the same generator. The model saw one fixed worked example in every condition.

I ran the 4-bit model locally on an M2 Max using MLX. I froze the base weights and trained rank-8 LoRA adapters on four projections in the final transformer block, giving me 458,752 trainable parameters.

Both arms started with identical adapter weights, task order and sampling seeds. Each got 64 groups of four responses. I used one on-policy update per nonflat group, weighting the mean token loss of each response by its relative advantage. Dense made 57 updates and exact-priority made 49. They used about 42,000 generated training tokens each.

For evaluation, I sampled four answers per specification using the same evaluation seeds across checkpoints. Each answer had to pass the standard 25 histories and a further 268 checks. Practice repeated the training prompts with fresh draws. Development used prompts excluded from optimisation.

The baseline, both training runs and all evaluations took about eight hours in total.

## The two scoreboards disagreed

| Checkpoint | Practice | Development |
|---|---:|---:|
| Frozen Qwen | 8/32 | 30/64 |
| Dense, halfway | 16/32 | 27/64 |
| Dense, final | **21/32** | 35/64 |
| Exact-priority, halfway | 14/32 | 38/64 |
| Exact-priority, final | 16/32 | **47/64** |

At the halfway point, dense training had doubled the number of practice successes. On development it had lost three.

By the end, both adapters beat the frozen model on both sets. Exact-priority went from a baseline of 46.9% to **73.4% on development**. Across matched draws, it gained 19 successes and lost two.

I expected the difference between the adapters to come from the harder tasks. The model had struggled most with strict rejection, where a debit must either go through in full or leave the wallet untouched. So I split the development results by that rule.

| Payment rule | Frozen | Dense | Exact-priority |
|---|---:|---:|---:|
| Strict rejection | 1/24 | 10/24 | 11/24 |
| Allow partial payment | 29/40 | 25/40 | 36/40 |

The two adapters finished **one answer apart** on strict rejection. Eleven of the twelve extra successes for exact-priority came from partial payments.

The clearest example was protecting a minimum wallet balance. The frozen model scored 12/12. Dense training dropped to 8/12. Exact-priority finished at 12/12.

That changed the question I wanted to ask next. When a model learns a new rule, what determines whether it keeps applying the old ones correctly?

## How much should I believe this?

There are 64 development answers, but only 16 policies. Four draws from the same prompt share a lot. I resampled whole policies 20,000 times, keeping the four matched draws together.

| Development comparison | Difference | Approximate 95% bootstrap interval |
|---|---:|---:|
| Dense vs frozen | +7.8 pp | −14.1 to +29.7 pp |
| Exact-priority vs frozen | +26.6 pp | +10.9 to +43.8 pp |
| Exact-priority vs dense | +18.8 pp | −1.6 to +37.5 pp |

The comparison I care about most, exact-priority versus dense, still includes zero. And those intervals hold the trained adapters fixed. I have one completed training seed for this comparison.

The policies also share a generator and a SQL scaffold. Development informed which approach I wanted to pursue. A stronger test would repeat both training arms, freeze the selection rule and evaluate on independently written problems. I'd especially like to see whether the same behaviour survives a change from wallet limits to API rate limiting.

## One more knob I want to turn

Suppose a model independently solves a given prompt with probability $p$ per draw. With a group of size $G$, the probability that exact-priority falls back to partial credit is

$$
P(\text{no perfect answer})=(1-p)^G.
$$

At a 10% success rate, four samples give the model partial credit about 66% of the time. With sixteen samples that falls to 19%.

So changing the group size also changes how often the model gets to learn from near misses. I'd like to vary that while holding the generation budget fixed, then measure acquisition and retention separately.

For now, the most useful thing I learned came from looking at those four answers side by side. I used to ask how close C was to being correct. Now I also ask what else the model generated in the same batch.

---

### Reproduce the numbers

The accompanying repository includes the SQLite environment, training code and all 992 responses from this comparison. Run `python results.py` with Python 3.12 to recompute the checkpoint table and paired intervals from the archived decisions. It also checks a sample of the SQL rewards. No model download is needed.

I used Codex to help implement the experiments, analyse the traces and prepare this write-up.
